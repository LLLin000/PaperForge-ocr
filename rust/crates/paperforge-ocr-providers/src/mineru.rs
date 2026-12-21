//! MinerU cloud OCR HTTP provider (`v1` Tasks API with auto-fallback to `v4` batch API),
//! OpenXLab AK/SK HMAC-SHA256 JWT exchange, pure-Rust ZIP extraction, and L1 normalization
//! for `content_list.json`, `middle.json`, `docvortex.middle`, and `structured_content.json`.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

use flate2::read::DeflateDecoder;
use paperforge_ocr_core::sha256_hex;
use paperforge_ocr_ir::{
    CoordinateSpace, RawBlock, RawDocument, RawPage, SpaceBBox, IR_SCHEMA_VERSION,
};
use serde_json::{json, Map, Value};

use crate::base::{compute_raw_hash, ProviderError};
use crate::http::{
    base64_encode, build_agent, hmac_sha256, percent_encode_path_segment, request_with_retry,
    same_origin, sleep_interruptible,
};

pub const DEFAULT_V1_BASE_URL: &str = "https://mineru.net/api";
pub const DEFAULT_OPENXLAB_AUTH_URL: &str =
    "https://openapi.openxlab.org.cn/api/v1/sso-be/api/v1/open/";
pub const DEFAULT_MODEL_VERSION: &str = "vlm";

const ZIP_EOCD_SIG: u32 = 0x0605_4b50;
const ZIP_CD_SIG: u32 = 0x0201_4b50;
const ZIP_LFH_SIG: u32 = 0x0403_4b50;
const MAX_ZIP_ENTRY_BYTES: u64 = 128 * 1024 * 1024;

static DATA_ID_SEQ: AtomicU64 = AtomicU64::new(1);

/// Configuration for [`MinerUProvider`].
#[derive(Debug, Clone)]
pub struct MinerUConfig {
    pub token: Option<String>,
    pub access_key: Option<String>,
    pub secret_key: Option<String>,
    pub openxlab_auth_url: String,
    pub v1_base_url: String,
    pub v4_base_url: String,
    pub api_protocol: String,
    pub model_version: String,
    pub language: String,
    pub is_ocr: bool,
    pub enable_formula: bool,
    pub enable_table: bool,
    pub tier: Option<String>,
    pub ocr_mode: String,
    pub page_range: Option<String>,
    pub timeout_s: u64,
    pub job_timeout_s: f64,
    pub poll_interval_s: f64,
    pub max_retries: usize,
    pub retry_backoff_s: f64,
    pub max_upload_mb: f64,
}

impl Default for MinerUConfig {
    fn default() -> Self {
        Self {
            token: None,
            access_key: None,
            secret_key: None,
            openxlab_auth_url: DEFAULT_OPENXLAB_AUTH_URL.to_string(),
            v1_base_url: DEFAULT_V1_BASE_URL.to_string(),
            v4_base_url: format!("{DEFAULT_V1_BASE_URL}/v4"),
            api_protocol: "auto".to_string(),
            model_version: DEFAULT_MODEL_VERSION.to_string(),
            language: "ch".to_string(),
            is_ocr: false,
            enable_formula: true,
            enable_table: true,
            tier: None,
            ocr_mode: "auto".to_string(),
            page_range: None,
            timeout_s: 120,
            job_timeout_s: 600.0,
            poll_interval_s: 3.0,
            max_retries: 3,
            retry_backoff_s: 1.0,
            max_upload_mb: 200.0,
        }
    }
}

fn split_base_urls(raw: &str) -> (String, String) {
    let trimmed = raw.trim().trim_end_matches('/');
    if let Some(stripped) = trimmed.strip_suffix("/v4") {
        (stripped.to_string(), trimmed.to_string())
    } else {
        (trimmed.to_string(), format!("{trimmed}/v4"))
    }
}

impl MinerUConfig {
    /// Load defaults from standard `MINERU_*` / `OPENXLAB_*` environment variables.
    pub fn from_env() -> Self {
        Self::from_env_lookup(|k| std::env::var(k).ok())
    }

    /// Load defaults via a custom env lookup function (deterministic in tests).
    pub fn from_env_lookup(get_env: impl Fn(&str) -> Option<String>) -> Self {
        let mut cfg = Self::default();
        let non_empty = |k: &str| {
            get_env(k)
                .map(|v| v.trim().to_string())
                .filter(|v| !v.is_empty())
        };
        cfg.token = non_empty("MINERU_API_KEY").or_else(|| non_empty("MINERU_TOKEN"));
        cfg.access_key = non_empty("MINERU_ACCESS_KEY").or_else(|| non_empty("OPENXLAB_AK"));
        cfg.secret_key = non_empty("MINERU_SECRET_KEY").or_else(|| non_empty("OPENXLAB_SK"));
        if let Some(auth_url) = non_empty("OPENXLAB_AUTH_URL") {
            cfg.openxlab_auth_url = format!("{}/", auth_url.trim_end_matches('/'));
        }
        if let Some(base_url) =
            non_empty("MINERU_API_URL").or_else(|| non_empty("MINERU_API_BASE_URL"))
        {
            let (v1, v4) = split_base_urls(&base_url);
            cfg.v1_base_url = v1;
            cfg.v4_base_url = v4;
        }
        cfg
    }

    /// Merge JSON config fields (e.g. from `--provider-config`) over this config.
    pub fn apply_json(&mut self, value: &Value) -> Result<(), ProviderError> {
        let Some(obj) = value.as_object() else {
            return Err(ProviderError::InvalidConfig(
                "MinerU provider config must be a JSON object".to_string(),
            ));
        };
        if let Some(v) = obj.get("token").and_then(Value::as_str) {
            let t = v.trim();
            self.token = (!t.is_empty()).then(|| t.to_string());
        }
        if let Some(v) = obj.get("access_key").and_then(Value::as_str) {
            let t = v.trim();
            self.access_key = (!t.is_empty()).then(|| t.to_string());
        }
        if let Some(v) = obj.get("secret_key").and_then(Value::as_str) {
            let t = v.trim();
            self.secret_key = (!t.is_empty()).then(|| t.to_string());
        }
        if let Some(v) = obj.get("openxlab_auth_url").and_then(Value::as_str) {
            let t = v.trim().trim_end_matches('/');
            if !t.is_empty() {
                self.openxlab_auth_url = format!("{t}/");
            }
        }
        if let Some(v) = obj.get("base_url").and_then(Value::as_str) {
            if !v.trim().is_empty() {
                let (v1, v4) = split_base_urls(v);
                self.v1_base_url = v1;
                self.v4_base_url = v4;
            }
        }
        if let Some(v) = obj.get("api_protocol").and_then(Value::as_str) {
            match v {
                "auto" | "v1" | "v4" => self.api_protocol = v.to_string(),
                other => {
                    return Err(ProviderError::InvalidConfig(format!(
                        "api_protocol must be 'auto', 'v1', or 'v4', got '{other}'"
                    )));
                }
            }
        }
        if let Some(v) = obj.get("model_version").and_then(Value::as_str) {
            match v {
                "pipeline" | "vlm" | "MinerU-HTML" => self.model_version = v.to_string(),
                other => {
                    return Err(ProviderError::InvalidConfig(format!(
                        "Unsupported MinerU API model_version: '{other}'"
                    )));
                }
            }
        }
        if let Some(v) = obj.get("tier").and_then(Value::as_str) {
            match v {
                "flash" | "basic" | "standard" | "advanced" => self.tier = Some(v.to_string()),
                other => {
                    return Err(ProviderError::InvalidConfig(format!(
                        "Unsupported MinerU API tier: '{other}'"
                    )));
                }
            }
        }
        if let Some(v) = obj.get("ocr_mode").and_then(Value::as_str) {
            match v {
                "auto" | "txt" | "ocr" => self.ocr_mode = v.to_string(),
                other => {
                    return Err(ProviderError::InvalidConfig(format!(
                        "Unsupported MinerU API ocr_mode: '{other}'"
                    )));
                }
            }
        }
        if let Some(v) = obj.get("language").and_then(Value::as_str) {
            if !v.trim().is_empty() {
                self.language = v.trim().to_string();
            }
        }
        if let Some(b) = obj.get("is_ocr").and_then(Value::as_bool) {
            self.is_ocr = b;
        }
        if let Some(b) = obj.get("enable_formula").and_then(Value::as_bool) {
            self.enable_formula = b;
        }
        if let Some(b) = obj.get("enable_table").and_then(Value::as_bool) {
            self.enable_table = b;
        }
        if let Some(v) = obj.get("page_range").and_then(Value::as_str) {
            let p = v.trim();
            self.page_range = (!p.is_empty()).then(|| p.to_string());
        }
        if let Some(v) = obj.get("timeout").or_else(|| obj.get("timeout_s")) {
            if let Some(n) = v.as_u64() {
                self.timeout_s = n.max(1);
            } else if let Some(f) = v.as_f64() {
                if f.is_finite() && f > 0.0 {
                    self.timeout_s = f.ceil() as u64;
                }
            }
        }
        if let Some(f) = obj.get("job_timeout_s").and_then(Value::as_f64) {
            if f.is_finite() && f > 0.0 {
                self.job_timeout_s = f;
            }
        }
        if let Some(f) = obj.get("poll_interval_s").and_then(Value::as_f64) {
            if f.is_finite() && f >= 0.0 {
                self.poll_interval_s = f;
            }
        }
        if let Some(n) = obj.get("max_retries").and_then(Value::as_u64) {
            self.max_retries = n as usize;
        }
        if let Some(f) = obj.get("retry_backoff_s").and_then(Value::as_f64) {
            if f.is_finite() && f >= 0.0 {
                self.retry_backoff_s = f;
            }
        }
        if let Some(f) = obj.get("max_upload_mb").and_then(Value::as_f64) {
            if f.is_finite() && f > 0.0 {
                self.max_upload_mb = f;
            }
        }
        Ok(())
    }
}

/// MinerU cloud HTTP provider emitting immutable L1 `RawDocument`.
#[derive(Debug, Clone)]
pub struct MinerUProvider {
    config: MinerUConfig,
}

impl MinerUProvider {
    pub fn new(config: MinerUConfig) -> Self {
        Self { config }
    }

    pub fn from_env() -> Self {
        Self::new(MinerUConfig::from_env())
    }

    pub fn from_env_with_json(override_cfg: Option<&Value>) -> Result<Self, ProviderError> {
        let mut cfg = MinerUConfig::from_env();
        if let Some(v) = override_cfg {
            cfg.apply_json(v)?;
        }
        Ok(Self::new(cfg))
    }

    pub fn config(&self) -> &MinerUConfig {
        &self.config
    }

    /// Normalize an in-memory MinerU JSON payload (`content_list`, `middle`, `docvortex.middle`,
    /// or `structured_content.json`).
    pub fn normalize_value(
        &self,
        payload: &Value,
        doc_id: &str,
    ) -> Result<RawDocument, ProviderError> {
        normalize_mineru_payload(payload, doc_id, "mineru", &self.config.model_version)
    }

    /// Parse a local `.json` or `.pdf` file (PDFs are uploaded to the MinerU cloud API).
    pub fn parse_file(
        &self,
        path: &Path,
        doc_id: Option<&str>,
        cancel: Option<&AtomicBool>,
    ) -> Result<RawDocument, ProviderError> {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(ProviderError::Cancelled);
        }
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let resolved_id = doc_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or(stem);

        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        match ext.as_str() {
            "json" => {
                let text = fs::read_to_string(path).map_err(|source| ProviderError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
                let val: Value = serde_json::from_str(&text)?;
                self.normalize_value(&val, resolved_id)
            }
            "pdf" => self.parse_pdf(path, resolved_id, cancel),
            _ => Err(ProviderError::UnsupportedSource(format!(
                "MinerU cloud provider expects .pdf or .json, got {}",
                path.display()
            ))),
        }
    }

    /// Upload a PDF to the MinerU cloud API, poll until completion, extract ZIP/JSON, and normalize.
    pub fn parse_pdf(
        &self,
        pdf_path: &Path,
        doc_id: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<RawDocument, ProviderError> {
        let agent = build_agent(self.config.timeout_s);
        let token = self.ensure_token(&agent, cancel)?;

        let pdf_bytes = fs::read(pdf_path).map_err(|source| ProviderError::Io {
            path: pdf_path.to_path_buf(),
            source,
        })?;
        let max_bytes = (self.config.max_upload_mb * 1024.0 * 1024.0) as u64;
        if (pdf_bytes.len() as u64) > max_bytes {
            return Err(ProviderError::InvalidConfig(format!(
                "PDF exceeds MinerU upload limit of {} MiB",
                self.config.max_upload_mb
            )));
        }

        let filename = pdf_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("document.pdf");

        match self.config.api_protocol.as_str() {
            "v1" => self.parse_v1(&agent, &token, filename, &pdf_bytes, doc_id, cancel),
            "v4" => self.parse_v4(&agent, &token, filename, &pdf_bytes, doc_id, cancel),
            _ => match self.parse_v1(&agent, &token, filename, &pdf_bytes, doc_id, cancel) {
                Ok(doc) => Ok(doc),
                Err(err) if is_v1_unavailable(&err) => {
                    if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                        return Err(ProviderError::Cancelled);
                    }
                    self.parse_v4(&agent, &token, filename, &pdf_bytes, doc_id, cancel)
                }
                Err(err) => Err(err),
            },
        }
    }

    fn ensure_token(
        &self,
        agent: &ureq::Agent,
        cancel: Option<&AtomicBool>,
    ) -> Result<String, ProviderError> {
        if let Some(ref t) = self.config.token {
            if !t.trim().is_empty() {
                return Ok(t.trim().to_string());
            }
        }
        let (Some(ak), Some(sk)) = (
            self.config
                .access_key
                .as_deref()
                .filter(|s| !s.trim().is_empty()),
            self.config
                .secret_key
                .as_deref()
                .filter(|s| !s.trim().is_empty()),
        ) else {
            return Err(ProviderError::AuthRequired(
                "MinerU API requires MINERU_API_KEY or MINERU_ACCESS_KEY + MINERU_SECRET_KEY (OpenXLab AK/SK)"
                    .to_string(),
            ));
        };

        let headers = vec![
            ("Content-Type".to_string(), "application/json".to_string()),
            ("accept".to_string(), "application/json".to_string()),
        ];

        let auth_url = format!("{}auth", self.config.openxlab_auth_url);
        let auth_body = serde_json::to_vec(&json!({"ak": ak.trim()}))?;
        let auth_resp = request_with_retry(
            agent,
            "POST",
            &auth_url,
            &headers,
            Some(&auth_body),
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if auth_resp.status >= 400 {
            return Err(ProviderError::Api(format!(
                "MinerU API HTTP {}: {}",
                auth_resp.status,
                auth_resp.text_preview(500)
            )));
        }
        let auth_json: Value = auth_resp
            .json()
            .map_err(|e| ProviderError::Api(format!("OpenXLab auth invalid JSON: {e}")))?;
        let auth_data = unwrap_openxlab_payload(&auth_json, "auth")?;
        let nonce = auth_data
            .get("nonce")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::Api("OpenXLab auth response omitted nonce".to_string())
            })?;

        let sig = base64_encode(&hmac_sha256(sk.trim().as_bytes(), nonce.as_bytes()));
        let jwt_url = format!("{}getJwt", self.config.openxlab_auth_url);
        let jwt_body = serde_json::to_vec(&json!({"ak": ak.trim(), "d": sig}))?;
        let jwt_resp = request_with_retry(
            agent,
            "POST",
            &jwt_url,
            &headers,
            Some(&jwt_body),
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if jwt_resp.status >= 400 {
            return Err(ProviderError::Api(format!(
                "MinerU API HTTP {}: {}",
                jwt_resp.status,
                jwt_resp.text_preview(500)
            )));
        }
        let jwt_json: Value = jwt_resp
            .json()
            .map_err(|e| ProviderError::Api(format!("OpenXLab getJwt invalid JSON: {e}")))?;
        let jwt_data = unwrap_openxlab_payload(&jwt_json, "getJwt")?;
        let jwt = jwt_data
            .get("jwt")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::Api("OpenXLab getJwt response omitted jwt".to_string())
            })?;
        Ok(jwt.to_string())
    }

    fn parse_v1(
        &self,
        agent: &ureq::Agent,
        token: &str,
        filename: &str,
        pdf_bytes: &[u8],
        doc_id: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<RawDocument, ProviderError> {
        let sha256sum = sha256_hex(pdf_bytes);
        let mut file_info = json!({
            "file_name": filename,
            "bytes": pdf_bytes.len(),
            "sha256sum": sha256sum,
        });
        if let Some(ref pr) = self.config.page_range {
            file_info["page_range"] = json!(pr);
        }
        let mut task_payload = json!({
            "files": [file_info],
            "output_formats": ["default"],
            "ocr_mode": self.config.ocr_mode,
        });
        if let Some(ref tier) = self.config.tier {
            task_payload["tier"] = json!(tier);
        }

        let create_url = format!("{}/v1/tasks", self.config.v1_base_url);
        let body = serde_json::to_vec(&task_payload)?;
        let headers = vec![
            ("Authorization".to_string(), format!("Bearer {token}")),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        let create_resp = request_with_retry(
            agent,
            "POST",
            &create_url,
            &headers,
            Some(&body),
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if create_resp.status >= 400 {
            return Err(ProviderError::Api(format!(
                "MinerU API HTTP {}: {}",
                create_resp.status,
                create_resp.text_preview(500)
            )));
        }
        let created_json = parse_mineru_api_json(&create_resp.body)?;
        let created = created_json
            .get("data")
            .and_then(Value::as_object)
            .or_else(|| created_json.as_object())
            .ok_or_else(|| {
                ProviderError::Api("MinerU Tasks API returned non-object response".to_string())
            })?;

        let task_id = created
            .get("task_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::Api(
                    "MinerU Tasks API create response omitted task_id, status, or files"
                        .to_string(),
                )
            })?
            .to_string();
        let initial_status = created
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let files = created
            .get("files")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .ok_or_else(|| {
                ProviderError::Api(
                    "MinerU Tasks API create response omitted task_id, status, or files"
                        .to_string(),
                )
            })?;
        if initial_status.is_empty() {
            return Err(ProviderError::Api(
                "MinerU Tasks API create response omitted task_id, status, or files".to_string(),
            ));
        }

        let mut file_row = files[0].clone();
        let file_status = file_row
            .get("status")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_ascii_lowercase();
        let v1_origin = format!("{}/", self.config.v1_base_url);
        if file_status == "waiting-file" {
            if let Some(upload) = file_row.get("upload").and_then(Value::as_object) {
                let upload_url = upload
                    .get("url")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                    .ok_or_else(|| {
                        ProviderError::Api(
                            "MinerU Tasks API returned invalid upload details".to_string(),
                        )
                    })?;
                let mut up_headers: Vec<(String, String)> = upload
                    .get("headers")
                    .and_then(Value::as_object)
                    .map(|m| {
                        m.iter()
                            .filter_map(|(k, v)| v.as_str().map(|s| (k.clone(), s.to_string())))
                            .collect()
                    })
                    .unwrap_or_default();
                if same_origin(upload_url, &v1_origin) {
                    up_headers.retain(|(k, _)| !k.eq_ignore_ascii_case("authorization"));
                    up_headers.push(("Authorization".to_string(), format!("Bearer {token}")));
                }
                up_headers.retain(|(k, _)| !k.eq_ignore_ascii_case("content-length"));
                up_headers.push(("Content-Length".to_string(), pdf_bytes.len().to_string()));
                let up_resp = request_with_retry(
                    agent,
                    "PUT",
                    upload_url,
                    &up_headers,
                    Some(pdf_bytes),
                    self.config.max_retries,
                    self.config.retry_backoff_s,
                    cancel,
                )?;
                if up_resp.status >= 400 {
                    return Err(ProviderError::Api(format!(
                        "MinerU API HTTP {}: {}",
                        up_resp.status,
                        up_resp.text_preview(500)
                    )));
                }
            }
        }

        let deadline =
            Instant::now() + Duration::from_secs_f64(self.config.job_timeout_s.max(0.001));
        let poll_url = format!(
            "{}/v1/tasks/{}",
            self.config.v1_base_url,
            percent_encode_path_segment(&task_id)
        );
        let auth_header = vec![("Authorization".to_string(), format!("Bearer {token}"))];

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(ProviderError::Cancelled);
            }
            let poll_resp = request_with_retry(
                agent,
                "GET",
                &poll_url,
                &auth_header,
                None,
                self.config.max_retries,
                self.config.retry_backoff_s,
                cancel,
            )?;
            if poll_resp.status >= 400 {
                return Err(ProviderError::Api(format!(
                    "MinerU API HTTP {}: {}",
                    poll_resp.status,
                    poll_resp.text_preview(500)
                )));
            }
            let poll_json = parse_mineru_api_json(&poll_resp.body)?;
            let current = poll_json
                .get("data")
                .and_then(Value::as_object)
                .or_else(|| poll_json.as_object())
                .ok_or_else(|| {
                    ProviderError::Api("MinerU Tasks API poll returned non-object".to_string())
                })?;
            let status = current
                .get("status")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_ascii_lowercase();
            if let Some(first_row) = current
                .get("files")
                .and_then(Value::as_array)
                .and_then(|a| a.first())
            {
                if first_row.is_object() {
                    file_row = first_row.clone();
                }
            }

            match status.as_str() {
                "failed" | "canceled" => {
                    let detail = current
                        .get("message")
                        .or_else(|| current.get("error"))
                        .or_else(|| file_row.get("message"))
                        .and_then(Value::as_str)
                        .unwrap_or(&status);
                    return Err(ProviderError::Api(format!(
                        "MinerU API task {status}: {detail}"
                    )));
                }
                "completed" | "partial" => {
                    let result_url = file_row
                        .get("result_url")
                        .or_else(|| current.get("result_url"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            ProviderError::Api(
                                "MinerU Tasks API completed without result_url".to_string(),
                            )
                        })?;
                    let dl_headers: Vec<(String, String)> = if same_origin(result_url, &v1_origin) {
                        vec![("Authorization".to_string(), format!("Bearer {token}"))]
                    } else {
                        Vec::new()
                    };
                    let dl_resp = request_with_retry(
                        agent,
                        "GET",
                        result_url,
                        &dl_headers,
                        None,
                        self.config.max_retries,
                        self.config.retry_backoff_s,
                        cancel,
                    )?;
                    if dl_resp.status >= 400 {
                        return Err(ProviderError::Api(format!(
                            "MinerU API HTTP {}: {}",
                            dl_resp.status,
                            dl_resp.text_preview(500)
                        )));
                    }
                    let mut doc = self.normalize_result_bytes(&dl_resp.body, doc_id)?;
                    if doc.pages.is_empty() || doc.pages.iter().all(|p| p.blocks.is_empty()) {
                        return Err(ProviderError::Api(
                            "MinerU result ZIP normalized to an empty document".to_string(),
                        ));
                    }
                    doc.metadata.insert("task_id".to_string(), json!(task_id));
                    return Ok(doc);
                }
                "waiting-file" | "uploading" | "pending" | "running" => {
                    if Instant::now() >= deadline {
                        return Err(ProviderError::Timeout(format!(
                            "MinerU API task timed out after {}s (task {task_id})",
                            self.config.job_timeout_s
                        )));
                    }
                    sleep_interruptible(self.config.poll_interval_s, cancel)?;
                }
                other => {
                    return Err(ProviderError::Api(format!(
                        "MinerU Tasks API returned unknown status: {other}"
                    )));
                }
            }
        }
    }

    fn parse_v4(
        &self,
        agent: &ureq::Agent,
        token: &str,
        filename: &str,
        pdf_bytes: &[u8],
        doc_id: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<RawDocument, ProviderError> {
        let seq = DATA_ID_SEQ.fetch_add(1, Ordering::Relaxed);
        let raw_data_id = sha256_hex(format!("{filename}:{}:{seq}", std::process::id()).as_bytes());
        let data_id = &raw_data_id[..30];

        let payload = json!({
            "files": [{"name": filename, "data_id": data_id}],
            "model_version": self.config.model_version,
            "language": self.config.language,
            "is_ocr": self.config.is_ocr,
            "enable_formula": self.config.enable_formula,
            "enable_table": self.config.enable_table,
        });
        let init_url = format!("{}/file-urls/batch", self.config.v4_base_url);
        let body = serde_json::to_vec(&payload)?;
        let headers = vec![
            ("Authorization".to_string(), format!("Bearer {token}")),
            ("Content-Type".to_string(), "application/json".to_string()),
        ];
        let init_resp = request_with_retry(
            agent,
            "POST",
            &init_url,
            &headers,
            Some(&body),
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if init_resp.status >= 400 {
            return Err(ProviderError::Api(format!(
                "MinerU API HTTP {}: {}",
                init_resp.status,
                init_resp.text_preview(500)
            )));
        }
        let init_json = parse_mineru_api_json(&init_resp.body)?;
        let data = init_json
            .get("data")
            .and_then(Value::as_object)
            .ok_or_else(|| {
                ProviderError::Api(
                    "MinerU API upload preflight did not return batch_id and file_urls".to_string(),
                )
            })?;
        let batch_id = data
            .get("batch_id")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::Api(
                    "MinerU API upload preflight did not return batch_id and file_urls".to_string(),
                )
            })?
            .to_string();
        let upload_url = data
            .get("file_urls")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .ok_or_else(|| {
                ProviderError::Api(
                    "MinerU API upload preflight did not return batch_id and file_urls".to_string(),
                )
            })?;

        let up_headers = vec![("Content-Type".to_string(), "application/pdf".to_string())];
        let up_resp = request_with_retry(
            agent,
            "PUT",
            upload_url,
            &up_headers,
            Some(pdf_bytes),
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if up_resp.status >= 400 {
            return Err(ProviderError::Api(format!(
                "MinerU API HTTP {}: {}",
                up_resp.status,
                up_resp.text_preview(500)
            )));
        }

        let deadline =
            Instant::now() + Duration::from_secs_f64(self.config.job_timeout_s.max(0.001));
        let poll_url = format!(
            "{}/extract-results/batch/{}",
            self.config.v4_base_url,
            percent_encode_path_segment(&batch_id)
        );
        let auth_header = vec![("Authorization".to_string(), format!("Bearer {token}"))];

        loop {
            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(ProviderError::Cancelled);
            }
            let poll_resp = request_with_retry(
                agent,
                "GET",
                &poll_url,
                &auth_header,
                None,
                self.config.max_retries,
                self.config.retry_backoff_s,
                cancel,
            )?;
            if poll_resp.status >= 400 {
                return Err(ProviderError::Api(format!(
                    "MinerU API HTTP {}: {}",
                    poll_resp.status,
                    poll_resp.text_preview(500)
                )));
            }
            let poll_json = parse_mineru_api_json(&poll_resp.body)?;
            let rows = poll_json
                .get("data")
                .and_then(|d| d.get("extract_result"))
                .and_then(Value::as_array)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let row = rows
                .iter()
                .find(|r| r.get("data_id").and_then(Value::as_str) == Some(data_id))
                .or_else(|| {
                    rows.iter()
                        .find(|r| r.get("file_name").and_then(Value::as_str) == Some(filename))
                });
            let state = row
                .and_then(|r| r.get("state"))
                .and_then(Value::as_str)
                .unwrap_or("pending")
                .to_ascii_lowercase();

            match state.as_str() {
                "failed" => {
                    let msg = row
                        .and_then(|r| r.get("err_msg"))
                        .and_then(Value::as_str)
                        .unwrap_or("unknown error");
                    return Err(ProviderError::Api(format!(
                        "MinerU API extraction failed: {msg}"
                    )));
                }
                "done" => {
                    let zip_url = row
                        .and_then(|r| r.get("full_zip_url"))
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .ok_or_else(|| {
                            ProviderError::Api(
                                "MinerU API completed without full_zip_url".to_string(),
                            )
                        })?;
                    let zip_resp = request_with_retry(
                        agent,
                        "GET",
                        zip_url,
                        &[],
                        None,
                        self.config.max_retries,
                        self.config.retry_backoff_s,
                        cancel,
                    )?;
                    if zip_resp.status >= 400 {
                        return Err(ProviderError::Api(format!(
                            "MinerU API HTTP {}: {}",
                            zip_resp.status,
                            zip_resp.text_preview(500)
                        )));
                    }
                    let mut doc = self.normalize_result_bytes(&zip_resp.body, doc_id)?;
                    if doc.pages.is_empty() || doc.pages.iter().all(|p| p.blocks.is_empty()) {
                        return Err(ProviderError::Api(
                            "MinerU result ZIP normalized to an empty document".to_string(),
                        ));
                    }
                    doc.metadata.insert("batch_id".to_string(), json!(batch_id));
                    return Ok(doc);
                }
                "waiting-file" | "uploading" | "pending" | "running" | "converting" => {
                    if Instant::now() >= deadline {
                        return Err(ProviderError::Timeout(format!(
                            "MinerU API job timed out after {}s (batch {batch_id})",
                            self.config.job_timeout_s
                        )));
                    }
                    sleep_interruptible(self.config.poll_interval_s, cancel)?;
                }
                other => {
                    return Err(ProviderError::Api(format!(
                        "MinerU API returned unknown extraction state: {other}"
                    )));
                }
            }
        }
    }

    fn normalize_result_bytes(
        &self,
        bytes: &[u8],
        doc_id: &str,
    ) -> Result<RawDocument, ProviderError> {
        let trimmed = bytes.iter().copied().find(|b| !b.is_ascii_whitespace());
        if matches!(trimmed, Some(b'{') | Some(b'[')) {
            if let Ok(val) = serde_json::from_slice::<Value>(bytes) {
                return self.normalize_value(&val, doc_id);
            }
        }
        let entries = extract_zip_json_entries(bytes)?;
        for (_name, payload_bytes) in entries {
            if let Ok(val) = serde_json::from_slice::<Value>(&payload_bytes) {
                if let Ok(doc) = self.normalize_value(&val, doc_id) {
                    return Ok(doc);
                }
            }
        }
        Err(ProviderError::Api(
            "MinerU result ZIP contains no supported content_list or middle JSON".to_string(),
        ))
    }
}

fn is_v1_unavailable(err: &ProviderError) -> bool {
    let ProviderError::Api(msg) = err else {
        return false;
    };
    let lower = msg.to_ascii_lowercase();
    lower.contains("http 404:")
        || lower.contains("http 405:")
        || lower.contains("api error 404:")
        || lower.contains("api error 405:")
        || (!lower.contains("http ") && lower.contains("endpoint not found"))
}

fn parse_mineru_api_json(bytes: &[u8]) -> Result<Value, ProviderError> {
    let data: Value = serde_json::from_slice(bytes)
        .map_err(|e| ProviderError::Api(format!("MinerU API returned invalid JSON: {e}")))?;
    let Some(obj) = data.as_object() else {
        return Err(ProviderError::Api(
            "MinerU API returned a non-object JSON response".to_string(),
        ));
    };
    if let Some(code_val) = obj.get("code") {
        let code_str = match code_val {
            Value::Number(n) => n.to_string(),
            Value::String(s) => s.clone(),
            Value::Null => "0".to_string(),
            other => other.to_string(),
        };
        if code_str != "0" && !code_str.is_empty() {
            let explanation = match code_str.as_str() {
                "A0202" => "invalid or expired API token",
                "A0211" => "token expired; refresh the API token",
                _ => "check API credentials, quota, and request parameters",
            };
            let msg = obj
                .get("msg")
                .or_else(|| obj.get("message"))
                .and_then(Value::as_str)
                .unwrap_or(explanation);
            return Err(ProviderError::Api(format!(
                "MinerU API error {code_str}: {msg}"
            )));
        }
    }
    Ok(data)
}

fn unwrap_openxlab_payload<'a>(
    data: &'a Value,
    action: &str,
) -> Result<&'a Map<String, Value>, ProviderError> {
    let Some(root) = data.as_object() else {
        return Err(ProviderError::Api(format!(
            "OpenXLab {action} returned an invalid payload"
        )));
    };
    let code_str = root
        .get("msgCode")
        .or_else(|| root.get("code"))
        .map(|v| match v {
            Value::String(s) => s.clone(),
            Value::Number(n) => n.to_string(),
            Value::Null => String::new(),
            other => other.to_string(),
        })
        .unwrap_or_default();
    if !matches!(code_str.as_str(), "" | "0" | "10000") {
        let msg = root
            .get("msg")
            .or_else(|| root.get("message"))
            .and_then(Value::as_str)
            .unwrap_or("unknown error");
        return Err(ProviderError::Api(format!(
            "OpenXLab {action} failed: {msg}"
        )));
    }
    let mut body = data;
    for _ in 0..3 {
        let Some(m) = body.as_object() else { break };
        if let Some(next) = m.get("data").filter(|d| d.is_object()) {
            body = next;
        } else {
            break;
        }
    }
    body.as_object()
        .ok_or_else(|| ProviderError::Api(format!("OpenXLab {action} returned an invalid payload")))
}

/// Extract `.json` entries from a ZIP archive sorted by MinerU priority
/// (`content_list` first, then `middle`, then lexicographic).
pub fn extract_zip_json_entries(buf: &[u8]) -> Result<Vec<(String, Vec<u8>)>, ProviderError> {
    let (cd_offset, cd_size, entry_count) = parse_zip_eocd(buf)?;
    let cd_end = cd_offset
        .checked_add(cd_size)
        .ok_or_else(|| ProviderError::Zip("central directory offset overflow".to_string()))?;
    if cd_end > buf.len() {
        return Err(ProviderError::Zip(
            "central directory extends past EOF".to_string(),
        ));
    }

    let mut candidates: Vec<(String, u16, usize, usize, usize)> = Vec::new();
    let mut pos = cd_offset;
    for _ in 0..entry_count {
        if pos + 46 > buf.len() {
            return Err(ProviderError::Zip(
                "truncated central directory entry".to_string(),
            ));
        }
        if read_u32_le(buf, pos) != ZIP_CD_SIG {
            return Err(ProviderError::Zip(
                "invalid central directory signature".to_string(),
            ));
        }
        let method = read_u16_le(buf, pos + 10);
        let comp_size = read_u32_le(buf, pos + 20);
        let uncomp_size = read_u32_le(buf, pos + 24);
        let fname_len = read_u16_le(buf, pos + 28) as usize;
        let extra_len = read_u16_le(buf, pos + 30) as usize;
        let comment_len = read_u16_le(buf, pos + 32) as usize;
        let lfh_offset = read_u32_le(buf, pos + 42);

        if comp_size == u32::MAX || uncomp_size == u32::MAX || lfh_offset == u32::MAX {
            return Err(ProviderError::Zip(
                "ZIP64 archives are not supported".to_string(),
            ));
        }
        let name_start = pos + 46;
        let name_end = name_start + fname_len;
        let next_pos = name_end + extra_len + comment_len;
        if next_pos > buf.len() {
            return Err(ProviderError::Zip(
                "central directory entry overflows archive".to_string(),
            ));
        }
        let raw_name = std::str::from_utf8(&buf[name_start..name_end])
            .map_err(|e| ProviderError::Zip(format!("non-UTF8 ZIP entry name: {e}")))?;
        pos = next_pos;

        if !is_safe_zip_path(raw_name) {
            return Err(ProviderError::Zip(format!(
                "MinerU result ZIP contains an unsafe path: {raw_name}"
            )));
        }
        if raw_name.ends_with('/') || !raw_name.to_ascii_lowercase().ends_with(".json") {
            continue;
        }
        candidates.push((
            raw_name.to_string(),
            method,
            lfh_offset as usize,
            comp_size as usize,
            uncomp_size as usize,
        ));
    }

    candidates.sort_by(|a, b| {
        let ka = (
            !a.0.contains("content_list"),
            !a.0.contains("middle"),
            a.0.as_str(),
        );
        let kb = (
            !b.0.contains("content_list"),
            !b.0.contains("middle"),
            b.0.as_str(),
        );
        ka.cmp(&kb)
    });

    let mut out = Vec::with_capacity(candidates.len());
    for (name, method, lfh_off, comp_size, uncomp_size) in candidates {
        if lfh_off + 30 > buf.len() || read_u32_le(buf, lfh_off) != ZIP_LFH_SIG {
            return Err(ProviderError::Zip(format!(
                "invalid local file header for `{name}`"
            )));
        }
        let lfh_fname_len = read_u16_le(buf, lfh_off + 26) as usize;
        let lfh_extra_len = read_u16_le(buf, lfh_off + 28) as usize;
        let data_start = lfh_off + 30 + lfh_fname_len + lfh_extra_len;
        let data_end = data_start
            .checked_add(comp_size)
            .ok_or_else(|| ProviderError::Zip(format!("entry `{name}` offset overflow")))?;
        if data_end > buf.len() {
            return Err(ProviderError::Zip(format!(
                "entry `{name}` extends past EOF"
            )));
        }
        if (uncomp_size as u64) > MAX_ZIP_ENTRY_BYTES {
            return Err(ProviderError::Zip(format!(
                "entry `{name}` exceeds {MAX_ZIP_ENTRY_BYTES} byte safety limit"
            )));
        }

        let payload = match method {
            0 => {
                if comp_size != uncomp_size {
                    return Err(ProviderError::Zip(format!(
                        "stored entry `{name}` comp_size ({comp_size}) != uncomp_size ({uncomp_size})"
                    )));
                }
                buf[data_start..data_end].to_vec()
            }
            8 => {
                let mut decoder = DeflateDecoder::new(&buf[data_start..data_end])
                    .take(MAX_ZIP_ENTRY_BYTES.saturating_add(1));
                let mut inflated = Vec::with_capacity(uncomp_size.min(4 * 1024 * 1024));
                decoder
                    .read_to_end(&mut inflated)
                    .map_err(|e| ProviderError::Zip(format!("deflate error in `{name}`: {e}")))?;
                if (inflated.len() as u64) > MAX_ZIP_ENTRY_BYTES {
                    return Err(ProviderError::Zip(format!(
                        "inflated entry `{name}` exceeded safety limit"
                    )));
                }
                inflated
            }
            other => {
                return Err(ProviderError::Zip(format!(
                    "unsupported ZIP compression method {other} for `{name}`"
                )));
            }
        };
        out.push((name, payload));
    }
    Ok(out)
}

fn is_safe_zip_path(name: &str) -> bool {
    if name.starts_with('/') || name.starts_with('\\') {
        return false;
    }
    let bytes = name.as_bytes();
    if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        return false;
    }
    for part in name.split(['/', '\\']) {
        if part == ".." {
            return false;
        }
    }
    true
}

fn parse_zip_eocd(buf: &[u8]) -> Result<(usize, usize, usize), ProviderError> {
    if buf.len() < 22 {
        return Err(ProviderError::Zip(
            "MinerU result was not a valid ZIP archive (too small)".to_string(),
        ));
    }
    let min_pos = buf.len().saturating_sub(22 + 65535);
    let mut pos = buf.len() - 22;
    loop {
        if read_u32_le(buf, pos) == ZIP_EOCD_SIG {
            let comment_len = read_u16_le(buf, pos + 20) as usize;
            if pos + 22 + comment_len == buf.len() {
                let entry_count = read_u16_le(buf, pos + 10) as usize;
                let cd_size = read_u32_le(buf, pos + 12) as usize;
                let cd_offset = read_u32_le(buf, pos + 16) as usize;
                return Ok((cd_offset, cd_size, entry_count));
            }
        }
        if pos == min_pos {
            break;
        }
        pos -= 1;
    }
    Err(ProviderError::Zip(
        "MinerU result was not a valid ZIP archive (missing EOCD)".to_string(),
    ))
}

#[inline]
fn read_u16_le(buf: &[u8], off: usize) -> u16 {
    u16::from_le_bytes([buf[off], buf[off + 1]])
}

#[inline]
fn read_u32_le(buf: &[u8], off: usize) -> u32 {
    u32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

// ── MinerU JSON normalization matching `paperforge_ocr.providers.mineru` ──

/// Map a MinerU block type into PaperForge-ocr canonical `raw_label` vocabulary.
pub fn map_mineru_label(
    mineru_type: &str,
    text_level: Option<i64>,
    page: i32,
    order_on_page: i32,
) -> &'static str {
    let key = mineru_type.trim().to_ascii_lowercase();
    if key == "title" {
        if text_level == Some(0)
            || (page == 1 && order_on_page == 0 && matches!(text_level, None | Some(1)))
        {
            return "doc_title";
        }
        return "paragraph_title";
    }
    match key.as_str() {
        "text" | "list" => "text",
        "paragraph_title" => "paragraph_title",
        "doc_title" => "doc_title",
        "abstract" => "abstract",
        "image" | "image_body" | "figure" | "figure_body" | "chart" | "chart_body" => "image",
        "figure_caption" | "image_caption" | "chart_caption" => "figure_title",
        "image_footnote" | "table_footnote" | "page_footnote" | "footnote" | "chart_footnote" => {
            "footnote"
        }
        "table" | "table_body" => "table",
        "table_caption" => "table_title",
        "equation" | "interline_equation" => "display_formula",
        "header" | "discarded" => "header",
        "footer" => "footer",
        "page_number" => "number",
        "ref_text" | "reference" | "index" => "reference_content",
        "aside_text" => "aside_text",
        _ => "text",
    }
}

/// Normalize a MinerU `content_list.json`, `middle.json`, `docvortex.middle`, or
/// `structured_content.json` value into an immutable L1 `RawDocument`.
pub fn normalize_mineru_payload(
    raw_payload: &Value,
    doc_id: &str,
    provider_name: &str,
    provider_version: &str,
) -> Result<RawDocument, ProviderError> {
    if is_docvortex_middle(raw_payload) || is_structured_content_json(raw_payload) {
        return normalize_docvortex_middle(raw_payload, doc_id, provider_name, provider_version);
    }
    if is_middle_json(raw_payload) {
        return normalize_middle_json(raw_payload, doc_id, provider_name, provider_version);
    }
    if is_content_list_json(raw_payload) {
        let items: &[Value] = if let Some(arr) = raw_payload.as_array() {
            arr
        } else if let Some(arr) = raw_payload.get("content_list").and_then(Value::as_array) {
            arr
        } else {
            &[]
        };
        return Ok(normalize_content_list(
            items,
            doc_id,
            provider_name,
            provider_version,
        ));
    }
    Err(ProviderError::InvalidPayload(
        "Unrecognized MinerU payload shape (expected content_list.json list or middle.json dict)"
            .to_string(),
    ))
}

fn is_docvortex_middle(v: &Value) -> bool {
    v.as_object().is_some_and(|m| {
        m.get("schema")
            .or_else(|| m.get("schema_id"))
            .and_then(Value::as_str)
            .is_some_and(|s| s.contains("docvortex.middle"))
    })
}

fn is_structured_content_json(v: &Value) -> bool {
    v.get("pages")
        .and_then(Value::as_array)
        .and_then(|pages| pages.first())
        .and_then(Value::as_object)
        .is_some_and(|p0| p0.get("blocks").is_some_and(Value::is_array))
}

fn is_middle_json(v: &Value) -> bool {
    v.as_object()
        .is_some_and(|m| m.get("pdf_info").is_some_and(Value::is_array))
}

fn is_content_list_json(v: &Value) -> bool {
    if let Some(arr) = v.as_array() {
        let Some(first) = arr.first() else {
            return true;
        };
        return first.as_object().is_some_and(|m| {
            m.contains_key("page_idx")
                || m.contains_key("type")
                || m.contains_key("img_path")
                || m.contains_key("table_body")
        });
    }
    v.as_object()
        .is_some_and(|m| m.get("content_list").is_some_and(Value::is_array))
}

fn safe_bbox(val: Option<&Value>) -> [f64; 4] {
    let Some(arr) = val.and_then(Value::as_array) else {
        return [0.0; 4];
    };
    if arr.len() < 4 {
        return [0.0; 4];
    }
    let f = |i: usize| arr[i].as_f64().unwrap_or(0.0);
    let (mut x0, mut y0, mut x1, mut y1) = (f(0), f(1), f(2), f(3));
    if x1 < x0 {
        std::mem::swap(&mut x0, &mut x1);
    }
    if y1 < y0 {
        std::mem::swap(&mut y0, &mut y1);
    }
    [x0, y0, x1, y1]
}

fn coerce_caption_text(val: Option<&Value>) -> String {
    match val {
        None | Some(Value::Null) => String::new(),
        Some(Value::String(s)) => s.trim().to_string(),
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| match v {
                Value::String(s) => {
                    let t = s.trim();
                    (!t.is_empty()).then(|| t.to_string())
                }
                Value::Null => None,
                other => {
                    let s = other.to_string();
                    let t = s.trim();
                    (!t.is_empty()).then(|| t.to_string())
                }
            })
            .collect::<Vec<_>>()
            .join(" "),
        Some(other) => other.to_string().trim().to_string(),
    }
}

fn wrap_math_text(raw: &str, node_type: &str) -> String {
    let text = raw.trim();
    if text.is_empty() {
        return String::new();
    }
    let kind = node_type.trim().to_ascii_lowercase();
    if matches!(
        kind.as_str(),
        "equation_inline" | "inline_equation" | "inline_formula" | "formula_inline"
    ) {
        if text.starts_with('$') || text.starts_with("\\(") {
            return text.to_string();
        }
        return format!("${text}$");
    }
    if matches!(
        kind.as_str(),
        "equation_display"
            | "display_equation"
            | "interline_equation"
            | "display_formula"
            | "equation_block"
    ) {
        if text.starts_with("$$") || text.starts_with("\\[") {
            return text.to_string();
        }
        return format!("$${text}$$");
    }
    text.to_string()
}

fn extract_lines_text(block: &Map<String, Value>) -> String {
    if let Some(s) = block
        .get("html")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return s.to_string();
    }
    if let Some(s) = block
        .get("text")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return s.to_string();
    }
    if let Some(s) = block
        .get("content")
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty())
    {
        return s.to_string();
    }
    let Some(lines) = block.get("lines").and_then(Value::as_array) else {
        return String::new();
    };
    let mut line_texts = Vec::new();
    for line in lines {
        let Some(spans) = line.get("spans").and_then(Value::as_array) else {
            continue;
        };
        let mut parts = Vec::new();
        for sp in spans {
            let Some(sm) = sp.as_object() else { continue };
            let sp_type = sm
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("text")
                .to_ascii_lowercase();
            if sp_type == "table" {
                if let Some(h) = sm.get("html").and_then(Value::as_str) {
                    parts.push(h.to_string());
                    continue;
                }
            }
            if let Some(c) = sm.get("content").and_then(Value::as_str) {
                let val = if sp_type == "inline_equation" && !c.is_empty() && !c.starts_with('$') {
                    format!("${c}$")
                } else if sp_type == "interline_equation" && !c.is_empty() && !c.starts_with("$$") {
                    format!("$${c}$$")
                } else {
                    c.to_string()
                };
                parts.push(val);
            }
        }
        let joined = parts.join("").trim().to_string();
        if !joined.is_empty() {
            line_texts.push(joined);
        }
    }
    line_texts.join("\n")
}

fn middle_content_item_text(item: &Map<String, Value>) -> String {
    let node_type = item.get("type").and_then(Value::as_str).unwrap_or("");
    let raw = item
        .get("text")
        .or_else(|| item.get("content"))
        .or_else(|| item.get("html"));
    let text = match raw {
        Some(Value::Array(children)) => children
            .iter()
            .filter_map(Value::as_object)
            .map(middle_content_item_text)
            .filter(|s| !s.is_empty())
            .collect::<Vec<_>>()
            .join("\n"),
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None => String::new(),
        Some(other) => other.to_string(),
    };
    wrap_math_text(&text, node_type)
}

fn middle_block_text(block: &Map<String, Value>) -> String {
    let btype = block.get("type").and_then(Value::as_str).unwrap_or("");
    for key in ["text", "html"] {
        if let Some(s) = block
            .get(key)
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
        {
            return wrap_math_text(s, btype);
        }
    }
    if let Some(content) = block.get("content") {
        match content {
            Value::Array(items) => {
                let text = items
                    .iter()
                    .filter_map(Value::as_object)
                    .map(middle_content_item_text)
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join("\n");
                if !text.is_empty() {
                    return text;
                }
            }
            Value::String(s) => {
                let w = wrap_math_text(s, btype);
                if !w.is_empty() {
                    return w;
                }
            }
            _ => {}
        }
    }
    extract_lines_text(block)
}

fn flatten_docvortex_blocks<'a>(blocks: &'a [Value], out: &mut Vec<&'a Map<String, Value>>) {
    for block in blocks {
        let Some(bm) = block.as_object() else {
            continue;
        };
        let children: Vec<&Value> = bm
            .get("content")
            .and_then(Value::as_array)
            .map(|items| {
                items
                    .iter()
                    .filter(|item| {
                        item.get("bbox")
                            .and_then(Value::as_array)
                            .is_some_and(|a| a.len() >= 4)
                    })
                    .collect()
            })
            .unwrap_or_default();
        if !children.is_empty() {
            for child in children {
                if let Some(cm) = child.as_object() {
                    let sub_slice = std::slice::from_ref(child);
                    if cm
                        .get("content")
                        .and_then(Value::as_array)
                        .is_some_and(|items| {
                            items.iter().any(|it| {
                                it.get("bbox")
                                    .and_then(Value::as_array)
                                    .is_some_and(|a| a.len() >= 4)
                            })
                        })
                    {
                        flatten_docvortex_blocks(sub_slice, out);
                    } else {
                        out.push(cm);
                    }
                }
            }
        } else {
            out.push(bm);
        }
    }
}

fn flatten_middle_blocks<'a>(blocks: &'a [Value], out: &mut Vec<&'a Map<String, Value>>) {
    for blk in blocks {
        let Some(bm) = blk.as_object() else { continue };
        if let Some(subs) = bm
            .get("blocks")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
        {
            flatten_middle_blocks(subs, out);
        } else {
            out.push(bm);
        }
    }
}

fn make_bbox_pair(coords: [f64; 4], pw: f64, ph: f64) -> (SpaceBBox, Option<SpaceBBox>) {
    let max_coord = coords.into_iter().fold(0.0_f64, f64::max);
    if (pw - 1.0).abs() < 1e-9 && (ph - 1.0).abs() < 1e-9 && max_coord <= 1.0 {
        let norm = SpaceBBox::new(
            coords[0].clamp(0.0, 1.0),
            coords[1].clamp(0.0, 1.0),
            coords[2].clamp(0.0, 1.0),
            coords[3].clamp(0.0, 1.0),
            CoordinateSpace::PageNormalized,
        )
        .unwrap_or(SpaceBBox {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            space: CoordinateSpace::PageNormalized,
        });
        (norm, None)
    } else {
        let raw = SpaceBBox::new(
            coords[0],
            coords[1],
            coords[2],
            coords[3],
            CoordinateSpace::Provider,
        )
        .unwrap_or(SpaceBBox {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            space: CoordinateSpace::Provider,
        });
        let norm = raw.normalize(pw, ph, true).unwrap_or(SpaceBBox {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            space: CoordinateSpace::PageNormalized,
        });
        (norm, Some(raw))
    }
}

fn normalize_docvortex_middle(
    payload: &Value,
    doc_id: &str,
    provider_name: &str,
    provider_version: &str,
) -> Result<RawDocument, ProviderError> {
    let layout_pages = payload
        .get("extensions")
        .and_then(|e| e.get("docvortex_layout"))
        .and_then(|l| l.get("pages"))
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let metadata = payload.get("metadata").and_then(Value::as_object);
    let version = metadata
        .and_then(|m| m.get("producer"))
        .and_then(|p| p.get("version"))
        .and_then(Value::as_str)
        .unwrap_or(provider_version)
        .to_string();

    let source_pages = payload
        .get("pages")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);

    let mut pages = Vec::with_capacity(source_pages.len());
    for (idx, page_info) in source_pages.iter().enumerate() {
        let Some(pm) = page_info.as_object() else {
            continue;
        };
        let pg_idx = pm
            .get("page_idx")
            .and_then(Value::as_i64)
            .unwrap_or(idx as i64) as usize;
        let pg = (pg_idx + 1) as i32;
        let layout = layout_pages.get(pg_idx).and_then(Value::as_object);
        let size_val = layout
            .and_then(|l| l.get("page_size"))
            .or_else(|| pm.get("page_size"))
            .or_else(|| metadata.and_then(|m| m.get("page_size")));
        let (pw, ph) = if let Some(arr) = size_val.and_then(Value::as_array) {
            if arr.len() >= 2 {
                (
                    arr[0].as_f64().unwrap_or(595.0),
                    arr[1].as_f64().unwrap_or(842.0),
                )
            } else {
                (595.0, 842.0)
            }
        } else {
            let pw = layout
                .and_then(|l| l.get("width_pt"))
                .or_else(|| pm.get("width_pt"))
                .and_then(Value::as_f64)
                .unwrap_or(595.0);
            let ph = layout
                .and_then(|l| l.get("height_pt"))
                .or_else(|| pm.get("height_pt"))
                .and_then(Value::as_f64)
                .unwrap_or(842.0);
            (pw, ph)
        };

        let raw_blocks = pm
            .get("blocks")
            .and_then(Value::as_array)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        if !raw_blocks.iter().any(|b| {
            b.as_object().is_some_and(|m| {
                m.get("bbox").is_some() || m.get("box").is_some() || m.get("position").is_some()
            })
        }) {
            return Err(ProviderError::InvalidPayload(format!(
                "MinerU 4.x docvortex.middle page {pg} has no block bbox"
            )));
        }
        let mut flat = Vec::new();
        flatten_docvortex_blocks(raw_blocks, &mut flat);

        let mut ir_blocks = Vec::with_capacity(flat.len());
        for (order_idx, blk) in flat.into_iter().enumerate() {
            let mut mtype = blk
                .get("type")
                .or_else(|| blk.get("block_type"))
                .and_then(Value::as_str)
                .unwrap_or("text")
                .trim()
                .to_ascii_lowercase();
            let subtype = blk
                .get("subtype")
                .or_else(|| blk.get("role"))
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim()
                .to_ascii_lowercase();
            if mtype == "caption" && !subtype.is_empty() {
                mtype = match subtype.as_str() {
                    "figure" | "image" => "image_caption".to_string(),
                    "table" => "table_caption".to_string(),
                    s if s.ends_with("_caption") => s.to_string(),
                    s => format!("{s}_caption"),
                };
            }
            let text_level = blk
                .get("text_level")
                .or_else(|| blk.get("level"))
                .and_then(Value::as_i64);
            let label = map_mineru_label(&mtype, text_level, pg, order_idx as i32);
            let coords = safe_bbox(
                blk.get("bbox")
                    .or_else(|| blk.get("box"))
                    .or_else(|| blk.get("position")),
            );
            let (norm_box, raw_box) = if coords[0] >= 0.0
                && coords[0] <= coords[2]
                && coords[2] <= 1.5
                && coords[1] >= 0.0
                && coords[1] <= coords[3]
                && coords[3] <= 1.5
            {
                let raw = SpaceBBox::new(
                    coords[0] * pw,
                    coords[1] * ph,
                    coords[2] * pw,
                    coords[3] * ph,
                    CoordinateSpace::Provider,
                )
                .ok();
                let norm = SpaceBBox::new(
                    coords[0].clamp(0.0, 1.0),
                    coords[1].clamp(0.0, 1.0),
                    coords[2].clamp(0.0, 1.0),
                    coords[3].clamp(0.0, 1.0),
                    CoordinateSpace::PageNormalized,
                )
                .unwrap_or(SpaceBBox {
                    x0: 0.0,
                    y0: 0.0,
                    x1: 0.0,
                    y1: 0.0,
                    space: CoordinateSpace::PageNormalized,
                });
                (norm, raw)
            } else {
                make_bbox_pair(coords, pw, ph)
            };

            let mut extra = BTreeMap::new();
            extra.insert("mineru_type".to_string(), json!(mtype));
            if !subtype.is_empty() {
                extra.insert("mineru_subtype".to_string(), json!(subtype));
            }
            if let Some(tl) = text_level {
                extra.insert("text_level".to_string(), json!(tl));
            }
            if let Some(ip) = blk
                .get("image_path")
                .or_else(|| blk.get("img_path"))
                .and_then(Value::as_str)
            {
                extra.insert("img_path".to_string(), json!(ip));
            }

            ir_blocks.push(RawBlock {
                block_id: format!("p{pg}_b{order_idx}"),
                page: pg,
                text: middle_block_text(blk),
                raw_label: label.to_string(),
                raw_order: order_idx as i32,
                bbox: norm_box,
                raw_bbox: raw_box,
                confidence: None,
                extra,
            });
        }
        pages.push(RawPage {
            page: pg,
            width: pw,
            height: ph,
            blocks: ir_blocks,
            rotation: 0,
        });
    }

    let raw_hash = compute_raw_hash(&pages);
    let mut doc_meta = BTreeMap::new();
    doc_meta.insert(
        "source_format".to_string(),
        json!("mineru_docvortex_middle"),
    );
    Ok(RawDocument {
        doc_id: doc_id.to_string(),
        provider_name: provider_name.to_string(),
        provider_version: version,
        schema_version: IR_SCHEMA_VERSION.to_string(),
        raw_hash,
        pages,
        metadata: doc_meta,
    })
}

fn normalize_middle_json(
    payload: &Value,
    doc_id: &str,
    provider_name: &str,
    provider_version: &str,
) -> Result<RawDocument, ProviderError> {
    let pdf_info = payload
        .get("pdf_info")
        .and_then(Value::as_array)
        .map(Vec::as_slice)
        .unwrap_or(&[]);
    let mut pages = Vec::with_capacity(pdf_info.len());

    for (idx, page_info) in pdf_info.iter().enumerate() {
        let Some(pm) = page_info.as_object() else {
            continue;
        };
        let pg = pm
            .get("page_idx")
            .and_then(Value::as_i64)
            .unwrap_or(idx as i64) as i32
            + 1;
        let (pw, ph) = pm
            .get("page_size")
            .and_then(Value::as_array)
            .filter(|a| a.len() >= 2)
            .map(|a| {
                let w = a[0].as_f64().unwrap_or(595.0);
                let h = a[1].as_f64().unwrap_or(842.0);
                if w > 0.0 && h > 0.0 {
                    (w, h)
                } else {
                    (595.0, 842.0)
                }
            })
            .unwrap_or((595.0, 842.0));

        let mut combined_values: Vec<Value> = Vec::new();
        let para_blocks = pm
            .get("para_blocks")
            .and_then(Value::as_array)
            .filter(|a| !a.is_empty())
            .or_else(|| pm.get("preproc_blocks").and_then(Value::as_array));
        if let Some(pb) = para_blocks {
            combined_values.extend(pb.iter().cloned());
        }
        if let Some(disc) = pm.get("discarded_blocks").and_then(Value::as_array) {
            combined_values.extend(disc.iter().cloned());
        }
        let mut flat = Vec::new();
        flatten_middle_blocks(&combined_values, &mut flat);

        let mut ir_blocks = Vec::with_capacity(flat.len());
        for (order_idx, blk) in flat.into_iter().enumerate() {
            let mtype = blk
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("text")
                .trim()
                .to_ascii_lowercase();
            let text_level = blk
                .get("level")
                .or_else(|| blk.get("text_level"))
                .and_then(Value::as_i64);
            let raw_label = map_mineru_label(&mtype, text_level, pg, order_idx as i32);
            let bb = safe_bbox(blk.get("bbox"));
            let (norm_box, raw_box) = make_bbox_pair(bb, pw, ph);
            let text = extract_lines_text(blk);

            let mut extra = BTreeMap::new();
            extra.insert("mineru_type".to_string(), json!(mtype));
            if let Some(tl) = text_level {
                extra.insert("text_level".to_string(), json!(tl));
            }
            if let Some(mi) = blk.get("index") {
                extra.insert("mineru_index".to_string(), mi.clone());
            }

            ir_blocks.push(RawBlock {
                block_id: format!("p{pg}_b{order_idx}"),
                page: pg,
                text,
                raw_label: raw_label.to_string(),
                raw_order: order_idx as i32,
                bbox: norm_box,
                raw_bbox: raw_box,
                confidence: None,
                extra,
            });
        }
        pages.push(RawPage {
            page: pg,
            width: pw,
            height: ph,
            blocks: ir_blocks,
            rotation: 0,
        });
    }

    let version = payload
        .get("_version_name")
        .and_then(Value::as_str)
        .unwrap_or(provider_version)
        .to_string();
    let raw_hash = compute_raw_hash(&pages);
    let mut doc_meta = BTreeMap::new();
    doc_meta.insert("source_format".to_string(), json!("mineru_middle_json"));
    Ok(RawDocument {
        doc_id: doc_id.to_string(),
        provider_name: provider_name.to_string(),
        provider_version: version,
        schema_version: IR_SCHEMA_VERSION.to_string(),
        raw_hash,
        pages,
        metadata: doc_meta,
    })
}

fn normalize_content_list(
    items: &[Value],
    doc_id: &str,
    provider_name: &str,
    provider_version: &str,
) -> RawDocument {
    let mut by_page: BTreeMap<i32, Vec<&Map<String, Value>>> = BTreeMap::new();
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    let mut explicit_page_sizes: BTreeMap<i32, (f64, f64)> = BTreeMap::new();

    for item in items {
        let Some(im) = item.as_object() else { continue };
        let pg = im.get("page_idx").and_then(Value::as_i64).unwrap_or(0) as i32 + 1;
        by_page.entry(pg).or_default().push(im);
        let bb = safe_bbox(im.get("bbox"));
        max_x = max_x.max(bb[2]);
        max_y = max_y.max(bb[3]);
        if let Some(ps) = im.get("page_size").and_then(Value::as_array) {
            if ps.len() >= 2 {
                let w = ps[0].as_f64().unwrap_or(0.0);
                let h = ps[1].as_f64().unwrap_or(0.0);
                if w > 0.0 && h > 0.0 {
                    explicit_page_sizes.insert(pg, (w, h));
                }
            }
        }
    }

    let (default_pw, default_ph) = if max_x <= 1.0 && max_y <= 1.0 && max_x > 0.0 {
        (1.0, 1.0)
    } else if max_x <= 1000.0 && max_y <= 1000.0 {
        (1000.0, 1000.0)
    } else {
        (max_x.max(1000.0), max_y.max(1000.0))
    };

    let mut pages = Vec::with_capacity(by_page.len());
    for (pg, page_items) in by_page {
        let (pw, ph) = explicit_page_sizes
            .get(&pg)
            .copied()
            .unwrap_or((default_pw, default_ph));
        let mut ir_blocks = Vec::new();
        let push_block = |blocks: &mut Vec<RawBlock>,
                          raw_label: &str,
                          text: String,
                          coords: [f64; 4],
                          extra: BTreeMap<String, Value>| {
            let order_idx = blocks.len() as i32;
            let (norm_box, raw_box) = make_bbox_pair(coords, pw, ph);
            blocks.push(RawBlock {
                block_id: format!("p{pg}_b{order_idx}"),
                page: pg,
                text,
                raw_label: raw_label.to_string(),
                raw_order: order_idx,
                bbox: norm_box,
                raw_bbox: raw_box,
                confidence: None,
                extra,
            });
        };

        for item in page_items {
            let mtype = item
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("text")
                .trim()
                .to_ascii_lowercase();
            let text_level = item.get("text_level").and_then(Value::as_i64);
            let bb = safe_bbox(item.get("bbox"));

            if mtype == "image" {
                let mut img_extra = BTreeMap::new();
                img_extra.insert("mineru_type".to_string(), json!(mtype));
                if let Some(ip) = item.get("img_path").and_then(Value::as_str) {
                    img_extra.insert("img_path".to_string(), json!(ip));
                }
                push_block(&mut ir_blocks, "image", String::new(), bb, img_extra);
                let cap = coerce_caption_text(item.get("img_caption"));
                if !cap.is_empty() {
                    let cap_y0 = (bb[3] + ph * 0.004).min(ph);
                    let cap_y1 = (cap_y0 + ph * 0.03).min(ph).max(cap_y0 + 1e-3);
                    let mut cextra = BTreeMap::new();
                    cextra.insert("mineru_type".to_string(), json!("image_caption"));
                    cextra.insert("synthetic_from".to_string(), json!("img_caption"));
                    push_block(
                        &mut ir_blocks,
                        "figure_title",
                        cap,
                        [bb[0], cap_y0, bb[2], cap_y1],
                        cextra,
                    );
                }
                let foot = coerce_caption_text(item.get("img_footnote"));
                if !foot.is_empty() {
                    let mut fextra = BTreeMap::new();
                    fextra.insert("mineru_type".to_string(), json!("image_footnote"));
                    fextra.insert("synthetic_from".to_string(), json!("img_footnote"));
                    push_block(&mut ir_blocks, "footnote", foot, bb, fextra);
                }
                continue;
            }

            if mtype == "table" {
                let t_cap = coerce_caption_text(item.get("table_caption"));
                if !t_cap.is_empty() {
                    let cap_y1 = (bb[1] - ph * 0.004).max(0.0);
                    let cap_y0 = (cap_y1 - ph * 0.03).max(0.0);
                    let mut cextra = BTreeMap::new();
                    cextra.insert("mineru_type".to_string(), json!("table_caption"));
                    cextra.insert("synthetic_from".to_string(), json!("table_caption"));
                    push_block(
                        &mut ir_blocks,
                        "table_title",
                        t_cap,
                        [bb[0], cap_y0, bb[2], cap_y1.max(cap_y0 + 1e-3)],
                        cextra,
                    );
                }
                let tbl_body = item
                    .get("table_body")
                    .or_else(|| item.get("text"))
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let mut textra = BTreeMap::new();
                textra.insert("mineru_type".to_string(), json!(mtype));
                if let Some(ip) = item.get("img_path").and_then(Value::as_str) {
                    textra.insert("img_path".to_string(), json!(ip));
                }
                push_block(&mut ir_blocks, "table", tbl_body, bb, textra);
                let t_foot = coerce_caption_text(item.get("table_footnote"));
                if !t_foot.is_empty() {
                    let mut fextra = BTreeMap::new();
                    fextra.insert("mineru_type".to_string(), json!("table_footnote"));
                    fextra.insert("synthetic_from".to_string(), json!("table_footnote"));
                    push_block(&mut ir_blocks, "footnote", t_foot, bb, fextra);
                }
                continue;
            }

            let raw_label = map_mineru_label(&mtype, text_level, pg, ir_blocks.len() as i32);
            let text = item
                .get("text")
                .or_else(|| item.get("table_body"))
                .and_then(Value::as_str)
                .map(|s| s.to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| {
                    let c = coerce_caption_text(item.get("img_caption"));
                    if !c.is_empty() {
                        c
                    } else {
                        coerce_caption_text(item.get("table_caption"))
                    }
                });
            let mut extra = BTreeMap::new();
            extra.insert("mineru_type".to_string(), json!(mtype));
            if let Some(tl) = text_level {
                extra.insert("text_level".to_string(), json!(tl));
            }
            if let Some(ip) = item.get("img_path").and_then(Value::as_str) {
                extra.insert("img_path".to_string(), json!(ip));
            }
            push_block(&mut ir_blocks, raw_label, text, bb, extra);
        }

        pages.push(RawPage {
            page: pg,
            width: pw,
            height: ph,
            blocks: ir_blocks,
            rotation: 0,
        });
    }

    let raw_hash = compute_raw_hash(&pages);
    let mut doc_meta = BTreeMap::new();
    doc_meta.insert("source_format".to_string(), json!("mineru_content_list"));
    RawDocument {
        doc_id: doc_id.to_string(),
        provider_name: provider_name.to_string(),
        provider_version: provider_version.to_string(),
        schema_version: IR_SCHEMA_VERSION.to_string(),
        raw_hash,
        pages,
        metadata: doc_meta,
    }
}
