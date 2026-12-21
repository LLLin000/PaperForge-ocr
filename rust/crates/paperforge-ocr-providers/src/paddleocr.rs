//! PaddleOCR AI Studio async jobs HTTP provider matching
//! `paperforge_ocr.providers.paddleocr`.

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use paperforge_ocr_ir::RawDocument;
use serde_json::{json, Map, Value};

use crate::base::ProviderError;
use crate::http::{
    build_agent, encode_multipart_formdata, percent_encode_path_segment, request_with_retry,
    sleep_interruptible,
};
use crate::preparsed::normalize_paddleocr_payload;

pub const DEFAULT_JOB_URL: &str = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs";
pub const DEFAULT_MODEL: &str = "PaddleOCR-VL-1.8";

/// Normalized remote job lifecycle state matching Python `ProviderStatus`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PaddleJobState {
    Queued,
    Running,
    Done,
    Failed,
    Unknown,
}

impl PaddleJobState {
    pub fn parse(state: &str) -> Self {
        match state.trim().to_ascii_lowercase().as_str() {
            "pending" | "queued" | "waiting" => Self::Queued,
            "running" => Self::Running,
            "done" | "complete" | "completed" | "success" | "succeeded" => Self::Done,
            "error" | "failed" | "failure" => Self::Failed,
            _ => Self::Unknown,
        }
    }
}

/// Configuration for [`PaddleOcrProvider`].
#[derive(Debug, Clone)]
pub struct PaddleOcrConfig {
    pub token: Option<String>,
    pub job_url: String,
    pub model: String,
    pub optional_payload: Map<String, Value>,
    pub page_ranges: Option<String>,
    pub batch_id: Option<String>,
    pub timeout_s: u64,
    pub max_retries: usize,
    pub retry_backoff_s: f64,
    pub max_upload_mb: f64,
    pub poll_interval_s: f64,
    pub max_wait_s: f64,
}

impl Default for PaddleOcrConfig {
    fn default() -> Self {
        let mut optional_payload = Map::new();
        // Digital-native papers must preserve source PDF coordinates.
        optional_payload.insert("useDocOrientationClassify".to_string(), json!(false));
        optional_payload.insert("useDocUnwarping".to_string(), json!(false));
        optional_payload.insert("useChartRecognition".to_string(), json!(false));
        Self {
            token: None,
            job_url: DEFAULT_JOB_URL.to_string(),
            model: DEFAULT_MODEL.to_string(),
            optional_payload,
            page_ranges: None,
            batch_id: None,
            timeout_s: 120,
            max_retries: 3,
            retry_backoff_s: 1.0,
            max_upload_mb: 50.0,
            poll_interval_s: 3.0,
            max_wait_s: 600.0,
        }
    }
}

impl PaddleOcrConfig {
    /// Load defaults from standard `PADDLEOCR_*` environment variables.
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
        cfg.token =
            non_empty("PADDLEOCR_ACCESS_TOKEN").or_else(|| non_empty("PADDLEOCR_API_TOKEN"));
        if let Some(job_url) = non_empty("PADDLEOCR_JOB_URL") {
            cfg.job_url = job_url.trim_end_matches('/').to_string();
        } else if let Some(base_url) = non_empty("PADDLEOCR_BASE_URL") {
            let trimmed = base_url.trim_end_matches('/');
            cfg.job_url = if trimmed.ends_with("/api/v2/ocr/jobs") {
                trimmed.to_string()
            } else {
                format!("{trimmed}/api/v2/ocr/jobs")
            };
        }
        if let Some(model) = non_empty("PADDLEOCR_MODEL") {
            cfg.model = model;
        }
        cfg
    }

    /// Merge JSON config fields (e.g. from `--provider-config`) over this config.
    pub fn apply_json(&mut self, value: &Value) -> Result<(), ProviderError> {
        let Some(obj) = value.as_object() else {
            return Err(ProviderError::InvalidConfig(
                "PaddleOCR provider config must be a JSON object".to_string(),
            ));
        };
        if let Some(v) = obj.get("token").and_then(Value::as_str) {
            let t = v.trim();
            self.token = (!t.is_empty()).then(|| t.to_string());
        }
        if let Some(v) = obj.get("job_url").and_then(Value::as_str) {
            let u = v.trim().trim_end_matches('/');
            if !u.is_empty() {
                self.job_url = u.to_string();
            }
        } else if let Some(v) = obj.get("base_url").and_then(Value::as_str) {
            let u = v.trim().trim_end_matches('/');
            if !u.is_empty() {
                self.job_url = if u.ends_with("/api/v2/ocr/jobs") {
                    u.to_string()
                } else {
                    format!("{u}/api/v2/ocr/jobs")
                };
            }
        }
        if let Some(v) = obj.get("model").and_then(Value::as_str) {
            if !v.trim().is_empty() {
                self.model = v.trim().to_string();
            }
        }
        if let Some(v) = obj.get("optional_payload").and_then(Value::as_object) {
            for (k, val) in v {
                self.optional_payload.insert(k.clone(), val.clone());
            }
        }
        if let Some(v) = obj.get("page_ranges") {
            self.page_ranges = match v {
                Value::String(s) if !s.trim().is_empty() => Some(s.trim().to_string()),
                Value::Array(_) => Some(serde_json::to_string(v)?),
                Value::Null => None,
                other => {
                    return Err(ProviderError::InvalidConfig(format!(
                        "page_ranges must be string or array, got {other}"
                    )));
                }
            };
        }
        if let Some(v) = obj.get("batch_id").and_then(Value::as_str) {
            let b = v.trim();
            self.batch_id = (!b.is_empty()).then(|| b.to_string());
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
        if let Some(f) = obj.get("poll_interval_s").and_then(Value::as_f64) {
            if f.is_finite() && f >= 0.0 {
                self.poll_interval_s = f;
            }
        }
        if let Some(f) = obj.get("max_wait_s").and_then(Value::as_f64) {
            if f.is_finite() && f > 0.0 {
                self.max_wait_s = f;
            }
        }
        Ok(())
    }
}

/// Extract result JSON/JSONL URL from a PaddleOCR job status payload.
pub fn extract_result_url(job_payload: &Value) -> Option<String> {
    let obj = job_payload.as_object()?;
    let candidates: Vec<&Map<String, Value>> = match obj.get("data").and_then(Value::as_object) {
        Some(data) => vec![data, obj],
        None => vec![obj],
    };
    for cand in candidates {
        if let Some(ru) = cand.get("resultUrl") {
            if let Some(url) = ru
                .as_object()
                .and_then(|m| m.get("jsonUrl"))
                .and_then(Value::as_str)
            {
                if !url.is_empty() {
                    return Some(url.to_string());
                }
            }
            if let Some(url) = ru.as_str() {
                if !url.is_empty() {
                    return Some(url.to_string());
                }
            }
        }
        if let Some(url) = cand.get("resultJsonUrl").and_then(Value::as_str) {
            if !url.is_empty() {
                return Some(url.to_string());
            }
        }
    }
    None
}

/// PaddleOCR cloud HTTP provider emitting immutable L1 `RawDocument`.
#[derive(Debug, Clone)]
pub struct PaddleOcrProvider {
    config: PaddleOcrConfig,
}

impl PaddleOcrProvider {
    pub fn new(config: PaddleOcrConfig) -> Self {
        Self { config }
    }

    pub fn from_env() -> Self {
        Self::new(PaddleOcrConfig::from_env())
    }

    pub fn from_env_with_json(override_cfg: Option<&Value>) -> Result<Self, ProviderError> {
        let mut cfg = PaddleOcrConfig::from_env();
        if let Some(v) = override_cfg {
            cfg.apply_json(v)?;
        }
        Ok(Self::new(cfg))
    }

    pub fn config(&self) -> &PaddleOcrConfig {
        &self.config
    }

    /// Normalize an in-memory PaddleOCR JSON value into an immutable L1 `RawDocument`.
    pub fn normalize_value(&self, payload: &Value, doc_id: &str) -> RawDocument {
        normalize_paddleocr_payload(payload, doc_id, "paddleocr", &self.config.model)
    }

    /// Parse a local `.json`, `.jsonl`, or `.pdf` file (PDFs are submitted to the remote API).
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
                Ok(self.normalize_value(&val, resolved_id))
            }
            "jsonl" => {
                let text = fs::read_to_string(path).map_err(|source| ProviderError::Io {
                    path: path.to_path_buf(),
                    source,
                })?;
                let rows = parse_jsonl_lines(&text)?;
                Ok(self.normalize_value(&Value::Array(rows), resolved_id))
            }
            "pdf" => self.parse_pdf(path, resolved_id, cancel),
            _ => Err(ProviderError::UnsupportedSource(format!(
                "PaddleOCR expects .pdf, .json, or .jsonl, got {}",
                path.display()
            ))),
        }
    }

    /// Submit a PDF to PaddleOCR AI Studio async jobs API, poll until completion, and normalize.
    pub fn parse_pdf(
        &self,
        pdf_path: &Path,
        doc_id: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<RawDocument, ProviderError> {
        let token = self
            .config
            .token
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| {
                ProviderError::AuthRequired(
                    "PaddleOCR API token is required (set PADDLEOCR_ACCESS_TOKEN or PADDLEOCR_API_TOKEN)"
                        .to_string(),
                )
            })?;

        let pdf_bytes = fs::read(pdf_path).map_err(|source| ProviderError::Io {
            path: pdf_path.to_path_buf(),
            source,
        })?;
        let max_bytes = (self.config.max_upload_mb * 1024.0 * 1024.0) as u64;
        if (pdf_bytes.len() as u64) > max_bytes {
            return Err(ProviderError::InvalidConfig(format!(
                "PDF exceeds upload limit of {} MiB",
                self.config.max_upload_mb
            )));
        }

        let filename = pdf_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("document.pdf");
        let agent = build_agent(self.config.timeout_s);

        let job_id = self.submit_job(&agent, token, filename, &pdf_bytes, cancel)?;
        let deadline = Instant::now() + Duration::from_secs_f64(self.config.max_wait_s.max(0.001));
        loop {
            if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
                return Err(ProviderError::Cancelled);
            }
            let (state, payload) = self.get_job_status(&agent, token, &job_id, cancel)?;
            match state {
                PaddleJobState::Done => {
                    let result_url = extract_result_url(&payload).ok_or_else(|| {
                        ProviderError::Api(format!("Job {job_id} finished without a result URL"))
                    })?;
                    let result_val = self.fetch_result(&agent, &result_url, cancel)?;
                    let is_empty = result_val.as_array().is_some_and(|a| a.is_empty());
                    if is_empty {
                        return Err(ProviderError::Api(
                            "PaddleOCR result contains no pages".to_string(),
                        ));
                    }
                    let mut doc = self.normalize_value(&result_val, doc_id);
                    doc.metadata.insert("job_id".to_string(), json!(job_id));
                    return Ok(doc);
                }
                PaddleJobState::Failed => {
                    let data = payload
                        .get("data")
                        .and_then(Value::as_object)
                        .or_else(|| payload.as_object());
                    let msg = data
                        .and_then(|m| {
                            ["errMsg", "errorMsg", "message", "msg"]
                                .into_iter()
                                .find_map(|k| m.get(k).and_then(Value::as_str))
                        })
                        .unwrap_or("job failed");
                    return Err(ProviderError::Api(format!(
                        "Remote PaddleOCR job {job_id} failed: {msg}"
                    )));
                }
                PaddleJobState::Queued | PaddleJobState::Running | PaddleJobState::Unknown => {
                    if Instant::now() >= deadline {
                        return Err(ProviderError::Timeout(format!(
                            "Timed out waiting for PaddleOCR job {job_id}"
                        )));
                    }
                    sleep_interruptible(self.config.poll_interval_s, cancel)?;
                }
            }
        }
    }

    fn submit_job(
        &self,
        agent: &ureq::Agent,
        token: &str,
        filename: &str,
        pdf_bytes: &[u8],
        cancel: Option<&AtomicBool>,
    ) -> Result<String, ProviderError> {
        let optional_json =
            serde_json::to_string(&Value::Object(self.config.optional_payload.clone()))?;
        let mut fields: Vec<(&str, &str)> = vec![("model", &self.config.model)];
        if !self.config.optional_payload.is_empty() {
            fields.push(("optionalPayload", &optional_json));
        }
        if let Some(ref batch_id) = self.config.batch_id {
            fields.push(("batchId", batch_id));
        }
        if let Some(ref page_ranges) = self.config.page_ranges {
            fields.push(("pageRanges", page_ranges));
        }

        let (body, content_type) = encode_multipart_formdata(&fields, "file", filename, pdf_bytes);
        let headers = vec![
            ("Authorization".to_string(), format!("Bearer {token}")),
            ("Content-Type".to_string(), content_type),
        ];

        let resp = request_with_retry(
            agent,
            "POST",
            &self.config.job_url,
            &headers,
            Some(&body),
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if resp.status != 200 && resp.status != 201 {
            return Err(ProviderError::Api(format!(
                "PaddleOCR upload rejected ({}): {}",
                resp.status,
                resp.text_preview(300)
            )));
        }
        let val: Value = resp.json().map_err(|e| {
            ProviderError::Api(format!(
                "PaddleOCR upload returned invalid JSON ({e}): {}",
                resp.text_preview(200)
            ))
        })?;
        val.get("data")
            .and_then(|d| d.get("jobId"))
            .and_then(|j| match j {
                Value::String(s) if !s.is_empty() => Some(s.clone()),
                Value::Number(n) => Some(n.to_string()),
                _ => None,
            })
            .ok_or_else(|| {
                ProviderError::Api(format!(
                    "PaddleOCR upload response missing jobId: {}",
                    resp.text_preview(200)
                ))
            })
    }

    fn get_job_status(
        &self,
        agent: &ureq::Agent,
        token: &str,
        job_id: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<(PaddleJobState, Value), ProviderError> {
        let url = format!(
            "{}/{}",
            self.config.job_url,
            percent_encode_path_segment(job_id)
        );
        let headers = vec![("Authorization".to_string(), format!("Bearer {token}"))];
        let resp = request_with_retry(
            agent,
            "GET",
            &url,
            &headers,
            None,
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if resp.status != 200 {
            return Err(ProviderError::Api(format!(
                "PaddleOCR job status failed ({}): {}",
                resp.status,
                resp.text_preview(200)
            )));
        }
        let val: Value = resp.json().map_err(|e| {
            ProviderError::Api(format!(
                "Invalid PaddleOCR job status JSON ({e}): {}",
                resp.text_preview(200)
            ))
        })?;
        let state_str = val
            .get("data")
            .and_then(|d| d.get("state"))
            .or_else(|| val.get("state"))
            .and_then(Value::as_str)
            .unwrap_or("");
        Ok((PaddleJobState::parse(state_str), val))
    }

    fn fetch_result(
        &self,
        agent: &ureq::Agent,
        result_url: &str,
        cancel: Option<&AtomicBool>,
    ) -> Result<Value, ProviderError> {
        // Result URLs are typically signed object-storage URLs: do not send Bearer auth.
        let resp = request_with_retry(
            agent,
            "GET",
            result_url,
            &[],
            None,
            self.config.max_retries,
            self.config.retry_backoff_s,
            cancel,
        )?;
        if resp.status >= 400 {
            return Err(ProviderError::Api(format!(
                "PaddleOCR result fetch failed ({}): {}",
                resp.status,
                resp.text_preview(200)
            )));
        }
        let text = resp.text_lossy();
        if let Ok(rows) = parse_jsonl_lines(&text) {
            if !rows.is_empty() {
                return Ok(Value::Array(rows));
            }
        }
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return Ok(Value::Array(Vec::new()));
        }
        serde_json::from_str::<Value>(trimmed).map_err(|e| {
            ProviderError::Api(format!(
                "Invalid PaddleOCR result JSON ({e}): {}",
                resp.text_preview(200)
            ))
        })
    }
}

fn parse_jsonl_lines(text: &str) -> Result<Vec<Value>, ProviderError> {
    let mut rows = Vec::new();
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val: Value = serde_json::from_str(trimmed)?;
        rows.push(val);
    }
    Ok(rows)
}
