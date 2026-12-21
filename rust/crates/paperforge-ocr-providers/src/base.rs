//! Shared provider capabilities, canonical `raw_hash`, registry helpers,
//! and the SDK-compatible `ocr.providers` status contract.

use std::path::Path;

use paperforge_ocr_core::sha256_hex;
use paperforge_ocr_ir::{RawDocument, RawPage};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

/// Execution model of an OCR provider matching Python `ExecutionMode`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    SyncLocal,
    AsyncRemote,
    PreparsedImport,
}

impl ExecutionMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SyncLocal => "sync_local",
            Self::AsyncRemote => "async_remote",
            Self::PreparsedImport => "preparsed_import",
        }
    }
}

/// Errors produced by L1 OCR providers.
#[derive(Debug, Error)]
pub enum ProviderError {
    #[error("Unknown OCR provider `{0}`; registered: [mineru, native_pdf, paddleocr, preparsed]")]
    UnknownProvider(String),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: std::path::PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JSON parse error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Unrecognized pre-parsed payload shape: {0}")]
    InvalidPayload(String),
    #[error("Invalid provider configuration: {0}")]
    InvalidConfig(String),
    #[error("Authentication required: {0}")]
    AuthRequired(String),
    #[error("HTTP request failed: {0}")]
    Http(String),
    #[error("Provider API error: {0}")]
    Api(String),
    #[error("Provider operation timed out: {0}")]
    Timeout(String),
    #[error("Unsupported provider input source: {0}")]
    UnsupportedSource(String),
    #[error("Archive error: {0}")]
    Zip(String),
    #[error("PDFium error: {0}")]
    Pdfium(#[from] paperforge_ocr_evidence::PdfiumError),
    #[error("Provider operation cancelled")]
    Cancelled,
}

/// Declared capabilities and status metadata matching `PaperForge-sdk` `ocr.providers` schema.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ProviderStatus {
    pub name: String,
    pub aliases: Vec<String>,
    pub provider_name: String,
    pub provider_version: String,
    pub execution_mode: String,
    pub coordinate_space: String,
    pub supports_tables: bool,
    pub supports_formulas: bool,
    pub supports_reading_order: bool,
    pub max_batch_pages: i32,
    pub state: String,
    pub ready: bool,
    pub requires_api_key: bool,
    pub reason: String,
    pub credential_env: Vec<String>,
    pub help_url: Option<String>,
}

/// Normalize a provider name or alias to its canonical Rust provider identifier.
pub fn canonical_provider_name(name: &str) -> Result<&'static str, ProviderError> {
    let key = name.trim().to_ascii_lowercase();
    match key.as_str() {
        "preparsed" | "json" | "jsonl" | "raw" | "pre-parsed" => Ok("preparsed"),
        "native_pdf" | "native-pdf" | "native" | "pdf" | "pdfium" => Ok("native_pdf"),
        "mineru" | "magic-pdf" | "mineru-api" | "mineru-cloud" => Ok("mineru"),
        "paddleocr" | "paddle" => Ok("paddleocr"),
        other => Err(ProviderError::UnknownProvider(other.to_string())),
    }
}

/// Default provider selected from source file extension.
pub fn default_provider_for(source: &Path) -> &'static str {
    if source
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"))
    {
        "native_pdf"
    } else {
        "preparsed"
    }
}

fn env_present(get_env: &impl Fn(&str) -> Option<String>, names: &[&str]) -> bool {
    names
        .iter()
        .any(|k| get_env(k).is_some_and(|v| !v.trim().is_empty()))
}

/// Return canonical SDK-compatible provider status snapshots sorted by name,
/// reading environment variables via `get_env` (for deterministic testing).
pub fn providers_report_with_env(
    pdfium_available: bool,
    get_env: impl Fn(&str) -> Option<String>,
) -> Vec<ProviderStatus> {
    let native_state = if pdfium_available {
        "ready"
    } else {
        "dependency_missing"
    };
    let native_reason = if pdfium_available {
        "offline born-digital PDF extraction via PDFium (zero external API or credentials)"
    } else {
        "PDFium shared library not found; set PAPERFORGE_PDFIUM_PATH or pass --pdfium-lib"
    };

    let mineru_env = [
        "MINERU_API_KEY",
        "MINERU_TOKEN",
        "MINERU_ACCESS_KEY",
        "MINERU_SECRET_KEY",
        "OPENXLAB_AK",
        "OPENXLAB_SK",
    ];
    let mineru_has_token = env_present(&get_env, &["MINERU_API_KEY", "MINERU_TOKEN"]);
    let mineru_has_aksk = (env_present(&get_env, &["MINERU_ACCESS_KEY"])
        && env_present(&get_env, &["MINERU_SECRET_KEY"]))
        || (env_present(&get_env, &["OPENXLAB_AK"]) && env_present(&get_env, &["OPENXLAB_SK"]));
    let mineru_ready = mineru_has_token || mineru_has_aksk;
    let mineru_state = if mineru_ready {
        "ready"
    } else {
        "auth_required"
    };
    let mineru_reason = if mineru_ready {
        "MinerU cloud API credentials configured"
    } else {
        "MinerU API requires MINERU_API_KEY or MINERU_ACCESS_KEY + MINERU_SECRET_KEY"
    };

    let paddle_env = ["PADDLEOCR_ACCESS_TOKEN", "PADDLEOCR_API_TOKEN"];
    let paddle_ready = env_present(&get_env, &paddle_env);
    let paddle_state = if paddle_ready {
        "ready"
    } else {
        "auth_required"
    };
    let paddle_reason = if paddle_ready {
        "PaddleOCR API token configured"
    } else {
        "PaddleOCR API token is required to parse PDFs remotely"
    };
    let paddle_model = get_env("PADDLEOCR_MODEL")
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "PaddleOCR-VL-1.8".to_string());

    vec![
        ProviderStatus {
            name: "mineru".to_string(),
            aliases: vec![
                "magic-pdf".to_string(),
                "mineru-api".to_string(),
                "mineru-cloud".to_string(),
            ],
            provider_name: "mineru".to_string(),
            provider_version: "vlm".to_string(),
            execution_mode: ExecutionMode::AsyncRemote.as_str().to_string(),
            coordinate_space: "provider".to_string(),
            supports_tables: true,
            supports_formulas: true,
            supports_reading_order: true,
            max_batch_pages: 0,
            state: mineru_state.to_string(),
            ready: mineru_ready,
            requires_api_key: true,
            reason: mineru_reason.to_string(),
            credential_env: mineru_env.iter().map(|s| (*s).to_string()).collect(),
            help_url: Some("https://mineru.net/apiManage/token".to_string()),
        },
        ProviderStatus {
            name: "native_pdf".to_string(),
            aliases: vec![
                "native".to_string(),
                "native-pdf".to_string(),
                "pdf".to_string(),
                "pdfium".to_string(),
            ],
            provider_name: "native_pdf".to_string(),
            provider_version: env!("CARGO_PKG_VERSION").to_string(),
            execution_mode: ExecutionMode::SyncLocal.as_str().to_string(),
            coordinate_space: "page_normalized".to_string(),
            supports_tables: true,
            supports_formulas: false,
            supports_reading_order: true,
            max_batch_pages: 0,
            state: native_state.to_string(),
            ready: pdfium_available,
            requires_api_key: false,
            reason: native_reason.to_string(),
            credential_env: Vec::new(),
            help_url: None,
        },
        ProviderStatus {
            name: "paddleocr".to_string(),
            aliases: vec!["paddle".to_string()],
            provider_name: "paddleocr".to_string(),
            provider_version: paddle_model,
            execution_mode: ExecutionMode::AsyncRemote.as_str().to_string(),
            coordinate_space: "provider".to_string(),
            supports_tables: true,
            supports_formulas: true,
            supports_reading_order: true,
            max_batch_pages: 100,
            state: paddle_state.to_string(),
            ready: paddle_ready,
            requires_api_key: true,
            reason: paddle_reason.to_string(),
            credential_env: paddle_env.iter().map(|s| (*s).to_string()).collect(),
            help_url: Some("https://aistudio.baidu.com/paddleocr/task".to_string()),
        },
        ProviderStatus {
            name: "preparsed".to_string(),
            aliases: vec![
                "json".to_string(),
                "jsonl".to_string(),
                "pre-parsed".to_string(),
                "raw".to_string(),
            ],
            provider_name: "preparsed".to_string(),
            provider_version: env!("CARGO_PKG_VERSION").to_string(),
            execution_mode: ExecutionMode::PreparsedImport.as_str().to_string(),
            coordinate_space: "provider".to_string(),
            supports_tables: true,
            supports_formulas: true,
            supports_reading_order: true,
            max_batch_pages: 0,
            state: "ready".to_string(),
            ready: true,
            requires_api_key: false,
            reason: "accepts pre-parsed OCR payloads without external credentials".to_string(),
            credential_env: Vec::new(),
            help_url: None,
        },
    ]
}

/// Return canonical SDK-compatible provider status snapshots sorted by name.
pub fn providers_report(pdfium_available: bool) -> Vec<ProviderStatus> {
    providers_report_with_env(pdfium_available, |k| std::env::var(k).ok())
}

/// Serialize `providers_report` in the exact `{"providers": [...]}` wire shape.
pub fn providers_report_json(pdfium_available: bool) -> Value {
    json!({
        "providers": providers_report(pdfium_available),
    })
}

/// Match Python's `round(x, ndigits)` half-to-even rounding for float hashing.
#[inline]
fn round_half_even(value: f64, digits: i32) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    let scale = 10_f64.powi(digits);
    let scaled = value * scale;
    let rounded = scaled.round_ties_even();
    let out = rounded / scale;
    if out == 0.0 {
        0.0
    } else {
        out
    }
}

#[derive(Serialize)]
struct HashBlock<'a> {
    bbox: [f64; 4],
    block_id: &'a str,
    page: i32,
    raw_label: &'a str,
    raw_order: i32,
    text: &'a str,
}

#[derive(Serialize)]
struct HashPage<'a> {
    blocks: Vec<HashBlock<'a>>,
    height: f64,
    page: i32,
    rotation: i32,
    width: f64,
}

/// Compute a deterministic SHA-256 digest over canonical normalized L1 observation pages.
///
/// Mirrors `paperforge_ocr.providers.base.compute_raw_hash` byte-for-byte.
pub fn compute_raw_hash(pages: &[RawPage]) -> String {
    let mut sorted_pages: Vec<&RawPage> = pages.iter().collect();
    sorted_pages.sort_by_key(|p| p.page);

    let canonical: Vec<HashPage<'_>> = sorted_pages
        .into_iter()
        .map(|p| {
            let blocks = p
                .blocks
                .iter()
                .map(|b| HashBlock {
                    bbox: [
                        round_half_even(b.bbox.x0, 6),
                        round_half_even(b.bbox.y0, 6),
                        round_half_even(b.bbox.x1, 6),
                        round_half_even(b.bbox.y1, 6),
                    ],
                    block_id: &b.block_id,
                    page: b.page,
                    raw_label: &b.raw_label,
                    raw_order: b.raw_order,
                    text: &b.text,
                })
                .collect();
            HashPage {
                blocks,
                height: round_half_even(p.height, 4),
                page: p.page,
                rotation: p.rotation,
                width: round_half_even(p.width, 4),
            }
        })
        .collect();

    let payload = serde_json::to_string(&canonical).unwrap_or_default();
    sha256_hex(payload.as_bytes())
}

/// Ensure `doc.raw_hash` is populated using [`compute_raw_hash`].
pub fn ensure_raw_hash(mut doc: RawDocument) -> RawDocument {
    if doc.raw_hash.is_empty() {
        doc.raw_hash = compute_raw_hash(&doc.pages);
    }
    doc
}
