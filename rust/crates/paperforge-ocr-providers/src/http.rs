//! Shared lightweight synchronous HTTP helpers backed by `ureq` (zero tokio bloat).
//!
//! Provides retry/backoff, multipart form encoding, RFC 2104 HMAC-SHA256,
//! Base64 encoding, percent-encoding, and same-origin credential guards.

use std::io::Read;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use sha2::{Digest, Sha256};

use crate::base::ProviderError;

/// Maximum buffered HTTP response body size (256 MiB).
pub const MAX_HTTP_BODY_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum preview bytes read from error responses.
const MAX_ERROR_BODY_BYTES: u64 = 64 * 1024;

static MULTIPART_SEQ: AtomicU64 = AtomicU64::new(1);

/// Response captured from an HTTP request.
#[derive(Debug, Clone)]
pub struct HttpResponse {
    pub status: u16,
    pub retry_after_s: Option<f64>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn text_lossy(&self) -> String {
        String::from_utf8_lossy(&self.body).into_owned()
    }

    pub fn text_preview(&self, max_chars: usize) -> String {
        let s = String::from_utf8_lossy(&self.body);
        s.chars().take(max_chars).collect()
    }

    pub fn json<T: serde::de::DeserializeOwned>(&self) -> Result<T, serde_json::Error> {
        serde_json::from_slice(&self.body)
    }
}

/// Build a `ureq::Agent` with explicit request timeout.
pub fn build_agent(timeout_s: u64) -> ureq::Agent {
    ureq::AgentBuilder::new()
        .timeout(Duration::from_secs(timeout_s.max(1)))
        .build()
}

/// Return true if HTTP status code should be retried automatically.
pub fn is_retryable_status(status: u16) -> bool {
    matches!(status, 408 | 429 | 500 | 502 | 503 | 504)
}

/// Sleep in small slices so cancellation takes effect promptly.
pub fn sleep_interruptible(seconds: f64, cancel: Option<&AtomicBool>) -> Result<(), ProviderError> {
    if !seconds.is_finite() || seconds <= 0.0 {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(ProviderError::Cancelled);
        }
        return Ok(());
    }
    let deadline = Instant::now() + Duration::from_secs_f64(seconds);
    loop {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(ProviderError::Cancelled);
        }
        let now = Instant::now();
        if now >= deadline {
            return Ok(());
        }
        let rem = deadline.duration_since(now);
        thread::sleep(rem.min(Duration::from_millis(100)));
    }
}

/// Parse numeric `Retry-After` header value in seconds, bounded to `[0, 60]`.
fn parse_retry_after(header: Option<&str>) -> Option<f64> {
    let raw = header?.trim();
    let secs = raw.parse::<f64>().ok()?;
    if secs.is_finite() && secs >= 0.0 {
        Some(secs.min(60.0))
    } else {
        None
    }
}

fn read_body_capped(resp: ureq::Response, max_bytes: u64) -> Result<Vec<u8>, ProviderError> {
    let mut reader = resp.into_reader().take(max_bytes.saturating_add(1));
    let mut buf = Vec::new();
    reader
        .read_to_end(&mut buf)
        .map_err(|e| ProviderError::Http(format!("failed reading HTTP response body: {e}")))?;
    if (buf.len() as u64) > max_bytes {
        return Err(ProviderError::Http(format!(
            "HTTP response body exceeded {max_bytes} byte limit"
        )));
    }
    Ok(buf)
}

/// Execute an HTTP request with retry/backoff for transient statuses and transport errors.
///
/// Returns `Ok(HttpResponse)` even on 4xx/5xx responses after retries are exhausted,
/// allowing callers to inspect exact status codes and JSON error envelopes.
#[allow(clippy::too_many_arguments)]
pub fn request_with_retry(
    agent: &ureq::Agent,
    method: &str,
    url: &str,
    headers: &[(String, String)],
    body: Option<&[u8]>,
    max_retries: usize,
    retry_backoff_s: f64,
    cancel: Option<&AtomicBool>,
) -> Result<HttpResponse, ProviderError> {
    let total_attempts = max_retries.saturating_add(1);
    for attempt in 0..total_attempts {
        if cancel.is_some_and(|c| c.load(Ordering::SeqCst)) {
            return Err(ProviderError::Cancelled);
        }

        let mut req = agent.request(method, url);
        for (k, v) in headers {
            req = req.set(k, v);
        }

        let result = match body {
            Some(bytes) => req.send_bytes(bytes),
            None => req.call(),
        };

        match result {
            Ok(resp) => {
                let status = resp.status();
                let retry_after_s = parse_retry_after(resp.header("Retry-After"));
                let bytes = read_body_capped(resp, MAX_HTTP_BODY_BYTES)?;
                return Ok(HttpResponse {
                    status,
                    retry_after_s,
                    body: bytes,
                });
            }
            Err(ureq::Error::Status(status, resp)) => {
                let retry_after_s = parse_retry_after(resp.header("Retry-After"));
                let bytes = read_body_capped(resp, MAX_ERROR_BODY_BYTES).unwrap_or_default();
                if is_retryable_status(status) && attempt + 1 < total_attempts {
                    let delay =
                        retry_after_s.unwrap_or_else(|| backoff_seconds(retry_backoff_s, attempt));
                    sleep_interruptible(delay, cancel)?;
                    continue;
                }
                return Ok(HttpResponse {
                    status,
                    retry_after_s,
                    body: bytes,
                });
            }
            Err(ureq::Error::Transport(err)) => {
                if attempt + 1 < total_attempts {
                    let delay = backoff_seconds(retry_backoff_s, attempt);
                    sleep_interruptible(delay, cancel)?;
                    continue;
                }
                return Err(ProviderError::Http(format!(
                    "{method} {url} transport error: {err}"
                )));
            }
        }
    }
    Err(ProviderError::Http(format!(
        "{method} {url} exhausted retries"
    )))
}

fn backoff_seconds(base: f64, attempt: usize) -> f64 {
    if !base.is_finite() || base <= 0.0 {
        return 0.0;
    }
    let factor = 2_f64.powi(attempt.min(6) as i32);
    (base * factor).min(60.0)
}

/// Compare two HTTP(S) URLs for same origin (`scheme`, lowercase `host`, effective `port`).
pub fn same_origin(left: &str, right: &str) -> bool {
    let (Some(a), Some(b)) = (parse_origin(left), parse_origin(right)) else {
        return false;
    };
    a == b
}

fn parse_origin(url: &str) -> Option<(String, String, u16)> {
    let (scheme_raw, rest) = url.trim().split_once("://")?;
    let scheme = scheme_raw.to_ascii_lowercase();
    let default_port = match scheme.as_str() {
        "http" => 80,
        "https" => 443,
        _ => return None,
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or(rest);
    let hostport = authority.rsplit('@').next().unwrap_or(authority);
    if hostport.is_empty() {
        return None;
    }
    let (host, port) = if let Some(inner) = hostport.strip_prefix('[') {
        let (addr, after) = inner.split_once(']')?;
        let port = if let Some(p) = after.strip_prefix(':') {
            p.parse::<u16>().ok()?
        } else if after.is_empty() {
            default_port
        } else {
            return None;
        };
        (format!("[{}]", addr.to_ascii_lowercase()), port)
    } else if let Some((h, p)) = hostport.rsplit_once(':') {
        (h.to_ascii_lowercase(), p.parse::<u16>().ok()?)
    } else {
        (hostport.to_ascii_lowercase(), default_port)
    };
    Some((scheme, host, port))
}

/// Encode form fields and one binary file upload as `multipart/form-data`.
///
/// Returns `(body_bytes, content_type_header)`.
pub fn encode_multipart_formdata(
    fields: &[(&str, &str)],
    file_field: &str,
    filename: &str,
    file_bytes: &[u8],
) -> (Vec<u8>, String) {
    let seq = MULTIPART_SEQ.fetch_add(1, Ordering::Relaxed);
    let boundary = format!("----paperforgeocr-{}-{seq}", std::process::id());
    let safe_filename = filename.replace(['"', '\r', '\n'], "_");

    let mut body = Vec::with_capacity(file_bytes.len() + fields.len() * 128 + 256);
    for (name, val) in fields {
        let safe_name = name.replace(['"', '\r', '\n'], "_");
        body.extend_from_slice(
            format!(
                "--{boundary}\r\nContent-Disposition: form-data; name=\"{safe_name}\"\r\n\r\n{val}\r\n"
            )
            .as_bytes(),
        );
    }
    let safe_file_field = file_field.replace(['"', '\r', '\n'], "_");
    body.extend_from_slice(
        format!(
            "--{boundary}\r\nContent-Disposition: form-data; name=\"{safe_file_field}\"; filename=\"{safe_filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n"
        )
        .as_bytes(),
    );
    body.extend_from_slice(file_bytes);
    body.extend_from_slice(format!("\r\n--{boundary}--\r\n").as_bytes());
    (body, format!("multipart/form-data; boundary={boundary}"))
}

/// Percent-encode a single URL path segment per RFC 3986 unreserved set.
pub fn percent_encode_path_segment(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for byte in input.bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            let hex = b"0123456789ABCDEF";
            out.push(hex[(byte >> 4) as usize] as char);
            out.push(hex[(byte & 0x0f) as usize] as char);
        }
    }
    out
}

/// RFC 2104 HMAC-SHA256 using `sha2::Sha256` (zero extra dependencies).
pub fn hmac_sha256(key: &[u8], message: &[u8]) -> [u8; 32] {
    const BLOCK_SIZE: usize = 64;
    let mut key_block = [0u8; BLOCK_SIZE];
    if key.len() > BLOCK_SIZE {
        let hashed = Sha256::digest(key);
        key_block[..32].copy_from_slice(&hashed);
    } else {
        key_block[..key.len()].copy_from_slice(key);
    }

    let mut ipad = [0x36u8; BLOCK_SIZE];
    let mut opad = [0x5cu8; BLOCK_SIZE];
    for i in 0..BLOCK_SIZE {
        ipad[i] ^= key_block[i];
        opad[i] ^= key_block[i];
    }

    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(message);
    let inner_digest = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_digest);
    let out = outer.finalize();
    let mut result = [0u8; 32];
    result.copy_from_slice(&out);
    result
}

/// Standard RFC 4648 Base64 encoding (with `=` padding).
pub fn base64_encode(input: &[u8]) -> String {
    const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    let mut out = String::with_capacity(input.len().div_ceil(3) * 4);
    for chunk in input.chunks(3) {
        let b0 = chunk[0] as u32;
        let b1 = if chunk.len() > 1 { chunk[1] as u32 } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] as u32 } else { 0 };
        let n = (b0 << 16) | (b1 << 8) | b2;
        out.push(ALPHABET[((n >> 18) & 0x3f) as usize] as char);
        out.push(ALPHABET[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(ALPHABET[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(ALPHABET[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Format a byte slice as lowercase hex.
pub fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}
