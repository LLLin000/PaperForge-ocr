//! Deterministic bundle hashing, canonical JSON serialization, Windows-safe atomic replace,
//! and model manifest SHA-256 verification.

use std::collections::BTreeMap;
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use thiserror::Error;

/// Exact ordered list of derived/exported bundle artifacts hashed into `result-hash.txt`.
/// Matches `paperforge_ocr.storage.bundle.RESULT_HASH_ARTIFACTS`.
pub const RESULT_HASH_ARTIFACTS: [&str; 7] = [
    "derived/blocks.structured.jsonl",
    "derived/figure_inventory.json",
    "derived/table_inventory.json",
    "exports/fulltext.md",
    "exports/render-map.json",
    "exports/role-index.json",
    "exports/structure-tree.json",
];

#[derive(Debug, Error)]
pub enum CoreError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Model manifest error: {0}")]
    Manifest(String),
}

/// Recursively sort all JSON object keys into lexicographical (`BTreeMap`) order.
pub fn sort_json_value(value: Value) -> Value {
    match value {
        Value::Object(map) => {
            let mut sorted: BTreeMap<String, Value> = BTreeMap::new();
            for (k, v) in map {
                sorted.insert(k, sort_json_value(v));
            }
            let out: serde_json::Map<String, Value> = sorted.into_iter().collect();
            Value::Object(out)
        }
        Value::Array(arr) => Value::Array(arr.into_iter().map(sort_json_value).collect()),
        other => other,
    }
}

/// Serialize a value deterministically to pretty UTF-8 JSON (2-space indent, sorted keys, trailing `\n`).
pub fn dump_canonical_json<T: Serialize + ?Sized>(data: &T) -> Result<String, CoreError> {
    let val = sort_json_value(serde_json::to_value(data)?);
    let mut s = serde_json::to_string_pretty(&val)?;
    s.push('\n');
    Ok(s)
}

/// Serialize a value deterministically to compact UTF-8 JSON (sorted keys, trailing `\n`).
pub fn dump_compact_json<T: Serialize + ?Sized>(data: &T) -> Result<String, CoreError> {
    let val = sort_json_value(serde_json::to_value(data)?);
    let mut s = serde_json::to_string(&val)?;
    s.push('\n');
    Ok(s)
}

/// Serialize a slice of rows deterministically to JSONL (sorted keys, LF-terminated).
pub fn dump_canonical_jsonl<T: Serialize>(rows: &[T]) -> Result<String, CoreError> {
    let mut out = String::new();
    for row in rows {
        let val = sort_json_value(serde_json::to_value(row)?);
        out.push_str(&serde_json::to_string(&val)?);
        out.push('\n');
    }
    Ok(out)
}

/// Compute SHA-256 hex digest of raw bytes.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Compute SHA-256 hex digest of a file using bounded 64 KiB streaming reads.
pub fn sha256_file_hex(path: &Path) -> Result<String, CoreError> {
    use std::io::Read;
    let mut file = fs::File::open(path).map_err(|source| CoreError::Io {
        path: path.to_path_buf(),
        source,
    })?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).map_err(|source| CoreError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Compute deterministic SHA-256 hex digest over the canonical bundle artifacts.
///
/// Matches `paperforge_ocr.storage.bundle.compute_result_hash`:
/// `sha256(sum(rel_path_utf8 + b"\0" + raw_bytes + b"\0"))`.
/// Returns `Ok(None)` if any required artifact is missing.
pub fn compute_result_hash(bundle_dir: &Path) -> Result<Option<String>, CoreError> {
    compute_result_hash_for(bundle_dir, &RESULT_HASH_ARTIFACTS)
}

/// Compute deterministic SHA-256 hex digest over an explicit ordered list of relative artifact paths.
pub fn compute_result_hash_for(
    bundle_dir: &Path,
    artifacts: &[&str],
) -> Result<Option<String>, CoreError> {
    let mut hasher = Sha256::new();
    for rel in artifacts {
        let target = bundle_dir.join(rel);
        if !target.is_file() {
            return Ok(None);
        }
        let bytes = fs::read(&target).map_err(|source| CoreError::Io {
            path: target.clone(),
            source,
        })?;
        hasher.update(rel.as_bytes());
        hasher.update(b"\0");
        hasher.update(&bytes);
        hasher.update(b"\0");
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

/// Retry `fs::rename` with exponential backoff for transient Windows AV/indexer locks
/// (`ERROR_ACCESS_DENIED = 5`, `ERROR_SHARING_VIOLATION = 32`).
pub fn replace_with_retry(src: &Path, dst: &Path, attempts: usize) -> io::Result<()> {
    let max_attempts = attempts.max(1);
    for idx in 0..max_attempts {
        match fs::rename(src, dst) {
            Ok(()) => return Ok(()),
            Err(err) => {
                let retryable_kind = err.kind() == io::ErrorKind::PermissionDenied;
                let retryable_win = matches!(err.raw_os_error(), Some(5) | Some(32));
                if (retryable_kind || retryable_win) && idx + 1 < max_attempts {
                    let delay_s = (0.01_f64 * 1.5_f64.powi(idx as i32)).min(0.2);
                    thread::sleep(Duration::from_secs_f64(delay_s));
                    continue;
                }
                return Err(err);
            }
        }
    }
    unreachable!("max_attempts >= 1 guarantees return inside loop")
}

/// Atomically write UTF-8 text via sibling temporary file and `replace_with_retry`.
pub fn write_text_atomic(path: &Path, text: &str) -> Result<(), CoreError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| CoreError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "file".to_string());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));

    let write_res = (|| -> io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(text.as_bytes())?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CoreError::Io {
            path: tmp_path,
            source,
        });
    }

    if let Err(source) = replace_with_retry(&tmp_path, path, 10) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CoreError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}
