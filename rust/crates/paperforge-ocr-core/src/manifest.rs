//! Engine manifest embedding and model bundle SHA-256 verification.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::bundle::CoreError;

/// Embedded copy of `models/engine_manifest.json` (zero drift).
pub const ENGINE_MANIFEST_JSON: &str = include_str!("../../../../models/engine_manifest.json");

/// Single file entry in `models/arbiter/manifest.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFileEntry {
    pub size_bytes: u64,
    pub sha256: String,
}

/// Parsed model bundle manifest (`models/arbiter/manifest.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelManifest {
    pub schema_version: u32,
    pub bundle_version: String,
    pub files: BTreeMap<String, ModelFileEntry>,
    #[serde(default)]
    pub total_size_kb: Option<f64>,
}

/// Per-file verification outcome.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelFileVerification {
    pub name: String,
    pub expected_size_bytes: u64,
    pub actual_size_bytes: Option<u64>,
    pub expected_sha256: String,
    pub actual_sha256: Option<String>,
    pub ok: bool,
    pub reason: Option<String>,
}

/// Aggregate verification report for a model bundle directory.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelVerificationReport {
    pub bundle_version: String,
    pub model_dir: String,
    pub ok: bool,
    pub files: Vec<ModelFileVerification>,
}

/// Parse the embedded `engine_manifest.json`.
pub fn load_engine_manifest_json() -> Result<serde_json::Value, CoreError> {
    Ok(serde_json::from_str(ENGINE_MANIFEST_JSON)?)
}

/// Parse a model bundle manifest from raw JSON text (e.g. embedded bytes).
pub fn parse_model_manifest_str(raw: &str) -> Result<ModelManifest, CoreError> {
    Ok(serde_json::from_str(raw)?)
}

/// Load a model bundle manifest from `manifest.json` or a directory containing it.
pub fn load_model_manifest(manifest_path: &Path) -> Result<ModelManifest, CoreError> {
    let target = if manifest_path.is_dir() {
        manifest_path.join("manifest.json")
    } else {
        manifest_path.to_path_buf()
    };
    let raw = fs::read_to_string(&target).map_err(|source| CoreError::Io {
        path: target,
        source,
    })?;
    parse_model_manifest_str(&raw)
}

/// Verify an in-memory model bundle (e.g. `include_bytes!`-embedded assets) against `manifest`.
pub fn verify_model_bundle_bytes(
    manifest: &ModelManifest,
    files: &[(&str, &[u8])],
    source_label: &str,
) -> ModelVerificationReport {
    let by_name: BTreeMap<&str, &[u8]> = files.iter().copied().collect();
    let mut results = Vec::with_capacity(manifest.files.len());
    let mut all_ok = true;

    for (name, expected) in &manifest.files {
        let Some(&bytes) = by_name.get(name.as_str()) else {
            all_ok = false;
            results.push(ModelFileVerification {
                name: name.clone(),
                expected_size_bytes: expected.size_bytes,
                actual_size_bytes: None,
                expected_sha256: expected.sha256.clone(),
                actual_sha256: None,
                ok: false,
                reason: Some("missing_file".to_string()),
            });
            continue;
        };
        let actual_size = bytes.len() as u64;
        let mut hasher = Sha256::new();
        hasher.update(bytes);
        let actual_sha = hex::encode(hasher.finalize());

        let size_ok = actual_size == expected.size_bytes;
        let sha_ok = actual_sha.eq_ignore_ascii_case(&expected.sha256);
        let ok = size_ok && sha_ok;
        let reason = if ok {
            None
        } else if !size_ok {
            Some("size_mismatch".to_string())
        } else {
            Some("sha256_mismatch".to_string())
        };
        if !ok {
            all_ok = false;
        }
        results.push(ModelFileVerification {
            name: name.clone(),
            expected_size_bytes: expected.size_bytes,
            actual_size_bytes: Some(actual_size),
            expected_sha256: expected.sha256.clone(),
            actual_sha256: Some(actual_sha),
            ok,
            reason,
        });
    }

    ModelVerificationReport {
        bundle_version: manifest.bundle_version.clone(),
        model_dir: source_label.to_string(),
        ok: all_ok,
        files: results,
    }
}

/// Verify every file listed in `manifest.json` against `model_dir` (exact size + SHA-256).
pub fn verify_model_bundle(
    manifest: &ModelManifest,
    model_dir: &Path,
) -> Result<ModelVerificationReport, CoreError> {
    let mut results = Vec::with_capacity(manifest.files.len());
    let mut all_ok = true;

    for (name, expected) in &manifest.files {
        let path = model_dir.join(name);
        if !path.is_file() {
            all_ok = false;
            results.push(ModelFileVerification {
                name: name.clone(),
                expected_size_bytes: expected.size_bytes,
                actual_size_bytes: None,
                expected_sha256: expected.sha256.clone(),
                actual_sha256: None,
                ok: false,
                reason: Some("missing_file".to_string()),
            });
            continue;
        }
        let bytes = fs::read(&path).map_err(|source| CoreError::Io {
            path: path.clone(),
            source,
        })?;
        let actual_size = bytes.len() as u64;
        let mut hasher = Sha256::new();
        hasher.update(&bytes);
        let actual_sha = hex::encode(hasher.finalize());

        let size_ok = actual_size == expected.size_bytes;
        let sha_ok = actual_sha.eq_ignore_ascii_case(&expected.sha256);
        let ok = size_ok && sha_ok;
        let reason = if ok {
            None
        } else if !size_ok {
            Some("size_mismatch".to_string())
        } else {
            Some("sha256_mismatch".to_string())
        };
        if !ok {
            all_ok = false;
        }
        results.push(ModelFileVerification {
            name: name.clone(),
            expected_size_bytes: expected.size_bytes,
            actual_size_bytes: Some(actual_size),
            expected_sha256: expected.sha256.clone(),
            actual_sha256: Some(actual_sha),
            ok,
            reason,
        });
    }

    Ok(ModelVerificationReport {
        bundle_version: manifest.bundle_version.clone(),
        model_dir: model_dir.display().to_string(),
        ok: all_ok,
        files: results,
    })
}

/// Resolve the default model directory (`~/.paperforge/models/ocr/<bundle_version>`).
pub fn default_model_dir(bundle_version: &str) -> Option<std::path::PathBuf> {
    let home = std::env::var_os("USERPROFILE").or_else(|| std::env::var_os("HOME"))?;
    Some(
        Path::new(&home)
            .join(".paperforge")
            .join("models")
            .join("ocr")
            .join(bundle_version),
    )
}
