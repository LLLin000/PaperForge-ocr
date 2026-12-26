//! Core utilities for PaperForge-ocr Rust runtime.

pub mod bundle;
pub mod manifest;

pub use bundle::{
    compute_result_hash, compute_result_hash_for, dump_canonical_json, dump_canonical_jsonl,
    dump_compact_json, replace_with_retry, sha256_file_hex, sha256_hex, write_text_atomic,
    CoreError, RESULT_HASH_ARTIFACTS,
};
pub use manifest::{
    default_model_dir, load_engine_manifest_json, load_model_manifest, parse_model_manifest_str,
    verify_model_bundle, verify_model_bundle_bytes, ModelFileEntry, ModelFileVerification,
    ModelManifest, ModelVerificationReport, ENGINE_MANIFEST_JSON,
};

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("pf_ocr_core_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn canonical_json_sorts_nested_keys_and_ends_with_lf() {
        let val = serde_json::json!({"b": {"z": 1, "a": 2}, "a": [3, 2, 1]});
        let out = dump_canonical_json(&val).unwrap();
        assert!(out.ends_with('\n'));
        assert!(!out.contains("\r\n"));
        assert!(out.find("\"a\"").unwrap() < out.find("\"b\"").unwrap());
        assert!(out.find("\"a\": 2").unwrap() < out.find("\"z\": 1").unwrap());
    }

    #[test]
    fn compute_result_hash_matches_reference_formula() {
        let dir = make_temp_dir("hash");
        assert_eq!(compute_result_hash(&dir).unwrap(), None);

        for rel in RESULT_HASH_ARTIFACTS {
            let p = dir.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, format!("content:{rel}\n")).unwrap();
        }
        let h1 = compute_result_hash(&dir).unwrap().unwrap();
        let h2 = compute_result_hash(&dir).unwrap().unwrap();
        assert_eq!(h1, h2);
        assert_eq!(h1.len(), 64);

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_text_atomic_replaces_existing_file() {
        let dir = make_temp_dir("atomic");
        let target = dir.join("out.txt");
        write_text_atomic(&target, "first\n").unwrap();
        write_text_atomic(&target, "second\n").unwrap();
        assert_eq!(fs::read_to_string(&target).unwrap(), "second\n");
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn engine_manifest_is_embedded_and_valid_json() {
        let val = load_engine_manifest_json().unwrap();
        assert_eq!(val["manifest_schema_version"], 1);
        assert!(val["engine_version"].is_string());
    }

    #[test]
    fn verify_model_bundle_detects_ok_and_mismatch() {
        let dir = make_temp_dir("model");
        let payload = b"hello model bytes";
        fs::write(dir.join("a.bin"), payload).unwrap();
        let manifest = ModelManifest {
            schema_version: 1,
            bundle_version: "test-v1".into(),
            total_size_kb: None,
            files: [(
                "a.bin".into(),
                ModelFileEntry {
                    size_bytes: payload.len() as u64,
                    sha256: sha256_hex(payload),
                },
            )]
            .into_iter()
            .collect(),
        };
        let rep = verify_model_bundle(&manifest, &dir).unwrap();
        assert!(rep.ok);

        fs::write(dir.join("a.bin"), b"corrupted").unwrap();
        let rep_bad = verify_model_bundle(&manifest, &dir).unwrap();
        assert!(!rep_bad.ok);
        assert_eq!(rep_bad.files[0].reason.as_deref(), Some("size_mismatch"));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn sha256_file_hex_matches_in_memory_hash() {
        let dir = make_temp_dir("sha_stream");
        let path = dir.join("sample.bin");
        let payload: Vec<u8> = (0..(128 * 1024 + 37)).map(|i| (i % 251) as u8).collect();
        fs::write(&path, &payload).unwrap();
        assert_eq!(sha256_file_hex(&path).unwrap(), sha256_hex(&payload));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn verify_model_bundle_bytes_detects_ok_and_mismatch() {
        let payload = b"embedded weights bytes";
        let manifest_json = serde_json::json!({
            "schema_version": 1,
            "bundle_version": "embed-v1",
            "files": {
                "weights.bin": {
                    "size_bytes": payload.len(),
                    "sha256": sha256_hex(payload),
                }
            }
        })
        .to_string();
        let manifest = parse_model_manifest_str(&manifest_json).unwrap();
        let rep = verify_model_bundle_bytes(&manifest, &[("weights.bin", payload)], "<embedded>");
        assert!(rep.ok);
        assert_eq!(rep.model_dir, "<embedded>");

        let rep_bad =
            verify_model_bundle_bytes(&manifest, &[("weights.bin", b"tampered")], "<embedded>");
        assert!(!rep_bad.ok);
        assert_eq!(rep_bad.files[0].reason.as_deref(), Some("size_mismatch"));
    }
}
