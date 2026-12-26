//! L1 OCR providers for PaperForge-ocr:
//! - `base`: provider status schema matching `PaperForge-sdk`, canonical `raw_hash`
//! - `preparsed`: `raw_document.json`, `blocks.raw.jsonl`, `ocr_payload.json` (PaddleOCR / generic)
//! - `native_pdf`: zero-API offline born-digital PDF extraction via `paperforge-ocr-evidence` PDFium
//! - `mineru`: MinerU cloud HTTP provider (`v1` Tasks API + `v4` batch fallback, ZIP/JSON normalization)
//! - `paddleocr`: PaddleOCR AI Studio async jobs HTTP provider

pub mod base;
pub mod http;
pub mod mineru;
pub mod native_pdf;
pub mod paddleocr;
pub mod preparsed;

pub use base::{
    canonical_provider_name, compute_raw_hash, default_provider_for, ensure_raw_hash,
    providers_report, providers_report_json, providers_report_with_env, ExecutionMode,
    ProviderError, ProviderStatus,
};
pub use mineru::{map_mineru_label, normalize_mineru_payload, MinerUConfig, MinerUProvider};
pub use native_pdf::{NativePdfOptions, NativePdfProvider};
pub use paddleocr::{extract_result_url, PaddleJobState, PaddleOcrConfig, PaddleOcrProvider};
pub use preparsed::PreParsedProvider;

#[cfg(test)]
mod tests {
    use super::*;
    use paperforge_ocr_evidence::CachedEvidenceBundle;
    use paperforge_ocr_ir::{
        CoordinateSpace, DocumentBlueprint, DocumentEvidence, PageEvidence, PdfCharSpan,
        PdfLineEvidence, PdfNativeHints, SpaceBBox,
    };
    use serde_json::json;

    #[test]
    fn providers_report_matches_sdk_schema() {
        let items = providers_report_with_env(true, |_| None);
        assert_eq!(items.len(), 4);
        let names: Vec<&str> = items.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(
            names,
            vec!["mineru", "native_pdf", "paddleocr", "preparsed"]
        );

        let by_name: std::collections::BTreeMap<&str, &ProviderStatus> =
            items.iter().map(|i| (i.name.as_str(), i)).collect();
        assert!(by_name["native_pdf"].ready);
        assert!(!by_name["native_pdf"].requires_api_key);
        assert!(by_name["preparsed"].ready);
        assert!(!by_name["preparsed"].requires_api_key);
        assert!(!by_name["mineru"].ready);
        assert_eq!(by_name["mineru"].state, "auth_required");
        assert!(by_name["mineru"].requires_api_key);
        assert!(by_name["mineru"]
            .credential_env
            .iter()
            .any(|k| k == "MINERU_API_KEY"));
        assert!(!by_name["paddleocr"].ready);
        assert_eq!(by_name["paddleocr"].state, "auth_required");
        assert!(by_name["paddleocr"].requires_api_key);
        assert!(by_name["paddleocr"]
            .credential_env
            .iter()
            .any(|k| k == "PADDLEOCR_ACCESS_TOKEN"));

        // With API keys present, both cloud providers transition to ready.
        let with_keys = providers_report_with_env(false, |k| match k {
            "MINERU_API_KEY" => Some("tok-m".to_string()),
            "PADDLEOCR_ACCESS_TOKEN" => Some("tok-p".to_string()),
            "PADDLEOCR_MODEL" => Some("Custom-VL".to_string()),
            _ => None,
        });
        let by_name_k: std::collections::BTreeMap<&str, &ProviderStatus> =
            with_keys.iter().map(|i| (i.name.as_str(), i)).collect();
        assert!(!by_name_k["native_pdf"].ready);
        assert_eq!(by_name_k["native_pdf"].state, "dependency_missing");
        assert!(by_name_k["mineru"].ready);
        assert_eq!(by_name_k["mineru"].state, "ready");
        assert!(by_name_k["paddleocr"].ready);
        assert_eq!(by_name_k["paddleocr"].state, "ready");
        assert_eq!(by_name_k["paddleocr"].provider_version, "Custom-VL");
        assert!(by_name_k["preparsed"].ready);

        // AK/SK pair also satisfies MinerU readiness.
        let with_aksk = providers_report_with_env(false, |k| match k {
            "OPENXLAB_AK" => Some("ak".to_string()),
            "OPENXLAB_SK" => Some("sk".to_string()),
            _ => None,
        });
        assert!(with_aksk.iter().find(|p| p.name == "mineru").unwrap().ready);

        let val = providers_report_json(false);
        let arr = val["providers"].as_array().unwrap();
        assert_eq!(arr.len(), 4);

        let required_keys = [
            "name",
            "aliases",
            "provider_name",
            "provider_version",
            "execution_mode",
            "coordinate_space",
            "supports_tables",
            "supports_formulas",
            "supports_reading_order",
            "max_batch_pages",
            "state",
            "ready",
            "requires_api_key",
            "reason",
            "credential_env",
            "help_url",
        ];
        for obj in arr {
            for key in required_keys {
                assert!(obj.get(key).is_some(), "missing SDK provider key `{key}`");
            }
        }
    }

    #[test]
    fn canonical_provider_names_and_aliases() {
        assert_eq!(canonical_provider_name("mineru").unwrap(), "mineru");
        assert_eq!(canonical_provider_name("mineru-api").unwrap(), "mineru");
        assert_eq!(canonical_provider_name("mineru-cloud").unwrap(), "mineru");
        assert_eq!(canonical_provider_name("magic-pdf").unwrap(), "mineru");
        assert_eq!(canonical_provider_name("paddleocr").unwrap(), "paddleocr");
        assert_eq!(canonical_provider_name("paddle").unwrap(), "paddleocr");
        assert_eq!(canonical_provider_name("native_pdf").unwrap(), "native_pdf");
        assert_eq!(canonical_provider_name("preparsed").unwrap(), "preparsed");
        assert!(canonical_provider_name("nonexistent").is_err());
    }

    #[test]
    fn hmac_and_base64_match_rfc_vectors() {
        // RFC 4231 test case 2: key = "Jefe", data = "what do ya want for nothing?"
        let mac = http::hmac_sha256(b"Jefe", b"what do ya want for nothing?");
        assert_eq!(
            http::hex_lower(&mac),
            "5bdcc146bf60754e6a042426089575c75a003f089d2739839dec58b964ec3843"
        );
        assert_eq!(http::base64_encode(b""), "");
        assert_eq!(http::base64_encode(b"f"), "Zg==");
        assert_eq!(http::base64_encode(b"fo"), "Zm8=");
        assert_eq!(http::base64_encode(b"foo"), "Zm9v");
        assert_eq!(http::base64_encode(b"foobar"), "Zm9vYmFy");
        assert!(http::same_origin(
            "https://mineru.net/api/v1",
            "https://MINERU.NET:443/x"
        ));
        assert!(!http::same_origin(
            "https://mineru.net/api",
            "https://cdn.example.com/file"
        ));
        assert!(!http::same_origin(
            "http://127.0.0.1:8080/a",
            "http://127.0.0.1:9090/b"
        ));
    }

    fn build_test_zip(entries: &[(&str, &[u8], bool)]) -> Vec<u8> {
        use flate2::write::DeflateEncoder;
        use flate2::Compression;
        use std::io::Write;

        let mut body = Vec::new();
        let mut central = Vec::new();
        for &(name, data, deflate) in entries {
            let name_bytes = name.as_bytes();
            let lfh_offset = body.len() as u32;
            let (method, payload) = if deflate {
                let mut enc = DeflateEncoder::new(Vec::new(), Compression::default());
                enc.write_all(data).unwrap();
                (8u16, enc.finish().unwrap())
            } else {
                (0u16, data.to_vec())
            };
            let comp_size = payload.len() as u32;
            let uncomp_size = data.len() as u32;

            // Local file header
            body.extend_from_slice(&0x0403_4b50u32.to_le_bytes());
            body.extend_from_slice(&20u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&method.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(&0u32.to_le_bytes()); // crc unused by reader
            body.extend_from_slice(&comp_size.to_le_bytes());
            body.extend_from_slice(&uncomp_size.to_le_bytes());
            body.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            body.extend_from_slice(&0u16.to_le_bytes());
            body.extend_from_slice(name_bytes);
            body.extend_from_slice(&payload);

            // Central directory entry
            central.extend_from_slice(&0x0201_4b50u32.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&20u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&method.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&comp_size.to_le_bytes());
            central.extend_from_slice(&uncomp_size.to_le_bytes());
            central.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u16.to_le_bytes());
            central.extend_from_slice(&0u32.to_le_bytes());
            central.extend_from_slice(&lfh_offset.to_le_bytes());
            central.extend_from_slice(name_bytes);
        }
        let cd_offset = body.len() as u32;
        let cd_size = central.len() as u32;
        body.extend_from_slice(&central);
        // EOCD
        body.extend_from_slice(&0x0605_4b50u32.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        body.extend_from_slice(&(entries.len() as u16).to_le_bytes());
        body.extend_from_slice(&cd_size.to_le_bytes());
        body.extend_from_slice(&cd_offset.to_le_bytes());
        body.extend_from_slice(&0u16.to_le_bytes());
        body
    }

    #[derive(Debug)]
    struct RecordedReq {
        method: String,
        path: String,
        auth: Option<String>,
        body: Vec<u8>,
    }

    struct MockHttpServer {
        base_url: String,
        recorded: std::sync::Arc<std::sync::Mutex<Vec<RecordedReq>>>,
        handle: Option<std::thread::JoinHandle<()>>,
    }

    impl MockHttpServer {
        fn start(
            expected_reqs: usize,
            handler: impl Fn(usize, &RecordedReq) -> (u16, &'static str, Vec<u8>) + Send + 'static,
        ) -> Self {
            use std::io::{Read, Write};
            use std::net::TcpListener;
            use std::sync::{Arc, Mutex};

            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let addr = listener.local_addr().unwrap();
            let recorded = Arc::new(Mutex::new(Vec::new()));
            let rec_clone = Arc::clone(&recorded);

            let handle = std::thread::spawn(move || {
                for idx in 0..expected_reqs {
                    let (mut stream, _) = listener.accept().unwrap();
                    stream
                        .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                        .unwrap();
                    let mut buf = Vec::new();
                    let mut chunk = [0u8; 4096];
                    let header_end;
                    loop {
                        let n = stream.read(&mut chunk).unwrap();
                        if n == 0 {
                            header_end = buf.len();
                            break;
                        }
                        buf.extend_from_slice(&chunk[..n]);
                        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                            header_end = pos + 4;
                            break;
                        }
                    }
                    let header_str = String::from_utf8_lossy(&buf[..header_end]).into_owned();
                    let mut lines = header_str.lines();
                    let request_line = lines.next().unwrap_or("");
                    let mut parts = request_line.split_whitespace();
                    let method = parts.next().unwrap_or("").to_string();
                    let path = parts.next().unwrap_or("").to_string();
                    let mut content_len = 0usize;
                    let mut auth = None;
                    for line in lines {
                        if let Some((k, v)) = line.split_once(':') {
                            let kl = k.trim().to_ascii_lowercase();
                            if kl == "content-length" {
                                content_len = v.trim().parse::<usize>().unwrap_or(0);
                            } else if kl == "authorization" {
                                auth = Some(v.trim().to_string());
                            }
                        }
                    }
                    let mut body = buf[header_end..].to_vec();
                    while body.len() < content_len {
                        let n = stream.read(&mut chunk).unwrap();
                        if n == 0 {
                            break;
                        }
                        body.extend_from_slice(&chunk[..n]);
                    }
                    body.truncate(content_len);
                    let req = RecordedReq {
                        method,
                        path,
                        auth,
                        body,
                    };
                    let (status, content_type, resp_body) = handler(idx, &req);
                    rec_clone.lock().unwrap().push(req);
                    let reason = match status {
                        200 => "OK",
                        201 => "Created",
                        404 => "Not Found",
                        429 => "Too Many Requests",
                        500 => "Internal Server Error",
                        _ => "Status",
                    };
                    let extra_hdr = if status == 429 {
                        "Retry-After: 0\r\n"
                    } else {
                        ""
                    };
                    let head = format!(
                        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\n{extra_hdr}Content-Length: {}\r\nConnection: close\r\n\r\n",
                        resp_body.len()
                    );
                    stream.write_all(head.as_bytes()).unwrap();
                    stream.write_all(&resp_body).unwrap();
                    stream.flush().unwrap();
                }
            });

            Self {
                base_url: format!("http://{addr}"),
                recorded,
                handle: Some(handle),
            }
        }

        fn finish(mut self) -> Vec<RecordedReq> {
            if let Some(h) = self.handle.take() {
                h.join().unwrap();
            }
            self.recorded.lock().unwrap().drain(..).collect()
        }
    }

    fn write_temp_pdf(tag: &str) -> std::path::PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "pf_ocr_prov_{tag}_{}_{nanos}.pdf",
            std::process::id()
        ));
        std::fs::write(&path, b"%PDF-1.4\n%mock\n%%EOF\n").unwrap();
        path
    }

    #[test]
    fn mineru_v1_upload_poll_retry_and_zip_extraction() {
        let content_list = json!([
            {"type": "title", "text": "Mock Study", "text_level": 0, "bbox": [100, 80, 900, 140], "page_idx": 0},
            {"type": "image", "img_path": "images/fig1.png", "img_caption": ["Figure 1. Cohort flow."], "bbox": [120, 200, 880, 500], "page_idx": 0},
            {"type": "table", "table_body": "<table><tr><td>A</td></tr></table>", "table_caption": "Table 1. Baseline.", "bbox": [120, 560, 880, 760], "page_idx": 0},
            {"type": "text", "text": "Main finding text.", "bbox": [100, 800, 900, 900], "page_idx": 0}
        ]);
        let cl_bytes = serde_json::to_vec(&content_list).unwrap();
        let zip_bytes = build_test_zip(&[
            ("other.json", br#"{"unused": true}"#, false),
            ("doc/content_list.json", &cl_bytes, true),
        ]);

        let server_holder = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let holder_for_srv = std::sync::Arc::clone(&server_holder);
        let zip_for_srv = zip_bytes.clone();

        let srv = MockHttpServer::start(6, move |idx, req| {
            let base = holder_for_srv.lock().unwrap().clone();
            match idx {
                // 0: POST /v1/tasks -> transient 429 retry
                0 => (429, "application/json", br#"{"error":"rate"}"#.to_vec()),
                // 1: POST /v1/tasks -> waiting-file with upload URL
                1 => (
                    200,
                    "application/json",
                    serde_json::to_vec(&json!({
                        "code": 0,
                        "data": {
                            "task_id": "task-123",
                            "status": "waiting-file",
                            "files": [{
                                "status": "waiting-file",
                                "upload": {"url": format!("{base}/upload/1"), "headers": {"X-Up": "1"}}
                            }]
                        }
                    }))
                    .unwrap(),
                ),
                // 2: PUT /upload/1
                2 => (200, "text/plain", Vec::new()),
                // 3: GET /v1/tasks/task-123 -> running
                3 => (
                    200,
                    "application/json",
                    serde_json::to_vec(&json!({
                        "code": 0,
                        "data": {"task_id": "task-123", "status": "running", "files": [{"status": "running"}]}
                    }))
                    .unwrap(),
                ),
                // 4: GET /v1/tasks/task-123 -> completed
                4 => (
                    200,
                    "application/json",
                    serde_json::to_vec(&json!({
                        "code": 0,
                        "data": {
                            "task_id": "task-123",
                            "status": "completed",
                            "files": [{"status": "completed", "result_url": format!("{base}/dl/result.zip")}]
                        }
                    }))
                    .unwrap(),
                ),
                // 5: GET /dl/result.zip
                5 => {
                    assert_eq!(req.method, "GET");
                    (200, "application/zip", zip_for_srv.clone())
                }
                _ => panic!("unexpected request index {idx}"),
            }
        });
        *server_holder.lock().unwrap() = srv.base_url.clone();

        let pdf = write_temp_pdf("mineru_v1");
        let cfg = MinerUConfig {
            token: Some("secret-mineru-tok".to_string()),
            v1_base_url: srv.base_url.clone(),
            v4_base_url: format!("{}/v4", srv.base_url),
            poll_interval_s: 0.0,
            retry_backoff_s: 0.0,
            max_retries: 2,
            ..MinerUConfig::default()
        };
        let doc = MinerUProvider::new(cfg)
            .parse_pdf(&pdf, "mineru_doc", None)
            .unwrap();
        let _ = std::fs::remove_file(&pdf);

        let reqs = srv.finish();
        assert_eq!(reqs.len(), 6);
        assert_eq!(reqs[1].path, "/v1/tasks");
        assert_eq!(reqs[1].auth.as_deref(), Some("Bearer secret-mineru-tok"));
        assert_eq!(reqs[2].method, "PUT");
        assert_eq!(reqs[2].auth.as_deref(), Some("Bearer secret-mineru-tok")); // same origin
        assert_eq!(reqs[3].path, "/v1/tasks/task-123");
        assert_eq!(reqs[5].path, "/dl/result.zip");
        assert_eq!(reqs[5].auth.as_deref(), Some("Bearer secret-mineru-tok")); // same origin

        assert_eq!(doc.provider_name, "mineru");
        assert_eq!(doc.doc_id, "mineru_doc");
        assert_eq!(doc.pages.len(), 1);
        assert_eq!(doc.pages[0].blocks.len(), 6); // title, image, fig_cap, table_cap, table, text
        assert_eq!(doc.pages[0].blocks[0].raw_label, "doc_title");
        assert_eq!(doc.pages[0].blocks[2].raw_label, "figure_title");
        assert_eq!(doc.pages[0].blocks[3].raw_label, "table_title");
        assert_eq!(doc.metadata["task_id"], json!("task-123"));
        assert_eq!(doc.raw_hash.len(), 64);
    }

    #[test]
    fn mineru_auto_fallback_v1_404_to_v4_and_openxlab_auth() {
        let middle_json = json!({
            "_version_name": "2.1.0",
            "pdf_info": [{
                "page_idx": 0,
                "page_size": [600, 800],
                "para_blocks": [{
                    "type": "text",
                    "bbox": [60, 80, 540, 160],
                    "lines": [{"spans": [{"type": "text", "content": "Hello "}, {"type": "inline_equation", "content": "x^2"}]}]
                }]
            }]
        });
        let zip_bytes = build_test_zip(&[(
            "middle.json",
            &serde_json::to_vec(&middle_json).unwrap(),
            false,
        )]);

        let holder = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let holder_srv = std::sync::Arc::clone(&holder);
        let data_id_holder = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let data_id_srv = std::sync::Arc::clone(&data_id_holder);
        let zip_srv = zip_bytes.clone();
        let srv = MockHttpServer::start(7, move |idx, req| {
            let base = holder_srv.lock().unwrap().clone();
            match idx {
                // 0: OpenXLab auth -> nonce
                0 => {
                    assert_eq!(req.path, "/ox/auth");
                    (
                        200,
                        "application/json",
                        br#"{"msgCode":"10000","data":{"nonce":"nonce-1"}}"#.to_vec(),
                    )
                }
                // 1: OpenXLab getJwt -> jwt
                1 => {
                    assert_eq!(req.path, "/ox/getJwt");
                    let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    let expected_sig =
                        http::base64_encode(&http::hmac_sha256(b"sk-test", b"nonce-1"));
                    assert_eq!(body["d"], json!(expected_sig));
                    (
                        200,
                        "application/json",
                        br#"{"msgCode":"10000","data":{"jwt":"jwt-from-ox"}}"#.to_vec(),
                    )
                }
                // 2: v1 tasks -> 404 triggers auto fallback to v4
                2 => {
                    assert_eq!(req.path, "/v1/tasks");
                    assert_eq!(req.auth.as_deref(), Some("Bearer jwt-from-ox"));
                    (
                        404,
                        "application/json",
                        br#"{"code":404,"msg":"not found"}"#.to_vec(),
                    )
                }
                // 3: v4 file-urls/batch
                3 => {
                    assert_eq!(req.path, "/v4/file-urls/batch");
                    let body: serde_json::Value = serde_json::from_slice(&req.body).unwrap();
                    let did = body["files"][0]["data_id"].as_str().unwrap().to_string();
                    *data_id_srv.lock().unwrap() = did;
                    (
                        200,
                        "application/json",
                        serde_json::to_vec(&json!({
                            "code": 0,
                            "data": {"batch_id": "batch-9", "file_urls": [format!("{base}/v4-up")]}
                        }))
                        .unwrap(),
                    )
                }
                // 4: PUT /v4-up
                4 => {
                    assert!(req.auth.is_none());
                    (200, "text/plain", Vec::new())
                }
                // 5: GET /v4/extract-results/batch/batch-9 -> done
                5 => {
                    let fname = req.path.clone();
                    assert_eq!(fname, "/v4/extract-results/batch/batch-9");
                    let did = data_id_srv.lock().unwrap().clone();
                    (
                        200,
                        "application/json",
                        serde_json::to_vec(&json!({
                            "code": 0,
                            "data": {
                                "extract_result": [{
                                    "data_id": did,
                                    "state": "done",
                                    "full_zip_url": format!("{base}/v4-zip")
                                }]
                            }
                        }))
                        .unwrap(),
                    )
                }
                // 6: GET /v4-zip
                6 => (200, "application/zip", zip_srv.clone()),
                _ => panic!("unexpected req {idx}"),
            }
        });
        *holder.lock().unwrap() = srv.base_url.clone();

        let pdf = write_temp_pdf("mineru_v4");
        let cfg = MinerUConfig {
            access_key: Some("ak-test".to_string()),
            secret_key: Some("sk-test".to_string()),
            openxlab_auth_url: format!("{}/ox/", srv.base_url),
            v1_base_url: srv.base_url.clone(),
            v4_base_url: format!("{}/v4", srv.base_url),
            api_protocol: "auto".to_string(),
            poll_interval_s: 0.0,
            retry_backoff_s: 0.0,
            ..MinerUConfig::default()
        };
        let doc = MinerUProvider::new(cfg)
            .parse_pdf(&pdf, "v4_doc", None)
            .unwrap();
        let _ = std::fs::remove_file(&pdf);
        let reqs = srv.finish();
        assert_eq!(reqs.len(), 7);
        assert_eq!(doc.pages[0].blocks[0].text, "Hello $x^2$");
        assert_eq!(doc.provider_version, "2.1.0");
        assert_eq!(doc.metadata["batch_id"], json!("batch-9"));
    }

    #[test]
    fn mineru_rejects_zip_path_traversal_and_missing_auth() {
        let bad_zip = build_test_zip(&[("../evil.json", b"{}", false)]);
        assert!(mineru::extract_zip_json_entries(&bad_zip).is_err());

        let pdf = write_temp_pdf("mineru_noauth");
        let err = MinerUProvider::new(MinerUConfig::default())
            .parse_pdf(&pdf, "noauth", None)
            .unwrap_err();
        let _ = std::fs::remove_file(&pdf);
        assert!(matches!(err, ProviderError::AuthRequired(_)));
    }

    #[test]
    fn paddleocr_submit_poll_retry_and_jsonl_fetch() {
        let line1 = serde_json::to_string(&json!({
            "prunedResult": {
                "width": 1000,
                "height": 1000,
                "parsing_res_list": [
                    {"block_id": 0, "block_label": "doc_title", "block_content": "Remote Title", "block_bbox": [50, 50, 950, 120], "block_order": 0}
                ]
            }
        }))
        .unwrap();
        let line2 = serde_json::to_string(&json!({
            "prunedResult": {
                "width": 1000,
                "height": 1000,
                "parsing_res_list": [
                    {"block_id": 1, "block_label": "text", "block_content": "Page two body.", "block_bbox": [50, 150, 950, 300], "block_order": 0}
                ]
            }
        }))
        .unwrap();
        let jsonl_body = format!("{line1}\n{line2}\n").into_bytes();

        let holder = std::sync::Arc::new(std::sync::Mutex::new(String::new()));
        let holder_srv = std::sync::Arc::clone(&holder);
        let srv = MockHttpServer::start(5, move |idx, req| {
            let base = holder_srv.lock().unwrap().clone();
            match idx {
                // 0: POST submit -> transient 500 retry
                0 => (500, "application/json", br#"{"error":"boom"}"#.to_vec()),
                // 1: POST submit -> 201 jobId
                1 => {
                    assert_eq!(req.method, "POST");
                    assert_eq!(req.path, "/api/v2/ocr/jobs");
                    assert_eq!(req.auth.as_deref(), Some("Bearer paddle-tok"));
                    let body_s = String::from_utf8_lossy(&req.body);
                    assert!(body_s.contains("name=\"model\""));
                    assert!(body_s.contains("PaddleOCR-VL-1.8"));
                    assert!(body_s.contains("name=\"file\""));
                    assert!(body_s.contains("%PDF-1.4"));
                    (
                        201,
                        "application/json",
                        br#"{"data":{"jobId":"job-42"}}"#.to_vec(),
                    )
                }
                // 2: GET status -> queued
                2 => {
                    assert_eq!(req.path, "/api/v2/ocr/jobs/job-42");
                    (
                        200,
                        "application/json",
                        br#"{"data":{"state":"queued"}}"#.to_vec(),
                    )
                }
                // 3: GET status -> done with resultUrl.jsonUrl
                3 => (
                    200,
                    "application/json",
                    serde_json::to_vec(&json!({
                        "data": {
                            "state": "done",
                            "resultUrl": {"jsonUrl": format!("{base}/results/job-42.jsonl")}
                        }
                    }))
                    .unwrap(),
                ),
                // 4: GET result (unauthenticated!)
                4 => {
                    assert_eq!(req.path, "/results/job-42.jsonl");
                    assert!(req.auth.is_none());
                    (200, "application/x-ndjson", jsonl_body.clone())
                }
                _ => panic!("unexpected req {idx}"),
            }
        });
        *holder.lock().unwrap() = srv.base_url.clone();

        let pdf = write_temp_pdf("paddle_ok");
        let cfg = PaddleOcrConfig {
            token: Some("paddle-tok".to_string()),
            job_url: format!("{}/api/v2/ocr/jobs", srv.base_url),
            poll_interval_s: 0.0,
            retry_backoff_s: 0.0,
            max_retries: 2,
            ..PaddleOcrConfig::default()
        };
        let doc = PaddleOcrProvider::new(cfg)
            .parse_pdf(&pdf, "paddle_doc", None)
            .unwrap();
        let _ = std::fs::remove_file(&pdf);
        let reqs = srv.finish();
        assert_eq!(reqs.len(), 5);
        assert_eq!(doc.provider_name, "paddleocr");
        assert_eq!(doc.doc_id, "paddle_doc");
        assert_eq!(doc.pages.len(), 2);
        assert_eq!(doc.pages[0].blocks[0].text, "Remote Title");
        assert_eq!(doc.pages[1].blocks[0].text, "Page two body.");
        assert_eq!(doc.metadata["job_id"], json!("job-42"));
        assert_eq!(doc.raw_hash.len(), 64);
    }

    #[test]
    fn paddleocr_reports_failed_job_and_missing_auth() {
        let srv = MockHttpServer::start(2, |idx, _req| match idx {
            0 => (
                200,
                "application/json",
                br#"{"data":{"jobId":"bad-job"}}"#.to_vec(),
            ),
            1 => (
                200,
                "application/json",
                br#"{"data":{"state":"failed","errMsg":"quota exceeded"}}"#.to_vec(),
            ),
            _ => panic!("unexpected req {idx}"),
        });
        let pdf = write_temp_pdf("paddle_fail");
        let cfg = PaddleOcrConfig {
            token: Some("tok".to_string()),
            job_url: format!("{}/api/v2/ocr/jobs", srv.base_url),
            poll_interval_s: 0.0,
            retry_backoff_s: 0.0,
            ..PaddleOcrConfig::default()
        };
        let err = PaddleOcrProvider::new(cfg)
            .parse_pdf(&pdf, "fail_doc", None)
            .unwrap_err();
        assert!(matches!(err, ProviderError::Api(msg) if msg.contains("quota exceeded")));
        let _ = srv.finish();

        let err_noauth = PaddleOcrProvider::new(PaddleOcrConfig::default())
            .parse_pdf(&pdf, "noauth", None)
            .unwrap_err();
        let _ = std::fs::remove_file(&pdf);
        assert!(matches!(err_noauth, ProviderError::AuthRequired(_)));
    }

    #[test]
    fn preparsed_imports_paddleocr_and_jsonl_shapes() {
        let prov = PreParsedProvider::new();
        let paddle = json!({
            "result": {
                "layoutParsingResults": [{
                    "prunedResult": {
                        "width": 1000,
                        "height": 1000,
                        "parsing_res_list": [
                            {"block_id": 0, "block_label": "doc_title", "block_content": "Title", "block_bbox": [100, 80, 900, 140], "block_order": 0},
                            {"block_id": 1, "block_label": "text", "block_content": "Body text.", "block_bbox": [100, 200, 900, 320], "block_order": 1}
                        ]
                    }
                }]
            }
        });
        let doc = prov.normalize_value(&paddle, "test_paddle").unwrap();
        assert_eq!(doc.doc_id, "test_paddle");
        assert_eq!(doc.pages.len(), 1);
        assert_eq!(doc.pages[0].blocks.len(), 2);
        assert_eq!(doc.raw_hash.len(), 64);
        assert!((doc.pages[0].blocks[0].bbox.x0 - 0.1).abs() < 1e-9);

        let rows = json!([
            {"page": 1, "block_id": "b0", "raw_label": "text", "text": "Hello", "bbox": [0.1, 0.1, 0.9, 0.2]}
        ]);
        let doc2 = prov.normalize_value(&rows, "test_rows").unwrap();
        assert_eq!(doc2.pages[0].blocks[0].block_id, "b0");
        assert_eq!(doc2.raw_hash.len(), 64);
    }

    #[test]
    fn native_pdf_merges_lines_and_classifies_headings() {
        let mk_line = |text: &str, y0: f64, y1: f64| PdfLineEvidence {
            page: 1,
            text: text.to_string(),
            bbox: SpaceBBox::new(0.1, y0, 0.9, y1, CoordinateSpace::PageNormalized).unwrap(),
            source_bbox_pdf: None,
            direction: [1.0, 0.0],
            source: "pdf_span_line".to_string(),
        };
        let mk_span = |text: &str, y0: f64, y1: f64, size: f64, bold: bool| PdfCharSpan {
            text: text.to_string(),
            size,
            font: "Helvetica".to_string(),
            flags: 0,
            color: 0,
            bbox: Some(SpaceBBox::new(0.1, y0, 0.9, y1, CoordinateSpace::PageNormalized).unwrap()),
            direction: Some([1.0, 0.0]),
            wmode: 0,
            is_bold: bold,
            is_italic: false,
        };
        let bundle = CachedEvidenceBundle {
            evidence: DocumentEvidence {
                doc_id: "syn".to_string(),
                pages: vec![PageEvidence {
                    page: 1,
                    page_width_pt: 612.0,
                    page_height_pt: 792.0,
                    rotation: 0,
                    spans_by_block: Default::default(),
                    lines: vec![
                        mk_line("Clinical Validation Study", 0.09, 0.13),
                        mk_line("1. Introduction", 0.18, 0.20),
                        mk_line("We evaluate a fast offline extraction pipe-", 0.22, 0.235),
                        mk_line("line across born-digital medical PDFs.", 0.24, 0.255),
                    ],
                    vector_layout: None,
                    visual_feature_ref: None,
                }],
                blueprint: DocumentBlueprint::default(),
                native_hints: PdfNativeHints::default(),
            },
            page_spans: vec![vec![
                mk_span("Clinical Validation Study", 0.09, 0.13, 18.0, true),
                mk_span("1. Introduction", 0.18, 0.20, 12.0, true),
                mk_span(
                    "We evaluate a fast offline extraction pipe-",
                    0.22,
                    0.235,
                    10.0,
                    false,
                ),
                mk_span(
                    "line across born-digital medical PDFs.",
                    0.24,
                    0.255,
                    10.0,
                    false,
                ),
            ]],
            page_images: vec![vec![]],
        };
        let raw = NativePdfProvider::new().from_evidence("syn", &bundle);
        assert_eq!(raw.provider_name, "native_pdf");
        assert_eq!(raw.pages[0].blocks.len(), 3);
        assert_eq!(raw.pages[0].blocks[0].raw_label, "doc_title");
        assert_eq!(raw.pages[0].blocks[1].raw_label, "paragraph_title");
        assert_eq!(raw.pages[0].blocks[2].raw_label, "text");
        assert!(raw.pages[0].blocks[2]
            .text
            .contains("pipeline across born-digital"));
    }

    #[test]
    fn native_pdf_imrad_numbered_headings_never_misclassified_as_reference() {
        let mk_line = |text: &str, y0: f64, y1: f64| PdfLineEvidence {
            page: 1,
            text: text.to_string(),
            bbox: SpaceBBox::new(0.1, y0, 0.9, y1, CoordinateSpace::PageNormalized).unwrap(),
            source_bbox_pdf: None,
            direction: [1.0, 0.0],
            source: "pdf_span_line".to_string(),
        };
        let mk_span = |text: &str, y0: f64, y1: f64, size: f64, bold: bool| PdfCharSpan {
            text: text.to_string(),
            size,
            font: "Helvetica".to_string(),
            flags: 0,
            color: 0,
            bbox: Some(SpaceBBox::new(0.1, y0, 0.9, y1, CoordinateSpace::PageNormalized).unwrap()),
            direction: Some([1.0, 0.0]),
            wmode: 0,
            is_bold: bold,
            is_italic: false,
        };
        let bundle = CachedEvidenceBundle {
            evidence: DocumentEvidence {
                doc_id: "imrad".to_string(),
                pages: vec![PageEvidence {
                    page: 1,
                    page_width_pt: 612.0,
                    page_height_pt: 792.0,
                    rotation: 0,
                    spans_by_block: Default::default(),
                    lines: vec![
                        mk_line("1. Introduction", 0.12, 0.135),
                        mk_line("Immune checkpoint blockade improves survival in NSCLC.", 0.142, 0.157),
                        mk_line("2. Methods and Patient Cohort Overview", 0.20, 0.215),
                        mk_line("We analyzed 240 patients treated between baseline and follow-up.", 0.222, 0.237),
                        mk_line("3. Results", 0.28, 0.295),
                        mk_line("Median overall survival reached 21.4 months with HR 0.62.", 0.302, 0.317),
                        mk_line("References", 0.45, 0.465),
                        mk_line("1. Smith J, Doe A. Checkpoint therapy in NSCLC. Nature Medicine. 2023;29:812-820.", 0.48, 0.495),
                    ],
                    vector_layout: None,
                    visual_feature_ref: None,
                }],
                blueprint: DocumentBlueprint::default(),
                native_hints: PdfNativeHints::default(),
            },
            page_spans: vec![vec![
                mk_span("1. Introduction", 0.12, 0.135, 11.0, false),
                mk_span("Immune checkpoint blockade improves survival in NSCLC.", 0.142, 0.157, 11.0, false),
                mk_span("2. Methods and Patient Cohort Overview", 0.20, 0.215, 11.0, false),
                mk_span("We analyzed 240 patients treated between baseline and follow-up.", 0.222, 0.237, 11.0, false),
                mk_span("3. Results", 0.28, 0.295, 11.0, false),
                mk_span("Median overall survival reached 21.4 months with HR 0.62.", 0.302, 0.317, 11.0, false),
                mk_span("References", 0.45, 0.465, 11.0, false),
                mk_span("1. Smith J, Doe A. Checkpoint therapy in NSCLC. Nature Medicine. 2023;29:812-820.", 0.48, 0.495, 10.0, false),
            ]],
            page_images: vec![vec![]],
        };
        let raw = NativePdfProvider::new().from_evidence("imrad", &bundle);
        let labels: Vec<(&str, &str)> = raw.pages[0]
            .blocks
            .iter()
            .map(|b| (b.text.as_str(), b.raw_label.as_str()))
            .collect();
        assert_eq!(labels.len(), 8, "unexpected blocks: {labels:?}");
        assert_eq!(labels[0].1, "paragraph_title");
        assert_eq!(labels[1].1, "text");
        assert_eq!(labels[2].1, "paragraph_title");
        assert_eq!(labels[3].1, "text");
        assert_eq!(labels[4].1, "paragraph_title");
        assert_eq!(labels[5].1, "text");
        assert_eq!(labels[6].1, "paragraph_title");
        assert_eq!(labels[7].1, "reference");
    }
}
