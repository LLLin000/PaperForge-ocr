//! L1 OCR providers for PaperForge-ocr:
//! - `base`: provider status schema matching `PaperForge-sdk`, canonical `raw_hash`
//! - `preparsed`: `raw_document.json`, `blocks.raw.jsonl`, `ocr_payload.json` (PaddleOCR / generic)
//! - `native_pdf`: zero-API offline born-digital PDF extraction via `paperforge-ocr-evidence` PDFium

pub mod base;
pub mod native_pdf;
pub mod preparsed;

pub use base::{
    canonical_provider_name, compute_raw_hash, default_provider_for, ensure_raw_hash,
    providers_report, providers_report_json, ExecutionMode, ProviderError, ProviderStatus,
};
pub use native_pdf::{NativePdfOptions, NativePdfProvider};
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
        let items = providers_report(true);
        assert_eq!(items.len(), 2);
        let names: Vec<&str> = items.iter().map(|i| i.name.as_str()).collect();
        assert_eq!(names, vec!["native_pdf", "preparsed"]);
        for item in &items {
            assert!(item.ready);
            assert_eq!(item.state, "ready");
            assert!(item.credential_env.is_empty());
        }
        let val = providers_report_json(false);
        let arr = val["providers"].as_array().unwrap();
        assert_eq!(arr[0]["state"], "dependency_missing");
        assert_eq!(arr[0]["ready"], false);
        assert_eq!(arr[1]["state"], "ready");
        assert_eq!(arr[1]["ready"], true);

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
}
