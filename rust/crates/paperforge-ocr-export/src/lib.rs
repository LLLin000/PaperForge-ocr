//! L5 export, crop materialization, quality/readiness auditing, and atomic `DocumentBundle` writer.

pub mod bundle;
pub mod crop;
pub mod markdown;
pub mod quality;

pub use bundle::{
    write_document_bundle, BundleError, BundleWriteOptions, BundleWriteResult,
    BUNDLE_SCHEMA_VERSION,
};
pub use crop::{
    crc32_ieee, crop_and_write_asset, expand_figure_crop_bbox, expand_table_crop_bbox,
    to_pixel_rect, write_bytes_atomic, CropError, CropMaterializationRecord, CropPadding, CropView,
    ImageEncoder, PageBitmapCache, PixelRect, PngEncoder, PpmEncoder,
    DEFAULT_BITMAP_CACHE_CAPACITY, PNG_SIGNATURE,
};
pub use markdown::{
    build_render_map, build_role_index, build_structure_tree, html_table_to_gfm,
    normalize_display_math, normalize_inline_math_delimiters, normalize_math_prose_boundaries,
    normalize_ocr_math_text, normalize_superscript_citations, render_fulltext_markdown,
    table_html_to_lines, unescape_html_entities, EmittedBlockEvent, FigureRef, HeadingEvent,
    RenderOptions, RenderOutput, TableRef,
};
pub use quality::{
    audit_bundle_consistency, build_health_report, evaluate_readiness, QualityIndicator,
    ReadinessEvaluation, ReadinessIndicators, ReadinessStatus, UseCaseGateResult,
    UseCaseRecommendation, READINESS_POLICY_VERSION,
};

#[cfg(test)]
mod tests {
    use super::*;
    use flate2::read::ZlibDecoder;
    use paperforge_ocr_core::{compute_result_hash, RESULT_HASH_ARTIFACTS};
    use paperforge_ocr_evidence::RenderedBitmap;
    use paperforge_ocr_ir::{
        BlockRole, CoordinateSpace, MacroZone, OwnershipLedgerSnapshot, ResolvedBlock,
        ResolvedDocument, ResolvedFigure, ResolvedTable, SpaceBBox,
    };
    use std::fs;
    use std::io::Read;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn make_temp_dir(tag: &str) -> std::path::PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "pf_ocr_export_{tag}_{}_{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn norm_box(x0: f64, y0: f64, x1: f64, y1: f64) -> SpaceBBox {
        SpaceBBox::new(x0, y0, x1, y1, CoordinateSpace::PageNormalized).unwrap()
    }

    fn sample_block(
        id: &str,
        page: i32,
        text: &str,
        role: BlockRole,
        bbox: SpaceBBox,
    ) -> ResolvedBlock {
        ResolvedBlock {
            block_id: id.to_string(),
            page,
            text: text.to_string(),
            bbox,
            role,
            zone: MacroZone::Body,
            reading_order: 0,
            owner_id: None,
            owner_family: None,
            association_reason: None,
            consumed: false,
            heading_level: None,
            confidence: 1.0,
        }
    }

    fn sample_doc_with_inner_text() -> ResolvedDocument {
        let mut inner_contained = sample_block(
            "b_inner_1",
            1,
            "Axis_Sensitivity_Label_Unique",
            BlockRole::FigureInnerText,
            norm_box(0.12, 0.25, 0.28, 0.35),
        );
        inner_contained.owner_id = Some("figure_001".to_string());
        inner_contained.owner_family = Some("figure".to_string());
        inner_contained.association_reason = Some("contained".to_string());
        inner_contained.consumed = true;

        let mut inner_side = sample_block(
            "b_inner_2",
            1,
            "SidePanel_Nomogram_Tick",
            BlockRole::FigureInnerText,
            norm_box(0.05, 0.30, 0.11, 0.45),
        );
        inner_side.owner_id = Some("figure_001".to_string());
        inner_side.owner_family = Some("figure".to_string());
        inner_side.association_reason = Some("side_adjacent".to_string());
        inner_side.consumed = true;

        let mut asset = sample_block(
            "b_asset_1",
            1,
            "",
            BlockRole::FigureAsset,
            norm_box(0.10, 0.20, 0.80, 0.50),
        );
        asset.owner_id = Some("figure_001".to_string());
        asset.owner_family = Some("figure".to_string());
        asset.consumed = true;

        let mut fig_cap = sample_block(
            "b_cap_1",
            1,
            "Figure 1. ROC curve with p $\\leq$0.05 threshold.",
            BlockRole::FigureCaption,
            norm_box(0.10, 0.52, 0.80, 0.58),
        );
        fig_cap.owner_id = Some("figure_001".to_string());
        fig_cap.owner_family = Some("figure".to_string());

        let mut tbl_cap = sample_block(
            "b_tcap_1",
            2,
            "Table 1. Cohort characteristics.",
            BlockRole::TableCaption,
            norm_box(0.10, 0.10, 0.80, 0.15),
        );
        tbl_cap.owner_id = Some("table_001".to_string());
        tbl_cap.owner_family = Some("table".to_string());

        let mut tbl_asset = sample_block(
            "b_tasset_1",
            2,
            "",
            BlockRole::TableAsset,
            norm_box(0.10, 0.16, 0.80, 0.40),
        );
        tbl_asset.owner_id = Some("table_001".to_string());
        tbl_asset.owner_family = Some("table".to_string());
        tbl_asset.consumed = true;

        let blocks = vec![
            sample_block(
                "b_abs_h",
                1,
                "Abstract",
                BlockRole::AbstractHeading,
                norm_box(0.10, 0.05, 0.50, 0.08),
            ),
            sample_block(
                "b_abs_b",
                1,
                "This study evaluates diagnostic performance with AUC = $ 0.94 $and sensitivity 91%.",
                BlockRole::AbstractBody,
                norm_box(0.10, 0.09, 0.90, 0.15),
            ),
            sample_block(
                "b_h1",
                1,
                "1 Introduction",
                BlockRole::SectionHeading,
                norm_box(0.10, 0.16, 0.50, 0.19),
            ),
            sample_block(
                "b_p1",
                1,
                "Opening paragraph with citation$^{1}next and cost $10 and $20.",
                BlockRole::BodyParagraph,
                norm_box(0.10, 0.60, 0.90, 0.68),
            ),
            asset,
            inner_contained,
            inner_side,
            fig_cap,
            sample_block(
                "b_h2",
                2,
                "2 Results",
                BlockRole::SectionHeading,
                norm_box(0.10, 0.05, 0.50, 0.08),
            ),
            sample_block(
                "b_h2_1",
                2,
                "2.1 Cohort",
                BlockRole::SubsectionHeading,
                norm_box(0.10, 0.42, 0.50, 0.45),
            ),
            tbl_cap,
            tbl_asset,
            sample_block(
                "b_p2",
                2,
                "Cohort size was n = 240 patients across two centers.",
                BlockRole::BodyParagraph,
                norm_box(0.10, 0.46, 0.90, 0.52),
            ),
            sample_block(
                "b_ref_h",
                2,
                "References",
                BlockRole::ReferenceHeading,
                norm_box(0.10, 0.60, 0.50, 0.63),
            ),
            sample_block(
                "b_ref_1",
                2,
                "1. Smith J. Example Study. 2025.",
                BlockRole::ReferenceItem,
                norm_box(0.10, 0.64, 0.90, 0.68),
            ),
        ];

        let fig = ResolvedFigure {
            figure_id: "figure_001".to_string(),
            figure_number: Some(1),
            page: 1,
            legend_block_id: Some("b_cap_1".to_string()),
            asset_block_ids: vec!["b_asset_1".to_string()],
            inner_text_block_ids: vec!["b_inner_1".to_string(), "b_inner_2".to_string()],
            caption_text: "Figure 1. ROC curve with p $\\leq$0.05 threshold.".to_string(),
            // Expanded crop covers [0.05..0.80] x [0.20..0.50]
            crop_bbox: Some(norm_box(0.05, 0.20, 0.80, 0.50)),
            image_path: Some("assets/figures/figure_001.png".to_string()),
            status: "matched".to_string(),
            confidence: 0.98,
        };

        let tbl = ResolvedTable {
            table_id: "table_001".to_string(),
            table_number: Some(1),
            page: 2,
            caption_block_id: Some("b_tcap_1".to_string()),
            asset_block_ids: vec!["b_tasset_1".to_string()],
            caption_text: "Table 1. Cohort characteristics.".to_string(),
            crop_bbox: Some(norm_box(0.10, 0.16, 0.80, 0.40)),
            image_path: Some("assets/tables/table_001.png".to_string()),
            html_content: Some(
                "<table><tr><th>Metric</th><th>Value &amp; CI</th></tr><tr><td>AUC</td><td>0.94 | high</td></tr></table>"
                    .to_string(),
            ),
            status: "matched".to_string(),
            confidence: 0.95,
        };

        ResolvedDocument {
            doc_id: "doc_test_001".to_string(),
            schema_version: paperforge_ocr_ir::IR_SCHEMA_VERSION.to_string(),
            blocks,
            figures: vec![fig],
            tables: vec![tbl],
            decisions: Vec::new(),
            ledger: OwnershipLedgerSnapshot::default(),
        }
    }

    #[test]
    fn expand_figure_crop_includes_contained_and_side_adjacent_inner_text_with_clamp() {
        let doc = sample_doc_with_inner_text();
        let mut fig = doc.figures[0].clone();
        // Start from unexpanded asset-only crop bbox
        fig.crop_bbox = Some(norm_box(0.10, 0.20, 0.80, 0.50));
        let expanded = expand_figure_crop_bbox(
            &fig,
            &doc.blocks,
            CropPadding::new(0.06, 0.02, 0.02, 0.01),
            612.0,
            792.0,
        )
        .unwrap();
        // Left edge: side-adjacent x0=0.05 minus 0.06 clamped to 0.0
        assert!((expanded.x0 - 0.0).abs() < 1e-9);
        assert!((expanded.y0 - 0.18).abs() < 1e-9);
        assert!((expanded.x1 - 0.82).abs() < 1e-9);
        assert!((expanded.y1 - 0.51).abs() < 1e-9);
        assert_eq!(expanded.space, CoordinateSpace::PageNormalized);
    }

    #[test]
    fn bitmap_cache_enforces_two_page_lru_eviction() {
        let mk = |fill: u8| RenderedBitmap {
            width: 2,
            height: 2,
            stride: 8,
            bytes: vec![fill; 16],
            reverse_byte_order: true,
        };
        let mut cache = PageBitmapCache::default();
        assert_eq!(cache.capacity(), 2);
        cache.insert(0, 1.0, mk(10));
        cache.insert(1, 1.0, mk(20));
        assert_eq!(cache.len(), 2);
        // Touch page 0 so page 1 becomes least-recently-used.
        assert_eq!(cache.get(0, 1.0).unwrap().bytes[0], 10);
        cache.insert(2, 1.0, mk(30));
        assert_eq!(cache.len(), 2);
        assert!(cache.get(1, 1.0).is_none());
        assert!(cache.get(0, 1.0).is_some());
        assert!(cache.get(2, 1.0).is_some());
    }

    #[test]
    fn png_encoder_roundtrip_header_crc_and_idat_pixels() {
        // 3x2 bitmap with padded stride=12 in BGR order (reverse_byte_order = false).
        let mut bytes = vec![0_u8; 12 * 2];
        // Row 0: (R=10,G=20,B=30), (R=40,G=50,B=60), (R=70,G=80,B=90) stored as BGR
        bytes[0..9].copy_from_slice(&[30, 20, 10, 60, 50, 40, 90, 80, 70]);
        // Row 1: (R=200,G=100,B=50), (R=1,G=2,B=3), (R=255,G=0,B=128) stored as BGR
        bytes[12..21].copy_from_slice(&[50, 100, 200, 3, 2, 1, 128, 0, 255]);

        let bm = RenderedBitmap {
            width: 3,
            height: 2,
            stride: 12,
            bytes,
            reverse_byte_order: false,
        };
        let view = CropView::new(
            &bm,
            PixelRect {
                x0: 1,
                y0: 0,
                x1: 3,
                y1: 2,
            },
        )
        .unwrap();
        let png = PngEncoder::default().encode(&view).unwrap();

        assert_eq!(&png[0..8], &PNG_SIGNATURE);

        let mut pos = 8_usize;
        let mut seen_ihdr = false;
        let mut seen_iend = false;
        let mut idat_bytes = Vec::new();
        while pos < png.len() {
            let len =
                u32::from_be_bytes([png[pos], png[pos + 1], png[pos + 2], png[pos + 3]]) as usize;
            let ctype = &png[pos + 4..pos + 8];
            let data = &png[pos + 8..pos + 8 + len];
            let expected_crc = u32::from_be_bytes([
                png[pos + 8 + len],
                png[pos + 9 + len],
                png[pos + 10 + len],
                png[pos + 11 + len],
            ]);
            let actual_crc = crc32_ieee(&png[pos + 4..pos + 8 + len]);
            assert_eq!(actual_crc, expected_crc, "CRC mismatch in chunk {ctype:?}");

            if ctype == b"IHDR" {
                seen_ihdr = true;
                assert_eq!(u32::from_be_bytes([data[0], data[1], data[2], data[3]]), 2);
                assert_eq!(u32::from_be_bytes([data[4], data[5], data[6], data[7]]), 2);
                assert_eq!(data[8], 8);
                assert_eq!(data[9], 2); // RGB
            } else if ctype == b"IDAT" {
                idat_bytes.extend_from_slice(data);
            } else if ctype == b"IEND" {
                seen_iend = true;
            }
            pos += 12 + len;
        }
        assert!(seen_ihdr);
        assert!(seen_iend);

        let mut decoded = Vec::new();
        ZlibDecoder::new(&idat_bytes[..])
            .read_to_end(&mut decoded)
            .unwrap();
        assert_eq!(
            decoded,
            vec![
                0, 40, 50, 60, 70, 80, 90, // row 0 (filter=0 + 2 RGB pixels)
                0, 1, 2, 3, 255, 0, 128, // row 1 (filter=0 + 2 RGB pixels)
            ]
        );

        let ppm = PpmEncoder.encode(&view).unwrap();
        assert!(ppm.starts_with(b"P6\n2 2\n255\n"));
        assert_eq!(&ppm[11..], &[40, 50, 60, 70, 80, 90, 1, 2, 3, 255, 0, 128]);
    }

    #[test]
    fn math_and_html_table_normalization_work() {
        assert_eq!(
            normalize_superscript_citations("Value$^{1}next and $^{ 2 }$."),
            "Value$^{1}$ next and $^{2}$."
        );
        let m =
            normalize_ocr_math_text("Display $$ x + 1 $$, inline $ 0.94 $and cost $10 and $20.");
        assert!(m.contains("$$x + 1$$"), "got: {m}");
        assert!(m.contains("$0.94$ and"), "got: {m}");
        assert!(m.contains("$10 and $20"), "got: {m}");

        let gfm = html_table_to_gfm(
            "<table><tr><th>Name</th><th>Score &amp; Rank</th></tr><tr><td>A</td><td>1 | 2</td></tr></table>",
        );
        assert_eq!(
            gfm,
            vec![
                "| Name | Score & Rank |",
                "| --- | --- |",
                "| A | 1 \\| 2 |",
            ]
        );
    }

    #[test]
    fn markdown_renders_figures_without_inner_text_leakage_and_builds_projections() {
        let doc = sample_doc_with_inner_text();
        let out = render_fulltext_markdown(&doc, &RenderOptions::default());

        assert!(out
            .markdown
            .contains("![Figure 1](assets/figures/figure_001.png)"));
        assert!(out.markdown.contains("ROC curve"));
        assert!(out.markdown.contains("| Metric | Value & CI |"));
        assert!(out.markdown.contains("0.94 \\| high"));
        // Core PaperForge invariant: figure_inner_text MUST NEVER appear in markdown body!
        assert!(!out.markdown.contains("Axis_Sensitivity_Label_Unique"));
        assert!(!out.markdown.contains("SidePanel_Nomogram_Tick"));
        assert!(out
            .emitted_block_events
            .iter()
            .all(|e| e.role != "figure_inner_text"));

        let rmap = build_render_map(&out);
        assert_eq!(rmap["figures"].as_array().unwrap().len(), 1);
        assert_eq!(rmap["tables"].as_array().unwrap().len(), 1);

        let stree = build_structure_tree(&doc, &out);
        let roots = stree["nodes"].as_array().unwrap();
        assert_eq!(roots.len(), 3); // 1 Introduction, 2 Results, References
        assert_eq!(roots[1]["children"].as_array().unwrap().len(), 1); // 2.1 Cohort

        let ridx = build_role_index(&doc);
        assert_eq!(ridx["captions"].as_array().unwrap().len(), 1);
        assert_eq!(ridx["tables"].as_array().unwrap().len(), 1);
        assert_eq!(ridx["references"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn consistency_auditor_catches_inner_text_leak_orphan_and_unexpanded_crop() {
        let mut doc = sample_doc_with_inner_text();
        let out = render_fulltext_markdown(&doc, &RenderOptions::default());
        let ok = audit_bundle_consistency(&doc, &out, None);
        assert!(ok.passed, "expected clean audit, got {:?}", ok.errors);

        // Shrink crop_bbox so it no longer encloses side-adjacent inner_text b_inner_2.
        doc.figures[0].crop_bbox = Some(norm_box(0.10, 0.20, 0.80, 0.50));
        // Add an orphan owner block.
        let mut orphan = sample_block(
            "b_orphan",
            1,
            "Orphan",
            BlockRole::BodyParagraph,
            norm_box(0.20, 0.70, 0.50, 0.75),
        );
        orphan.owner_id = Some("figure_999".to_string());
        doc.blocks.push(orphan);

        let bad = audit_bundle_consistency(&doc, &out, None);
        assert!(!bad.passed);
        assert!(bad
            .errors
            .iter()
            .any(|e| e.contains("unexpanded_inner_text_crop")));
        assert!(bad.errors.iter().any(|e| e.contains("orphan_owner_ref")));
    }

    #[test]
    fn write_document_bundle_emits_atomic_files_and_byte_exact_result_hash() {
        let dir = make_temp_dir("bundle");
        let doc = sample_doc_with_inner_text();
        let res = write_document_bundle(&dir, &doc, &BundleWriteOptions::default()).unwrap();

        assert!(res.consistency.passed);
        assert!(dir.join("exports/fulltext.md").is_file());
        assert!(dir.join("fulltext.md").is_file());
        assert_eq!(
            fs::read_to_string(dir.join("exports/fulltext.md")).unwrap(),
            fs::read_to_string(dir.join("fulltext.md")).unwrap()
        );
        assert!(dir.join("quality/health.json").is_file());
        assert!(dir.join("quality/readiness.json").is_file());
        assert!(dir.join("quality/consistency.json").is_file());
        assert!(dir.join("derived/resolved_document.json").is_file());
        assert!(dir.join("bundle.manifest.json").is_file());
        assert!(dir.join("meta.json").is_file());
        assert!(dir.join("result-hash.txt").is_file());

        let tbl_inv: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(dir.join("derived/table_inventory.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            tbl_inv["tables"][0]["image_path"].as_str(),
            Some("assets/tables/table_001.png")
        );

        let meta: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
        assert_eq!(meta["status"].as_str(), Some("done"));
        assert_eq!(meta["ocr_status"].as_str(), Some("done"));
        assert_eq!(meta["engine"].as_str(), Some("paperforge-ocr-rs"));
        assert_eq!(meta["result_hash"].as_str(), Some(res.result_hash.as_str()));
        assert_eq!(meta["block_count"].as_u64(), Some(doc.blocks.len() as u64));
        assert_eq!(
            meta["figure_count"].as_u64(),
            Some(doc.figures.len() as u64)
        );
        assert_eq!(meta["table_count"].as_u64(), Some(doc.tables.len() as u64));
        assert_eq!(meta["raw_version"]["pdf_fingerprint"].as_str(), Some(""));

        for rel in RESULT_HASH_ARTIFACTS {
            assert!(dir.join(rel).is_file(), "missing hash artifact {rel}");
        }

        let disk_hash = fs::read_to_string(dir.join("result-hash.txt")).unwrap();
        let recomputed = compute_result_hash(&dir).unwrap().unwrap();
        assert_eq!(disk_hash.trim(), recomputed);
        assert_eq!(res.result_hash, recomputed);

        // Short sample doc (<2000 chars) should trigger hard-red `fulltext_too_short`.
        assert_eq!(res.readiness.status, ReadinessStatus::Red);
        assert!(res
            .readiness
            .hard_red_triggers
            .contains(&"fulltext_too_short".to_string()));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn write_document_bundle_propagates_pdf_fingerprint_and_table_image_path() {
        let dir = make_temp_dir("compat");
        let doc = sample_doc_with_inner_text();
        let opts = BundleWriteOptions {
            pdf_fingerprint: Some("sha256:0123456789abcdef".to_string()),
            provider_name: "native_pdf".to_string(),
            page_count: 5,
            ..BundleWriteOptions::default()
        };
        let res = write_document_bundle(&dir, &doc, &opts).unwrap();
        let meta: serde_json::Value =
            serde_json::from_str(&fs::read_to_string(dir.join("meta.json")).unwrap()).unwrap();
        assert_eq!(
            meta["pdf_fingerprint"].as_str(),
            Some("sha256:0123456789abcdef")
        );
        assert_eq!(
            meta["raw_version"]["pdf_fingerprint"].as_str(),
            Some("sha256:0123456789abcdef")
        );
        assert_eq!(meta["provider"].as_str(), Some("native_pdf"));
        assert_eq!(meta["page_count"].as_u64(), Some(5));
        assert_eq!(meta["result_hash"].as_str(), Some(res.result_hash.as_str()));

        let tbl_inv: serde_json::Value = serde_json::from_str(
            &fs::read_to_string(dir.join("derived/table_inventory.json")).unwrap(),
        )
        .unwrap();
        assert_eq!(
            tbl_inv["tables"][0]["image_path"].as_str(),
            Some("assets/tables/table_001.png")
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
