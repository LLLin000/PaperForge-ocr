//! Layer 1 Semantics crate for PaperForge-ocr:
//! - `seed_roles`: deterministic provider-label prior -> canonical seed roles
//! - `gates`: non-destructive structural gate (`ACCEPT`/`HOLD`/`MISSING`) + chrome/watermark suppression
//! - `normalize`: V3 `pre_match_normalize` / `post_match_normalize` + reference-island exit
//! - `features`: exact 51-dim `seam1_role` & 65-dim `seam1_meta_callout` feature extractors

pub mod features;
pub mod gates;
pub mod normalize;
pub mod seed_roles;

pub use features::{
    build_mc_stack_inputs, extract_meta_callout_features, extract_seam1_block_features,
    is_author_list_cue, resolve_structured_meta_role, META_CALLOUT_CLASSES, META_CALLOUT_FEAT_DIM,
    SEAM1_BLOCK_FEAT_DIM,
};
pub use gates::{
    apply_chrome_suppression, build_document_abstract_span, detect_chrome_and_watermark_keys,
    evaluate_structural_gate, AbstractSpanContext, AbstractSpanResult, ChromeSuppressionKeys,
    StructuralGateReport,
};
pub use normalize::{
    build_blueprint_summary, extract_block_style, post_match_normalize, pre_match_normalize,
    settle_tail_and_reference_exit, sync_render_index_defaults, BlockStyle, BlueprintSummary,
    ClusterKey, DocumentStructure, FigureClaimRef, TableClaimRef,
};
pub use seed_roles::{
    annotate_cover_page_drop, assign_seed_role, assign_seed_roles, has_figure_prefix,
    has_nonpreproof_cover_page_one, has_preproof_cover_page_one, has_table_prefix,
    is_candidate_role, is_cjk_char, is_non_index_role, is_non_render_role, is_preproof_marker,
    merge_adjacent_headings, norm_box, RoleAssignment, SemanticBlock, SpanMeta, SpanSignature,
    CANDIDATE_ROLES, NON_INDEX_ROLES, NON_RENDER_ROLES,
};

#[cfg(test)]
mod tests {
    use super::*;

    fn blk(id: &str, page: i32, bbox: [f64; 4], raw_label: &str, text: &str) -> SemanticBlock {
        SemanticBlock {
            block_id: id.to_string(),
            page,
            bbox: Some(bbox),
            page_width: 1.0,
            page_height: 1.0,
            raw_label: raw_label.to_string(),
            text: text.to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn seed_roles_map_provider_labels_and_guards() {
        let img = blk("i1", 1, [0.1, 0.2, 0.9, 0.5], "image", "");
        let cap = blk(
            "c1",
            1,
            [0.1, 0.52, 0.9, 0.58],
            "text",
            "Figure 1. Architecture overview.",
        );
        let inline_fig = blk(
            "b1",
            1,
            [0.1, 0.62, 0.9, 0.70],
            "text",
            "Figure 1 shows the overall pipeline across three stages.",
        );
        let tbl_cap = blk(
            "t1",
            1,
            [0.1, 0.72, 0.9, 0.76],
            "text",
            "Table II: Baseline demographics.",
        );
        let hdr = blk(
            "h1",
            1,
            [0.1, 0.02, 0.9, 0.05],
            "header",
            "Journal Name 2026",
        );
        let panel = blk("p1", 1, [0.12, 0.22, 0.16, 0.25], "text", "(A)");
        let form = blk(
            "f1",
            1,
            [0.2, 0.8, 0.8, 0.85],
            "display_formula",
            "E = mc^2",
        );
        let ref_h = blk(
            "rh",
            3,
            [0.1, 0.1, 0.4, 0.14],
            "paragraph_title",
            "References",
        );
        let page = vec![img, cap, inline_fig, tbl_cap, hdr, panel, form, ref_h];

        let out = assign_seed_roles(&page);
        let role_of = |id: &str| {
            out.iter()
                .find(|b| b.block_id == id)
                .map(|b| b.seed_role.as_str())
                .unwrap_or("")
        };
        assert_eq!(role_of("i1"), "media_asset");
        assert_eq!(role_of("c1"), "figure_caption");
        assert_eq!(role_of("b1"), "body_paragraph");
        assert_eq!(role_of("t1"), "table_caption");
        assert_eq!(role_of("h1"), "noise");
        assert_eq!(role_of("p1"), "figure_inner_text");
        assert_eq!(role_of("f1"), "display_formula");
        assert_eq!(role_of("rh"), "reference_heading");
    }

    #[test]
    fn seed_roles_long_footer_prose_guard_and_candidate_role() {
        let long_prose = "This clinical investigation evaluated longitudinal outcomes across twelve participating hospitals using a prospectively registered cohort protocol with blinded radiographic adjudication.";
        let footer_prose = blk("fp", 2, [0.1, 0.88, 0.9, 0.95], "footer", long_prose);
        let unattached_fig = blk(
            "fc",
            2,
            [0.1, 0.3, 0.9, 0.36],
            "text",
            "Figure 2. Survival curves across cohorts.",
        );
        let out = assign_seed_roles(&[footer_prose, unattached_fig]);
        assert_eq!(out[0].seed_role, "body_paragraph");
        assert_eq!(out[1].seed_role, "figure_caption_candidate");
        assert!(!out[1].render_default);
    }

    #[test]
    fn chrome_suppression_preserves_section_headings() {
        let mut blocks = vec![
            blk(
                "h1",
                1,
                [0.1, 0.02, 0.9, 0.05],
                "header",
                "Nature Medicine 2026",
            ),
            blk(
                "s1",
                1,
                [0.1, 0.10, 0.5, 0.13],
                "paragraph_title",
                "Introduction",
            ),
            blk(
                "h2",
                2,
                [0.1, 0.02, 0.9, 0.05],
                "header",
                "Nature Medicine 2026",
            ),
            blk(
                "s2",
                2,
                [0.1, 0.10, 0.5, 0.13],
                "paragraph_title",
                "Methods",
            ),
            blk(
                "h3",
                3,
                [0.1, 0.02, 0.9, 0.05],
                "header",
                "Nature Medicine 2026",
            ),
            blk(
                "s3",
                3,
                [0.1, 0.10, 0.5, 0.13],
                "paragraph_title",
                "Results",
            ),
        ];
        // Also simulate a repeating top heading name to ensure headings are never swallowed.
        for b in &mut blocks {
            if b.block_id.starts_with('s') {
                b.seed_role = "section_heading".to_string();
                b.role = "section_heading".to_string();
            }
        }
        let mut wm = blk(
            "w1",
            2,
            [0.01, 0.25, 0.04, 0.75],
            "aside_text",
            "Downloaded from journal.org by guest on December 20, 2026",
        );
        wm.span_metadata.push(SpanMeta {
            text: "Downloaded".to_string(),
            size: Some(8.0),
            direction: Some([0.0, -1.0]),
            ..Default::default()
        });
        blocks.push(wm);

        let keys = detect_chrome_and_watermark_keys(&blocks);
        assert!(keys.repeating_chrome_keys.contains(&(1, "h1".to_string())));
        assert!(keys.repeating_chrome_keys.contains(&(2, "h2".to_string())));
        assert!(keys.repeating_chrome_keys.contains(&(3, "h3".to_string())));
        assert!(keys.watermark_keys.contains(&(2, "w1".to_string())));
        assert!(!keys.repeating_chrome_keys.contains(&(1, "s1".to_string())));

        apply_chrome_suppression(&mut blocks, &keys);
        assert_eq!(blocks[0].role, "page_header");
        assert!(!blocks[0].render_default);
        assert_eq!(blocks[1].role, "section_heading");
        assert!(blocks[1].render_default);
        let wm_out = blocks.iter().find(|b| b.block_id == "w1").unwrap();
        assert_eq!(wm_out.role, "watermark");
        assert!(!wm_out.render_default);
    }

    #[test]
    fn v3_pre_and_post_match_preserve_seed_and_reassert_claims() {
        let mut b_fig = blk(
            "fc1",
            1,
            [0.1, 0.4, 0.9, 0.45],
            "text",
            "Figure 1. Cohort flow diagram.",
        );
        b_fig.seed_role = "figure_caption_candidate".to_string();
        b_fig.role = "figure_caption_candidate".to_string();

        let mut b_asset = blk("a1", 1, [0.1, 0.15, 0.9, 0.38], "image", "");
        b_asset.seed_role = "media_asset".to_string();
        b_asset.role = "media_asset".to_string();

        let mut b_tbl_mis = blk(
            "tc1",
            1,
            [0.1, 0.6, 0.9, 0.64],
            "text",
            "Table 1. Patient characteristics.",
        );
        b_tbl_mis.seed_role = "figure_caption_candidate".to_string();
        b_tbl_mis.role = "figure_caption_candidate".to_string();

        let (pre, ds) = pre_match_normalize(&[b_asset, b_fig, b_tbl_mis], None);
        // V3 invariant: `role` stays at `seed_role` before matching while `role_candidate` updates.
        assert_eq!(pre[2].role, "figure_caption_candidate");
        assert_eq!(pre[2].seed_role, "figure_caption_candidate");
        assert_eq!(pre[2].role_candidate.as_deref(), Some("table_caption"));

        let fig_claims = vec![FigureClaimRef {
            page: 1,
            legend_page: Some(1),
            legend_block_id: Some("fc1".to_string()),
            asset_pages: vec![1],
            asset_block_ids: vec!["a1".to_string()],
            matched_assets: vec![(1, "a1".to_string())],
        }];
        let (post, _ds2) = post_match_normalize(&pre, &fig_claims, &[], Some(ds));
        assert_eq!(post[0].role, "figure_asset");
        assert_eq!(post[1].role, "figure_caption");
        assert!(post[1].render_default);
        assert_eq!(post[2].role, "table_caption");
        assert!(post[2].render_default);
    }

    #[test]
    fn post_match_exits_reference_island_cleanly_without_backmatter_zone() {
        let raw = vec![
            blk("t1", 1, [0.1, 0.08, 0.9, 0.14], "doc_title", "A Comprehensive Validation Study"),
            blk("ab", 1, [0.1, 0.18, 0.9, 0.21], "paragraph_title", "Abstract"),
            blk("ap", 1, [0.1, 0.22, 0.9, 0.35], "abstract", "Background: We validate the pipeline on 500 papers."),
            blk("in", 1, [0.1, 0.40, 0.5, 0.43], "paragraph_title", "1. Introduction"),
            blk("bp", 2, [0.1, 0.10, 0.9, 0.40], "text", "Long narrative body paragraph describing methodology and primary results across multi-center cohorts."),
            blk("rh", 3, [0.1, 0.10, 0.4, 0.13], "paragraph_title", "References"),
            blk("r1", 3, [0.1, 0.15, 0.9, 0.22], "reference", "[1] Smith J, et al. (2024) Journal 12:1-10."),
            blk("ak", 4, [0.1, 0.10, 0.5, 0.13], "paragraph_title", "Acknowledgments"),
            blk("ap2", 4, [0.1, 0.15, 0.9, 0.25], "text", "We thank the imaging core facility for technical support."),
            blk("ax", 4, [0.1, 0.30, 0.5, 0.33], "paragraph_title", "Appendix A"),
            blk("axp", 4, [0.1, 0.35, 0.9, 0.48], "text", "Additional sensitivity analysis results are summarized here."),
        ];
        let seeded = assign_seed_roles(&raw);
        let (pre, ds) = pre_match_normalize(&seeded, None);
        let (post, ds2) = post_match_normalize(&pre, &[], &[], Some(ds));

        let zone_of = |id: &str| {
            post.iter()
                .find(|b| b.block_id == id)
                .map(|b| b.zone.as_str())
                .unwrap_or("")
        };
        assert_eq!(zone_of("t1"), "FRONTMATTER");
        assert_eq!(zone_of("ab"), "ABSTRACT");
        assert_eq!(zone_of("in"), "BODY");
        assert_eq!(zone_of("rh"), "REFERENCES");
        assert_eq!(zone_of("r1"), "REFERENCES");
        assert_eq!(zone_of("ak"), "BODY");
        assert_eq!(zone_of("ap2"), "BODY");
        assert_eq!(zone_of("ax"), "BODY");
        assert_eq!(zone_of("axp"), "BODY");
        assert!(post.iter().all(|b| b.zone != "BACKMATTER"));
        assert_eq!(ds2.abstract_span.unwrap().status, "ACCEPT");
        assert_eq!(ds2.gate.unwrap().status, "ACCEPT");
    }

    #[test]
    fn feature_extractors_produce_exact_dimensions_and_values() {
        let mut blocks = vec![
            blk(
                "h",
                1,
                [0.1, 0.08, 0.9, 0.12],
                "paragraph_title",
                "1. Introduction",
            ),
            blk(
                "b1",
                1,
                [0.1, 0.15, 0.9, 0.30],
                "text",
                "Smith et al. (2024) demonstrated significant accuracy gains.",
            ),
            blk(
                "kw",
                1,
                [0.1, 0.35, 0.9, 0.40],
                "text",
                "Keywords: radiology, deep learning, OCR",
            ),
            blk(
                "co",
                1,
                [0.1, 0.44, 0.45, 0.55],
                "text",
                "• Point one\n• Point two",
            ),
        ];
        blocks[0].span_metadata.push(SpanMeta {
            text: "1. Introduction".to_string(),
            size: Some(14.0),
            font: "Times-Bold".to_string(),
            is_bold: true,
            ..Default::default()
        });
        blocks[1].span_metadata.push(SpanMeta {
            text: "Smith et al.".to_string(),
            size: Some(10.0),
            font: "Times-Roman".to_string(),
            ..Default::default()
        });
        blocks[3].in_visual_container = true;

        let seeded = assign_seed_roles(&blocks);
        let f51 = extract_seam1_block_features(&seeded, None, None);
        assert_eq!(f51.len(), 4);
        assert_eq!(f51[0].len(), SEAM1_BLOCK_FEAT_DIM);
        assert_eq!(f51[0][2], 1.0); // raw_label == paragraph_title
        assert_eq!(f51[0][40], 1.0); // re_num_head match
        assert_eq!(f51[1][1], 1.0); // raw_label == text
        assert!(f51[1][43] >= 1.0); // bib citation cue

        let f65 = extract_meta_callout_features(&seeded, None, None);
        assert_eq!(f65.len(), 4);
        assert_eq!(f65[0].len(), META_CALLOUT_FEAT_DIM);
        assert_eq!(f65[2][38], 1.0); // keywords regex cue
        assert_eq!(f65[3][17], 1.0); // in_visual_container
        assert_eq!(f65[3][40], 1.0); // callout kv cue
        assert_eq!(f65[3][44], 1.0); // bullet start

        assert_eq!(resolve_structured_meta_role(&seeded[2].text), "keywords");
        let (seq_ids, cont_ids) = build_mc_stack_inputs("doc1", &seeded);
        assert_eq!(seq_ids.len(), 4);
        assert_eq!(cont_ids[3], "doc1:p1:vc");
    }
}
