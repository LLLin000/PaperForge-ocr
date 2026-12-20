//! Fast deterministic layout ordering (`xy_cut_plus`), 4-state macro-zone Viterbi decoding,
//! DFA-safe structural cues, and shadow-parity diff helpers.

pub mod macro_zones;
pub mod structural_cues;
pub mod xy_cut_plus;

pub use macro_zones::{
    decode_macro_zones, detect_cover_page_one, MACRO_INIT_BIAS, MACRO_TRANSITION_LOGP, MACRO_ZONES,
};
pub use xy_cut_plus::{is_layout_chrome_block, xy_cut_plus_order_ids, xy_cut_plus_order_indices};

use serde::{Deserialize, Serialize};

fn default_page() -> i32 {
    1
}

/// Minimal block view accepted by both `xy_cut_plus` and `decode_macro_zones`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutBlock {
    #[serde(default)]
    pub block_id: String,
    #[serde(default = "default_page")]
    pub page: i32,
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub role_candidate: Option<String>,
    #[serde(default)]
    pub raw_label: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub marker_type: Option<String>,
}

/// Shadow-mode parity summary comparing Python reference outputs with Rust outputs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ShadowDiffReport {
    pub block_seq_exact: bool,
    pub zone_agreement: f64,
    pub block_count: usize,
    pub latency_us: u128,
}

/// Compute exact reading-order equality and macro-zone agreement rate.
pub fn compute_shadow_diff(
    ref_order: &[String],
    rust_order: &[String],
    ref_zones: &[String],
    rust_zones: &[&str],
    latency_us: u128,
) -> ShadowDiffReport {
    let block_seq_exact = ref_order == rust_order;
    let total = ref_zones.len().max(rust_zones.len());
    let zone_agreement = if total == 0 {
        1.0
    } else {
        let matches = ref_zones
            .iter()
            .zip(rust_zones.iter())
            .filter(|(a, b)| a.as_str() == **b)
            .count();
        matches as f64 / total as f64
    };
    ShadowDiffReport {
        block_seq_exact,
        zone_agreement,
        block_count: ref_order.len(),
        latency_us,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    fn blk(id: &str, bbox: [f64; 4], role: &str) -> LayoutBlock {
        LayoutBlock {
            block_id: id.into(),
            page: 1,
            bbox: Some(bbox),
            role: role.into(),
            role_candidate: None,
            raw_label: String::new(),
            text: String::new(),
            marker_type: None,
        }
    }

    #[test]
    fn xy_cut_plus_orders_spanning_heading_and_two_columns() {
        let blocks = vec![
            blk("r1", [0.55, 0.25, 0.92, 0.45], "body_paragraph"),
            blk("l2", [0.08, 0.50, 0.45, 0.70], "body_paragraph"),
            blk("title", [0.10, 0.08, 0.90, 0.16], "section_heading"),
            blk("l1", [0.08, 0.25, 0.45, 0.45], "body_paragraph"),
            blk("r2", [0.55, 0.50, 0.92, 0.70], "body_paragraph"),
            blk("hdr", [0.08, 0.01, 0.92, 0.04], "page_header"),
            blk("ftr", [0.08, 0.95, 0.92, 0.98], "page_footer"),
        ];
        let ordered = xy_cut_plus_order_ids(&blocks, 1.0, 1.0, &[]);
        assert_eq!(ordered, vec!["hdr", "title", "l1", "l2", "r1", "r2", "ftr"]);
    }

    #[test]
    fn macro_zones_viterbi_decodes_standard_paper_flow() {
        let blocks = vec![
            LayoutBlock {
                block_id: "b1".into(),
                page: 1,
                bbox: None,
                role: "paper_title".into(),
                role_candidate: None,
                raw_label: "doc_title".into(),
                text: "A Study".into(),
                marker_type: None,
            },
            LayoutBlock {
                block_id: "b2".into(),
                page: 1,
                bbox: None,
                role: "abstract_heading".into(),
                role_candidate: None,
                raw_label: "abstract".into(),
                text: "Abstract".into(),
                marker_type: None,
            },
            LayoutBlock {
                block_id: "b3".into(),
                page: 1,
                bbox: None,
                role: "section_heading".into(),
                role_candidate: None,
                raw_label: "paragraph_title".into(),
                text: "1. Introduction".into(),
                marker_type: None,
            },
            LayoutBlock {
                block_id: "b4".into(),
                page: 2,
                bbox: None,
                role: "body_paragraph".into(),
                role_candidate: None,
                raw_label: "text".into(),
                text: "Methods and results body text.".into(),
                marker_type: None,
            },
            LayoutBlock {
                block_id: "b5".into(),
                page: 3,
                bbox: None,
                role: "reference_heading".into(),
                role_candidate: None,
                raw_label: "paragraph_title".into(),
                text: "References".into(),
                marker_type: None,
            },
            LayoutBlock {
                block_id: "b6".into(),
                page: 3,
                bbox: None,
                role: "reference_item".into(),
                role_candidate: None,
                raw_label: "reference".into(),
                text: "[1] Smith et al., 2024.".into(),
                marker_type: None,
            },
        ];
        let zones = decode_macro_zones(&blocks, &BTreeSet::new(), Some(3), None);
        assert_eq!(
            zones,
            vec![
                "FRONTMATTER",
                "ABSTRACT",
                "BODY",
                "BODY",
                "REFERENCES",
                "REFERENCES"
            ]
        );
    }

    #[test]
    fn structural_cues_handle_captions_body_verbs_and_romans() {
        assert!(structural_cues::is_formal_figure_caption(
            "Figure 3A: Overview."
        ));
        assert!(structural_cues::is_formal_figure_caption(
            "Fig. II. Architecture"
        ));
        assert!(structural_cues::is_formal_figure_caption("图 1 流程示意图"));
        assert!(!structural_cues::is_formal_figure_caption(
            "Figure 3 shows the overall pipeline."
        ));
        assert!(structural_cues::has_figure_prefix(
            "Figure 3 shows the overall pipeline."
        ));
        assert!(structural_cues::has_formal_table_caption(
            "Table IV: Summary"
        ));
        assert!(!structural_cues::has_formal_table_caption(
            "Table 1 presents baseline characteristics."
        ));
        assert_eq!(structural_cues::roman_to_int("IV"), Some(4));
        assert_eq!(structural_cues::roman_to_int("XII"), Some(12));
        assert_eq!(structural_cues::roman_to_int("bad"), None);
    }

    #[test]
    fn shadow_diff_report_calculates_exact_agreement() {
        let rep = compute_shadow_diff(
            &["a".into(), "b".into()],
            &["a".into(), "b".into()],
            &["FRONTMATTER".into(), "BODY".into()],
            &["FRONTMATTER", "REFERENCES"],
            42,
        );
        assert!(rep.block_seq_exact);
        assert!((rep.zone_agreement - 0.5).abs() < 1e-12);
        assert_eq!(rep.latency_us, 42);
    }
}
