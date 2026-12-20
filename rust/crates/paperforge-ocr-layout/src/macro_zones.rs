//! Exact Rust port of 4-state Viterbi `decode_macro_zones` and `detect_cover_page_one`
//! from `paperforge_ocr.evidence.blueprint`.

use std::collections::BTreeSet;

use crate::structural_cues::{
    re_abstract_cue, re_cover_p1_marker, re_intro_anchor, re_post_ref_section_head, re_ref_head,
    re_top_level_anchor,
};
use crate::LayoutBlock;

/// Canonical 4-state Viterbi zone labels.
pub const MACRO_ZONES: [&str; 4] = ["FRONTMATTER", "ABSTRACT", "BODY", "REFERENCES"];

/// Exact 16-entry transition log-probability matrix matching Python `_MACRO_TRANSITION_LOGP`.
/// Rows = previous state (`p`), columns = current state (`s`).
pub const MACRO_TRANSITION_LOGP: [[f64; 4]; 4] = [
    // From FRONTMATTER -> [FM, ABS, BODY, REF]
    [0.0, -0.4, -0.8, -6.0],
    // From ABSTRACT -> [FM, ABS, BODY, REF]
    [-3.5, 0.0, -0.3, -5.5],
    // From BODY -> [FM, ABS, BODY, REF]
    [-7.0, -5.5, 0.0, -0.6],
    // From REFERENCES -> [FM, ABS, BODY, REF]
    [-8.0, -8.0, -1.2, 0.0],
];

/// Exact initial state bias matching Python `init_bias = [0.6, 0.0, -0.3, -4.0]`.
pub const MACRO_INIT_BIAS: [f64; 4] = [0.6, 0.0, -0.3, -4.0];

/// Detect whether page 1 is a journal cover/pre-proof sheet without body sections.
pub fn detect_cover_page_one(blocks: &[LayoutBlock]) -> bool {
    let mut has_marker = false;
    for b in blocks {
        if b.page != 1 {
            continue;
        }
        if matches!(
            b.role.as_str(),
            "abstract_heading" | "abstract_body" | "section_heading"
        ) {
            return false;
        }
        let is_preproof_sig = b.marker_type.as_deref() == Some("preproof_marker");
        if is_preproof_sig || re_cover_p1_marker().is_match(&b.text) {
            has_marker = true;
        }
    }
    has_marker
}

#[inline]
fn emission(
    b: &LayoutBlock,
    idx: usize,
    n_blocks: usize,
    cover_p1: bool,
    chrome_keys: &BTreeSet<(i32, String)>,
    ref_start_page: Option<i32>,
) -> [f64; 4] {
    let pg = b.page;
    let eff_pg = if cover_p1 { (pg - 1).max(1) } else { pg };
    let role = b.role.as_str();
    let rc = b
        .role_candidate
        .as_deref()
        .filter(|s| !s.is_empty())
        .unwrap_or(role);
    let rl = b.raw_label.to_ascii_lowercase();
    let txt = b.text.trim();
    let txt_chars = txt.chars().count();

    let mut e = [0.0_f64; 4];
    if chrome_keys.contains(&(pg, b.block_id.clone()))
        || matches!(role, "noise" | "page_header" | "page_footer")
    {
        return e;
    }

    if rl == "doc_title"
        || matches!(
            role,
            "paper_title" | "authors" | "affiliation" | "frontmatter_noise"
        )
    {
        e[0] += 3.5;
    }

    if rl == "abstract"
        || matches!(role, "abstract_heading" | "abstract_body")
        || matches!(rc, "abstract_heading" | "abstract_body")
    {
        e[1] += if eff_pg <= 2 { 4.0 } else { 0.5 };
    }

    if re_abstract_cue().is_match(txt) && txt_chars <= 40 && eff_pg <= 2 {
        e[1] += 3.5;
    }

    let is_ref_head = re_ref_head().is_match(txt);
    if re_intro_anchor().is_match(txt) {
        e[2] += 4.5;
    }

    let is_body_heading = matches!(
        role,
        "section_heading"
            | "subsection_heading"
            | "sub_subsection_heading"
            | "backmatter_heading"
            | "backmatter_boundary_heading"
    ) && !is_ref_head;
    let is_anchor_heading = matches!(role, "body_paragraph" | "unknown_structural")
        && !is_ref_head
        && txt_chars <= 80
        && !txt.ends_with('.')
        && (re_top_level_anchor().is_match(txt) || re_post_ref_section_head().is_match(txt));
    if is_body_heading || is_anchor_heading {
        e[2] += 2.2;
    } else if matches!(role, "body_paragraph" | "backmatter_body") && rl != "reference_content" {
        e[2] += 1.2;
    }

    if matches!(role, "reference_heading" | "reference_item")
        || matches!(rl.as_str(), "reference" | "reference_content")
    {
        e[3] += 4.5;
    }
    if is_ref_head {
        e[3] += 5.0;
    }

    if pg == 1 && idx < n_blocks.min(12) {
        e[0] += 0.8;
        e[3] -= 3.0;
    } else if eff_pg >= 3 {
        e[0] -= 3.0;
        e[1] -= 2.0;
    }

    if let Some(rsp) = ref_start_page {
        if pg < rsp {
            e[3] -= 2.0;
        } else if pg > rsp {
            e[2] -= 0.4;
        }
    }

    e
}

/// 1D Viterbi decoder over 4 academic paper macro zones using stack `[f64; 4]` DP.
///
/// Returns one zone string per input block (preserving input order).
pub fn decode_macro_zones(
    blocks: &[LayoutBlock],
    chrome_keys: &BTreeSet<(i32, String)>,
    ref_start_page: Option<i32>,
    has_cover_p1: Option<bool>,
) -> Vec<&'static str> {
    let n_blocks = blocks.len();
    if n_blocks == 0 {
        return Vec::new();
    }

    let cover_p1 = has_cover_p1.unwrap_or_else(|| detect_cover_page_one(blocks));
    let mut back: Vec<[u8; 4]> = vec![[0; 4]; n_blocks];

    let em0 = emission(
        &blocks[0],
        0,
        n_blocks,
        cover_p1,
        chrome_keys,
        ref_start_page,
    );
    let mut prev_dp = [
        em0[0] + MACRO_INIT_BIAS[0],
        em0[1] + MACRO_INIT_BIAS[1],
        em0[2] + MACRO_INIT_BIAS[2],
        em0[3] + MACRO_INIT_BIAS[3],
    ];

    for t in 1..n_blocks {
        let em = emission(
            &blocks[t],
            t,
            n_blocks,
            cover_p1,
            chrome_keys,
            ref_start_page,
        );
        let mut cur_dp = [-1e9_f64; 4];
        for s in 0..4 {
            let mut best_v = -1e18_f64;
            let mut best_p = 0_u8;
            for p in 0..4 {
                let v = prev_dp[p] + MACRO_TRANSITION_LOGP[p][s];
                if v > best_v {
                    best_v = v;
                    best_p = p as u8;
                }
            }
            cur_dp[s] = best_v + em[s];
            back[t][s] = best_p;
        }
        prev_dp = cur_dp;
    }

    // Match Python `max(range(n_states), key=...)` first-index tie-breaking.
    let mut best_last = 0_usize;
    let mut best_score = prev_dp[0];
    for (s, &score) in prev_dp.iter().enumerate().skip(1) {
        if score > best_score {
            best_score = score;
            best_last = s;
        }
    }

    let mut states = vec![0_u8; n_blocks];
    states[n_blocks - 1] = best_last as u8;
    for t in (0..n_blocks - 1).rev() {
        states[t] = back[t + 1][states[t + 1] as usize];
    }

    states
        .into_iter()
        .map(|st| MACRO_ZONES[st as usize])
        .collect()
}
