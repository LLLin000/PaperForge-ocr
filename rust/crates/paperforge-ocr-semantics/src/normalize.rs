//! V3 candidate pre-match & post-match claim-reassertion normalization + tail settlement.
//!
//! Direct Rust port of `src/paperforge_ocr/semantics/normalize.py` with full V3 contract:
//! 1. `pre_match_normalize`: builds lightweight `BlueprintSummary`, decodes the 4 canonical
//!    macro zones (`FRONTMATTER`, `ABSTRACT`, `BODY`, `REFERENCES` — never `BACKMATTER`),
//!    populates `role_candidate` (promoting table-prefixed caption candidates), while
//!    keeping `role = seed_role` intact so figure/table matching sees candidate roles.
//! 2. `post_match_normalize`: commits final roles, enforces `_reassert_claimed_roles` so
//!    figure/table inventory ownership claims outrank Seam 1, performs **tail settlement /
//!    reference-island exit** so trailing acknowledgments/appendices/supplementary sections
//!    after `REFERENCES` return cleanly to `BODY`, and syncs `render_default`/`index_default`.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use paperforge_ocr_layout::decode_macro_zones;
use paperforge_ocr_layout::structural_cues::{
    re_backmatter_anchor, re_body_verb_after_fig, re_fig_cap, re_h1_num, re_h2_num, re_h3_num,
    re_post_ref_section_head, re_ref_head, re_tbl_cap, re_top_level_anchor,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::gates::{
    build_document_abstract_span, detect_chrome_and_watermark_keys, evaluate_structural_gate,
    AbstractSpanResult, ChromeSuppressionKeys, StructuralGateReport,
};
use crate::seed_roles::{
    assign_seed_role, has_table_prefix, infer_page_dims, is_candidate_role, is_non_index_role,
    is_non_render_role, norm_box, SemanticBlock, SpanMeta,
};

/// Single figure entry used by `post_match_normalize` to enforce ownership supremacy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct FigureClaimRef {
    pub page: i32,
    pub legend_page: Option<i32>,
    pub legend_block_id: Option<String>,
    pub asset_pages: Vec<i32>,
    pub asset_block_ids: Vec<String>,
    /// Optional explicit `(page, block_id)` pairs overriding `asset_pages`.
    pub matched_assets: Vec<(i32, String)>,
}

/// Single table entry used by `post_match_normalize` to enforce ownership supremacy.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TableClaimRef {
    pub page: i32,
    pub caption_block_id: Option<String>,
    pub has_asset: bool,
    pub asset_page: Option<i32>,
    pub asset_block_id: Option<String>,
}

/// Extracted authoritative PDF native typography for a block.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct BlockStyle {
    pub font_size: Option<f64>,
    pub font_size_bucket: Option<f64>,
    pub font_family: String,
    pub is_bold: bool,
    pub is_italic: bool,
    pub is_colored: bool,
    pub rel_override: Option<f64>,
    pub has_style: bool,
}

/// Typography cluster signature `(size_bucket_x2, family, bold, italic, colored)`.
pub type ClusterKey = (Option<i64>, String, bool, bool, bool);

/// Lightweight whole-document blueprint computed in pure Rust (<2 ms).
#[derive(Debug, Clone, Default)]
pub struct BlueprintSummary {
    pub total_pages: i32,
    pub chrome: ChromeSuppressionKeys,
    pub has_body_style: bool,
    pub body_font_size: Option<f64>,
    pub body_font_family: String,
    pub body_is_bold: bool,
    pub body_is_italic: bool,
    pub body_is_colored: bool,
    pub has_caption_style: bool,
    pub caption_font_size: Option<f64>,
    pub caption_font_family: String,
    pub caption_style_distinct: bool,
    pub ref_start_page: Option<i32>,
    pub has_cover_p1: bool,
    pub macro_zone_by_key: BTreeMap<(i32, String), String>,
    pub split_continuation_prev: BTreeMap<(i32, String), (i32, String)>,
    pub block_order_index_by_key: BTreeMap<(i32, String), usize>,
    pub first_body_anchor_index: Option<usize>,
    pub cluster_by_key: BTreeMap<(i32, String), ClusterKey>,
    pub cluster_page_spread: BTreeMap<ClusterKey, usize>,
}

impl BlueprintSummary {
    pub fn macro_zone_for(&self, block: &SemanticBlock) -> &str {
        self.macro_zone_by_key
            .get(&(block.page.max(1), block.block_id.clone()))
            .map(String::as_str)
            .unwrap_or("BODY")
    }

    pub fn is_before_first_body_section(&self, block: &SemanticBlock) -> bool {
        let key = (block.page.max(1), block.block_id.clone());
        match (
            self.block_order_index_by_key.get(&key),
            self.first_body_anchor_index,
        ) {
            (Some(&idx), Some(anchor)) => idx < anchor,
            _ => matches!(self.macro_zone_for(block), "FRONTMATTER" | "ABSTRACT"),
        }
    }

    pub fn is_backmatter_meta_region(&self, block: &SemanticBlock) -> bool {
        let pg = block.page.max(1);
        if let Some(rsp) = self.ref_start_page {
            if pg >= rsp {
                return true;
            }
        }
        self.total_pages >= 2 && pg == self.total_pages
    }

    pub fn matches_body_style(&self, block: &SemanticBlock) -> bool {
        if !self.has_body_style {
            return false;
        }
        let Some(body_fs) = self.body_font_size else {
            return false;
        };
        let st = extract_block_style(block);
        let Some(fs) = st.font_size else {
            return false;
        };
        if !st.has_style || (fs - body_fs).abs() > (body_fs * 0.05).max(0.45) {
            return false;
        }
        if !self.body_font_family.is_empty()
            && !st.font_family.is_empty()
            && st.font_family != self.body_font_family
        {
            return false;
        }
        st.is_bold == self.body_is_bold && st.is_italic == self.body_is_italic
    }

    pub fn matches_caption_style(&self, block: &SemanticBlock) -> bool {
        if !self.has_caption_style {
            return false;
        }
        let Some(cap_fs) = self.caption_font_size else {
            return false;
        };
        let st = extract_block_style(block);
        let Some(fs) = st.font_size else {
            return false;
        };
        if !st.has_style || (fs - cap_fs).abs() > (cap_fs * 0.05).max(0.45) {
            return false;
        }
        if !self.caption_font_family.is_empty()
            && !st.font_family.is_empty()
            && st.font_family != self.caption_font_family
        {
            return false;
        }
        true
    }
}

/// Lightweight document-level structure metadata carried across pipeline stages.
#[derive(Debug, Clone, Default)]
pub struct DocumentStructure {
    pub blueprint: BlueprintSummary,
    pub abstract_span: Option<AbstractSpanResult>,
    pub gate: Option<StructuralGateReport>,
}

fn re_bold_font_name() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:bold|black|heavy|demi|semi|medi|simhei|heiti|\.b$|-b$|bd$)")
            .expect("valid re_bold_font_name")
    })
}

fn re_italic_font_name() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:ital|obliq|slant|\.i$|-i$)").expect("valid re_italic_font_name")
    })
}

fn re_subset_prefix() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^[A-Z]{6}\+").expect("valid re_subset_prefix"))
}

fn strip_font_subset_prefix(font: &str) -> &str {
    let trimmed = font.trim();
    if let Some(m) = re_subset_prefix().find(trimmed) {
        &trimmed[m.end()..]
    } else {
        trimmed
    }
}

/// Extract authoritative PDF native typography matching `evidence/blueprint.py:extract_pdf_style`.
pub fn extract_block_style(block: &SemanticBlock) -> BlockStyle {
    let mut font_size: Option<f64> = None;
    let mut family = String::new();
    let mut is_bold = false;
    let mut is_italic = false;
    let mut is_colored = false;
    let mut rel_override: Option<f64> = None;

    if let Some(ref sig) = block.span_signature {
        font_size = sig
            .font_size_median
            .filter(|&v| v > 0.0)
            .or_else(|| sig.font_size.filter(|&v| v > 0.0));
        family = sig.font_family_norm.trim().to_string();
        is_bold = sig.bold;
        is_italic = sig.italic;
        is_colored = sig.is_colored;
        rel_override = sig.relative_font_size;
    }

    if !block.span_metadata.is_empty() {
        let mut sizes = Vec::new();
        let mut fam_counts: HashMap<&str, usize> = HashMap::new();
        for sp in &block.span_metadata {
            if let Some(sz) = sp.size {
                if sz > 0.0 {
                    sizes.push(sz);
                }
            }
            if !sp.font.trim().is_empty() {
                *fam_counts.entry(sp.font.trim()).or_insert(0) += 1;
            }
            if sp.is_bold {
                is_bold = true;
            }
            if sp.is_italic {
                is_italic = true;
            }
            if sp.color != 0 {
                is_colored = true;
            }
        }
        if font_size.is_none() && !sizes.is_empty() {
            sizes.sort_by(f64::total_cmp);
            font_size = Some(sizes[sizes.len() / 2]);
        }
        if family.is_empty() {
            if let Some((fam, _)) = fam_counts.into_iter().max_by_key(|&(_, c)| c) {
                family = fam.to_string();
            }
        }
    }

    let fam_norm = strip_font_subset_prefix(&family).to_lowercase();
    if !fam_norm.is_empty() {
        if re_bold_font_name().is_match(&fam_norm) {
            is_bold = true;
        }
        if re_italic_font_name().is_match(&fam_norm) {
            is_italic = true;
        }
    }

    let font_size_bucket = font_size.map(|fs| (fs * 2.0).round() / 2.0);
    let has_style = font_size.map(|fs| fs > 0.0).unwrap_or(false) || rel_override.is_some();

    BlockStyle {
        font_size,
        font_size_bucket,
        font_family: fam_norm,
        is_bold,
        is_italic,
        is_colored,
        rel_override,
        has_style,
    }
}

fn physical_span_obs(
    spans: &[SpanMeta],
    block_char_len: usize,
) -> Vec<(f64, f64, String, bool, bool, bool)> {
    let mut parsed = Vec::new();
    let mut text_lens = Vec::new();
    for sp in spans {
        let Some(sz) = sp.size else {
            continue;
        };
        if sz <= 0.0 {
            continue;
        }
        let fam_norm = strip_font_subset_prefix(&sp.font).trim().to_lowercase();
        let mut bold = sp.is_bold;
        let mut italic = sp.is_italic;
        if !fam_norm.is_empty() {
            if re_bold_font_name().is_match(&fam_norm) {
                bold = true;
            }
            if re_italic_font_name().is_match(&fam_norm) {
                italic = true;
            }
        }
        parsed.push((sz, fam_norm, bold, italic, sp.color != 0));
        text_lens.push(sp.text.chars().count());
    }
    if parsed.is_empty() {
        return Vec::new();
    }
    let any_len = text_lens.iter().any(|&l| l > 0);
    let default_w = if !any_len {
        block_char_len as f64 / parsed.len() as f64
    } else {
        1.0
    };
    parsed
        .into_iter()
        .zip(text_lens)
        .map(|((sz, fam, b, it, col), tl)| {
            let w = if tl > 0 { tl as f64 } else { default_w };
            (sz, w, fam, b, it, col)
        })
        .collect()
}

fn detect_split_continuations(
    blocks: &[SemanticBlock],
    chrome_keys: &BTreeSet<(i32, String)>,
    bp: &BlueprintSummary,
) -> BTreeMap<(i32, String), (i32, String)> {
    let mut cont_map = BTreeMap::new();
    let mut last_body: Option<(i32, String, usize)> = None;
    for (idx, b) in blocks.iter().enumerate() {
        let pg = b.page.max(1);
        let role = b.role.as_str();
        let rc = b.role_candidate.as_deref().unwrap_or(role);
        let is_float_or_chrome = |r: &str| {
            matches!(
                r,
                "noise"
                    | "page_header"
                    | "page_footer"
                    | "figure_asset"
                    | "media_asset"
                    | "figure_caption"
                    | "figure_caption_candidate"
                    | "figure_inner_text"
                    | "table_html"
                    | "table_asset"
                    | "table_caption"
                    | "table_caption_candidate"
                    | "table_note"
                    | "footnote"
                    | "display_formula"
                    | "formula_number"
            )
        };
        if chrome_keys.contains(&(pg, b.block_id.clone()))
            || is_float_or_chrome(role)
            || is_float_or_chrome(rc)
        {
            continue;
        }
        if !matches!(role, "body_paragraph" | "abstract_body")
            && !matches!(rc, "body_paragraph" | "abstract_body")
        {
            last_body = None;
            continue;
        }
        let txt = b.text.trim();
        if txt.chars().count() < 20 {
            last_body = None;
            continue;
        }
        if let Some((prev_pg, ref prev_bid, prev_idx)) = last_body {
            let prev_txt = blocks[prev_idx].text.trim();
            let prev_last = prev_txt.chars().last();
            let cur_first = txt.chars().next();
            let ends_open = prev_last
                .map(|c| {
                    !matches!(
                        c,
                        '.' | '?' | '!' | '。' | '？' | '！' | ':' | ';' | '"' | '”' | '’' | ')'
                    )
                })
                .unwrap_or(false);
            let starts_cont = cur_first
                .map(|c| {
                    c.is_lowercase()
                        || prev_last == Some('-')
                        || (c as u32 >= 0x4E00 && !re_h1_num().is_match(txt))
                })
                .unwrap_or(false);
            if (0..=1).contains(&(pg - prev_pg))
                && ends_open
                && starts_cont
                && !re_fig_cap().is_match(txt)
                && !re_tbl_cap().is_match(txt)
                && (!bp.has_body_style
                    || (bp.matches_body_style(&blocks[prev_idx]) && bp.matches_body_style(b)))
            {
                cont_map.insert((pg, b.block_id.clone()), (prev_pg, prev_bid.clone()));
            }
        }
        last_body = Some((pg, b.block_id.clone(), idx));
    }
    cont_map
}

/// Build the Layer-0 `BlueprintSummary` from `SemanticBlock`s using
/// `paperforge-ocr-layout::decode_macro_zones` (4 canonical zones, zero `BACKMATTER`).
pub fn build_blueprint_summary(blocks: &[SemanticBlock]) -> BlueprintSummary {
    if blocks.is_empty() {
        return BlueprintSummary::default();
    }

    let chrome = detect_chrome_and_watermark_keys(blocks);
    let mut by_page: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (idx, b) in blocks.iter().enumerate() {
        by_page.entry(b.page.max(1)).or_default().push(idx);
    }
    let total_pages = by_page.keys().copied().max().unwrap_or(1);
    let page_dims: BTreeMap<i32, (f64, f64)> = by_page
        .iter()
        .map(|(&pg, idxs)| {
            let refs: Vec<&SemanticBlock> = idxs.iter().map(|&i| &blocks[i]).collect();
            (pg, infer_page_dims(&refs))
        })
        .collect();

    let mut phys_bin_weight: BTreeMap<i64, f64> = BTreeMap::new();
    let mut phys_bin_sizes: BTreeMap<i64, Vec<(f64, f64)>> = BTreeMap::new();
    let mut phys_bin_fams: BTreeMap<i64, HashMap<String, f64>> = BTreeMap::new();
    let mut phys_bin_bold: BTreeMap<i64, f64> = BTreeMap::new();
    let mut phys_bin_italic: BTreeMap<i64, f64> = BTreeMap::new();
    let mut phys_bin_colored: BTreeMap<i64, f64> = BTreeMap::new();

    let mut body_sizes = Vec::new();
    let mut body_fams: HashMap<String, usize> = HashMap::new();
    let mut body_bold_cnt = 0usize;
    let mut body_italic_cnt = 0usize;
    let mut body_color_cnt = 0usize;
    let mut body_total = 0usize;
    let mut cap_sizes = Vec::new();
    let mut cap_fams: HashMap<String, usize> = HashMap::new();
    let mut ref_start_page: Option<i32> = None;

    let mut styles_cache = Vec::with_capacity(blocks.len());
    for b in blocks {
        let st = extract_block_style(b);
        let pg = b.page.max(1);
        let key = (pg, b.block_id.clone());
        let txt = b.text.trim();
        let rl = b.raw_label.to_ascii_lowercase();
        if b.role == "reference_heading"
            || (b.role == "reference_item" && pg >= (total_pages / 2).max(2))
        {
            ref_start_page = Some(ref_start_page.map_or(pg, |p| p.min(pg)));
        }

        let excluded_rl = matches!(
            rl.as_str(),
            "table"
                | "image"
                | "figure"
                | "chart"
                | "formula"
                | "display_formula"
                | "header"
                | "footer"
                | "header_image"
                | "footer_image"
                | "number"
                | "reference"
                | "reference_content"
        );
        if txt.chars().count() >= 60
            && !chrome.repeating_chrome_keys.contains(&key)
            && !chrome.watermark_keys.contains(&key)
            && !excluded_rl
        {
            let (fpw, fph) = page_dims[&pg];
            let [_, py0, _, py1] = norm_box(b, fpw, fph);
            if py0 >= 0.08 && py1 <= 0.92 {
                for (sz, wgt, fam, bld, itl, col) in
                    physical_span_obs(&b.span_metadata, txt.chars().count())
                {
                    let bucket = (sz * 2.0).round() as i64;
                    *phys_bin_weight.entry(bucket).or_insert(0.0) += wgt;
                    phys_bin_sizes.entry(bucket).or_default().push((sz, wgt));
                    if !fam.is_empty() {
                        *phys_bin_fams
                            .entry(bucket)
                            .or_default()
                            .entry(fam)
                            .or_insert(0.0) += wgt;
                    }
                    *phys_bin_bold.entry(bucket).or_insert(0.0) += if bld { wgt } else { 0.0 };
                    *phys_bin_italic.entry(bucket).or_insert(0.0) += if itl { wgt } else { 0.0 };
                    *phys_bin_colored.entry(bucket).or_insert(0.0) += if col { wgt } else { 0.0 };
                }
            }
        }

        if st.has_style {
            if b.role == "body_paragraph" && txt.chars().count() >= 60 {
                body_total += 1;
                if let Some(fs) = st.font_size {
                    body_sizes.push(fs);
                }
                if !st.font_family.is_empty() {
                    *body_fams.entry(st.font_family.clone()).or_insert(0) += 1;
                }
                if st.is_bold {
                    body_bold_cnt += 1;
                }
                if st.is_italic {
                    body_italic_cnt += 1;
                }
                if st.is_colored {
                    body_color_cnt += 1;
                }
            } else if matches!(b.role.as_str(), "figure_caption" | "table_caption")
                && (re_fig_cap().is_match(txt) || re_tbl_cap().is_match(txt))
                && !re_body_verb_after_fig().is_match(txt)
                && txt.chars().count() >= 25
            {
                if let Some(fs) = st.font_size {
                    cap_sizes.push(fs);
                }
                if !st.font_family.is_empty() {
                    *cap_fams.entry(st.font_family.clone()).or_insert(0) += 1;
                }
            }
        }
        styles_cache.push(st);
    }

    let (body_fs, body_fam, body_is_bold, body_is_italic, body_is_colored) =
        if let Some((&dom_bucket, &dom_total)) =
            phys_bin_weight.iter().max_by(|a, b| a.1.total_cmp(b.1))
        {
            let mut sizes = phys_bin_sizes.remove(&dom_bucket).unwrap_or_default();
            sizes.sort_by(|a, b| a.0.total_cmp(&b.0));
            let mut cum = 0.0;
            let mut chosen = None;
            for (sz, wgt) in sizes {
                cum += wgt;
                chosen = Some(sz);
                if cum >= dom_total / 2.0 {
                    break;
                }
            }
            let fam = phys_bin_fams
                .get(&dom_bucket)
                .and_then(|m| m.iter().max_by(|a, b| a.1.total_cmp(b.1)))
                .map(|(k, _)| k.clone())
                .unwrap_or_default();
            let bold = dom_total > 0.0
                && (*phys_bin_bold.get(&dom_bucket).unwrap_or(&0.0) / dom_total) >= 0.6;
            let italic = dom_total > 0.0
                && (*phys_bin_italic.get(&dom_bucket).unwrap_or(&0.0) / dom_total) >= 0.6;
            let colored = dom_total > 0.0
                && (*phys_bin_colored.get(&dom_bucket).unwrap_or(&0.0) / dom_total) >= 0.6;
            (chosen, fam, bold, italic, colored)
        } else {
            body_sizes.sort_by(f64::total_cmp);
            let fs = if body_sizes.is_empty() {
                None
            } else {
                Some(body_sizes[body_sizes.len() / 2])
            };
            let fam = body_fams
                .into_iter()
                .max_by_key(|&(_, c)| c)
                .map(|(k, _)| k)
                .unwrap_or_default();
            let bold = body_total > 0 && (body_bold_cnt as f64 / body_total as f64) >= 0.6;
            let italic = body_total > 0 && (body_italic_cnt as f64 / body_total as f64) >= 0.6;
            let colored = body_total > 0 && (body_color_cnt as f64 / body_total as f64) >= 0.6;
            (fs, fam, bold, italic, colored)
        };

    cap_sizes.sort_by(f64::total_cmp);
    let cap_fs = if cap_sizes.is_empty() {
        None
    } else {
        Some(cap_sizes[cap_sizes.len() / 2])
    };
    let cap_fam = cap_fams
        .into_iter()
        .max_by_key(|&(_, c)| c)
        .map(|(k, _)| k)
        .unwrap_or_default();
    let cap_distinct = match (body_fs, cap_fs) {
        (Some(bfs), Some(cfs)) => {
            (cfs - bfs).abs() >= 0.45
                || (!cap_fam.is_empty() && !body_fam.is_empty() && cap_fam != body_fam)
        }
        _ => false,
    };

    // Typography clusters & cross-page spread.
    let mut cluster_by_key = BTreeMap::new();
    let mut cluster_pages: BTreeMap<ClusterKey, BTreeSet<i32>> = BTreeMap::new();
    for (b, st) in blocks.iter().zip(styles_cache.iter()) {
        if !st.has_style {
            continue;
        }
        let key = (b.page.max(1), b.block_id.clone());
        let cid: ClusterKey = (
            st.font_size_bucket.map(|v| (v * 2.0).round() as i64),
            st.font_family.clone(),
            st.is_bold,
            st.is_italic,
            st.is_colored,
        );
        cluster_by_key.insert(key, cid.clone());
        cluster_pages.entry(cid).or_default().insert(b.page.max(1));
    }
    let cluster_page_spread: BTreeMap<ClusterKey, usize> = cluster_pages
        .into_iter()
        .map(|(k, pgs)| (k, pgs.len()))
        .collect();

    // Decode 4 canonical macro zones via paperforge-ocr-layout::decode_macro_zones.
    let layout_blocks: Vec<paperforge_ocr_layout::LayoutBlock> =
        blocks.iter().map(SemanticBlock::to_layout_block).collect();
    let has_cover_p1 = paperforge_ocr_layout::detect_cover_page_one(&layout_blocks);
    let zones = decode_macro_zones(
        &layout_blocks,
        &chrome.repeating_chrome_keys,
        ref_start_page,
        Some(has_cover_p1),
    );
    let mut macro_zone_by_key = BTreeMap::new();
    let mut block_order_index_by_key = BTreeMap::new();
    let mut first_body_anchor_index = None;
    for (idx, (b, z)) in blocks.iter().zip(zones).enumerate() {
        let key = (b.page.max(1), b.block_id.clone());
        macro_zone_by_key.insert(key.clone(), z.to_string());
        block_order_index_by_key.insert(key, idx);
        if first_body_anchor_index.is_none() && z == "BODY" {
            first_body_anchor_index = Some(idx);
        }
    }

    let mut bp = BlueprintSummary {
        total_pages,
        chrome,
        has_body_style: body_fs.is_some(),
        body_font_size: body_fs,
        body_font_family: body_fam,
        body_is_bold,
        body_is_italic,
        body_is_colored,
        has_caption_style: cap_fs.is_some(),
        caption_font_size: cap_fs,
        caption_font_family: cap_fam,
        caption_style_distinct: cap_distinct,
        ref_start_page,
        has_cover_p1,
        macro_zone_by_key,
        split_continuation_prev: BTreeMap::new(),
        block_order_index_by_key,
        first_body_anchor_index,
        cluster_by_key,
        cluster_page_spread,
    };
    bp.split_continuation_prev =
        detect_split_continuations(blocks, &bp.chrome.repeating_chrome_keys, &bp);
    bp
}

/// Synchronize `render_default` and `index_default` with final block roles.
pub fn sync_render_index_defaults(rows: &mut [SemanticBlock]) {
    for row in rows.iter_mut() {
        let role = row.role.as_str();
        if row.container_of.is_some() {
            row.render_default = false;
            row.index_default = !is_candidate_role(role);
            continue;
        }
        if row.suppressed_heading {
            row.render_default = false;
            row.index_default = false;
            continue;
        }
        if role == "figure_caption_candidate"
            && row.object_owner_id.is_none()
            && !row.object_consumed
        {
            row.render_default = true;
        } else {
            row.render_default = !is_non_render_role(role) && !is_candidate_role(role);
        }
        row.index_default = !is_non_index_role(role) && !is_candidate_role(role);
    }
}

type BlockRoleMap = BTreeMap<(i32, String), String>;

fn inventory_claimed_roles(
    rows: &[SemanticBlock],
    figures: &[FigureClaimRef],
    tables: &[TableClaimRef],
) -> (BlockRoleMap, BlockRoleMap) {
    let mut claimed: BTreeMap<(i32, String), String> = BTreeMap::new();
    let mut families: BTreeMap<(i32, String), BTreeSet<&'static str>> = BTreeMap::new();

    let mut claim = |page: i32, block_id: &str, role: &str, family: &'static str| {
        if block_id.is_empty() {
            return;
        }
        let key = (page, block_id.to_string());
        claimed.insert(key.clone(), role.to_string());
        families.entry(key).or_default().insert(family);
    };

    for fig in figures {
        let legend_page = fig.legend_page.unwrap_or(fig.page);
        if let Some(ref lid) = fig.legend_block_id {
            claim(legend_page, lid, "figure_caption", "figure");
        }
        let default_asset_page = if fig.asset_pages.len() == 1 {
            fig.asset_pages[0]
        } else {
            fig.page
        };
        let mut claimed_asset_ids = BTreeSet::new();
        for (ap, bid) in &fig.matched_assets {
            claim(*ap, bid, "figure_asset", "figure");
            claimed_asset_ids.insert(bid.as_str());
        }
        for bid in &fig.asset_block_ids {
            if !bid.is_empty() && !claimed_asset_ids.contains(bid.as_str()) {
                claim(default_asset_page, bid, "figure_asset", "figure");
            }
        }
    }

    for tbl in tables {
        if let Some(ref cid) = tbl.caption_block_id {
            claim(tbl.page, cid, "table_caption", "table");
        }
        if tbl.has_asset {
            if let Some(ref aid) = tbl.asset_block_id {
                let ap = tbl.asset_page.unwrap_or(tbl.page);
                claim(ap, aid, "table_html", "table");
            }
        }
    }

    let mut counts: HashMap<(i32, String), usize> = HashMap::new();
    for row in rows {
        *counts.entry((row.page, row.block_id.clone())).or_insert(0) += 1;
    }

    let mut unsafe_roles = BTreeMap::new();
    let keys: Vec<(i32, String)> = claimed.keys().cloned().collect();
    for key in keys {
        if counts.get(&key).copied().unwrap_or(0) > 1 {
            unsafe_roles.insert(key.clone(), "duplicate_identity".to_string());
            claimed.remove(&key);
        } else if families.get(&key).map(|s| s.len()).unwrap_or(0) > 1 {
            unsafe_roles.insert(key.clone(), "contested_ownership".to_string());
            claimed.remove(&key);
        }
    }
    (claimed, unsafe_roles)
}

fn reassert_claimed_roles(rows: &mut [SemanticBlock], claimed: &BTreeMap<(i32, String), String>) {
    for row in rows.iter_mut() {
        let key = (row.page, row.block_id.clone());
        let Some(expected) = claimed.get(&key) else {
            continue;
        };
        if &row.role != expected {
            row.post_match_role_override = Some(json!({
                "role": row.role,
                "expected": expected,
                "source": "figure_table_inventory",
            }));
        }
        row.role = expected.clone();
    }
}

/// Tail settlement & reference-island exit:
/// When trailing sections such as Acknowledgments, Appendix, Supplementary Material,
/// or Declarations appear after a `REFERENCES` island, exit back to `BODY` cleanly
/// (never emitting a polluted `BACKMATTER` macro zone) and settle heading/body roles.
pub fn settle_tail_and_reference_exit(rows: &mut [SemanticBlock], bp: &mut BlueprintSummary) {
    let mut in_ref_island = false;
    let mut exited_ref_island = false;
    let mut ref_exit_idx: Option<usize> = None;

    for (idx, row) in rows.iter_mut().enumerate() {
        let txt = row.text.trim();
        let is_ref_head = row.role == "reference_heading" || re_ref_head().is_match(txt);
        if is_ref_head {
            in_ref_island = true;
            exited_ref_island = false;
            row.zone = "REFERENCES".to_string();
            bp.macro_zone_by_key.insert(
                (row.page.max(1), row.block_id.clone()),
                "REFERENCES".to_string(),
            );
            continue;
        }

        if in_ref_island {
            let is_post_ref_head = re_post_ref_section_head().is_match(txt)
                || re_backmatter_anchor().is_match(txt)
                || (re_h1_num().is_match(txt) && txt.chars().count() <= 80 && !txt.ends_with('.'))
                || (matches!(
                    row.role.as_str(),
                    "section_heading" | "subsection_heading" | "backmatter_heading"
                ) && !re_ref_head().is_match(txt))
                || (row.raw_label.eq_ignore_ascii_case("paragraph_title")
                    && (re_top_level_anchor().is_match(txt)
                        || re_h2_num().is_match(txt)
                        || re_h3_num().is_match(txt)));

            if is_post_ref_head {
                in_ref_island = false;
                exited_ref_island = true;
                ref_exit_idx = Some(idx);
                if matches!(
                    row.role.as_str(),
                    "reference_item" | "body_paragraph" | "unknown_structural"
                ) {
                    row.role = if re_backmatter_anchor().is_match(txt) {
                        "backmatter_heading".to_string()
                    } else {
                        "section_heading".to_string()
                    };
                }
                row.zone = "BODY".to_string();
                bp.macro_zone_by_key
                    .insert((row.page.max(1), row.block_id.clone()), "BODY".to_string());
                let tag = "reference_island_exit".to_string();
                if !row.evidence.contains(&tag) {
                    row.evidence.push(tag);
                }
                continue;
            }
        }

        if exited_ref_island {
            // Keep trailing prose/headings in BODY unless another explicit References heading appears.
            if matches!(row.zone.as_str(), "REFERENCES" | "BACKMATTER" | "") {
                row.zone = "BODY".to_string();
                bp.macro_zone_by_key
                    .insert((row.page.max(1), row.block_id.clone()), "BODY".to_string());
            }
            if row.role == "reference_item"
                && row.raw_label.eq_ignore_ascii_case("text")
                && ref_exit_idx.is_some()
            {
                row.role = "body_paragraph".to_string();
                row.evidence
                    .push("tail_settlement_body_restore".to_string());
            }
        }

        // Guard against any external caller sneaking a BACKMATTER zone string in.
        if row.zone == "BACKMATTER" {
            row.zone = "BODY".to_string();
            bp.macro_zone_by_key
                .insert((row.page.max(1), row.block_id.clone()), "BODY".to_string());
        }
    }
}

/// V3 pre-match normalization:
/// Builds `BlueprintSummary`, sets `zone` and `role_candidate`, while preserving
/// `role = seed_role` so figure/table matching sees candidate roles (V3 invariant).
pub fn pre_match_normalize(
    rows: &[SemanticBlock],
    doc_structure: Option<DocumentStructure>,
) -> (Vec<SemanticBlock>, DocumentStructure) {
    let mut live_rows: Vec<SemanticBlock> = rows.to_vec();
    let snapshot: Vec<SemanticBlock> = live_rows.clone();

    for (i, row) in live_rows.iter_mut().enumerate() {
        if row.seed_role.is_empty() {
            let pblks: Vec<SemanticBlock> = snapshot
                .iter()
                .filter(|b| b.page == row.page)
                .cloned()
                .collect();
            let pw = row.page_width.max(1.0);
            let ph = row.page_height.max(1.0);
            row.seed_role = assign_seed_role(&snapshot[i], &pblks, pw, ph).role;
        }
        if row.role.is_empty() {
            row.role = row.seed_role.clone();
        }
        let mut cand = row
            .role_candidate
            .clone()
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| row.role.clone());
        if matches!(cand.as_str(), "figure_caption" | "figure_caption_candidate")
            && has_table_prefix(&row.text)
        {
            cand = "table_caption".to_string();
        }
        row.role_candidate = Some(cand);
    }

    let bp = build_blueprint_summary(&live_rows);
    for row in live_rows.iter_mut() {
        let zone = bp.macro_zone_for(row);
        row.zone = if zone == "BACKMATTER" {
            "BODY".to_string()
        } else {
            zone.to_string()
        };
        if let Some(prev) = bp
            .split_continuation_prev
            .get(&(row.page.max(1), row.block_id.clone()))
        {
            row.continues_prev_paragraph = Some(prev.clone());
        }
    }

    let mut ds = doc_structure.unwrap_or_default();
    ds.blueprint = bp;
    (live_rows, ds)
}

/// V3 post-match normalization:
/// Commits final roles from `role_candidate`, enforces ownership supremacy for
/// figure/table claims, runs tail settlement + reference-island exit, syncs
/// `render_default`/`index_default`, and updates structural gate metadata.
pub fn post_match_normalize(
    rows: &[SemanticBlock],
    figures: &[FigureClaimRef],
    tables: &[TableClaimRef],
    doc_structure: Option<DocumentStructure>,
) -> (Vec<SemanticBlock>, DocumentStructure) {
    let mut live_rows: Vec<SemanticBlock> = rows.to_vec();
    let (mut claimed_roles, unsafe_roles) = inventory_claimed_roles(&live_rows, figures, tables);

    for row in live_rows.iter_mut() {
        let key = (row.page, row.block_id.clone());
        if let Some(reason) = unsafe_roles.get(&key) {
            row.post_match_role_ambiguous = Some(reason.clone());
        }
        if row.object_owner_id.is_some()
            && !unsafe_roles.contains_key(&key)
            && !claimed_roles.contains_key(&key)
        {
            claimed_roles.insert(key.clone(), row.role.clone());
        }
        if !claimed_roles.contains_key(&key) && row.role == row.seed_role {
            if let Some(cand) = row.role_candidate.as_deref() {
                if !cand.is_empty() {
                    row.role = match cand {
                        "backmatter_heading_candidate" => "backmatter_heading".to_string(),
                        "structured_insert_candidate" => "structured_insert".to_string(),
                        other => other.to_string(),
                    };
                }
            }
        }
    }

    if !claimed_roles.is_empty() {
        reassert_claimed_roles(&mut live_rows, &claimed_roles);
    }

    let mut ds = doc_structure.unwrap_or_default();
    if ds.blueprint.macro_zone_by_key.is_empty() {
        ds.blueprint = build_blueprint_summary(&live_rows);
    }
    settle_tail_and_reference_exit(&mut live_rows, &mut ds.blueprint);
    sync_render_index_defaults(&mut live_rows);

    let abs_span = build_document_abstract_span(&live_rows, None);
    let gate = evaluate_structural_gate(&live_rows, Some(abs_span.clone()));
    ds.abstract_span = Some(abs_span);
    ds.gate = Some(gate);

    (live_rows, ds)
}
