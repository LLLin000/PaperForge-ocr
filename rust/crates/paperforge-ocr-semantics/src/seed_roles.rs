//! Thin deterministic seed-role assignment and pre-seed structural hygiene.
//!
//! Direct Rust port of `src/paperforge_ocr/semantics/seed_roles.py`.
//! Maps provider raw labels and deterministic invariants (`display_formula`,
//! `formula_number`, `table_html`, `media_asset`, `header`/`footer`/`number`,
//! explicit `Figure N` / `Table N` prefixes, reference headings, adjacent heading
//! merging, and page-1 cover detection) without frontmatter regex bloat.

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use paperforge_ocr_layout::structural_cues::{
    has_figure_prefix as cues_has_figure_prefix, has_table_prefix as cues_has_table_prefix,
    re_body_verb_after_fig, re_caption_delim, re_editorial_history, re_fig_desc_open,
    re_frontiers_fig, re_h1_num, re_h2_num, re_h3_num, re_panel_label, re_preproof, re_ref_head,
    re_roman_tbl_cap, re_top_level_anchor,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Candidate roles deferred until post-match commit / Seam 1 arbitration.
pub const CANDIDATE_ROLES: &[&str] = &[
    "figure_caption_candidate",
    "table_caption_candidate",
    "backmatter_heading_candidate",
    "structured_insert_candidate",
];

/// Roles excluded from rendered Markdown by default.
pub const NON_RENDER_ROLES: &[&str] = &[
    "noise",
    "page_header",
    "page_footer",
    "frontmatter_noise",
    "non_body_insert",
    "structured_insert",
    "author_bio_asset",
    "figure_inner_text",
    "formula_number",
    "ocr_raw_error",
    "unknown_structural",
];

/// Roles excluded from full-text indexing by default.
pub const NON_INDEX_ROLES: &[&str] = &[
    "noise",
    "frontmatter_noise",
    "frontmatter_heading",
    "table_html",
    "non_body_insert",
    "structured_insert",
    "author_bio_asset",
    "formula_number",
    "ocr_raw_error",
];

const PAGE1_ARTICLE_TYPES: &[&str] = &[
    "review",
    "review article",
    "research article",
    "original article",
    "case report",
    "brief communication",
    "rapid communication",
];

const PAGE1_CALLOUT_HEADS: &[&str] = &[
    "key points",
    "highlights",
    "graphical abstract",
    "authors",
    "author",
    "article info",
    "contents",
    "keywords",
    "key words",
    "summary",
    "in brief",
    "editor's note",
    "editorial note",
];

const COVER_MARKERS: &[&str] = &[
    "just accepted",
    "accepted manuscript",
    "this is a pdf file of an unedited manuscript",
    "this is a pdf file of a manuscript that has been accepted",
    "manuscript has been accepted",
];

fn default_page() -> i32 {
    1
}

fn default_true() -> bool {
    true
}

/// PDF character-span typography attached to a block (mirrors Python `span_metadata` dicts).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpanMeta {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub size: Option<f64>,
    #[serde(default)]
    pub font: String,
    #[serde(default)]
    pub is_bold: bool,
    #[serde(default)]
    pub is_italic: bool,
    #[serde(default)]
    pub color: i64,
    #[serde(default)]
    pub direction: Option<[f64; 2]>,
    #[serde(default)]
    pub wmode: i32,
}

/// Block-level span summary signature (mirrors Python `span_signature` dict).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct SpanSignature {
    #[serde(default)]
    pub font_size_median: Option<f64>,
    #[serde(default)]
    pub font_size: Option<f64>,
    #[serde(default)]
    pub font_family_norm: String,
    #[serde(default)]
    pub bold: bool,
    #[serde(default)]
    pub italic: bool,
    #[serde(default)]
    pub is_colored: bool,
    #[serde(default)]
    pub relative_font_size: Option<f64>,
}

/// Mutable semantic block representation shared across seed roles, gates,
/// normalization, and Seam 1 feature extraction.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SemanticBlock {
    #[serde(default)]
    pub block_id: String,
    #[serde(default = "default_page")]
    pub page: i32,
    #[serde(default)]
    pub bbox: Option<[f64; 4]>,
    #[serde(default)]
    pub page_width: f64,
    #[serde(default)]
    pub page_height: f64,
    #[serde(default)]
    pub raw_label: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub seed_role: String,
    #[serde(default)]
    pub role: String,
    #[serde(default)]
    pub role_candidate: Option<String>,
    #[serde(default)]
    pub role_confidence: f64,
    #[serde(default)]
    pub role_source: String,
    #[serde(default)]
    pub zone: String,
    #[serde(default = "default_true")]
    pub render_default: bool,
    #[serde(default = "default_true")]
    pub index_default: bool,
    #[serde(default)]
    pub marker_type: Option<String>,
    #[serde(default)]
    pub ocr_raw_status: Option<String>,
    #[serde(default)]
    pub ocr_raw_error_type: Option<String>,
    #[serde(default)]
    pub span_metadata: Vec<SpanMeta>,
    #[serde(default)]
    pub span_signature: Option<SpanSignature>,
    #[serde(default)]
    pub evidence: Vec<String>,
    #[serde(default)]
    pub merged_into: Option<String>,
    #[serde(default)]
    pub object_owner_id: Option<String>,
    #[serde(default)]
    pub object_consumed: bool,
    #[serde(default)]
    pub in_visual_container: bool,
    #[serde(default)]
    pub container_of: Option<String>,
    #[serde(default)]
    pub container_text: Option<String>,
    #[serde(default)]
    pub suppressed_heading: bool,
    #[serde(default)]
    pub continues_prev_paragraph: Option<(i32, String)>,
    #[serde(default)]
    pub post_match_role_override: Option<Value>,
    #[serde(default)]
    pub post_match_role_ambiguous: Option<String>,
    #[serde(default)]
    pub extra: BTreeMap<String, Value>,
}

impl Default for SemanticBlock {
    fn default() -> Self {
        Self {
            block_id: String::new(),
            page: 1,
            bbox: None,
            page_width: 0.0,
            page_height: 0.0,
            raw_label: String::new(),
            text: String::new(),
            seed_role: String::new(),
            role: String::new(),
            role_candidate: None,
            role_confidence: 0.0,
            role_source: String::new(),
            zone: String::new(),
            render_default: true,
            index_default: true,
            marker_type: None,
            ocr_raw_status: None,
            ocr_raw_error_type: None,
            span_metadata: Vec::new(),
            span_signature: None,
            evidence: Vec::new(),
            merged_into: None,
            object_owner_id: None,
            object_consumed: false,
            in_visual_container: false,
            container_of: None,
            container_text: None,
            suppressed_heading: false,
            continues_prev_paragraph: None,
            post_match_role_override: None,
            post_match_role_ambiguous: None,
            extra: BTreeMap::new(),
        }
    }
}

impl SemanticBlock {
    /// Convert to `paperforge_ocr_layout::LayoutBlock` for XY-Cut++ and macro-zone decoding.
    pub fn to_layout_block(&self) -> paperforge_ocr_layout::LayoutBlock {
        paperforge_ocr_layout::LayoutBlock {
            block_id: self.block_id.clone(),
            page: self.page,
            bbox: self.bbox,
            role: self.role.clone(),
            role_candidate: self.role_candidate.clone(),
            raw_label: self.raw_label.clone(),
            text: self.text.clone(),
            marker_type: self.marker_type.clone(),
        }
    }

    /// Effective role (`role` -> `seed_role` -> `""`).
    pub fn effective_role(&self) -> &str {
        if !self.role.is_empty() {
            &self.role
        } else {
            &self.seed_role
        }
    }
}

/// Seed role classification result for a single block.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleAssignment {
    pub role: String,
    pub confidence: f64,
    pub evidence: Vec<String>,
}

impl RoleAssignment {
    fn new(role: &str, confidence: f64, ev: impl Into<String>) -> Self {
        Self {
            role: role.to_string(),
            confidence,
            evidence: vec![ev.into()],
        }
    }
}

pub fn is_candidate_role(role: &str) -> bool {
    CANDIDATE_ROLES.contains(&role)
}

pub fn is_non_render_role(role: &str) -> bool {
    NON_RENDER_ROLES.contains(&role)
}

pub fn is_non_index_role(role: &str) -> bool {
    NON_INDEX_ROLES.contains(&role)
}

fn re_ref_item() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:\[\d+\]\s+\S|\(\d+\)\s+[A-Z]|\d+\.\s+[A-Z][A-Za-z'\-]+|[A-Z][A-Za-z'\-]+(?:\s+[A-Z]{1,3})?,.*\(\d{4}[a-z]?\))",
        )
        .expect("valid re_ref_item")
    })
}

fn re_roman_head() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*[IVXLCDM]{1,4}\.\s+[A-Z]").expect("valid re_roman_head"))
}

fn re_alpha_sub() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*[A-Z]\.\s+[A-Z]").expect("valid re_alpha_sub"))
}

fn re_heading_num_depth() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*(\d+(?:\.\d+)*)").expect("valid re_heading_num_depth"))
}

fn re_explicit_subhead_prefix() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:[\(（]\s*(?:\d+|[A-Za-z]|[一二三四五六七八九十]+)\s*[\)）]|\d+(?:\.\d+)*\.?\s+\S|[A-Za-z]\.\s+\S|[一二三四五六七八九十]+[、.])",
        )
        .expect("valid re_explicit_subhead_prefix")
    })
}

fn re_multiline_split_head() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*(?:\d+(?:\.\d+){0,2}\.?\s+\S|[一二三四五六七八九十]+[、.]\s*\S)")
            .expect("valid re_multiline_split_head")
    })
}

fn re_chrome_footer() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(https?://|www\.|\bdoi\b|10\.\d{4,9}/|©|copyright|all rights reserved|creative commons|\blicen[cs]e\b|downloaded from|correspondence|e-?mail|[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}|\breceived\b|\baccepted\b|published online|\bvol(?:ume)?\.?\s*\d+|\bissue\b|neutral with regard to jurisdictional|jurisdictional claims|institutional affiliations|open access article distributed|permission to reproduce)",
        )
        .expect("valid re_chrome_footer")
    })
}

fn re_footnote_abbrev_marker() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:[*†‡§a-d]\s|NOTE\.|[A-Z]{2,6}\s*[=:,]\s)")
            .expect("valid re_footnote_abbrev_marker")
    })
}

#[inline]
pub fn is_cjk_char(ch: char) -> bool {
    ('\u{4e00}'..='\u{9fff}').contains(&ch)
}

fn cjk_count(text: &str) -> usize {
    text.chars().filter(|&c| is_cjk_char(c)).count()
}

fn is_cjk_dominant(text: &str) -> bool {
    if text.is_empty() {
        return false;
    }
    let char_len = text.chars().count();
    let threshold = ((char_len as f64) * 0.25) as usize;
    cjk_count(text) >= threshold.max(2)
}

fn is_long_footer_prose(text: &str) -> bool {
    if text.chars().count() < 80 {
        return false;
    }
    if re_chrome_footer().is_match(text) {
        return false;
    }
    let mut alpha = 0usize;
    let mut upper = 0usize;
    for ch in text.chars() {
        if ch.is_alphabetic() {
            alpha += 1;
            if ch.is_uppercase() {
                upper += 1;
            }
        }
    }
    if alpha >= 10 && (upper as f64) >= 0.8 * (alpha as f64) {
        return false;
    }
    text.split_whitespace().count() >= 10 || cjk_count(text) >= 30
}

/// Normalize a block bbox into `[0, 1]` page coordinates.
pub fn norm_box(block: &SemanticBlock, fallback_pw: f64, fallback_ph: f64) -> [f64; 4] {
    let Some(bb) = block.bbox else {
        return [0.0, 0.0, 0.0, 0.0];
    };
    let pw = if block.page_width > 0.0 {
        block.page_width
    } else {
        fallback_pw
    };
    let ph = if block.page_height > 0.0 {
        block.page_height
    } else {
        fallback_ph
    };
    if pw <= 0.0 || ph <= 0.0 {
        return [0.0, 0.0, 0.0, 0.0];
    }
    let x0 = (bb[0] / pw).clamp(0.0, 1.0);
    let y0 = (bb[1] / ph).clamp(0.0, 1.0);
    let x1 = (bb[2] / pw).clamp(x0, 1.0);
    let y1 = (bb[3] / ph).clamp(y0, 1.0);
    [x0, y0, x1, y1]
}

/// Infer page dimensions `(width, height)` for a page's blocks.
pub fn infer_page_dims(blocks: &[&SemanticBlock]) -> (f64, f64) {
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    for b in blocks {
        if b.page_width > 1.0 && b.page_height > 1.0 {
            return (b.page_width, b.page_height);
        }
        if let Some(bb) = b.bbox {
            if bb[2] > max_x {
                max_x = bb[2];
            }
            if bb[3] > max_y {
                max_y = bb[3];
            }
        }
    }
    if max_x <= 1.0 && max_y <= 1.0 && max_x > 0.0 {
        return (1.0, 1.0);
    }
    let pw = if max_x > 1.0 { max_x } else { 1200.0 };
    let ph = if max_y > 1.0 { max_y } else { 1600.0 };
    (pw.max(1.0), ph.max(1.0))
}

pub fn has_figure_prefix(text: &str) -> bool {
    cues_has_figure_prefix(text)
}

pub fn has_table_prefix(text: &str) -> bool {
    let s = text.trim();
    cues_has_table_prefix(s) || re_roman_tbl_cap().is_match(s)
}

pub fn is_preproof_marker(text: &str) -> bool {
    re_preproof().is_match(text.trim())
}

fn is_textual_table(text: &str) -> bool {
    let trimmed = text.trim();
    if trimmed.to_ascii_lowercase().starts_with("<table") {
        return false;
    }
    let mut bullets = 0usize;
    let mut has_lines = false;
    for ln in text.lines() {
        let s = ln.trim();
        if s.is_empty() {
            continue;
        }
        has_lines = true;
        let first_is_digit_dot = s
            .chars()
            .next()
            .map(|c| c.is_ascii_digit())
            .unwrap_or(false)
            && s.chars().take(4).collect::<String>().contains(". ");
        if s.starts_with('•') || s.starts_with('-') || s.starts_with('*') || first_is_digit_dot {
            bullets += 1;
        }
    }
    has_lines && bullets >= 2
}

fn near_figure_media(
    block: &SemanticBlock,
    page_blocks: &[SemanticBlock],
    pw: f64,
    ph: f64,
    max_gap_norm: f64,
) -> bool {
    let b_pw = if block.page_width > 0.0 {
        block.page_width
    } else {
        pw
    };
    let b_ph = if block.page_height > 0.0 {
        block.page_height
    } else {
        ph
    };
    let [ax0, ay0, ax1, _] = norm_box(block, b_pw, b_ph);
    for other in page_blocks {
        if std::ptr::eq(other, block) {
            continue;
        }
        let rl = other.raw_label.to_ascii_lowercase();
        if !matches!(rl.as_str(), "image" | "chart" | "figure") {
            continue;
        }
        let [ox0, _, ox1, oy1] = norm_box(other, b_pw, b_ph);
        if ax0 < ox1 && ox0 < ax1 {
            let gap = ay0 - oy1;
            if (-0.05..=max_gap_norm).contains(&gap) {
                return true;
            }
        }
    }
    false
}

fn near_asset_unnumbered_caption(
    block: &SemanticBlock,
    page_blocks: &[SemanticBlock],
    pw: f64,
    ph: f64,
) -> bool {
    let text = block.text.trim();
    if text.chars().count() < 25 || re_footnote_abbrev_marker().is_match(text) {
        return false;
    }
    let [rx0, ry0, rx1, _] = norm_box(block, pw, ph);
    let rw = (rx1 - rx0).max(1e-6);
    let mut near_media = false;
    let mut table_above = false;
    for other in page_blocks {
        if std::ptr::eq(other, block) {
            continue;
        }
        let rl = other.raw_label.trim().to_ascii_lowercase();
        let [ox0, _, ox1, oy1] = norm_box(other, pw, ph);
        let ov = (rx1.min(ox1) - rx0.max(ox0)).max(0.0);
        if ov / rw.min(ox1 - ox0).max(1e-6) < 0.45 {
            continue;
        }
        let gap = ry0 - oy1;
        if !(-0.005..=0.055).contains(&gap) {
            continue;
        }
        if matches!(rl.as_str(), "chart" | "image" | "figure") {
            near_media = true;
        }
        if rl == "table" || other.role == "table_html" {
            table_above = true;
        }
    }
    near_media && !table_above
}

fn heading_depth(text: &str) -> usize {
    match re_heading_num_depth().captures(text.trim()) {
        Some(cap) => cap[1].matches('.').count() + 1,
        None => 0,
    }
}

fn heading_role_for_text(text: &str) -> &'static str {
    if re_h3_num().is_match(text) {
        "sub_subsection_heading"
    } else if re_h2_num().is_match(text) || re_alpha_sub().is_match(text) {
        "subsection_heading"
    } else if re_h1_num().is_match(text)
        || re_roman_head().is_match(text)
        || re_top_level_anchor().is_match(text)
    {
        "section_heading"
    } else {
        "subsection_heading"
    }
}

fn non_space_spans(b: &SemanticBlock) -> Vec<&SpanMeta> {
    b.span_metadata
        .iter()
        .filter(|s| {
            if !s.text.is_empty() && s.text.trim().is_empty() {
                return false;
            }
            if s.font.to_ascii_lowercase().starts_with("dummy-space") {
                return false;
            }
            s.size.is_some()
        })
        .collect()
}

fn dominant_font_size(b: &SemanticBlock) -> Option<f64> {
    let mut counts: BTreeMap<i64, usize> = BTreeMap::new();
    for s in non_space_spans(b) {
        let sz = s.size?;
        let key = (sz * 100.0).round() as i64;
        let w = s.text.trim().chars().count().max(1);
        *counts.entry(key).or_insert(0) += w;
    }
    counts
        .into_iter()
        .max_by_key(|&(_, w)| w)
        .map(|(k, _)| k as f64 / 100.0)
}

fn dominant_font_name(b: &SemanticBlock) -> Option<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for s in non_space_spans(b) {
        let fn_s = s.font.trim();
        if fn_s.is_empty() {
            continue;
        }
        let w = s.text.trim().chars().count().max(1);
        *counts.entry(fn_s).or_insert(0) += w;
    }
    counts
        .into_iter()
        .max_by_key(|&(_, w)| w)
        .map(|(k, _)| k.to_string())
}

fn font_styles_compatible(a: &SemanticBlock, b: &SemanticBlock) -> bool {
    if let (Some(sa), Some(sb)) = (dominant_font_size(a), dominant_font_size(b)) {
        if (sa - sb).abs() > 0.6 {
            return false;
        }
    }
    if let (Some(fa), Some(fb)) = (dominant_font_name(a), dominant_font_name(b)) {
        if !fa.eq_ignore_ascii_case(&fb) {
            return false;
        }
    }
    true
}

fn split_multilevel_paragraph_titles(rows: &mut Vec<SemanticBlock>) {
    let mut expanded: Vec<SemanticBlock> = Vec::with_capacity(rows.len());
    for row in rows.drain(..) {
        let label = row.raw_label.to_ascii_lowercase();
        let spans = non_space_spans(&row);
        if label != "paragraph_title" || !row.text.contains('\n') || spans.len() < 2 {
            expanded.push(row);
            continue;
        }
        let mut runs: Vec<Vec<SpanMeta>> = vec![vec![spans[0].clone()]];
        let mut cur_size = spans[0].size.unwrap_or(0.0);
        for sp in spans.iter().skip(1) {
            let sp_size = sp.size.unwrap_or(cur_size);
            if (sp_size - cur_size).abs() > 0.6 {
                runs.push(vec![(*sp).clone()]);
                cur_size = sp_size;
            } else if let Some(last) = runs.last_mut() {
                last.push((*sp).clone());
            }
        }
        if runs.len() < 2 {
            expanded.push(row);
            continue;
        }
        let lines: Vec<&str> = row
            .text
            .split('\n')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        let has_span_text = spans.iter().all(|s| !s.text.trim().is_empty());
        if lines.len() != runs.len() && !has_span_text {
            expanded.push(row);
            continue;
        }
        let n_runs = runs.len();
        let orig_bbox = row.bbox;
        for (idx, run) in runs.into_iter().enumerate() {
            let seg_text = if lines.len() == n_runs {
                lines[idx].to_string()
            } else {
                run.iter()
                    .map(|s| s.text.trim())
                    .filter(|s| !s.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            if seg_text.is_empty() {
                continue;
            }
            let mut part = row.clone();
            part.text = seg_text;
            part.span_metadata = run;
            if idx > 0 && !part.block_id.is_empty() {
                part.block_id = format!("{}_sub{idx}", part.block_id);
            }
            if let Some([x0, y0, x1, y1]) = orig_bbox {
                let h = y1 - y0;
                part.bbox = Some([
                    x0,
                    y0 + (h * idx as f64) / n_runs as f64,
                    x1,
                    y0 + (h * (idx + 1) as f64) / n_runs as f64,
                ]);
            }
            expanded.push(part);
        }
    }
    *rows = expanded;
}

/// Merge consecutive `paragraph_title` blocks split by OCR line wraps in the same column.
pub fn merge_adjacent_headings(rows: &mut Vec<SemanticBlock>) {
    split_multilevel_paragraph_titles(rows);
    for row in rows.iter_mut() {
        if row.raw_label.eq_ignore_ascii_case("paragraph_title") {
            row.text = row.text.replace('\n', " ");
        }
    }

    let col = |b: &SemanticBlock| -> i32 {
        let pw = if b.page_width > 0.0 {
            b.page_width
        } else {
            1.0
        };
        let ph = if b.page_height > 0.0 {
            b.page_height
        } else {
            1.0
        };
        let [x0, _, x1, _] = norm_box(b, pw, ph);
        if (x0 + x1) * 0.5 < 0.5 {
            0
        } else {
            1
        }
    };

    let case_style = |b: &SemanticBlock| -> &'static str {
        let t = &b.text;
        if t.is_empty() {
            return "empty";
        }
        let upper = t.chars().filter(|c| c.is_uppercase()).count();
        let total = t.chars().count().max(1);
        if (upper as f64 / total as f64) > 0.7 {
            "upper"
        } else {
            "mixed"
        }
    };

    let norm_vgap = |a: &SemanticBlock, b: &SemanticBlock| -> f64 {
        let pw = if a.page_width > 0.0 {
            a.page_width
        } else if b.page_width > 0.0 {
            b.page_width
        } else {
            1.0
        };
        let ph = if a.page_height > 0.0 {
            a.page_height
        } else if b.page_height > 0.0 {
            b.page_height
        } else {
            1.0
        };
        let [_, _, _, ay1] = norm_box(a, pw, ph);
        let [_, by0, _, _] = norm_box(b, pw, ph);
        by0 - ay1
    };

    let mut i = 0usize;
    while i + 1 < rows.len() {
        let cur_txt = rows[i].text.trim().to_string();
        let nxt_txt = rows[i + 1].text.trim().to_string();
        let cur_lower = cur_txt.to_lowercase();
        let cur_lower_stripped = cur_lower.trim_end_matches(':');
        let is_callout_or_anchor = PAGE1_CALLOUT_HEADS.contains(&cur_lower_stripped)
            || matches!(cur_lower_stripped, "abstract" | "summary" | "introduction");
        let cur_ends_punct = cur_txt
            .chars()
            .last()
            .map(|c| matches!(c, '?' | '？' | '.' | '!' | ':' | '：'))
            .unwrap_or(false);
        let nxt_ends_q = nxt_txt
            .chars()
            .last()
            .map(|c| matches!(c, '?' | '？'))
            .unwrap_or(false);

        let should_merge = rows[i].raw_label.eq_ignore_ascii_case("paragraph_title")
            && rows[i + 1]
                .raw_label
                .eq_ignore_ascii_case("paragraph_title")
            && rows[i].page == rows[i + 1].page
            && col(&rows[i]) == col(&rows[i + 1])
            && (-0.005..=0.022).contains(&norm_vgap(&rows[i], &rows[i + 1]))
            && heading_depth(&cur_txt) >= heading_depth(&nxt_txt)
            && !re_explicit_subhead_prefix().is_match(&nxt_txt)
            && !is_callout_or_anchor
            && !cur_ends_punct
            && !nxt_ends_q
            && case_style(&rows[i]) == case_style(&rows[i + 1])
            && font_styles_compatible(&rows[i], &rows[i + 1]);

        if should_merge {
            let merged_txt = format!("{cur_txt} {nxt_txt}").trim().to_string();
            let cur_id = rows[i].block_id.clone();
            let nxt_bbox = rows[i + 1].bbox;
            rows[i].text = merged_txt;
            if let (Some(ba), Some(bb)) = (rows[i].bbox, nxt_bbox) {
                rows[i].bbox = Some([
                    ba[0].min(bb[0]),
                    ba[1].min(bb[1]),
                    ba[2].max(bb[2]),
                    ba[3].max(bb[3]),
                ]);
            }
            rows[i + 1].merged_into = Some(cur_id);
            rows[i + 1].text.clear();
            rows[i + 1].raw_label = "footer".to_string();
            i += 2;
        } else {
            i += 1;
        }
    }
}

pub fn has_preproof_cover_page_one(rows: &[SemanticBlock]) -> bool {
    rows.iter().any(|r| {
        r.page == 1
            && (r.marker_type.as_deref() == Some("preproof_marker") || is_preproof_marker(&r.text))
    })
}

pub fn has_nonpreproof_cover_page_one(rows: &[SemanticBlock]) -> bool {
    let p1: Vec<&SemanticBlock> = rows.iter().filter(|r| r.page == 1).collect();
    if p1.is_empty() {
        return false;
    }
    let joined = p1
        .iter()
        .map(|r| r.text.to_lowercase())
        .collect::<Vec<_>>()
        .join(" ");
    if !COVER_MARKERS.iter().any(|m| joined.contains(m)) {
        return false;
    }
    for r in p1 {
        if matches!(
            r.seed_role.as_str(),
            "section_heading"
                | "subsection_heading"
                | "sub_subsection_heading"
                | "abstract_body"
                | "abstract_heading"
                | "authors"
        ) {
            return false;
        }
        if r.seed_role == "body_paragraph" && r.text.split_whitespace().count() >= 20 {
            return false;
        }
    }
    true
}

pub fn annotate_cover_page_drop(rows: &mut [SemanticBlock], reason: &str) {
    let label = format!("page_1_cover_dropped_upstream:{reason}");
    for row in rows.iter_mut() {
        if row.page <= 1 {
            continue;
        }
        if !row.evidence.contains(&label) {
            row.evidence.push(label);
        }
        return;
    }
}

/// Assign a clean deterministic seed role based on provider label and invariants.
pub fn assign_seed_role(
    block: &SemanticBlock,
    page_blocks: &[SemanticBlock],
    page_width: f64,
    page_height: f64,
) -> RoleAssignment {
    let raw_label = block.raw_label.trim().to_ascii_lowercase();
    let text = block.text.trim();
    let pw = if block.page_width > 0.0 {
        block.page_width
    } else if page_width > 0.0 {
        page_width
    } else {
        1.0
    };
    let ph = if block.page_height > 0.0 {
        block.page_height
    } else if page_height > 0.0 {
        page_height
    } else {
        1.0
    };
    let [x0, y0, x1, y1] = norm_box(block, pw, ph);
    let page_num = block.page.max(1);

    if block.merged_into.is_some() {
        return RoleAssignment::new("noise", 0.99, "merged into preceding heading");
    }

    if let Some(status) = block.ocr_raw_status.as_deref() {
        if matches!(status, "missing_text_unrecovered" | "missing_text_rejected") {
            let err_t = block.ocr_raw_error_type.as_deref().unwrap_or("unknown");
            return RoleAssignment::new(
                "ocr_raw_error",
                0.99,
                format!("unrecovered empty text: {err_t}"),
            );
        }
    } else if matches!(raw_label.as_str(), "text" | "")
        && text.is_empty()
        && (x1 - x0) > 0.02
        && (y1 - y0) > 0.008
    {
        return RoleAssignment::new(
            "ocr_text_missing",
            0.80,
            format!("empty text region (raw_label={raw_label})"),
        );
    }

    if raw_label == "display_formula" {
        return RoleAssignment::new("display_formula", 0.95, "display_formula raw_label");
    }
    if raw_label == "formula_number" {
        return RoleAssignment::new("formula_number", 0.95, "formula_number raw_label");
    }
    if text.to_ascii_lowercase().starts_with("<table") {
        return RoleAssignment::new("table_html", 0.95, "inline table HTML");
    }
    if raw_label == "table" && is_textual_table(text) {
        return RoleAssignment::new(
            "structured_insert_candidate",
            0.70,
            "bulleted list labeled table",
        );
    }
    if matches!(raw_label.as_str(), "image" | "chart" | "figure" | "table") {
        return RoleAssignment::new("media_asset", 0.90, format!("media label: {raw_label}"));
    }
    if raw_label == "footer" && is_long_footer_prose(text) {
        return RoleAssignment::new("body_paragraph", 0.62, "long footer prose guard");
    }
    if matches!(
        raw_label.as_str(),
        "header" | "header_image" | "footer" | "footer_image" | "number"
    ) {
        return RoleAssignment::new("noise", 0.90, format!("chrome label: {raw_label}"));
    }
    if raw_label == "aside_text"
        && x1 <= 0.14
        && !text.is_empty()
        && text
            .chars()
            .all(|c| c.is_ascii_digit() || c.is_whitespace())
    {
        return RoleAssignment::new("noise", 0.92, "left-margin line numbers (aside_text)");
    }
    if raw_label == "reference_content" {
        return RoleAssignment::new("reference_item", 0.85, "reference_content raw_label");
    }

    let char_len = text.chars().count();
    if re_preproof().is_match(text) && ((page_num == 1 && char_len <= 80) || y0 < 0.06) {
        return RoleAssignment::new(
            "frontmatter_noise",
            0.95,
            "journal pre-proof/accepted cover marker",
        );
    }

    if page_num == 1
        && char_len <= 400
        && matches!(
            raw_label.as_str(),
            "" | "text" | "aside_text" | "header" | "paragraph_title"
        )
        && re_editorial_history().is_match(text)
    {
        return RoleAssignment::new(
            "frontmatter_noise",
            0.95,
            "page-1 editorial history/journal chrome",
        );
    }

    if !text.is_empty() && re_panel_label().is_match(text) {
        return RoleAssignment::new("figure_inner_text", 0.88, format!("panel label: {text}"));
    }

    if re_frontiers_fig().is_match(text) {
        return RoleAssignment::new("figure_caption", 0.92, "Frontiers figure title");
    }

    if has_figure_prefix(text) {
        let preview: String = text.chars().take(50).collect();
        if re_body_verb_after_fig().is_match(text) {
            return RoleAssignment::new(
                "body_paragraph",
                0.82,
                format!("inline figure mention: {preview}"),
            );
        }
        let near_media = near_figure_media(block, page_blocks, pw, ph, 0.14);
        if raw_label == "figure_title" || (near_media && re_caption_delim().is_match(text)) {
            return RoleAssignment::new(
                "figure_caption",
                0.92,
                format!("formal figure caption: {preview}"),
            );
        }
        return RoleAssignment::new(
            "figure_caption_candidate",
            0.85,
            format!("figure caption candidate: {preview}"),
        );
    }

    if has_table_prefix(text) {
        let preview: String = text.chars().take(50).collect();
        if re_body_verb_after_fig().is_match(text) {
            return RoleAssignment::new(
                "body_paragraph",
                0.82,
                format!("inline table mention: {preview}"),
            );
        }
        return RoleAssignment::new(
            "table_caption",
            0.92,
            format!("table caption prefix: {preview}"),
        );
    }

    if raw_label == "figure_title" {
        return RoleAssignment::new("figure_caption", 0.85, "figure_title raw_label");
    }
    if raw_label == "table_title" {
        return RoleAssignment::new("table_caption", 0.85, "table_title raw_label");
    }

    if raw_label == "doc_title" && page_num <= 2 && !text.is_empty() {
        let lower_dt = text.to_lowercase();
        let lower_dt = lower_dt.trim().trim_end_matches(':');
        if page_num == 1 && PAGE1_ARTICLE_TYPES.contains(&lower_dt) {
            return RoleAssignment::new(
                "frontmatter_noise",
                0.90,
                format!("page-1 article-type doc_title: {lower_dt}"),
            );
        }
        if char_len <= 28 && y0 < 0.25 {
            let my_cjk = is_cjk_dominant(text);
            for ob in page_blocks {
                if std::ptr::eq(ob, block) {
                    continue;
                }
                if !ob.raw_label.trim().eq_ignore_ascii_case("doc_title") {
                    continue;
                }
                let ob_txt = ob.text.trim();
                let [_, ob_y0, _, _] = norm_box(ob, pw, ph);
                if ob_y0 > y0
                    && ob_txt.chars().count() >= (char_len * 2).max(25)
                    && is_cjk_dominant(ob_txt) == my_cjk
                {
                    return RoleAssignment::new(
                        "frontmatter_noise",
                        0.88,
                        "short kicker doc_title above primary title",
                    );
                }
            }
        }
        if char_len > 10 {
            return RoleAssignment::new("paper_title", 0.80, "doc_title on page 1-2");
        }
    }

    if raw_label == "abstract" {
        return RoleAssignment::new("abstract_body", 0.85, "abstract raw_label");
    }

    if matches!(raw_label.as_str(), "footnote" | "vision_footnote") {
        if re_fig_desc_open().is_match(text) && near_figure_media(block, page_blocks, pw, ph, 0.14)
        {
            return RoleAssignment::new(
                "figure_caption",
                0.88,
                "footnote with figure opening near media",
            );
        }
        if raw_label == "vision_footnote"
            && near_asset_unnumbered_caption(block, page_blocks, pw, ph)
        {
            return RoleAssignment::new(
                "figure_caption_candidate",
                0.72,
                "near-asset unnumbered vision_footnote -> figure_caption_candidate",
            );
        }
        return RoleAssignment::new("footnote", 0.72, format!("{raw_label} raw_label"));
    }

    let lower = text.to_lowercase();
    let lower_stripped = lower.trim().trim_end_matches(':');
    let compact: String = lower_stripped
        .chars()
        .filter(|c| !c.is_whitespace())
        .collect();
    if compact == "abstract" && char_len <= 24 {
        return RoleAssignment::new("abstract_heading", 0.92, "abstract heading");
    }
    if re_ref_head().is_match(text) {
        return RoleAssignment::new("reference_heading", 0.90, "references heading");
    }

    if raw_label == "paragraph_title" {
        if page_num == 1 && PAGE1_ARTICLE_TYPES.contains(&lower_stripped) {
            return RoleAssignment::new(
                "frontmatter_noise",
                0.85,
                format!("page-1 article-type label: {lower_stripped}"),
            );
        }
        let has_doc_title = page_blocks.iter().any(|ob| {
            ob.raw_label.trim().eq_ignore_ascii_case("doc_title")
                && ob.text.trim().chars().count() > 10
        });
        if page_num == 1
            && y0 < 0.25
            && !has_doc_title
            && char_len >= 15
            && !PAGE1_CALLOUT_HEADS.contains(&lower_stripped)
            && heading_depth(text) == 0
            && !re_top_level_anchor().is_match(text)
        {
            return RoleAssignment::new("paper_title", 0.72, "page-1 top paragraph_title");
        }
        let preview: String = text.chars().take(50).collect();
        return RoleAssignment::new(
            heading_role_for_text(text),
            0.78,
            format!("paragraph_title heading: {preview}"),
        );
    }

    if raw_label == "reference" {
        return RoleAssignment::new("reference_item", 0.70, "reference raw_label");
    }

    if page_num >= 3 && re_ref_item().is_match(text) {
        if page_blocks.len() <= 1 {
            return RoleAssignment::new("reference_item", 0.70, "reference pattern");
        }
        let mut ref_signals = 0usize;
        for ob in page_blocks {
            let ob_rl = ob.raw_label.trim().to_ascii_lowercase();
            let ob_txt = ob.text.trim();
            if matches!(ob_rl.as_str(), "reference" | "reference_content")
                || re_ref_head().is_match(ob_txt)
                || (matches!(ob_rl.as_str(), "text" | "content" | "")
                    && re_ref_item().is_match(ob_txt))
            {
                ref_signals += 1;
            }
        }
        if ref_signals >= 2 {
            return RoleAssignment::new("reference_item", 0.70, "reference pattern");
        }
    }

    if matches!(raw_label.as_str(), "text" | "content" | "") {
        return RoleAssignment::new("body_paragraph", 0.65, "default prose block");
    }

    RoleAssignment::new(
        "unknown_structural",
        0.40,
        format!("unmapped raw_label={raw_label}"),
    )
}

fn reconcile_page_figure_table_contexts(pblocks: &mut [SemanticBlock], pw: f64, ph: f64) {
    let tables: Vec<(usize, [f64; 4])> = pblocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.raw_label.eq_ignore_ascii_case("table") || b.role == "table_html")
        .map(|(i, b)| (i, norm_box(b, pw, ph)))
        .collect();
    let table_nums: Vec<[f64; 4]> = pblocks
        .iter()
        .filter(|b| b.role == "table_caption" && b.text.trim().chars().count() <= 24)
        .map(|b| norm_box(b, pw, ph))
        .collect();
    let media_boxes: Vec<[f64; 4]> = pblocks
        .iter()
        .filter(|b| {
            matches!(
                b.raw_label.to_ascii_lowercase().as_str(),
                "image" | "chart" | "figure"
            )
        })
        .map(|b| norm_box(b, pw, ph))
        .collect();
    let explicit_tbl_caps: Vec<(usize, [f64; 4])> = pblocks
        .iter()
        .enumerate()
        .filter(|(_, b)| b.role == "table_caption" && has_table_prefix(b.text.trim()))
        .map(|(i, b)| (i, norm_box(b, pw, ph)))
        .collect();

    for (i, blk) in pblocks.iter_mut().enumerate() {
        if !blk.raw_label.eq_ignore_ascii_case("figure_title") {
            continue;
        }
        if !matches!(
            blk.role.as_str(),
            "figure_caption" | "figure_caption_candidate"
        ) {
            continue;
        }
        let txt = blk.text.trim().to_string();
        if has_figure_prefix(&txt) || has_table_prefix(&txt) {
            continue;
        }
        let [rx0, ry0, rx1, ry1] = norm_box(blk, pw, ph);
        let rw = (rx1 - rx0).max(1e-6);

        let near_tbl_num = table_nums
            .iter()
            .any(|tb| (rx0 - tb[0]).abs() <= 0.15 && (-0.005..=0.030).contains(&(ry0 - tb[3])));
        let mut matched_tbl: Option<(usize, [f64; 4])> = None;
        for &(ti, tb) in &tables {
            let h_ov = (rx1.min(tb[2]) - rx0.max(tb[0])).max(0.0);
            if h_ov / rw.min((tb[2] - tb[0]).max(1e-6)) >= 0.40
                && (-0.005..=0.035).contains(&(tb[1] - ry1))
            {
                matched_tbl = Some((ti, tb));
                break;
            }
        }
        let char_len = txt.chars().count();
        let is_running_header =
            ry1 <= 0.11 || (ry0 <= 0.08 && char_len <= 45 && !has_table_prefix(&txt));
        let has_explicit_cap_between = if let Some((ti, tb)) = matched_tbl {
            explicit_tbl_caps.iter().any(|&(bi, bb)| {
                if bi == i || bi == ti {
                    return false;
                }
                let ov_tb = (bb[2].min(tb[2]) - bb[0].max(tb[0])).max(0.0);
                if ov_tb / (bb[2] - bb[0]).min(tb[2] - tb[0]).max(1e-6) < 0.40 {
                    return false;
                }
                bb[3] >= ry1 - 0.005 && (-0.005..=0.05).contains(&(tb[1] - bb[3]))
            })
        } else {
            false
        };

        if near_tbl_num
            || (matched_tbl.is_some() && !is_running_header && !has_explicit_cap_between)
        {
            blk.role = "table_caption".to_string();
            blk.seed_role = "table_caption".to_string();
            blk.role_confidence = 0.90;
            blk.render_default = true;
            blk.evidence
                .push("split/table-adjacent raw figure_title -> table_caption".to_string());
            continue;
        }

        if char_len <= 42 && !txt.ends_with('.') && !txt.ends_with('。') && !media_boxes.is_empty()
        {
            let rcx = (rx0 + rx1) * 0.5;
            let rcy = (ry0 + ry1) * 0.5;
            let inside = media_boxes.iter().any(|mb| {
                (mb[0] - 0.02) <= rcx
                    && rcx <= (mb[2] + 0.02)
                    && (mb[1] - 0.01) <= rcy
                    && rcy <= (mb[3] + 0.01)
            });
            if inside {
                blk.role = "figure_inner_text".to_string();
                blk.seed_role = "figure_inner_text".to_string();
                blk.role_confidence = 0.88;
                blk.render_default = false;
                blk.evidence.push(
                    "short unnumbered figure_title inside media -> figure_inner_text".to_string(),
                );
            }
        }
    }

    // Check vision_footnote blocks for unnumbered near-asset captions.
    let snapshot: Vec<SemanticBlock> = pblocks.to_vec();
    for i in 0..pblocks.len() {
        if !pblocks[i].raw_label.eq_ignore_ascii_case("vision_footnote") {
            continue;
        }
        if !matches!(
            pblocks[i].role.as_str(),
            "footnote" | "figure_caption_candidate"
        ) {
            continue;
        }
        if near_asset_unnumbered_caption(&snapshot[i], &snapshot, pw, ph) {
            pblocks[i].role = "figure_caption_candidate".to_string();
            pblocks[i].seed_role = "figure_caption_candidate".to_string();
            pblocks[i].role_confidence = 0.72;
            pblocks[i].render_default = true;
            pblocks[i].evidence.push(
                "near-asset unnumbered vision_footnote -> figure_caption_candidate".to_string(),
            );
        }
    }
}

fn split_first_line_spans(
    row: &SemanticBlock,
    first_ln: &str,
) -> (bool, Vec<SpanMeta>, Vec<SpanMeta>) {
    let spans = non_space_spans(row);
    if spans.len() < 2 {
        return (false, Vec::new(), Vec::new());
    }
    let target_len: usize = first_ln.chars().filter(|c| !c.is_whitespace()).count();
    if target_len == 0 {
        return (false, Vec::new(), Vec::new());
    }
    let mut head_spans = Vec::new();
    let mut tail_spans = Vec::new();
    let mut acc = 0usize;
    for sp in spans {
        let sp_len = sp.text.chars().filter(|c| !c.is_whitespace()).count();
        if sp_len == 0 {
            tail_spans.push(sp.clone());
            continue;
        }
        if acc < target_len {
            head_spans.push(sp.clone());
            acc += sp_len;
        } else {
            tail_spans.push(sp.clone());
        }
    }
    if head_spans.is_empty() || tail_spans.is_empty() {
        return (false, Vec::new(), Vec::new());
    }
    let head_bold =
        head_spans.iter().filter(|s| s.is_bold).count() as f64 / head_spans.len() as f64;
    let tail_bold =
        tail_spans.iter().filter(|s| s.is_bold).count() as f64 / tail_spans.len() as f64;
    if head_bold >= 0.80 && tail_bold <= 0.25 {
        return (true, head_spans, tail_spans);
    }
    let mut head_sizes: Vec<f64> = head_spans.iter().filter_map(|s| s.size).collect();
    let mut tail_sizes: Vec<f64> = tail_spans.iter().filter_map(|s| s.size).collect();
    head_sizes.sort_by(f64::total_cmp);
    tail_sizes.sort_by(f64::total_cmp);
    if head_sizes.is_empty() || tail_sizes.is_empty() {
        return (false, Vec::new(), Vec::new());
    }
    let head_med = head_sizes[head_sizes.len() / 2];
    let tail_med = tail_sizes[tail_sizes.len() / 2];
    (head_med >= tail_med + 0.6, head_spans, tail_spans)
}

fn split_inline_multiline_heading_prose(rows: Vec<SemanticBlock>) -> Vec<SemanticBlock> {
    let mut out = Vec::with_capacity(rows.len());
    for row in rows {
        let rl = row.raw_label.to_ascii_lowercase();
        let txt = row.text.trim().to_string();
        if rl == "text" && txt.contains('\n') && row.role == "body_paragraph" {
            if let Some((first_raw, rest_raw)) = txt.split_once('\n') {
                let first_ln = first_raw.trim();
                let rest = rest_raw.trim();
                let first_len = first_ln.chars().count();
                let rest_len = rest.chars().count();
                let bad_end = first_ln
                    .chars()
                    .last()
                    .map(|c| {
                        matches!(
                            c,
                            '.' | '。' | '?' | '!' | ';' | '；' | ',' | '，' | ':' | '：'
                        )
                    })
                    .unwrap_or(false);
                if (4..=60).contains(&first_len) && rest_len >= 25 && !bad_end {
                    let has_spans = non_space_spans(&row).len() >= 2;
                    let (has_trans, head_spans, tail_spans) =
                        split_first_line_spans(&row, first_ln);
                    let first_char = first_ln.chars().next().unwrap_or(' ');
                    let l2_transition = has_trans
                        && (first_char.is_uppercase()
                            || first_char.is_ascii_digit()
                            || is_cjk_char(first_char));
                    let regex_fallback = !has_spans && re_multiline_split_head().is_match(first_ln);
                    if l2_transition || regex_fallback {
                        let mut head_row = row.clone();
                        head_row.text = first_ln.to_string();
                        if l2_transition && !head_spans.is_empty() {
                            head_row.span_metadata = head_spans;
                        }
                        let head_role = heading_role_for_text(first_ln);
                        head_row.role = head_role.to_string();
                        head_row.seed_role = head_role.to_string();
                        head_row.role_confidence = 0.86;
                        head_row.render_default = true;
                        head_row.evidence.push(
                            if l2_transition {
                                "split multiline raw text first-line heading (l2_style)"
                            } else {
                                "split multiline raw text first-line heading (numbered)"
                            }
                            .to_string(),
                        );

                        let mut body_row = row;
                        if !body_row.block_id.is_empty() {
                            body_row.block_id = format!("{}__body2", body_row.block_id);
                        }
                        body_row.text = rest.to_string();
                        if l2_transition && !tail_spans.is_empty() {
                            body_row.span_metadata = tail_spans;
                        }
                        body_row.role = "body_paragraph".to_string();
                        body_row.seed_role = "body_paragraph".to_string();
                        body_row.render_default = true;
                        body_row
                            .evidence
                            .push("split multiline raw text trailing prose".to_string());
                        out.push(head_row);
                        out.push(body_row);
                        continue;
                    }
                }
            }
        }
        out.push(row);
    }
    out
}

/// Run pre-seed heading merge and deterministic seed-role assignment on raw blocks.
pub fn assign_seed_roles(raw_blocks: &[SemanticBlock]) -> Vec<SemanticBlock> {
    let mut rows: Vec<SemanticBlock> = raw_blocks.to_vec();
    merge_adjacent_headings(&mut rows);

    let mut page_indices: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (idx, row) in rows.iter().enumerate() {
        page_indices.entry(row.page.max(1)).or_default().push(idx);
    }

    for indices in page_indices.values() {
        let mut pblocks: Vec<SemanticBlock> = indices.iter().map(|&i| rows[i].clone()).collect();
        let pw = pblocks.iter().map(|b| b.page_width).fold(0.0_f64, f64::max);
        let ph = pblocks
            .iter()
            .map(|b| b.page_height)
            .fold(0.0_f64, f64::max);
        let pw = if pw > 0.0 { pw } else { 1.0 };
        let ph = if ph > 0.0 { ph } else { 1.0 };

        let snapshot: Vec<SemanticBlock> = pblocks.clone();
        for (local_i, row) in pblocks.iter_mut().enumerate() {
            let res = assign_seed_role(&snapshot[local_i], &snapshot, pw, ph);
            row.seed_role = res.role.clone();
            row.role = res.role.clone();
            row.role_confidence = res.confidence;
            row.role_source = "seed_roles".to_string();
            row.evidence.extend(res.evidence);
            row.render_default = !is_non_render_role(&res.role) && !is_candidate_role(&res.role);
            row.index_default = !is_candidate_role(&res.role)
                && !matches!(
                    res.role.as_str(),
                    "noise"
                        | "frontmatter_noise"
                        | "table_html"
                        | "formula_number"
                        | "ocr_raw_error"
                );
        }
        reconcile_page_figure_table_contexts(&mut pblocks, pw, ph);

        for (&global_i, updated) in indices.iter().zip(pblocks) {
            rows[global_i] = updated;
        }
    }

    let mut rows = split_inline_multiline_heading_prose(rows);
    if has_preproof_cover_page_one(&rows) {
        annotate_cover_page_drop(&mut rows, "preproof_marker");
    } else if has_nonpreproof_cover_page_one(&rows) {
        annotate_cover_page_drop(&mut rows, "cover_marker_no_body");
    }
    rows
}
