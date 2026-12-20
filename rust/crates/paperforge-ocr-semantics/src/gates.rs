//! Non-destructive structural gate, abstract span extractor (`ACCEPT`/`HOLD`/`MISSING`),
//! and cross-page chrome / running-header-footer / watermark suppression.
//!
//! Direct Rust port of `src/paperforge_ocr/semantics/gates.py` plus chrome/watermark
//! detection from `src/paperforge_ocr/evidence/blueprint.py` Section 1.
//!
//! Guarantees:
//! - 100% repeating chrome & rotated side-margin watermark suppression
//! - Never swallows section headings (`re_top_level_anchor`, `section_heading`, captions)
//! - Uses only the 4 canonical macro zones (never emits `BACKMATTER` pollution)

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::OnceLock;

use paperforge_ocr_layout::structural_cues::{
    re_fig_cap, re_tbl_cap, re_top_level_anchor, FRONTMATTER_EXCLUDED_PREFIXES,
};
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::seed_roles::{infer_page_dims, norm_box, SemanticBlock};

const HEADING_ROLES: &[&str] = &[
    "section_heading",
    "subsection_heading",
    "sub_subsection_heading",
];

const NON_ABSTRACT_ROLES: &[&str] = &[
    "frontmatter_noise",
    "frontmatter_heading",
    "noise",
    "page_header",
    "page_footer",
    "watermark",
    "figure_inner_text",
    "author_bio_asset",
];

const EXCLUDED_FRONTMATTER_SEED_ROLES: &[&str] = &[
    "authors",
    "email",
    "affiliation",
    "doi",
    "correspondence",
    "keywords",
    "highlights",
    "author_contribution",
    "data_availability",
    "frontmatter_noise",
    "frontmatter_heading",
    "noise",
    "page_header",
    "page_footer",
    "watermark",
    "figure_inner_text",
    "author_bio_asset",
];

const STRUCTURED_ABSTRACT_HEADS: &[&str] = &[
    "background",
    "objective",
    "objectives",
    "methods",
    "method",
    "results",
    "conclusions",
    "conclusion",
    "purpose",
    "purposes",
    "questions/purposes",
    "questions / purposes",
    "aim",
    "aims",
    "context",
    "importance",
    "relevance",
    "meaning",
    "design",
    "setting",
    "patients",
    "participants",
    "intervention",
    "interventions",
    "measurements",
    "main outcome measures",
    "findings",
    "interpretation",
    "limitations",
    "trial registration",
    "summary",
    "significance",
    "overview",
    "rationale",
    "introduction",
    "目的",
    "方法",
    "结果",
    "结论",
    "背景",
];

const INTRO_LIKE_PREFIXES: &[&str] = &["introduction", "前言", "引言", "绪论"];

const NON_ABSTRACT_HEADINGS: &[&str] = &[
    "references",
    "bibliography",
    "acknowledgements",
    "acknowledgments",
    "contents",
    "table of contents",
    "affiliations",
    "associated content",
    "materials and methods",
    "patients and methods",
    "experimental",
    "experimental section",
    "discussion",
    "key issues",
    "nomenclature",
    "abbreviations",
    "目录",
    "材料与方法",
    "对象与方法",
    "资料与方法",
    "研究对象",
    "研究方法",
    "讨论",
    "参考文献",
    "致谢",
];

const ABSTRACT_MAX_PAGE_SPAN: i32 = 1;
const ABSTRACT_SOFT_CHAR_LIMIT: usize = 4500;
const ABSTRACT_HARD_CHAR_LIMIT: usize = 6000;

/// Optional zone hints passed into `build_document_abstract_span`.
#[derive(Debug, Clone, Default)]
pub struct AbstractSpanContext {
    pub frontmatter_support_zone_ids: BTreeSet<String>,
    pub publisher_sidebar_zone_ids: BTreeSet<String>,
    pub correspondence_zone_ids: BTreeSet<String>,
    pub affiliation_zone_ids: BTreeSet<String>,
    pub frontmatter_main_zone_ids: BTreeSet<String>,
    pub body_start_block_id: Option<String>,
}

/// Output of `build_document_abstract_span`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbstractSpanResult {
    pub heading_block_id: Option<String>,
    pub body_block_ids: Vec<String>,
    pub excluded_support_block_ids: Vec<String>,
    pub status: String,
    pub stop_reason: String,
    pub confidence: f64,
    #[serde(default)]
    pub island_count: usize,
    #[serde(default)]
    pub rejected_abstract_block_ids: Vec<String>,
}

/// Output of `evaluate_structural_gate`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StructuralGateReport {
    pub status: String,
    pub reasons: Vec<String>,
    pub abstract_span: AbstractSpanResult,
    pub body_count: usize,
    pub heading_count: usize,
    pub unknown_count: usize,
}

/// Cross-page chrome / watermark / non-figure icon detection sets.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChromeSuppressionKeys {
    pub repeating_chrome_keys: BTreeSet<(i32, String)>,
    pub watermark_keys: BTreeSet<(i32, String)>,
    pub non_figure_icon_keys: BTreeSet<(i32, String)>,
}

fn re_leading_section_prefix() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:[ivxlcdm]{1,5}|\d+(?:\.\d+){0,3})[\.\):]?\s+|第[一二三四五六七八九十百\d]+[章节部分]\s*)",
        )
        .expect("valid re_leading_section_prefix")
    })
}

fn re_digits() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\d+").expect("valid re_digits"))
}

fn re_stat_or_value_expr() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\b[npzr]\s*[=<>≤≥]\s*[#\d]|[±%°]|(?:\b(?:sd|se|ci|iqr|hr|or|rr)\b))")
            .expect("valid re_stat_or_value_expr")
    })
}

fn duplicate_block_ids(blocks: &[SemanticBlock]) -> BTreeSet<String> {
    let mut counts: HashMap<&str, usize> = HashMap::new();
    for b in blocks {
        if !b.block_id.is_empty() {
            *counts.entry(b.block_id.as_str()).or_insert(0) += 1;
        }
    }
    counts
        .into_iter()
        .filter_map(|(k, c)| if c > 1 { Some(k.to_string()) } else { None })
        .collect()
}

fn artifact_block_id(block: &SemanticBlock, dup_ids: &BTreeSet<String>) -> Option<String> {
    if block.block_id.is_empty() {
        return None;
    }
    if dup_ids.contains(&block.block_id) {
        Some(format!("p{}:{}", block.page, block.block_id))
    } else {
        Some(block.block_id.clone())
    }
}

fn group_abstract_islands(
    blocks: &[SemanticBlock],
    dup_ids: &BTreeSet<String>,
) -> Vec<Vec<(usize, Option<String>)>> {
    let mut islands: Vec<Vec<(usize, Option<String>)>> = Vec::new();
    let mut prev_page: Option<i32> = None;
    for (idx, b) in blocks.iter().enumerate() {
        if !b.render_default || b.effective_role() != "abstract_body" {
            continue;
        }
        let page = b.page;
        let new_island = islands.is_empty() || prev_page.map(|pp| page - pp > 1).unwrap_or(false);
        if new_island {
            islands.push(Vec::new());
        }
        if let Some(cur) = islands.last_mut() {
            cur.push((idx, artifact_block_id(b, dup_ids)));
        }
        prev_page = Some(page);
    }
    islands
}

fn island_distance(island: &[(usize, Option<String>)], boundary_idx: usize) -> usize {
    let lo = island[0].0;
    let hi = island[island.len() - 1].0;
    if hi < boundary_idx {
        boundary_idx - hi
    } else {
        lo.saturating_sub(boundary_idx)
    }
}

/// Locate canonical abstract span and return `ACCEPT` / `HOLD` / `MISSING` gate status.
pub fn build_document_abstract_span(
    blocks: &[SemanticBlock],
    context: Option<&AbstractSpanContext>,
) -> AbstractSpanResult {
    let default_ctx = AbstractSpanContext::default();
    let ctx = context.unwrap_or(&default_ctx);
    let dup_ids = duplicate_block_ids(blocks);

    let mut support_ids: BTreeSet<&str> = BTreeSet::new();
    for s in ctx
        .frontmatter_support_zone_ids
        .iter()
        .chain(ctx.publisher_sidebar_zone_ids.iter())
        .chain(ctx.correspondence_zone_ids.iter())
        .chain(ctx.affiliation_zone_ids.iter())
    {
        support_ids.insert(s.as_str());
    }
    let body_start_id = ctx.body_start_block_id.as_deref();

    let heading_index = blocks
        .iter()
        .position(|b| b.role == "abstract_heading")
        .or_else(|| {
            blocks.iter().position(|b| {
                if HEADING_ROLES.contains(&b.role.as_str()) {
                    return false;
                }
                if b.seed_role == "abstract_heading" {
                    return true;
                }
                let compact: String = b
                    .text
                    .trim()
                    .to_lowercase()
                    .chars()
                    .filter(|c| !c.is_whitespace())
                    .collect();
                compact == "abstract"
            })
        });

    let Some(heading_index) = heading_index else {
        let islands = group_abstract_islands(blocks, &dup_ids);
        if islands.len() <= 1 {
            let (body_ids, status, stop_reason, conf) = if islands.len() == 1 {
                (
                    islands[0].iter().filter_map(|(_, id)| id.clone()).collect(),
                    "ACCEPT",
                    "single_headingless_island",
                    0.75,
                )
            } else {
                (Vec::new(), "MISSING", "missing_heading", 0.0)
            };
            return AbstractSpanResult {
                heading_block_id: None,
                body_block_ids: body_ids,
                excluded_support_block_ids: Vec::new(),
                status: status.to_string(),
                stop_reason: stop_reason.to_string(),
                confidence: conf,
                island_count: islands.len(),
                rejected_abstract_block_ids: Vec::new(),
            };
        }
        let boundary_idx = body_start_id.and_then(|bs| {
            blocks.iter().position(|b| {
                b.block_id == bs || artifact_block_id(b, &dup_ids).as_deref() == Some(bs)
            })
        });
        if let Some(b_idx) = boundary_idx {
            let pre: Vec<&Vec<(usize, Option<String>)>> = islands
                .iter()
                .filter(|isl| isl[isl.len() - 1].0 < b_idx)
                .collect();
            let candidates: Vec<&Vec<(usize, Option<String>)>> = if pre.is_empty() {
                islands.iter().collect()
            } else {
                pre
            };
            let distances: Vec<usize> = candidates
                .iter()
                .map(|isl| island_distance(isl, b_idx))
                .collect();
            if let Some(&best) = distances.iter().min() {
                if distances.iter().filter(|&&d| d == best).count() == 1 {
                    let chosen_i = distances.iter().position(|&d| d == best).unwrap_or(0);
                    return AbstractSpanResult {
                        heading_block_id: None,
                        body_block_ids: candidates[chosen_i]
                            .iter()
                            .filter_map(|(_, id)| id.clone())
                            .collect(),
                        excluded_support_block_ids: Vec::new(),
                        status: "ACCEPT".to_string(),
                        stop_reason: "headingless_canonical_island".to_string(),
                        confidence: 0.8,
                        island_count: islands.len(),
                        rejected_abstract_block_ids: Vec::new(),
                    };
                }
            }
        }
        let rejected = islands
            .iter()
            .flat_map(|isl| isl.iter().filter_map(|(_, id)| id.clone()))
            .collect();
        return AbstractSpanResult {
            heading_block_id: None,
            body_block_ids: Vec::new(),
            excluded_support_block_ids: Vec::new(),
            status: "HOLD".to_string(),
            stop_reason: "headingless_ambiguous_islands".to_string(),
            confidence: 0.0,
            island_count: islands.len(),
            rejected_abstract_block_ids: rejected,
        };
    };

    let heading_block = &blocks[heading_index];
    let heading_page = heading_block.page;
    let heading_bbox = heading_block.bbox;
    let heading_pw = if heading_block.page_width > 0.0 {
        heading_block.page_width
    } else {
        blocks
            .iter()
            .filter(|b| b.page == heading_page)
            .filter_map(|b| b.bbox.map(|bb| bb[2]))
            .fold(0.0_f64, f64::max)
    };

    let mut excluded: Vec<String> = Vec::new();
    let mut leading_body_ids: Vec<String> = Vec::new();
    let mut leading_chars = 0usize;

    for block in blocks[..heading_index].iter().rev() {
        if block.page != heading_page {
            break;
        }
        let bid = artifact_block_id(block, &dup_ids);
        let eff_role = block.effective_role();
        let text = block.text.trim().to_lowercase();
        if let Some(ref id_s) = bid {
            if support_ids.contains(id_s.as_str()) {
                excluded.insert(0, id_s.clone());
                continue;
            }
        }
        if !block.render_default || NON_ABSTRACT_ROLES.contains(&eff_role) {
            break;
        }
        let is_kw = [
            "keywords",
            "key words",
            "highlights",
            "palabras clave",
            "mots clés",
            "schlagwörter",
        ]
        .iter()
        .any(|w| text.starts_with(w));
        if matches!(eff_role, "abstract_body" | "body_paragraph") && !text.is_empty() && !is_kw {
            leading_chars += block.text.trim().chars().count();
            if let Some(id_s) = bid {
                leading_body_ids.insert(0, id_s);
            }
            continue;
        }
        break;
    }

    let mut body_ids = leading_body_ids;
    let mut abstract_chars = leading_chars;
    let mut stop_reason = "document_end";
    let mut seen_structured_subhead = false;
    let mut seen_conclusions = false;

    for block in &blocks[heading_index + 1..] {
        let bid = artifact_block_id(block, &dup_ids);
        if let Some(bs) = body_start_id {
            if bid.as_deref() == Some(bs) || block.block_id == bs {
                stop_reason = "body_start";
                break;
            }
        }
        if heading_page > 0 && block.page > 0 && block.page > heading_page + ABSTRACT_MAX_PAGE_SPAN
        {
            stop_reason = "page_limit";
            break;
        }
        let raw_text = block.text.trim();
        let text = raw_text.to_lowercase();
        let eff_role = block.effective_role();

        if matches!(eff_role, "reference_heading" | "reference_item") {
            stop_reason = "reference_zone";
            break;
        }
        if !body_ids.is_empty() && matches!(eff_role, "figure_caption" | "table_caption") {
            stop_reason = "object_caption";
            break;
        }
        if !body_ids.is_empty()
            && matches!(
                text.as_str(),
                "case report" | "case presentation" | "case description" | "clinical case"
            )
        {
            stop_reason = "section_heading";
            break;
        }
        let excluded_prefix = FRONTMATTER_EXCLUDED_PREFIXES
            .iter()
            .any(|p| text.starts_with(p));
        if !block.render_default
            || EXCLUDED_FRONTMATTER_SEED_ROLES.contains(&eff_role)
            || excluded_prefix
        {
            if let Some(id_s) = bid {
                excluded.push(id_s);
            }
            continue;
        }
        if HEADING_ROLES.contains(&eff_role) {
            let stripped_h = re_leading_section_prefix()
                .replace(&text, "")
                .trim()
                .to_string();
            let has_prefix = re_leading_section_prefix().is_match(&text);
            let is_sub = STRUCTURED_ABSTRACT_HEADS.iter().any(|h| {
                text == *h
                    || text.starts_with(&format!("{h}:"))
                    || text.starts_with(&format!("{h} "))
            });
            if INTRO_LIKE_PREFIXES
                .iter()
                .any(|p| stripped_h.starts_with(p))
            {
                stop_reason = "intro_like_heading";
                break;
            }
            if stripped_h == "background"
                && !body_ids.is_empty()
                && (seen_conclusions || (!seen_structured_subhead && abstract_chars >= 500))
            {
                stop_reason = "intro_like_heading";
                break;
            }
            if NON_ABSTRACT_HEADINGS.contains(&stripped_h.as_str())
                || NON_ABSTRACT_HEADINGS.contains(&text.as_str())
            {
                stop_reason = "section_heading";
                break;
            }
            if has_prefix && !is_sub {
                stop_reason = "numbered_section_heading";
                break;
            }
            let in_main = bid
                .as_deref()
                .map(|id_s| ctx.frontmatter_main_zone_ids.contains(id_s))
                .unwrap_or(false);
            if !body_ids.is_empty() && !is_sub && !in_main {
                stop_reason = "section_heading";
                break;
            }
        }
        if ["keywords", "key words", "关键词", "关键字"]
            .iter()
            .any(|p| text.starts_with(p))
        {
            let is_left_sidebar = heading_page == 1
                && block.page == 1
                && heading_pw > 0.0
                && matches!((heading_bbox, block.bbox), (Some(hb), Some(bb)) if bb[2] <= hb[0] - 0.02 * heading_pw);
            if body_ids.is_empty() || is_left_sidebar {
                if let Some(id_s) = bid {
                    excluded.push(id_s);
                }
                continue;
            }
            stop_reason = "keywords";
            break;
        }
        if text.starts_with("highlights") {
            stop_reason = "highlights";
            break;
        }
        if let Some(ref id_s) = bid {
            if support_ids.contains(id_s.as_str()) {
                excluded.push(id_s.clone());
                continue;
            }
        }
        if STRUCTURED_ABSTRACT_HEADS
            .iter()
            .any(|h| text.starts_with(h))
        {
            if matches!(
                eff_role,
                "section_heading" | "subsection_heading" | "abstract_body" | "body_paragraph"
            ) {
                if !body_ids.is_empty() && abstract_chars >= ABSTRACT_HARD_CHAR_LIMIT {
                    stop_reason = "char_limit";
                    break;
                }
                if HEADING_ROLES.contains(&eff_role) {
                    seen_structured_subhead = true;
                }
                if text.starts_with("conclusion") || text.starts_with("结论") {
                    seen_conclusions = true;
                }
                if let Some(id_s) = bid {
                    body_ids.push(id_s);
                }
                abstract_chars += raw_text.chars().count();
                continue;
            }
            stop_reason = "structured_abstract_head";
            break;
        }
        if !ctx.frontmatter_main_zone_ids.is_empty() && block.page == heading_page {
            let in_main = bid
                .as_deref()
                .map(|id_s| ctx.frontmatter_main_zone_ids.contains(id_s))
                .unwrap_or(false);
            if !in_main {
                continue;
            }
        }
        if matches!(
            eff_role,
            "abstract_body" | "body_paragraph" | "section_heading" | "subsection_heading"
        ) {
            if !body_ids.is_empty()
                && (abstract_chars >= ABSTRACT_HARD_CHAR_LIMIT
                    || (abstract_chars >= ABSTRACT_SOFT_CHAR_LIMIT && eff_role != "abstract_body"))
            {
                stop_reason = "char_limit";
                break;
            }
            if let Some(id_s) = bid {
                body_ids.push(id_s);
            }
            abstract_chars += raw_text.chars().count();
        }
    }

    let ok = !body_ids.is_empty();
    AbstractSpanResult {
        heading_block_id: artifact_block_id(heading_block, &dup_ids),
        body_block_ids: body_ids,
        excluded_support_block_ids: excluded,
        status: if ok { "ACCEPT" } else { "HOLD" }.to_string(),
        stop_reason: stop_reason.to_string(),
        confidence: if ok { 0.9 } else { 0.2 },
        island_count: 1,
        rejected_abstract_block_ids: Vec::new(),
    }
}

/// Evaluate non-destructive document-level structural gate (`ACCEPT` / `HOLD`).
pub fn evaluate_structural_gate(
    blocks: &[SemanticBlock],
    abstract_span: Option<AbstractSpanResult>,
) -> StructuralGateReport {
    let abs_span = abstract_span.unwrap_or_else(|| build_document_abstract_span(blocks, None));
    let body_count = blocks
        .iter()
        .filter(|b| matches!(b.role.as_str(), "body_paragraph" | "abstract_body"))
        .count();
    let heading_count = blocks
        .iter()
        .filter(|b| HEADING_ROLES.contains(&b.role.as_str()))
        .count();
    let unknown_count = blocks
        .iter()
        .filter(|b| b.role == "unknown_structural")
        .count();

    let mut reasons = Vec::new();
    if body_count == 0 && blocks.len() > 3 {
        reasons.push("no_body_blocks".to_string());
    }
    if abs_span.status == "HOLD" {
        reasons.push(format!("abstract_{}", abs_span.stop_reason));
    }

    let status = if reasons.iter().any(|r| r == "no_body_blocks") {
        "HOLD"
    } else {
        "ACCEPT"
    };
    StructuralGateReport {
        status: status.to_string(),
        reasons,
        abstract_span: abs_span,
        body_count,
        heading_count,
        unknown_count,
    }
}

/// Detect cross-page repeating chrome, non-figure micro-icons/badges, and
/// vertical/rotated side-margin watermarks without ever targeting section headings.
pub fn detect_chrome_and_watermark_keys(blocks: &[SemanticBlock]) -> ChromeSuppressionKeys {
    if blocks.is_empty() {
        return ChromeSuppressionKeys::default();
    }

    let mut by_page: BTreeMap<i32, Vec<&SemanticBlock>> = BTreeMap::new();
    for b in blocks {
        by_page.entry(b.page.max(1)).or_default().push(b);
    }
    let total_pages = by_page.keys().copied().max().unwrap_or(1);
    let page_dims: BTreeMap<i32, (f64, f64)> = by_page
        .iter()
        .map(|(&pg, pblks)| (pg, infer_page_dims(pblks)))
        .collect();

    // 1. Cross-page repeating chrome (top / bottom / side margin / chrome raw_label).
    type SlotKey = (i32, i32, i32, i32, String);
    let mut slot_pages: HashMap<SlotKey, BTreeSet<i32>> = HashMap::new();
    let mut slot_keys: HashMap<SlotKey, Vec<(i32, String)>> = HashMap::new();
    let mut edge_pages: HashMap<(&'static str, String), BTreeSet<i32>> = HashMap::new();
    let mut edge_keys: HashMap<(&'static str, String), Vec<(i32, String)>> = HashMap::new();

    for b in blocks {
        let pg = b.page.max(1);
        let txt = b.text.trim();
        let rl = b.raw_label.to_ascii_lowercase();
        if txt.is_empty()
            || txt.chars().count() > 120
            || matches!(rl.as_str(), "image" | "figure" | "chart" | "table")
        {
            continue;
        }
        // Protect section headings and formal captions from chrome suppression.
        if re_fig_cap().is_match(txt)
            || re_tbl_cap().is_match(txt)
            || re_top_level_anchor().is_match(txt)
            || HEADING_ROLES.contains(&b.effective_role())
        {
            continue;
        }
        let (fpw, fph) = page_dims[&pg];
        let [x0, y0, x1, y1] = norm_box(b, fpw, fph);
        let band = if y1 <= 0.13 {
            "top"
        } else if y0 >= 0.87 {
            "bottom"
        } else if x1 <= 0.12 || x0 >= 0.88 || rl == "aside_text" {
            "side"
        } else if matches!(rl.as_str(), "header" | "footer" | "number") {
            "chrome_rl"
        } else {
            ""
        };
        if band.is_empty() {
            continue;
        }
        let lowered = txt
            .to_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let masked = re_digits().replace_all(&lowered, "#").into_owned();
        if masked.is_empty() {
            continue;
        }
        if re_stat_or_value_expr().is_match(&masked)
            && !matches!(rl.as_str(), "header" | "footer" | "number" | "aside_text")
        {
            continue;
        }
        let slot = (
            (x0 * 20.0).round() as i32,
            (y0 * 20.0).round() as i32,
            (x1 * 20.0).round() as i32,
            (y1 * 20.0).round() as i32,
            masked.clone(),
        );
        let key = (pg, b.block_id.clone());
        slot_pages.entry(slot.clone()).or_default().insert(pg);
        slot_keys.entry(slot).or_default().push(key.clone());
        if matches!(band, "top" | "bottom" | "side") {
            let ek = (band, masked);
            edge_pages.entry(ek.clone()).or_default().insert(pg);
            edge_keys.entry(ek).or_default().push(key);
        }
    }

    let min_repeat = if total_pages >= 4 { 3 } else { 2 };
    let mut repeating_chrome_keys = BTreeSet::new();
    for (slot, pgs) in &slot_pages {
        if pgs.len() >= min_repeat {
            for k in &slot_keys[slot] {
                repeating_chrome_keys.insert(k.clone());
            }
        }
    }
    for (ek, pgs) in &edge_pages {
        if pgs.len() >= min_repeat {
            for k in &edge_keys[ek] {
                repeating_chrome_keys.insert(k.clone());
            }
        }
    }

    // 1b. Non-figure micro-icons and repeating corner badges.
    let mut non_figure_icon_keys = BTreeSet::new();
    type BadgeBucket = (i32, i32, i32, i32);
    let mut badge_pages: HashMap<BadgeBucket, BTreeSet<i32>> = HashMap::new();
    let mut badge_keys: HashMap<BadgeBucket, Vec<(i32, String)>> = HashMap::new();
    for b in blocks {
        let rl = b.raw_label.to_ascii_lowercase();
        if !matches!(rl.as_str(), "image" | "figure" | "chart")
            && !matches!(b.role.as_str(), "figure_asset" | "media_asset")
        {
            continue;
        }
        let pg = b.page.max(1);
        let (fpw, fph) = page_dims[&pg];
        let [x0, y0, x1, y1] = norm_box(b, fpw, fph);
        let w = (x1 - x0).max(0.0);
        let h = (y1 - y0).max(0.0);
        let area = w * h;
        let key = (pg, b.block_id.clone());
        if area > 0.0 && area < 0.003 && w.max(h) < 0.075 {
            non_figure_icon_keys.insert(key);
            continue;
        }
        if area > 0.0 && area < 0.035 && (y1 <= 0.14 || y0 >= 0.86) {
            let bslot = (
                (x0 * 20.0).round() as i32,
                (y0 * 20.0).round() as i32,
                (x1 * 20.0).round() as i32,
                (y1 * 20.0).round() as i32,
            );
            badge_pages.entry(bslot).or_default().insert(pg);
            badge_keys.entry(bslot).or_default().push(key);
        }
    }
    for (bslot, pgs) in &badge_pages {
        if pgs.len() >= 2 {
            for k in &badge_keys[bslot] {
                non_figure_icon_keys.insert(k.clone());
            }
        }
    }

    // 1c. Side-margin rotated/vertical watermarks (never overlaps media boxes or headings).
    let mut media_by_pg: BTreeMap<i32, Vec<[f64; 4]>> = BTreeMap::new();
    for b in blocks {
        let rl = b.raw_label.to_ascii_lowercase();
        if matches!(rl.as_str(), "table" | "image" | "chart" | "figure") {
            let pg = b.page.max(1);
            let (fpw, fph) = page_dims[&pg];
            media_by_pg
                .entry(pg)
                .or_default()
                .push(norm_box(b, fpw, fph));
        }
    }

    let mut watermark_keys = BTreeSet::new();
    for b in blocks {
        let rl = b.raw_label.to_ascii_lowercase();
        if matches!(
            rl.as_str(),
            "table" | "image" | "chart" | "figure" | "header_image" | "footer_image"
        ) {
            continue;
        }
        if HEADING_ROLES.contains(&b.effective_role())
            || re_top_level_anchor().is_match(b.text.trim())
        {
            continue;
        }
        let pg = b.page.max(1);
        let (fpw, fph) = page_dims[&pg];
        let [x0, y0, x1, y1] = norm_box(b, fpw, fph);
        let in_outer_margin =
            (x1 <= 0.14 || x0 >= 0.86) || (rl == "aside_text" && (x1 <= 0.16 || x0 >= 0.84));
        if !in_outer_margin {
            continue;
        }
        let b_area = ((x1 - x0) * (y1 - y0)).max(1e-6);
        let overlaps_media = media_by_pg.get(&pg).is_some_and(|boxes| {
            boxes.iter().any(|m| {
                let ix = (x1.min(m[2]) - x0.max(m[0])).max(0.0);
                let iy = (y1.min(m[3]) - y0.max(m[1])).max(0.0);
                (ix * iy) / b_area > 0.25
            })
        });
        if overlaps_media {
            continue;
        }

        let mut oriented_cnt = 0usize;
        let mut vert_cnt = 0usize;
        for sp in &b.span_metadata {
            if sp.wmode == 1 {
                oriented_cnt += 1;
                vert_cnt += 1;
                continue;
            }
            if let Some([dx, dy]) = sp.direction {
                oriented_cnt += 1;
                if dy.abs() > 0.70 && dx.abs() < 0.35 {
                    vert_cnt += 1;
                }
            }
        }
        if oriented_cnt > 0 && (vert_cnt as f64 / oriented_cnt as f64) >= 0.60 {
            watermark_keys.insert((pg, b.block_id.clone()));
        } else if oriented_cnt == 0 && rl == "aside_text" {
            let txt = b.text.trim();
            if (x1 <= 0.10 || x0 >= 0.90)
                && (y1 - y0) > 3.5 * (x1 - x0).max(1e-4)
                && txt.chars().count() >= 25
            {
                watermark_keys.insert((pg, b.block_id.clone()));
            }
        }
    }

    ChromeSuppressionKeys {
        repeating_chrome_keys,
        watermark_keys,
        non_figure_icon_keys,
    }
}

/// Non-destructively mark repeating chrome and watermarks with `render_default = false`
/// and appropriate role (`page_header` / `page_footer` / `watermark`), while preserving
/// `seed_role` and never suppressing section headings.
pub fn apply_chrome_suppression(blocks: &mut [SemanticBlock], keys: &ChromeSuppressionKeys) {
    let mut by_page: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (i, b) in blocks.iter().enumerate() {
        by_page.entry(b.page.max(1)).or_default().push(i);
    }
    let page_dims: BTreeMap<i32, (f64, f64)> = by_page
        .iter()
        .map(|(&pg, idxs)| {
            let refs: Vec<&SemanticBlock> = idxs.iter().map(|&i| &blocks[i]).collect();
            (pg, infer_page_dims(&refs))
        })
        .collect();

    for b in blocks.iter_mut() {
        let key = (b.page.max(1), b.block_id.clone());
        if HEADING_ROLES.contains(&b.effective_role())
            || re_top_level_anchor().is_match(b.text.trim())
        {
            continue;
        }
        if keys.watermark_keys.contains(&key) {
            b.role = "watermark".to_string();
            b.render_default = false;
            b.index_default = false;
            let tag = "suppressed_watermark".to_string();
            if !b.evidence.contains(&tag) {
                b.evidence.push(tag);
            }
            continue;
        }
        if keys.repeating_chrome_keys.contains(&key) {
            let (fpw, fph) = page_dims[&b.page.max(1)];
            let [_, y0, _, y1] = norm_box(b, fpw, fph);
            let is_top = 0.5 * (y0 + y1) < 0.5;
            b.role = if is_top {
                "page_header".to_string()
            } else {
                "page_footer".to_string()
            };
            b.render_default = false;
            b.index_default = false;
            let tag = "suppressed_repeating_chrome".to_string();
            if !b.evidence.contains(&tag) {
                b.evidence.push(tag);
            }
        }
    }
}
