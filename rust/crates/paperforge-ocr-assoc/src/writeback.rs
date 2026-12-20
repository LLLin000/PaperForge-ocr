//! Cross-type media asset conflict resolution and Seam-4 object writeback.
//!
//! Mirrors `paperforge_ocr.association.figures.inventory.resolve_media_asset_conflicts`,
//! `tag_figure_contained_text`, and `paperforge_ocr.association.writeback.apply_object_writebacks`.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use regex::Regex;
use serde::{Deserialize, Serialize};

const LEAK_ROLES: &[&str] = &[
    "body_paragraph",
    "section_heading",
    "subsection_heading",
    "sub_subsection_heading",
    "backmatter_heading",
    "backmatter_body",
    "tail_candidate_body",
    "footnote",
    "structured_insert",
    "non_body_insert",
    "frontmatter_noise",
    "figure_inner_text",
];

const PROTECTED_ROLES: &[&str] = &[
    "reference_item",
    "reference_heading",
    "section_heading",
    "subsection_heading",
    "sub_subsection_heading",
    "abstract_heading",
    "display_formula",
    "paper_title",
    "authors",
    "author_bio",
    "footnote",
    "table_cell",
    "table_caption",
    "figure_caption",
];

const PROSE_ROLES: &[&str] = &[
    "body_paragraph",
    "section_heading",
    "subsection_heading",
    "sub_subsection_heading",
    "backmatter_heading",
    "backmatter_body",
    "tail_candidate_body",
];

fn panel_label_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\(?[A-Za-z]\)?[.:]?$").expect("valid panel label regex"))
}

fn sentence_punct_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r#"[.!?]+(?:\s|$|["'\)\]])"#).expect("valid sentence regex"))
}

/// Structured block participating in conflict resolution and Seam-4 writeback.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct StructuredBlock {
    pub block_id: String,
    #[serde(default = "default_page_one")]
    pub page: i32,
    #[serde(default)]
    pub bbox: Vec<f64>,
    #[serde(default)]
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed_role: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub role_candidate: Option<String>,
    #[serde(default)]
    pub raw_label: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub page_width: f64,
    #[serde(default)]
    pub page_height: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_family_hint: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_family: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub font_size: Option<f64>,
    #[serde(default)]
    pub render_default: Option<bool>,
    #[serde(default)]
    pub index_default: Option<bool>,
    #[serde(default, rename = "_in_visual_container")]
    pub in_visual_container: bool,
    #[serde(default, rename = "_figure_contained")]
    pub figure_contained: bool,
    #[serde(default, rename = "_fallback_figure_proximity")]
    pub fallback_figure_proximity: bool,
    #[serde(default, rename = "_excluded_from_figure_inventory")]
    pub excluded_from_figure_inventory: bool,
    #[serde(
        default,
        rename = "_container_bbox",
        skip_serializing_if = "Option::is_none"
    )]
    pub container_bbox: Option<Vec<f64>>,
    #[serde(
        default,
        rename = "_object_owner_family",
        skip_serializing_if = "Option::is_none"
    )]
    pub object_owner_family: Option<String>,
    #[serde(
        default,
        rename = "_object_owner_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub object_owner_id: Option<String>,
    #[serde(
        default,
        rename = "_object_owner_role",
        skip_serializing_if = "Option::is_none"
    )]
    pub object_owner_role: Option<String>,
    #[serde(
        default,
        rename = "_object_association_reason",
        skip_serializing_if = "Option::is_none"
    )]
    pub object_association_reason: Option<String>,
    #[serde(
        default,
        rename = "_object_writeback_phase",
        skip_serializing_if = "Option::is_none"
    )]
    pub object_writeback_phase: Option<String>,
    #[serde(
        default,
        rename = "_object_consumed",
        skip_serializing_if = "Option::is_none"
    )]
    pub object_consumed: Option<bool>,
    #[serde(
        default,
        rename = "_owning_asset_block_id",
        skip_serializing_if = "Option::is_none"
    )]
    pub owning_asset_block_id: Option<String>,
    #[serde(
        default,
        rename = "_demoted_reason",
        skip_serializing_if = "Option::is_none"
    )]
    pub demoted_reason: Option<String>,
    #[serde(default, rename = "_asset_is_table_scored")]
    pub asset_is_table_scored: bool,
    #[serde(default, rename = "_has_vector_table")]
    pub has_vector_table: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub table_probability: Option<f64>,
}

fn default_page_one() -> i32 {
    1
}

/// Asset entry inside a matched figure.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct MatchedAsset {
    pub block_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<i32>,
    #[serde(default)]
    pub bbox: Vec<f64>,
}

/// Matched figure inventory entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FigureEntry {
    pub figure_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub legend_page: Option<i32>,
    #[serde(default)]
    pub legend_block_id: String,
    #[serde(default)]
    pub text: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub figure_number: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub namespace: Option<String>,
    #[serde(default)]
    pub matched_assets: Vec<MatchedAsset>,
    #[serde(default)]
    pub asset_block_ids: Vec<String>,
    #[serde(default)]
    pub asset_pages: Vec<i32>,
    #[serde(default)]
    pub cluster_bbox: Vec<f64>,
    #[serde(default)]
    pub crop_bbox: Vec<f64>,
    #[serde(default)]
    pub asset_bbox: Vec<f64>,
    #[serde(default)]
    pub match_score: f64,
    #[serde(default)]
    pub consumed_block_ids: Vec<String>,
    #[serde(default)]
    pub associated_text_block_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub association_status: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hold_reason: Option<String>,
}

/// Unresolved figure cluster entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct UnresolvedCluster {
    #[serde(default)]
    pub cluster_id: String,
    #[serde(default)]
    pub page: i32,
    #[serde(default)]
    pub crop_bbox: Vec<f64>,
    #[serde(default)]
    pub cluster_bbox: Vec<f64>,
    #[serde(default)]
    pub associated_text_block_ids: Vec<String>,
    #[serde(default)]
    pub consumed_block_ids: Vec<String>,
}

/// One segment belonging to a (potentially cross-page) table entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TableSegment {
    pub page: i32,
    pub asset_block_id: String,
    #[serde(default)]
    pub asset_bbox: Vec<f64>,
    #[serde(default)]
    pub is_continuation: bool,
}

/// Table inventory entry.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TableEntry {
    pub table_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub page: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub asset_page: Option<i32>,
    #[serde(default)]
    pub caption_block_id: String,
    #[serde(default)]
    pub caption_text: String,
    #[serde(default)]
    pub asset_block_id: String,
    #[serde(default)]
    pub asset_bbox: Vec<f64>,
    #[serde(default)]
    pub render_bbox: Vec<f64>,
    #[serde(default)]
    pub segments: Vec<TableSegment>,
    #[serde(default)]
    pub has_asset: bool,
    #[serde(default)]
    pub is_continuation: bool,
    #[serde(default)]
    pub match_score: f64,
    #[serde(default)]
    pub match_status: String,
    #[serde(default)]
    pub consumed_block_ids: Vec<String>,
}

/// Resolution record for one cross-type contested asset.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConflictResolution {
    pub page: i32,
    pub block_id: String,
    pub winner: String,
    pub reason: String,
    #[serde(default)]
    pub figure_evidence: f64,
    #[serde(default)]
    pub table_evidence: f64,
}

/// Ownership conflict entry reported when dual ownership remains.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct OwnershipConflict {
    pub page: i32,
    pub block_id: String,
    pub conflict_type: String,
    pub owners: Vec<String>,
}

/// Figure inventory container.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct FigureInventory {
    #[serde(default)]
    pub matched_figures: Vec<FigureEntry>,
    #[serde(default)]
    pub held_figures: Vec<FigureEntry>,
    #[serde(default)]
    pub unresolved_clusters: Vec<UnresolvedCluster>,
    #[serde(default)]
    pub official_figure_count: usize,
    #[serde(default)]
    pub ownership_resolutions: Vec<ConflictResolution>,
    #[serde(default)]
    pub ownership_conflicts: Vec<OwnershipConflict>,
}

/// Table inventory container.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct TableInventory {
    #[serde(default)]
    pub tables: Vec<TableEntry>,
    #[serde(default)]
    pub official_table_count: usize,
}

/// Writeback claim record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OwnershipClaim {
    pub owner_family: String,
    pub owner_id: String,
    pub owner_role: String,
    pub association_reason: String,
    pub confidence: f64,
    pub source_phase: String,
    pub source_block_ids: Vec<String>,
}

/// One applied writeback entry.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AppliedWriteback {
    pub block_id: String,
    pub role: String,
}

/// One skipped writeback entry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SkippedWriteback {
    pub block_id: String,
    pub score: f64,
    pub reason: String,
}

/// Summary report returned by [`apply_object_writebacks`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct WritebackReport {
    pub claims: Vec<OwnershipClaim>,
    pub applied: Vec<AppliedWriteback>,
    pub skipped: Vec<SkippedWriteback>,
    pub conflicts: Vec<OwnershipConflict>,
    pub consumed_block_ids: BTreeMap<String, Vec<String>>,
    pub applied_count: usize,
}

// ---------------------------------------------------------------------------
// Internal geometry / helper routines
// ---------------------------------------------------------------------------

fn cluster_bbox_of(boxes: &[&[f64]]) -> Vec<f64> {
    let first = boxes[0];
    let (mut x0, mut y0, mut x1, mut y1) = (first[0], first[1], first[2], first[3]);
    for b in &boxes[1..] {
        x0 = x0.min(b[0]);
        y0 = y0.min(b[1]);
        x1 = x1.max(b[2]);
        y1 = y1.max(b[3]);
    }
    vec![x0, y0, x1, y1]
}

fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

fn bbox_gap(bb: &[f64], reg: &[f64]) -> (f64, f64) {
    let xg = (bb[0] - reg[2]).max(reg[0] - bb[2]).max(0.0);
    let yg = (bb[1] - reg[3]).max(reg[1] - bb[3]).max(0.0);
    (xg, yg)
}

fn edge_gap(cap_box: &[f64], asset_box: &[f64], page_height: f64) -> Option<f64> {
    if cap_box.len() < 4 || asset_box.len() < 4 || page_height <= 0.0 {
        return None;
    }
    let gap = (asset_box[1] - cap_box[3])
        .max(cap_box[1] - asset_box[3])
        .max(0.0);
    Some(gap / page_height)
}

fn is_contained(bb: &[f64], reg: &[f64]) -> bool {
    if bb.len() < 4 || reg.len() < 4 {
        return false;
    }
    let (bx1, by1, bx2, by2) = (bb[0], bb[1], bb[2], bb[3]);
    let (rx1, ry1, rx2, ry2) = (reg[0], reg[1], reg[2], reg[3]);
    let block_w = bx2 - bx1;
    let region_w = rx2 - rx1;
    if block_w > region_w * 0.95 {
        return false;
    }
    let cx = 0.5 * (bx1 + bx2);
    let cy = 0.5 * (by1 + by2);
    if !(rx1 <= cx && cx <= rx2 && ry1 <= cy && cy <= ry2) {
        return false;
    }
    let ow = (bx2.min(rx2) - bx1.max(rx1)).max(0.0);
    let oh = (by2.min(ry2) - by1.max(ry1)).max(0.0);
    let area = (block_w * (by2 - by1)).max(1e-6);
    (ow * oh) / area >= 0.85
}

fn infer_page_dims(blocks: &[&StructuredBlock]) -> (f64, f64) {
    let mut pw = 0.0f64;
    let mut ph = 0.0f64;
    for b in blocks {
        if b.page_width > pw {
            pw = b.page_width;
        }
        if b.page_height > ph {
            ph = b.page_height;
        }
    }
    if pw <= 0.0 {
        pw = blocks
            .iter()
            .filter_map(|b| b.bbox.get(2).copied())
            .fold(1.0, f64::max);
    }
    if ph <= 0.0 {
        ph = blocks
            .iter()
            .filter_map(|b| b.bbox.get(3).copied())
            .fold(1.0, f64::max);
    }
    (pw, ph)
}

fn figure_asset_page(fig: &FigureEntry, asset: Option<&MatchedAsset>) -> i32 {
    if let Some(a) = asset {
        if let Some(p) = a.page {
            return p;
        }
    }
    for a in &fig.matched_assets {
        if let Some(p) = a.page {
            return p;
        }
    }
    if let Some(&p) = fig.asset_pages.first() {
        return p;
    }
    fig.page.unwrap_or(0)
}

fn figure_asset_pages(fig: &FigureEntry) -> Vec<i32> {
    let mut pages = Vec::new();
    for a in &fig.matched_assets {
        if let Some(p) = a.page {
            if p > 0 && !pages.contains(&p) {
                pages.push(p);
            }
        }
    }
    for &p in &fig.asset_pages {
        if p > 0 && !pages.contains(&p) {
            pages.push(p);
        }
    }
    if pages.is_empty() {
        let p = fig.page.unwrap_or(0);
        if p > 0 {
            pages.push(p);
        }
    }
    pages
}

fn figure_page_bbox(fig: &FigureEntry, page: i32) -> Option<Vec<f64>> {
    let boxes: Vec<&[f64]> = fig
        .matched_assets
        .iter()
        .filter(|a| a.page.is_none_or(|p| p == page) && a.bbox.len() >= 4)
        .map(|a| &a.bbox[..4])
        .collect();
    if !boxes.is_empty() {
        return Some(cluster_bbox_of(&boxes));
    }
    if fig.cluster_bbox.len() >= 4 {
        return Some(fig.cluster_bbox[..4].to_vec());
    }
    if fig.asset_bbox.len() >= 4 {
        return Some(fig.asset_bbox[..4].to_vec());
    }
    None
}

fn figure_asset_bboxes(fig: &FigureEntry, page: i32) -> Vec<(String, Vec<f64>)> {
    fig.matched_assets
        .iter()
        .filter(|a| a.page.is_none_or(|p| p == page) && a.bbox.len() >= 4)
        .map(|a| (a.block_id.clone(), a.bbox[..4].to_vec()))
        .collect()
}

fn figure_asset_keys(fig: &FigureEntry) -> BTreeSet<(i32, String)> {
    let mut keys = BTreeSet::new();
    let default_pg = figure_asset_page(fig, None);
    let mut seen_ids = BTreeSet::new();
    for a in &fig.matched_assets {
        let ap = a.page.unwrap_or(default_pg);
        keys.insert((ap, a.block_id.clone()));
        seen_ids.insert(a.block_id.as_str());
    }
    for bid in &fig.asset_block_ids {
        if !seen_ids.contains(bid.as_str()) {
            keys.insert((default_pg, bid.clone()));
        }
    }
    keys
}

fn table_asset_keys(tbl: &TableEntry) -> Vec<(i32, String)> {
    let mut keys = Vec::new();
    let mut seen = BTreeSet::new();
    if tbl.has_asset && !tbl.asset_block_id.is_empty() {
        let seg_pg = tbl.segments.first().map(|s| s.page);
        let ap = tbl.asset_page.or(seg_pg).or(tbl.page).unwrap_or(0);
        let k = (ap, tbl.asset_block_id.clone());
        seen.insert(k.clone());
        keys.push(k);
    }
    for seg in &tbl.segments {
        if !seg.asset_block_id.is_empty() {
            let k = (seg.page, seg.asset_block_id.clone());
            if seen.insert(k.clone()) {
                keys.push(k);
            }
        }
    }
    keys
}

fn strip_asset_from_figure(fig: &mut FigureEntry, target: &(i32, String)) -> bool {
    let default_pg = figure_asset_page(fig, None);
    fig.matched_assets
        .retain(|a| &(a.page.unwrap_or(default_pg), a.block_id.clone()) != target);

    let default_id_pg = if fig.asset_pages.len() == 1 {
        fig.asset_pages[0]
    } else {
        fig.page.unwrap_or(0)
    };
    if !fig.matched_assets.is_empty() {
        let mut ids = Vec::new();
        let mut seen = BTreeSet::new();
        for a in &fig.matched_assets {
            if seen.insert(a.block_id.clone()) {
                ids.push(a.block_id.clone());
            }
        }
        fig.asset_block_ids = ids;
        let boxes: Vec<&[f64]> = fig
            .matched_assets
            .iter()
            .filter(|a| a.bbox.len() >= 4)
            .map(|a| &a.bbox[..4])
            .collect();
        if !boxes.is_empty() {
            let cb = cluster_bbox_of(&boxes);
            fig.cluster_bbox = cb.clone();
            fig.crop_bbox = cb;
        }
        let mut pgs: Vec<i32> = fig
            .matched_assets
            .iter()
            .map(|a| a.page.unwrap_or(default_pg))
            .filter(|&p| p > 0)
            .collect();
        pgs.sort_unstable();
        pgs.dedup();
        fig.asset_pages = pgs;
    } else {
        fig.asset_block_ids
            .retain(|bid| &(default_id_pg, bid.clone()) != target);
        if fig.asset_block_ids.is_empty() {
            fig.cluster_bbox.clear();
            fig.crop_bbox.clear();
        }
    }
    fig.consumed_block_ids
        .retain(|bid| &(default_id_pg, bid.clone()) != target);
    !fig.matched_assets.is_empty() || !fig.asset_block_ids.is_empty()
}

fn withdraw_table_asset(tbl: &mut TableEntry, old_block_id: &str) {
    tbl.asset_block_id.clear();
    tbl.asset_bbox.clear();
    tbl.render_bbox.clear();
    tbl.segments.clear();
    tbl.match_score = 0.0;
    tbl.match_status = "ambiguous".to_string();
    tbl.has_asset = false;
    tbl.consumed_block_ids.retain(|b| b != old_block_id);
}

fn mark_owned(
    b: &mut StructuredBlock,
    family: &str,
    owner_id: &str,
    owner_role: &str,
    reason: &str,
) {
    b.object_owner_family = Some(family.to_string());
    b.object_owner_id = Some(owner_id.to_string());
    b.object_owner_role = Some(owner_role.to_string());
    b.object_association_reason = Some(reason.to_string());
    b.object_writeback_phase = Some("post_inventory".to_string());
    b.object_consumed = Some(true);
}

fn clear_ownership(b: &mut StructuredBlock) {
    b.object_owner_family = None;
    b.object_owner_id = None;
    b.object_owner_role = None;
    b.object_association_reason = None;
    b.object_writeback_phase = None;
    b.object_consumed = None;
    b.owning_asset_block_id = None;
}

fn push_unique(list: &mut Vec<String>, item: &str) {
    if !item.is_empty() && !list.iter().any(|x| x == item) {
        list.push(item.to_string());
    }
}

fn owning_asset(bb: &[f64], asset_bboxes: &[(String, Vec<f64>)]) -> (Option<String>, bool, f64) {
    let (bx1, by1, bx2, by2) = (bb[0], bb[1], bb[2], bb[3]);
    let mut best_contained: Option<(f64, &str)> = None;
    let mut best_near: Option<(f64, &str)> = None;
    for (bid, reg) in asset_bboxes {
        if bx1 >= reg[0] && by1 >= reg[1] && bx2 <= reg[2] && by2 <= reg[3] {
            let area = (reg[2] - reg[0]).max(0.0) * (reg[3] - reg[1]).max(0.0);
            if best_contained.is_none_or(|(ba, _)| area < ba) {
                best_contained = Some((area, bid.as_str()));
            }
        }
        let (xg, yg) = bbox_gap(bb, reg);
        let dist = xg + yg;
        if best_near.is_none_or(|(bd, _)| dist < bd) {
            best_near = Some((dist, bid.as_str()));
        }
    }
    if let Some((_, bid)) = best_contained {
        (Some(bid.to_string()), true, 0.0)
    } else if let Some((dist, bid)) = best_near {
        (Some(bid.to_string()), false, dist)
    } else {
        (None, false, f64::INFINITY)
    }
}

fn reference_body_font_size(page_blocks: &[&StructuredBlock]) -> Option<f64> {
    let mut sizes: Vec<f64> = page_blocks
        .iter()
        .filter(|b| PROSE_ROLES.contains(&b.role.as_str()))
        .filter_map(|b| b.font_size)
        .collect();
    if sizes.is_empty() {
        return None;
    }
    sizes.sort_by(f64::total_cmp);
    let mid = sizes.len() / 2;
    if sizes.len() % 2 == 1 {
        Some(sizes[mid])
    } else {
        Some(0.5 * (sizes[mid - 1] + sizes[mid]))
    }
}

fn looks_like_short_prose(block: &StructuredBlock, page_blocks: &[&StructuredBlock]) -> bool {
    let text = block.text.trim();
    if text.len() < 15 || panel_label_regex().is_match(text) {
        return false;
    }
    let words = text.split_whitespace().count();
    let has_sentence = sentence_punct_regex().is_match(text)
        || text.ends_with('.')
        || text.ends_with('!')
        || text.ends_with('?');
    if has_sentence && words >= 3 {
        return true;
    }
    if let (Some(sz), Some(ref_sz)) = (block.font_size, reference_body_font_size(page_blocks)) {
        if ref_sz > 0.0 && (sz - ref_sz).abs() <= 1.0_f64.max(ref_sz * 0.10) && words >= 3 {
            return true;
        }
    }
    let is_prose_role = PROSE_ROLES.contains(&block.role.as_str())
        || block
            .seed_role
            .as_deref()
            .is_some_and(|r| PROSE_ROLES.contains(&r))
        || block
            .role_candidate
            .as_deref()
            .is_some_and(|r| PROSE_ROLES.contains(&r));
    if is_prose_role && words >= 4 {
        if let (Some(sz), Some(ref_sz)) = (block.font_size, reference_body_font_size(page_blocks)) {
            if ref_sz > 0.0 && sz <= ref_sz - 0.8_f64.max(ref_sz * 0.08) {
                return false;
            }
        }
        return true;
    }
    false
}

// ---------------------------------------------------------------------------
// Public API: resolve_media_asset_conflicts
// ---------------------------------------------------------------------------

/// Arbitrate shared assets between `figure_inventory` and `table_inventory`
/// guaranteeing zero dual-ownership. Matches Python's continuous evidence + 0.03
/// epsilon tie-breaker rules.
pub fn resolve_media_asset_conflicts(
    figure_inventory: &mut FigureInventory,
    table_inventory: &mut TableInventory,
    structured: &mut [StructuredBlock],
) -> Vec<ConflictResolution> {
    let mut blocks_by_key: BTreeMap<(i32, String), usize> = BTreeMap::new();
    for (idx, b) in structured.iter().enumerate() {
        blocks_by_key
            .entry((b.page, b.block_id.clone()))
            .or_insert(idx);
    }

    let mut tables_by_asset: BTreeMap<(i32, String), Vec<usize>> = BTreeMap::new();
    for (tidx, tbl) in table_inventory.tables.iter().enumerate() {
        if !tbl.has_asset {
            continue;
        }
        for key in table_asset_keys(tbl) {
            tables_by_asset.entry(key).or_default().push(tidx);
        }
    }

    let mut resolutions = Vec::new();
    let mut kept_figures = Vec::new();
    let mut losing_fig_ids = BTreeSet::new();
    let mut dropped_fig_ids = BTreeSet::new();
    let mut table_asset_regions: Vec<(i32, Vec<f64>)> = Vec::new();

    let incoming_figs = std::mem::take(&mut figure_inventory.matched_figures);
    for mut fig in incoming_figs {
        let fig_keys: Vec<(i32, String)> = figure_asset_keys(&fig).into_iter().collect();
        let conflicts: Vec<(i32, String)> = fig_keys
            .into_iter()
            .filter(|k| tables_by_asset.contains_key(k))
            .collect();
        if conflicts.is_empty() {
            kept_figures.push(fig);
            continue;
        }

        let mut fig_survives = true;
        for conflict_id in conflicts {
            let tbl_indices = tables_by_asset
                .get(&conflict_id)
                .cloned()
                .unwrap_or_default();
            for tidx in tbl_indices {
                if !table_asset_keys(&table_inventory.tables[tidx]).contains(&conflict_id) {
                    continue;
                }
                let asset_opt = blocks_by_key.get(&conflict_id).map(|&i| &structured[i]);
                let (winner, reason, fig_ev, tbl_ev) = if let Some(asset) = asset_opt {
                    let h = asset.page_height;
                    let fig_pg = fig.legend_page.or(fig.page).unwrap_or(0);
                    let tbl_pg = table_inventory.tables[tidx].page.unwrap_or(0);
                    let fig_cap_opt = blocks_by_key
                        .get(&(fig_pg, fig.legend_block_id.clone()))
                        .map(|&i| &structured[i]);
                    let tbl_cap_opt = blocks_by_key
                        .get(&(
                            tbl_pg,
                            table_inventory.tables[tidx].caption_block_id.clone(),
                        ))
                        .map(|&i| &structured[i]);

                    let fig_txt = fig_cap_opt
                        .map(|b| b.text.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(fig.text.as_str());
                    let tbl_txt = tbl_cap_opt
                        .map(|b| b.text.as_str())
                        .filter(|s| !s.is_empty())
                        .unwrap_or(table_inventory.tables[tidx].caption_text.as_str());

                    let mut fe = fig.match_score.clamp(0.0, 1.0);
                    let mut te = table_inventory.tables[tidx].match_score.clamp(0.0, 1.0);
                    let fig_low = fig_txt.trim_start().to_ascii_lowercase();
                    let tbl_low = tbl_txt.trim_start().to_ascii_lowercase();
                    if fig_low.starts_with("figure")
                        || fig_low.starts_with("fig.")
                        || fig_low.starts_with("fig ")
                    {
                        fe += 0.15;
                    }
                    if tbl_low.starts_with("table")
                        || tbl_low.starts_with("extended data table")
                        || tbl_low.starts_with("extended table")
                    {
                        te += 0.15;
                    }
                    let raw_l = asset.raw_label.to_ascii_lowercase();
                    let role_l = asset.role.to_ascii_lowercase();
                    if matches!(raw_l.as_str(), "table" | "table_image")
                        || matches!(role_l.as_str(), "table_html" | "table_asset")
                    {
                        te += 0.25;
                    }
                    if matches!(raw_l.as_str(), "chart" | "figure" | "figure_title")
                        || role_l == "figure_asset"
                    {
                        fe += 0.20;
                    }
                    match asset.asset_family_hint.as_deref() {
                        Some("table_like") => te += 0.20,
                        Some("figure_like") => fe += 0.20,
                        _ => {}
                    }
                    let p_tbl = asset.table_probability.unwrap_or(0.0);
                    if p_tbl > 0.0 {
                        te += 0.30 * p_tbl;
                    }
                    if asset.asset_is_table_scored
                        && !matches!(raw_l.as_str(), "table" | "table_image")
                        && !matches!(role_l.as_str(), "table_html" | "table_asset")
                        && !asset.has_vector_table
                    {
                        fe += 0.35 * (1.0 - p_tbl);
                    }

                    for (cap_opt, is_tbl) in [(fig_cap_opt, false), (tbl_cap_opt, true)] {
                        let cb_opt = cap_opt.and_then(|c| {
                            if c.bbox.len() >= 4 {
                                Some(&c.bbox[..4])
                            } else {
                                None
                            }
                        });
                        let ab_opt = if asset.bbox.len() >= 4 {
                            Some(&asset.bbox[..4])
                        } else {
                            None
                        };
                        let prox = match (cb_opt, ab_opt) {
                            (Some(cb), Some(ab)) => edge_gap(cb, ab, h)
                                .map(|g| 0.20 * (1.0 - g / 0.25).max(0.0))
                                .unwrap_or(0.0),
                            _ => 0.0,
                        };
                        let xov = match (cb_opt, ab_opt) {
                            (Some(cb), Some(ab)) => {
                                let ov = (cb[2].min(ab[2]) - cb[0].max(ab[0])).max(0.0);
                                let denom = (cb[2] - cb[0]).min(ab[2] - ab[0]).max(1e-6);
                                0.15 * (ov / denom).min(1.0)
                            }
                            _ => 0.0,
                        };
                        if is_tbl {
                            te += prox + xov;
                        } else {
                            fe += prox + xov;
                        }
                    }

                    let fe_r = round4(fe);
                    let te_r = round4(te);
                    let diff = te_r - fe_r;
                    let w = if diff > 0.03 { "table" } else { "figure" };
                    let rsn = if diff.abs() > 0.03 {
                        "continuous_cross_type_evidence"
                    } else {
                        "cross_type_tie_resolved"
                    };
                    (w, rsn, fe_r, te_r)
                } else {
                    let fs = fig.match_score;
                    let ts = table_inventory.tables[tidx].match_score;
                    let w = if ts > fs + 0.03 { "table" } else { "figure" };
                    (w, "cross_type_tie_resolved", round4(fs), round4(ts))
                };

                resolutions.push(ConflictResolution {
                    page: conflict_id.0,
                    block_id: conflict_id.1.clone(),
                    winner: winner.to_string(),
                    reason: reason.to_string(),
                    figure_evidence: fig_ev,
                    table_evidence: tbl_ev,
                });

                if winner == "table" {
                    fig_survives = strip_asset_from_figure(&mut fig, &conflict_id);
                    if let Some(&bidx) = blocks_by_key.get(&conflict_id) {
                        if structured[bidx].role == "figure_asset" {
                            structured[bidx].role = "table_html".to_string();
                        }
                        if structured[bidx].role_candidate.as_deref() == Some("figure_asset") {
                            structured[bidx].role_candidate = Some("table_html".to_string());
                        }
                        if structured[bidx].bbox.len() >= 4 {
                            table_asset_regions
                                .push((conflict_id.0, structured[bidx].bbox[..4].to_vec()));
                        }
                    } else if table_inventory.tables[tidx].asset_bbox.len() >= 4 {
                        table_asset_regions.push((
                            conflict_id.0,
                            table_inventory.tables[tidx].asset_bbox[..4].to_vec(),
                        ));
                    }
                    if !fig.figure_id.is_empty() {
                        losing_fig_ids.insert(fig.figure_id.clone());
                        if !fig_survives {
                            dropped_fig_ids.insert(fig.figure_id.clone());
                        }
                    }
                } else {
                    withdraw_table_asset(&mut table_inventory.tables[tidx], &conflict_id.1);
                    tables_by_asset.remove(&conflict_id);
                }

                if !fig_survives {
                    break;
                }
            }
            if !fig_survives {
                break;
            }
        }

        if fig_survives {
            kept_figures.push(fig);
        } else if !fig.legend_block_id.is_empty() {
            fig.association_status = Some("HOLD".to_string());
            fig.hold_reason = Some("lost_cross_type_asset_conflict".to_string());
            figure_inventory.held_figures.push(fig);
        }
    }

    // Clear stale ownership on losing figure inner_text inside winning table regions.
    if !losing_fig_ids.is_empty() || !dropped_fig_ids.is_empty() || !table_asset_regions.is_empty()
    {
        let surviving_ids: BTreeSet<String> = kept_figures
            .iter()
            .filter(|f| !f.figure_id.is_empty())
            .map(|f| f.figure_id.clone())
            .collect();
        for blk in structured.iter_mut() {
            let owner = blk.object_owner_id.as_deref().unwrap_or("");
            if !owner.is_empty() && surviving_ids.contains(owner) && !losing_fig_ids.contains(owner)
            {
                continue;
            }
            let in_tbl_reg = blk.bbox.len() >= 4
                && table_asset_regions.iter().any(|(tpg, tb)| {
                    *tpg == blk.page
                        && blk.bbox[0] >= tb[0]
                        && blk.bbox[1] >= tb[1]
                        && blk.bbox[2] <= tb[2]
                        && blk.bbox[3] <= tb[3]
                });
            let reset_owner = !owner.is_empty()
                && (dropped_fig_ids.contains(owner)
                    || (losing_fig_ids.contains(owner) && in_tbl_reg));
            let clear_contained = blk.figure_contained && in_tbl_reg;
            if reset_owner {
                blk.figure_contained = false;
                clear_ownership(blk);
                if blk.role == "figure_inner_text" {
                    let restored = blk
                        .seed_role
                        .as_deref()
                        .filter(|&r| !r.is_empty() && r != "figure_inner_text")
                        .unwrap_or("body_paragraph")
                        .to_string();
                    blk.role = restored;
                    blk.render_default = Some(true);
                    blk.index_default = Some(true);
                }
            } else if clear_contained {
                blk.figure_contained = false;
                if blk.role == "figure_inner_text" && blk.object_owner_id.is_none() {
                    blk.role = "body_paragraph".to_string();
                    blk.render_default = Some(true);
                    blk.index_default = Some(true);
                }
            }
        }
    }

    figure_inventory.matched_figures = kept_figures;
    figure_inventory.official_figure_count = figure_inventory.matched_figures.len();
    figure_inventory.ownership_resolutions = resolutions.clone();
    table_inventory.official_table_count = table_inventory
        .tables
        .iter()
        .filter(|t| t.has_asset && !t.is_continuation)
        .count();
    resolutions
}

fn build_ownership_conflicts(
    figure_inventory: &FigureInventory,
    table_inventory: &TableInventory,
) -> Vec<OwnershipConflict> {
    let mut fig_owned = BTreeSet::new();
    for fig in &figure_inventory.matched_figures {
        fig_owned.extend(figure_asset_keys(fig));
    }
    let mut tbl_owned = BTreeSet::new();
    for tbl in &table_inventory.tables {
        if tbl.has_asset {
            tbl_owned.extend(table_asset_keys(tbl));
        }
    }
    fig_owned
        .intersection(&tbl_owned)
        .map(|(pg, bid)| OwnershipConflict {
            page: *pg,
            block_id: bid.clone(),
            conflict_type: "ownership_conflict".to_string(),
            owners: vec!["figure".to_string(), "table".to_string()],
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Public API: tag_figure_contained_text
// ---------------------------------------------------------------------------

/// Tag text blocks strictly contained inside matched figure regions.
pub fn tag_figure_contained_text(blocks: &mut [StructuredBlock], matched_figures: &[FigureEntry]) {
    let mut pages = BTreeSet::new();
    for b in blocks.iter() {
        pages.insert(b.page);
    }
    for page in pages {
        let mut regions: Vec<(Vec<f64>, String)> = Vec::new();
        for mf in matched_figures {
            if figure_asset_pages(mf).contains(&page) {
                if let Some(reg) = figure_page_bbox(mf, page) {
                    regions.push((reg, mf.figure_id.clone()));
                }
            }
        }
        if regions.is_empty() {
            continue;
        }
        for blk in blocks.iter_mut().filter(|b| b.page == page) {
            if blk.object_owner_id.is_some()
                || blk.object_owner_family.as_deref() == Some("author_bio")
                || blk.excluded_from_figure_inventory
            {
                continue;
            }
            if matches!(
                blk.role.as_str(),
                "figure_asset"
                    | "media_asset"
                    | "noise"
                    | "author_bio_asset"
                    | "figure_caption"
                    | "figure_caption_candidate"
                    | "table_html"
                    | "table_asset"
            ) {
                continue;
            }
            if blk.bbox.len() < 4 {
                continue;
            }
            for (reg, fid) in &regions {
                if is_contained(&blk.bbox, reg) {
                    blk.figure_contained = true;
                    if LEAK_ROLES.contains(&blk.role.as_str()) {
                        blk.role = "figure_inner_text".to_string();
                        blk.object_owner_id = Some(fid.clone());
                        blk.object_owner_family = Some("figure".to_string());
                        blk.object_owner_role = Some("inner_text".to_string());
                        blk.object_association_reason = Some("contained".to_string());
                    }
                    break;
                }
            }
        }
    }
}

fn side_adjacent_evidence(
    block: &StructuredBlock,
    fig: &FigureEntry,
    page_blocks: &[&StructuredBlock],
    page_figures: &[FigureEntry],
) -> (f64, f64) {
    if block.bbox.len() < 4 || !figure_asset_pages(fig).contains(&block.page) {
        return (0.0, 0.0);
    }
    let Some(fig_bbox) = figure_page_bbox(fig, block.page) else {
        return (0.0, 0.0);
    };
    if fig_bbox.len() < 4 {
        return (0.0, 0.0);
    }
    let (fpw, _) = infer_page_dims(page_blocks);
    let page_width = if block.page_width > 0.0 {
        block.page_width
    } else {
        fpw
    };
    let max_side_gap = if page_width > 10.0 {
        40.0_f64.max(page_width * 0.034)
    } else {
        0.04
    };
    let y_ov = (block.bbox[3].min(fig_bbox[3]) - block.bbox[1].max(fig_bbox[1])).max(0.0);
    let h_gap = (fig_bbox[0] - block.bbox[2])
        .abs()
        .min((block.bbox[0] - fig_bbox[2]).abs());
    if y_ov <= 0.0 || h_gap > max_side_gap {
        return (0.0, 0.0);
    }
    if PROTECTED_ROLES.contains(&block.role.as_str()) {
        return (0.0, 0.0);
    }
    let raw_l = block.raw_label.to_ascii_lowercase();
    if block.role == "figure_inner_text" {
        if !matches!(
            raw_l.as_str(),
            "text" | "figure_title" | "aside_text" | "formula" | ""
        ) {
            return (0.0, 0.0);
        }
    } else if raw_l != "text" {
        return (0.0, 0.0);
    }
    let text = block.text.trim();
    if text.is_empty() || text.split_whitespace().count() > 80 {
        return (0.0, 0.0);
    }

    let mut score = 0.30;
    let in_vis = block.in_visual_container
        || (block.bbox[0] >= fig_bbox[0]
            && block.bbox[1] >= fig_bbox[1]
            && block.bbox[2] <= fig_bbox[2]
            && block.bbox[3] <= fig_bbox[3]);
    if in_vis {
        score += 0.25;
    } else if y_ov >= (block.bbox[3] - block.bbox[1]) * 0.5 && h_gap <= max_side_gap {
        score += 0.20;
    }

    let mut style_matches = false;
    let mut style_evaluable = false;
    for cap in page_blocks {
        if cap.block_id != fig.legend_block_id {
            continue;
        }
        if !matches!(
            cap.role.as_str(),
            "figure_caption" | "figure_caption_candidate"
        ) {
            continue;
        }
        let mut comparable = false;
        let mut agrees = true;
        if let (Some(bf), Some(cf)) = (block.font_family.as_deref(), cap.font_family.as_deref()) {
            if !bf.is_empty() && !cf.is_empty() {
                comparable = true;
                agrees &= bf.trim().eq_ignore_ascii_case(cf.trim());
            }
        }
        if let (Some(bs), Some(cs)) = (block.font_size, cap.font_size) {
            comparable = true;
            agrees &= (bs - cs).abs() <= 1.0;
        }
        if comparable {
            style_evaluable = true;
            if agrees {
                style_matches = true;
                break;
            }
        }
    }
    let mut denom = 1.0_f64;
    if style_matches {
        score += 0.20;
    } else if !style_evaluable {
        denom -= 0.20;
    }

    let competing = page_figures.iter().any(|other| {
        if other.figure_id == fig.figure_id || other.page != Some(block.page) {
            return false;
        }
        let ob = if other.cluster_bbox.len() >= 4 {
            &other.cluster_bbox
        } else {
            &other.asset_bbox
        };
        if ob.len() < 4 {
            return false;
        }
        let oy = (block.bbox[3].min(ob[3]) - block.bbox[1].max(ob[1])).max(0.0);
        let og = (ob[0] - block.bbox[2])
            .abs()
            .min((block.bbox[0] - ob[2]).abs());
        oy > 0.0 && og <= max_side_gap
    });
    if !competing {
        score += 0.15;
    }

    let (x1, x2) = if block.bbox[2] <= fig_bbox[0] {
        (block.bbox[2], fig_bbox[0])
    } else {
        (fig_bbox[2], block.bbox[0])
    };
    let separator = page_blocks.iter().any(|cand| {
        if cand.block_id == block.block_id && cand.page == block.page {
            return false;
        }
        if cand.bbox.len() < 4 {
            return false;
        }
        let y_min = cand.bbox[3].min(block.bbox[3]).min(fig_bbox[3]);
        let y_max = cand.bbox[1].max(block.bbox[1]).max(fig_bbox[1]);
        cand.bbox[0] >= x1
            && cand.bbox[2] <= x2
            && (y_min - y_max) > 0.0
            && (cand.raw_label != "text"
                || matches!(
                    cand.role.as_str(),
                    "figure_asset" | "media_asset" | "table_html"
                )
                || cand.in_visual_container)
    });
    let gutter = page_width * 0.5;
    let crosses_col = page_width > 0.0
        && x1 < gutter
        && gutter < x2
        && block.bbox[2].max(fig_bbox[2]) - block.bbox[0].min(fig_bbox[0]) < page_width * 0.65;
    if !separator && !crosses_col {
        score += 0.10;
    }
    (round4((score / denom).min(1.0)), denom)
}

// ---------------------------------------------------------------------------
// Public API: Seam 4 apply_object_writebacks
// ---------------------------------------------------------------------------

/// Stamp figure/table ownership metadata and `figure_inner_text` tags onto
/// structured blocks, enforce the zero-unowned-`inner_text` invariant, and
/// expand every matched figure's `crop_bbox` to enclose all owned inner text.
pub fn apply_object_writebacks(
    structured_blocks: &mut [StructuredBlock],
    figure_inventory: &mut FigureInventory,
    table_inventory: &mut TableInventory,
) -> WritebackReport {
    let mut claims = Vec::new();
    let mut applied = Vec::new();
    let mut skipped = Vec::new();
    let mut consumed_block_ids: BTreeMap<String, Vec<String>> = BTreeMap::new();

    let mut idx_by_key: BTreeMap<(i32, String), usize> = BTreeMap::new();
    let mut page_indices: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (idx, b) in structured_blocks.iter().enumerate() {
        page_indices.entry(b.page).or_default().push(idx);
        idx_by_key
            .entry((b.page, b.block_id.clone()))
            .or_insert(idx);
    }

    // --- 1. Figure asset writeback ---
    for fig in &mut figure_inventory.matched_figures {
        let fid = fig.figure_id.clone();
        let mut fig_consumed = Vec::new();
        for asset in &fig.matched_assets {
            let fpg = figure_asset_page(fig, Some(asset));
            if let Some(&bidx) = idx_by_key.get(&(fpg, asset.block_id.clone())) {
                let blk = &mut structured_blocks[bidx];
                if blk.object_writeback_phase.is_some() {
                    continue;
                }
                blk.role = "figure_asset".to_string();
                mark_owned(blk, "figure", &fid, "asset", "matched_asset");
                claims.push(OwnershipClaim {
                    owner_family: "figure".to_string(),
                    owner_id: fid.clone(),
                    owner_role: "asset".to_string(),
                    association_reason: "matched_asset".to_string(),
                    confidence: 1.0,
                    source_phase: "post_inventory".to_string(),
                    source_block_ids: vec![asset.block_id.clone()],
                });
                applied.push(AppliedWriteback {
                    block_id: asset.block_id.clone(),
                    role: "figure_asset".to_string(),
                });
                fig_consumed.push(asset.block_id.clone());
            }
        }
        if !fig_consumed.is_empty() {
            for cid in fig_consumed {
                push_unique(&mut fig.consumed_block_ids, &cid);
                push_unique(consumed_block_ids.entry(fid.clone()).or_default(), &cid);
            }
        }
    }

    // --- 2. Table asset & caption writeback ---
    for (idx, tbl) in table_inventory.tables.iter_mut().enumerate() {
        if tbl.table_id.is_empty() {
            tbl.table_id = format!("table_{:03}", idx + 1);
        }
        let tid = tbl.table_id.clone();
        let t_asset_pg = tbl
            .asset_page
            .or_else(|| tbl.segments.first().map(|s| s.page))
            .or(tbl.page)
            .unwrap_or(0);
        if !tbl.asset_block_id.is_empty() {
            if let Some(&bidx) = idx_by_key.get(&(t_asset_pg, tbl.asset_block_id.clone())) {
                let blk = &mut structured_blocks[bidx];
                if blk.object_writeback_phase.is_none() {
                    blk.role = "table_html".to_string();
                    mark_owned(blk, "table", &tid, "asset", "matched_asset");
                    claims.push(OwnershipClaim {
                        owner_family: "table".to_string(),
                        owner_id: tid.clone(),
                        owner_role: "asset".to_string(),
                        association_reason: "matched_asset".to_string(),
                        confidence: 1.0,
                        source_phase: "post_inventory".to_string(),
                        source_block_ids: vec![tbl.asset_block_id.clone()],
                    });
                    applied.push(AppliedWriteback {
                        block_id: tbl.asset_block_id.clone(),
                        role: "table_html".to_string(),
                    });
                    push_unique(&mut tbl.consumed_block_ids, &tbl.asset_block_id.clone());
                    push_unique(
                        consumed_block_ids.entry(tid.clone()).or_default(),
                        &tbl.asset_block_id,
                    );
                }
            }
        }

        let cap_pg = tbl.page.unwrap_or(0);
        if tbl.has_asset && !tbl.caption_block_id.is_empty() {
            if let Some(&bidx) = idx_by_key.get(&(cap_pg, tbl.caption_block_id.clone())) {
                let blk = &mut structured_blocks[bidx];
                if blk.object_writeback_phase.is_none() {
                    blk.object_owner_family = Some("table".to_string());
                    blk.object_owner_id = Some(tid.clone());
                    blk.object_owner_role = Some("caption".to_string());
                    blk.object_association_reason = Some("matched_caption".to_string());
                    blk.object_writeback_phase = Some("post_inventory".to_string());
                    let role = if blk.role.is_empty() {
                        "table_caption".to_string()
                    } else {
                        blk.role.clone()
                    };
                    claims.push(OwnershipClaim {
                        owner_family: "table".to_string(),
                        owner_id: tid.clone(),
                        owner_role: "caption".to_string(),
                        association_reason: "matched_caption".to_string(),
                        confidence: 1.0,
                        source_phase: "post_inventory".to_string(),
                        source_block_ids: vec![tbl.caption_block_id.clone()],
                    });
                    applied.push(AppliedWriteback {
                        block_id: tbl.caption_block_id.clone(),
                        role,
                    });
                    push_unique(&mut tbl.consumed_block_ids, &tbl.caption_block_id.clone());
                    push_unique(
                        consumed_block_ids.entry(tid.clone()).or_default(),
                        &tbl.caption_block_id,
                    );
                }
            }
        }
    }

    figure_inventory.ownership_conflicts =
        build_ownership_conflicts(figure_inventory, table_inventory);

    // --- 3. Contained inner_text tagging ---
    let pre_roles: Vec<String> = structured_blocks.iter().map(|b| b.role.clone()).collect();
    tag_figure_contained_text(structured_blocks, &figure_inventory.matched_figures);

    for fig in &mut figure_inventory.matched_figures {
        let fid = fig.figure_id.clone();
        for fpg in figure_asset_pages(fig) {
            let Some(region) = figure_page_bbox(fig, fpg) else {
                continue;
            };
            let asset_bboxes = figure_asset_bboxes(fig, fpg);
            let Some(idxs) = page_indices.get(&fpg) else {
                continue;
            };
            let page_refs: Vec<&StructuredBlock> =
                idxs.iter().map(|&i| &structured_blocks[i]).collect();
            let short_prose_flags: Vec<bool> = idxs
                .iter()
                .map(|&i| looks_like_short_prose(&structured_blocks[i], &page_refs))
                .collect();

            for (pos, &bidx) in idxs.iter().enumerate() {
                let blk = &mut structured_blocks[bidx];
                if blk.object_writeback_phase.is_some() || !blk.figure_contained {
                    continue;
                }
                if blk
                    .object_owner_id
                    .as_deref()
                    .is_some_and(|oid| !oid.is_empty() && oid != fid)
                {
                    continue;
                }
                if blk.bbox.len() < 4 {
                    continue;
                }
                let already_tagged = blk.object_owner_id.as_deref() == Some(fid.as_str())
                    && blk.object_owner_role.as_deref() == Some("inner_text");
                if !already_tagged
                    && !(blk.bbox[0] >= region[0]
                        && blk.bbox[1] >= region[1]
                        && blk.bbox[2] <= region[2]
                        && blk.bbox[3] <= region[3])
                {
                    continue;
                }
                let (own_asset, inside_any, _) = if !asset_bboxes.is_empty() {
                    owning_asset(&blk.bbox, &asset_bboxes)
                } else {
                    (None, false, f64::INFINITY)
                };
                if !asset_bboxes.is_empty()
                    && !inside_any
                    && blk.text.trim().len() < 60
                    && short_prose_flags[pos]
                {
                    blk.figure_contained = false;
                    clear_ownership(blk);
                    let restored =
                        if pre_roles[bidx].is_empty() || pre_roles[bidx] == "figure_inner_text" {
                            "body_paragraph".to_string()
                        } else {
                            pre_roles[bidx].clone()
                        };
                    blk.role = restored;
                    blk.render_default = Some(true);
                    blk.index_default = Some(true);
                    fig.consumed_block_ids.retain(|x| x != &blk.block_id);
                    fig.associated_text_block_ids.retain(|x| x != &blk.block_id);
                    skipped.push(SkippedWriteback {
                        block_id: blk.block_id.clone(),
                        score: 0.0,
                        reason: "short_prose_outside_asset".to_string(),
                    });
                    continue;
                }

                blk.role = "figure_inner_text".to_string();
                mark_owned(blk, "figure", &fid, "inner_text", "contained");
                if let Some(aid) = own_asset {
                    blk.owning_asset_block_id = Some(aid);
                }
                push_unique(&mut fig.consumed_block_ids, &blk.block_id);
                push_unique(&mut fig.associated_text_block_ids, &blk.block_id);
                push_unique(
                    consumed_block_ids.entry(fid.clone()).or_default(),
                    &blk.block_id,
                );
                claims.push(OwnershipClaim {
                    owner_family: "figure".to_string(),
                    owner_id: fid.clone(),
                    owner_role: "inner_text".to_string(),
                    association_reason: "contained".to_string(),
                    confidence: 0.8,
                    source_phase: "post_inventory".to_string(),
                    source_block_ids: vec![blk.block_id.clone()],
                });
                applied.push(AppliedWriteback {
                    block_id: blk.block_id.clone(),
                    role: "figure_inner_text".to_string(),
                });
            }
        }
    }

    // --- 4. Side-adjacent figure inner_text scoring ---
    let fig_snapshots = figure_inventory.matched_figures.clone();
    for (fidx, fig_snap) in fig_snapshots.iter().enumerate() {
        let fid = fig_snap.figure_id.clone();
        for fpg in figure_asset_pages(fig_snap) {
            let Some(idxs) = page_indices.get(&fpg) else {
                continue;
            };
            let asset_bboxes = figure_asset_bboxes(fig_snap, fpg);
            let page_refs: Vec<&StructuredBlock> =
                idxs.iter().map(|&i| &structured_blocks[i]).collect();
            let scores: Vec<(usize, f64, f64)> = idxs
                .iter()
                .filter_map(|&bidx| {
                    if structured_blocks[bidx].object_writeback_phase.is_some() {
                        return None;
                    }
                    let (sc, cov) = side_adjacent_evidence(
                        &structured_blocks[bidx],
                        fig_snap,
                        &page_refs,
                        &fig_snapshots,
                    );
                    if sc > 0.0 {
                        Some((bidx, sc, cov))
                    } else {
                        None
                    }
                })
                .collect();

            for (bidx, sc, _cov) in scores {
                let blk = &mut structured_blocks[bidx];
                if sc >= 0.9 {
                    blk.role = "figure_inner_text".to_string();
                    mark_owned(blk, "figure", &fid, "inner_text", "side_adjacent");
                    if !asset_bboxes.is_empty() && blk.bbox.len() >= 4 {
                        let (oid, _, _) = owning_asset(&blk.bbox, &asset_bboxes);
                        if let Some(a) = oid {
                            blk.owning_asset_block_id = Some(a);
                        }
                    }
                    let fig_mut = &mut figure_inventory.matched_figures[fidx];
                    push_unique(&mut fig_mut.associated_text_block_ids, &blk.block_id);
                    push_unique(&mut fig_mut.consumed_block_ids, &blk.block_id);
                    push_unique(
                        consumed_block_ids.entry(fid.clone()).or_default(),
                        &blk.block_id,
                    );
                    claims.push(OwnershipClaim {
                        owner_family: "figure".to_string(),
                        owner_id: fid.clone(),
                        owner_role: "inner_text".to_string(),
                        association_reason: "side_adjacent".to_string(),
                        confidence: sc,
                        source_phase: "post_inventory".to_string(),
                        source_block_ids: vec![blk.block_id.clone()],
                    });
                    applied.push(AppliedWriteback {
                        block_id: blk.block_id.clone(),
                        role: "figure_inner_text".to_string(),
                    });
                } else {
                    skipped.push(SkippedWriteback {
                        block_id: blk.block_id.clone(),
                        score: sc,
                        reason: "below_threshold".to_string(),
                    });
                }
            }
        }
    }

    // --- 5. Panel labels adjacent to matched figures ---
    let mut fig_entries_by_pg: BTreeMap<i32, Vec<(usize, Vec<f64>)>> = BTreeMap::new();
    for (fidx, fig) in figure_inventory.matched_figures.iter().enumerate() {
        for fpg in figure_asset_pages(fig) {
            if let Some(reg) = figure_page_bbox(fig, fpg) {
                fig_entries_by_pg.entry(fpg).or_default().push((fidx, reg));
            }
        }
    }
    for (fpg, entries) in &fig_entries_by_pg {
        let Some(idxs) = page_indices.get(fpg) else {
            continue;
        };
        let page_refs: Vec<&StructuredBlock> =
            idxs.iter().map(|&i| &structured_blocks[i]).collect();
        let (fpw, fph) = infer_page_dims(&page_refs);
        for &bidx in idxs {
            let blk = &mut structured_blocks[bidx];
            if blk.object_writeback_phase.is_some()
                || blk.object_owner_id.is_some()
                || blk.role != "figure_inner_text"
                || blk.bbox.len() < 4
            {
                continue;
            }
            let pw = if blk.page_width > 0.0 {
                blk.page_width
            } else {
                fpw
            };
            let ph = if blk.page_height > 0.0 {
                blk.page_height
            } else {
                fph
            };
            let x_lim = if pw > 10.0 {
                80.0_f64.max(pw * 0.08)
            } else {
                0.08
            };
            let y_lim = if ph > 10.0 {
                80.0_f64.max(ph * 0.08)
            } else {
                0.08
            };
            let mut best: Option<(f64, usize)> = None;
            for &(fidx, ref reg) in entries {
                let (xg, yg) = bbox_gap(&blk.bbox, reg);
                if xg <= x_lim && yg <= y_lim {
                    let dist = xg + yg;
                    if best.is_none_or(|(bd, _)| dist < bd) {
                        best = Some((dist, fidx));
                    }
                }
            }
            if let Some((_, fidx)) = best {
                let fig_mut = &mut figure_inventory.matched_figures[fidx];
                let fid = fig_mut.figure_id.clone();
                mark_owned(blk, "figure", &fid, "inner_text", "panel_label_adjacent");
                let aboxes = figure_asset_bboxes(fig_mut, *fpg);
                if !aboxes.is_empty() {
                    if let (Some(aid), _, _) = owning_asset(&blk.bbox, &aboxes) {
                        blk.owning_asset_block_id = Some(aid);
                    }
                }
                push_unique(&mut fig_mut.associated_text_block_ids, &blk.block_id);
                push_unique(&mut fig_mut.consumed_block_ids, &blk.block_id);
                push_unique(
                    consumed_block_ids.entry(fid.clone()).or_default(),
                    &blk.block_id,
                );
                claims.push(OwnershipClaim {
                    owner_family: "figure".to_string(),
                    owner_id: fid,
                    owner_role: "inner_text".to_string(),
                    association_reason: "panel_label_adjacent".to_string(),
                    confidence: 0.85,
                    source_phase: "post_inventory".to_string(),
                    source_block_ids: vec![blk.block_id.clone()],
                });
                applied.push(AppliedWriteback {
                    block_id: blk.block_id.clone(),
                    role: "figure_inner_text".to_string(),
                });
            }
        }
    }

    // --- 6. Hard invariant sweep: ZERO blocks exit with role=figure_inner_text and no owner ---
    let mut survivor_ids = BTreeSet::new();
    for fig in &figure_inventory.matched_figures {
        if !fig.figure_id.is_empty() {
            survivor_ids.insert(fig.figure_id.clone());
        }
    }
    for tbl in &table_inventory.tables {
        if tbl.has_asset && !tbl.table_id.is_empty() {
            survivor_ids.insert(tbl.table_id.clone());
        }
    }
    for (idx, clu) in figure_inventory.unresolved_clusters.iter_mut().enumerate() {
        if clu.cluster_id.is_empty() {
            clu.cluster_id = format!("unresolved_cluster_{:03}", idx + 1);
        }
        survivor_ids.insert(clu.cluster_id.clone());
    }

    for blk in structured_blocks.iter_mut() {
        if blk.role != "figure_inner_text" {
            continue;
        }
        if let Some(ref oid) = blk.object_owner_id {
            if survivor_ids.contains(oid) {
                if !blk.object_consumed.unwrap_or(false) {
                    blk.object_consumed = Some(true);
                    blk.object_writeback_phase = Some("post_inventory".to_string());
                }
                continue;
            }
        }
        // Try nearest visual figure/table/cluster within 10% page dimension.
        let pg = blk.page;
        let page_idxs = page_indices.get(&pg).cloned().unwrap_or_default();
        let (fpw, fph) = if blk.page_width > 0.0 && blk.page_height > 0.0 {
            (blk.page_width, blk.page_height)
        } else {
            (blk.page_width.max(1.0), blk.page_height.max(1.0))
        };
        let _ = page_idxs;
        let x_lim = if fpw > 10.0 { fpw * 0.10 } else { 0.10 };
        let y_lim = if fph > 10.0 { fph * 0.10 } else { 0.10 };
        let mut best_fig: Option<(f64, usize)> = None;
        if blk.bbox.len() >= 4 {
            for (fidx, fig) in figure_inventory.matched_figures.iter().enumerate() {
                if !figure_asset_pages(fig).contains(&pg) {
                    continue;
                }
                if let Some(reg) = figure_page_bbox(fig, pg) {
                    let (xg, yg) = bbox_gap(&blk.bbox, &reg);
                    if xg <= x_lim && yg <= y_lim {
                        let d = xg + yg;
                        if best_fig.is_none_or(|(bd, _)| d < bd) {
                            best_fig = Some((d, fidx));
                        }
                    }
                }
            }
        }
        if let Some((_, fidx)) = best_fig {
            let fig_mut = &mut figure_inventory.matched_figures[fidx];
            let fid = fig_mut.figure_id.clone();
            mark_owned(
                blk,
                "figure",
                &fid,
                "inner_text",
                "unowned_inner_text_nearest_visual",
            );
            push_unique(&mut fig_mut.associated_text_block_ids, &blk.block_id);
            push_unique(&mut fig_mut.consumed_block_ids, &blk.block_id);
            push_unique(
                consumed_block_ids.entry(fid.clone()).or_default(),
                &blk.block_id,
            );
            claims.push(OwnershipClaim {
                owner_family: "figure".to_string(),
                owner_id: fid,
                owner_role: "inner_text".to_string(),
                association_reason: "unowned_inner_text_nearest_visual".to_string(),
                confidence: 0.8,
                source_phase: "post_inventory".to_string(),
                source_block_ids: vec![blk.block_id.clone()],
            });
            applied.push(AppliedWriteback {
                block_id: blk.block_id.clone(),
                role: "figure_inner_text".to_string(),
            });
            continue;
        }
        clear_ownership(blk);
        blk.figure_contained = false;
        blk.object_consumed = Some(false);
        let txt = blk.text.trim();
        if panel_label_regex().is_match(txt) || txt.len() <= 12 {
            blk.role = "noise".to_string();
            blk.role_candidate = Some("noise".to_string());
            blk.render_default = Some(false);
            blk.index_default = Some(false);
            blk.demoted_reason = Some("unclaimed_panel_label".to_string());
            skipped.push(SkippedWriteback {
                block_id: blk.block_id.clone(),
                score: 0.0,
                reason: "unclaimed_panel_label".to_string(),
            });
        } else {
            let restored = blk
                .seed_role
                .as_deref()
                .filter(|&r| !r.is_empty() && r != "figure_inner_text")
                .unwrap_or("body_paragraph")
                .to_string();
            blk.role = restored;
            blk.render_default = Some(true);
            blk.index_default = Some(true);
            blk.demoted_reason = Some("unowned_inner_text_restored".to_string());
            skipped.push(SkippedWriteback {
                block_id: blk.block_id.clone(),
                score: 0.0,
                reason: "unowned_inner_text_restored".to_string(),
            });
        }
    }

    // --- 7. Expand figure crop_bbox to union of base bbox + owned inner_text ---
    for fig in &mut figure_inventory.matched_figures {
        let fid = fig.figure_id.clone();
        let fpg = figure_asset_page(fig, None);
        let base_box = if fig.crop_bbox.len() >= 4 {
            Some(fig.crop_bbox[..4].to_vec())
        } else if fig.cluster_bbox.len() >= 4 {
            Some(fig.cluster_bbox[..4].to_vec())
        } else if fig.asset_bbox.len() >= 4 {
            Some(fig.asset_bbox[..4].to_vec())
        } else {
            let abbs: Vec<&[f64]> = fig
                .matched_assets
                .iter()
                .filter(|a| a.bbox.len() >= 4)
                .map(|a| &a.bbox[..4])
                .collect();
            if abbs.is_empty() {
                None
            } else {
                Some(cluster_bbox_of(&abbs))
            }
        };
        let Some(mut ubox) = base_box else {
            continue;
        };
        let mut expanded = false;
        if let Some(idxs) = page_indices.get(&fpg) {
            for &bidx in idxs {
                let blk = &structured_blocks[bidx];
                if blk.object_owner_id.as_deref() == Some(fid.as_str())
                    && blk.object_owner_family.as_deref() == Some("figure")
                    && blk.object_owner_role.as_deref() == Some("inner_text")
                    && blk.bbox.len() >= 4
                {
                    ubox[0] = ubox[0].min(blk.bbox[0]);
                    ubox[1] = ubox[1].min(blk.bbox[1]);
                    ubox[2] = ubox[2].max(blk.bbox[2]);
                    ubox[3] = ubox[3].max(blk.bbox[3]);
                    expanded = true;
                }
            }
        }
        if expanded {
            fig.crop_bbox = ubox;
        }
    }

    for fig in &figure_inventory.matched_figures {
        for cb in &fig.consumed_block_ids {
            push_unique(
                consumed_block_ids.entry(fig.figure_id.clone()).or_default(),
                cb,
            );
        }
    }
    for tbl in &table_inventory.tables {
        for cb in &tbl.consumed_block_ids {
            push_unique(
                consumed_block_ids.entry(tbl.table_id.clone()).or_default(),
                cb,
            );
        }
    }

    let applied_count = applied.len();
    WritebackReport {
        claims,
        applied,
        skipped,
        conflicts: figure_inventory.ownership_conflicts.clone(),
        consumed_block_ids,
        applied_count,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolves_conflict_and_stamps_inner_text_crop_bbox() {
        let mut blocks = vec![
            StructuredBlock {
                block_id: "img1".into(),
                page: 1,
                bbox: vec![100.0, 100.0, 500.0, 400.0],
                role: "figure_asset".into(),
                raw_label: "image".into(),
                page_width: 1000.0,
                page_height: 1400.0,
                ..Default::default()
            },
            StructuredBlock {
                block_id: "lbl_side".into(),
                page: 1,
                bbox: vec![65.0, 180.0, 95.0, 320.0],
                role: "body_paragraph".into(),
                raw_label: "text".into(),
                text: "Y-axis (mL)".into(),
                page_width: 1000.0,
                page_height: 1400.0,
                ..Default::default()
            },
            StructuredBlock {
                block_id: "cap1".into(),
                page: 1,
                bbox: vec![100.0, 410.0, 500.0, 440.0],
                role: "figure_caption".into(),
                text: "Figure 1. Growth curve.".into(),
                page_width: 1000.0,
                page_height: 1400.0,
                ..Default::default()
            },
        ];
        let mut fig_inv = FigureInventory {
            matched_figures: vec![FigureEntry {
                figure_id: "fig_001".into(),
                page: Some(1),
                legend_page: Some(1),
                legend_block_id: "cap1".into(),
                text: "Figure 1. Growth curve.".into(),
                matched_assets: vec![MatchedAsset {
                    block_id: "img1".into(),
                    page: Some(1),
                    bbox: vec![100.0, 100.0, 500.0, 400.0],
                }],
                asset_block_ids: vec!["img1".into()],
                asset_pages: vec![1],
                cluster_bbox: vec![100.0, 100.0, 500.0, 400.0],
                crop_bbox: vec![100.0, 100.0, 500.0, 400.0],
                match_score: 0.9,
                ..Default::default()
            }],
            ..Default::default()
        };
        let mut tbl_inv = TableInventory {
            tables: vec![TableEntry {
                table_id: "table_001".into(),
                page: Some(1),
                asset_page: Some(1),
                asset_block_id: "img1".into(),
                asset_bbox: vec![100.0, 100.0, 500.0, 400.0],
                has_asset: true,
                match_score: 0.5,
                ..Default::default()
            }],
            official_table_count: 1,
        };

        let res = resolve_media_asset_conflicts(&mut fig_inv, &mut tbl_inv, &mut blocks);
        assert_eq!(res.len(), 1);
        assert_eq!(res[0].winner, "figure");
        assert!(!tbl_inv.tables[0].has_asset);

        let report = apply_object_writebacks(&mut blocks, &mut fig_inv, &mut tbl_inv);
        assert!(report.conflicts.is_empty());
        assert_eq!(blocks[1].role, "figure_inner_text");
        assert_eq!(blocks[1].object_owner_id.as_deref(), Some("fig_001"));
        assert_eq!(
            blocks[1].object_association_reason.as_deref(),
            Some("side_adjacent")
        );
        // Crop bbox expanded leftwards to include lbl_side (x0 = 65.0).
        assert_eq!(fig_inv.matched_figures[0].crop_bbox[0], 65.0);
    }
}
