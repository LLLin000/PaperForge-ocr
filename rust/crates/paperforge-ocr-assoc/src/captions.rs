//! Pure-DFA zero-lookaround figure/table caption parser and deterministic
//! caption-to-cluster / cross-page table family pairing.
//!
//! Mirrors `paperforge_ocr.voe.captions.parse_caption_ref` without any regex
//! lookarounds so worst-case parsing stays strictly linear in input length.

use std::collections::BTreeSet;
use std::sync::OnceLock;

use paperforge_ocr_ir::BBox;
use regex::Regex;
use serde::{Deserialize, Serialize};

use crate::grouping::ObjectCluster;
use crate::writeback::{
    FigureEntry, FigureInventory, MatchedAsset, TableEntry, TableInventory, TableSegment,
};

const BODY_VERBS: &[&str] = &[
    "show",
    "shows",
    "showed",
    "shown",
    "illustrate",
    "illustrates",
    "demonstrated",
    "demonstrates",
    "depict",
    "depicts",
    "present",
    "presents",
    "compare",
    "compares",
    "summarize",
    "summarizes",
    "summarise",
    "summarises",
    "indicate",
    "indicates",
    "reveal",
    "reveals",
    "is",
    "are",
    "was",
    "were",
    "has",
    "have",
    "had",
    "contain",
    "contains",
    "provide",
    "provides",
    "give",
    "gives",
    "describe",
    "describes",
    "list",
    "lists",
    "used",
    "uses",
    "using",
];

const CN_BODY_VERBS: &[&str] = &["显示", "表明", "展示"];

/// Canonical caption namespace.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CaptionNamespace {
    Main,
    Supplementary,
    ExtendedData,
    Appendix,
}

impl CaptionNamespace {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Main => "main",
            Self::Supplementary => "supplementary",
            Self::ExtendedData => "extended_data",
            Self::Appendix => "appendix",
        }
    }

    pub fn sort_rank(&self) -> u8 {
        match self {
            Self::Main => 0,
            Self::ExtendedData => 1,
            Self::Supplementary => 2,
            Self::Appendix => 3,
        }
    }
}

/// Parsed formal caption reference header.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CaptionRef {
    pub kind: String,
    pub namespace: String,
    pub number: i32,
    pub raw_label_token: String,
    #[serde(default)]
    pub is_continuation: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub subpanel_range: Option<String>,
}

/// Assembled caption unit used by grouping recognizers and pairing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CaptionUnit {
    pub caption_id: String,
    pub page: i32,
    pub bbox: BBox,
    #[serde(default)]
    pub source_block_ids: Vec<String>,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub caption_ref: Option<CaptionRef>,
    #[serde(default = "default_primary_slot")]
    pub slot_hint: String,
    #[serde(default)]
    pub is_formal: bool,
    #[serde(default)]
    pub style_consistency: f64,
}

fn default_primary_slot() -> String {
    "primary_caption".to_string()
}

/// Output of [`pair_captions_to_objects`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PairedObjectsOutput {
    pub figure_inventory: FigureInventory,
    pub table_inventory: TableInventory,
}

// ---------------------------------------------------------------------------
// Pure-DFA regexes (ZERO lookahead / lookbehind)
// ---------------------------------------------------------------------------

fn head_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?x)^\s*
            (?P<ns_word>(?i:supplementary|supporting|extended\s+data|additional\s+file|appendix)\s+)?
            (?P<kind>(?i:图版|反应式|路线|plates?|charts?|schemes?|sch\.?|tables?|tab\.|tbl\.?|figures?|figs?\.?|图|圖|ͼ|表))
            \s*
            (?:
                (?:(?P<prefix_a>[A-Za-z])\.?\s*)?
                (?P<arabic>\d+)(?:\.\d+)?(?:[-–—]\d+(?:\.\d+)?)?
                |
                (?P<roman>[IVXLCDM]{1,10})
                |
                (?P<prefix_r>[A-Za-z])\.?\s*(?P<roman_p>[IVXLCDM]{1,10})
            )
            (?P<alpha>[A-Za-z])?",
        )
        .expect("valid DFA caption head regex")
    })
}

fn cont_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?ix)^\s*(?:\(\s*(?:cont(?:inued)?\.?|续)\s*\)|（\s*续\s*）|cont(?:inued)?\.?|续)",
        )
        .expect("valid DFA continuation regex")
    })
}

fn note_prefix_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?ix)^(?:注|註|notes?|abbreviations?|\(?[a-z0-9]{1,2}\)|（[a-z0-9]{1,2}）)\s*[:：.\s]?",
        )
        .expect("valid DFA note prefix regex")
    })
}

fn subpanel_range_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\(\s*([A-Za-z])\s*[-–—]\s*([A-Za-z])\s*\)|\b([a-z])\s*[-–—]\s*([a-z])\b")
            .expect("valid DFA subpanel range regex")
    })
}

fn leading_alpha_word(s: &str) -> Option<&str> {
    let end = s
        .char_indices()
        .take_while(|(_, c)| c.is_ascii_alphabetic())
        .map(|(i, c)| i + c.len_utf8())
        .last()?;
    Some(&s[..end])
}

fn collapse_ws(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn roman_to_int(token: &str) -> Option<i32> {
    let tok = token.to_ascii_uppercase();
    if tok.is_empty() {
        return None;
    }
    let val_of = |c: char| -> Option<i32> {
        match c {
            'I' => Some(1),
            'V' => Some(5),
            'X' => Some(10),
            'L' => Some(50),
            'C' => Some(100),
            'D' => Some(500),
            'M' => Some(1000),
            _ => None,
        }
    };
    let mut total = 0i32;
    let mut prev = 0i32;
    for ch in tok.chars().rev() {
        let v = val_of(ch)?;
        if v < prev {
            total -= v;
        } else {
            total += v;
            prev = v;
        }
    }
    if !(1..=100).contains(&total) {
        return None;
    }
    // Canonical re-encode check (rejects IIII, IL, etc.).
    let table: &[(i32, &str)] = &[
        (100, "C"),
        (90, "XC"),
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ];
    let mut n = total;
    let mut enc = String::new();
    for &(v, sym) in table {
        while n >= v {
            enc.push_str(sym);
            n -= v;
        }
    }
    if enc == tok {
        Some(total)
    } else {
        None
    }
}

fn kind_of(word: &str) -> &'static str {
    let w: String = word
        .chars()
        .filter(|c| !c.is_whitespace())
        .flat_map(|c| c.to_lowercase())
        .collect();
    let w = w.trim_end_matches('.');
    if w.contains("图版") || w.contains("plate") {
        "plate"
    } else if w.starts_with("chart") {
        "chart"
    } else if w == "反应式" || w == "路线" || w.starts_with("scheme") || w.starts_with("sch") {
        "scheme"
    } else if w == "表" || w.starts_with("table") || w.starts_with("tab") || w.starts_with("tbl") {
        "table"
    } else {
        "figure"
    }
}

/// Extract a sub-panel range such as `"a-d"` from a caption string.
pub fn parse_subpanel_range(text: &str) -> Option<String> {
    let caps = subpanel_range_regex().captures(text)?;
    let (lo, hi) = match (caps.get(1), caps.get(2)) {
        (Some(a), Some(b)) => (a.as_str(), b.as_str()),
        _ => (caps.get(3)?.as_str(), caps.get(4)?.as_str()),
    };
    let lc = lo.chars().next()?.to_ascii_lowercase();
    let hc = hi.chars().next()?.to_ascii_lowercase();
    if lc.is_ascii_alphabetic() && hc.is_ascii_alphabetic() && lc < hc {
        Some(format!("{lc}-{hc}"))
    } else {
        None
    }
}

fn match_head(raw: &str) -> Option<regex::Captures<'_>> {
    let caps = head_regex().captures(raw)?;
    let full = caps.get(0)?;
    // Zero-lookaround equivalent of `(?![A-Za-z0-9])`.
    if let Some(next_ch) = raw[full.end()..].chars().next() {
        if next_ch.is_ascii_alphanumeric() {
            return None;
        }
    }
    Some(caps)
}

/// Parse a formal caption head at the start of `text` (or line 2-3 after a note/panel prefix).
/// Returns `None` for inline narrative citations (e.g. `"Figure 2 shows ..."`).
pub fn parse_caption_ref(text: &str) -> Option<CaptionRef> {
    let mut raw = text;
    let mut caps = match_head(raw);

    if caps.is_none() && raw.contains('\n') {
        let lines: Vec<&str> = raw
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .collect();
        if let Some(&first_ln) = lines.first() {
            if note_prefix_regex().is_match(first_ln) {
                for &line_s in lines.iter().skip(1).take(2) {
                    if let Some(m2) = match_head(line_s) {
                        raw = line_s;
                        caps = Some(m2);
                        break;
                    }
                }
            }
        }
    }

    let caps = caps?;
    let number = if let Some(arabic) = caps.name("arabic") {
        arabic.as_str().parse::<i32>().ok()?
    } else {
        let rom = caps
            .name("roman")
            .or_else(|| caps.name("roman_p"))
            .map(|m| m.as_str())
            .unwrap_or("");
        roman_to_int(rom)?
    };

    let mut end = caps.get(0)?.end();
    let mut is_cont = false;
    if let Some(cm) = cont_regex().find(&raw[end..]) {
        // Ensure bare "cont"/"continued"/"续" is followed by end or separator, matching Python.
        let after = &raw[end + cm.end()..];
        let matched_str = cm.as_str().trim();
        let paren_wrapped = matched_str.starts_with('(') || matched_str.starts_with('（');
        let ok_boundary = paren_wrapped
            || after.is_empty()
            || after.chars().next().is_some_and(|c| {
                c.is_whitespace() || matches!(c, ':' | '：' | '.' | '-' | '–' | '—')
            });
        if ok_boundary {
            is_cont = true;
            end += cm.end();
        }
    }

    // Inline-reference / narrative-verb guard.
    let rest = raw[end..].trim_start();
    if let Some(first_c) = rest.chars().next() {
        if !matches!(
            first_c,
            ':' | '.' | '|' | '—' | '–' | '-' | '：' | '。' | ';' | '；' | '、'
        ) {
            if CN_BODY_VERBS.iter().any(|v| rest.starts_with(v)) {
                return None;
            }
            if let Some(word) = leading_alpha_word(rest) {
                let kind_low: String = caps
                    .name("kind")
                    .map(|m| {
                        m.as_str()
                            .chars()
                            .filter(|c| c.is_ascii_alphabetic())
                            .flat_map(|c| c.to_lowercase())
                            .collect()
                    })
                    .unwrap_or_default();
                let plural_list = word == "and"
                    && matches!(kind_low.as_str(), "figs" | "figures")
                    && rest[word.len()..]
                        .trim_start()
                        .chars()
                        .next()
                        .is_some_and(|c| c.is_ascii_digit());
                let word_low = word.to_ascii_lowercase();
                if BODY_VERBS.contains(&word_low.as_str()) {
                    return None;
                }
                if (word == "in" || word == "and") && !plural_list {
                    return None;
                }
            }
        }
    }

    let ns_word = collapse_ws(
        &caps
            .name("ns_word")
            .map(|m| m.as_str().to_ascii_lowercase())
            .unwrap_or_default(),
    );
    let prefix = caps
        .name("prefix_a")
        .or_else(|| caps.name("prefix_r"))
        .map(|m| m.as_str().to_ascii_uppercase())
        .unwrap_or_default();

    let namespace = if ns_word.contains("extended") {
        CaptionNamespace::ExtendedData
    } else if matches!(
        ns_word.as_str(),
        "supplementary" | "supporting" | "additional file"
    ) {
        CaptionNamespace::Supplementary
    } else if ns_word == "appendix" {
        CaptionNamespace::Appendix
    } else if prefix == "S" {
        CaptionNamespace::Supplementary
    } else if !prefix.is_empty() {
        CaptionNamespace::Appendix
    } else {
        CaptionNamespace::Main
    };

    let token = collapse_ws(&raw[..end]);
    let kind = kind_of(caps.name("kind").map(|m| m.as_str()).unwrap_or("")).to_string();
    let subpanel_range = parse_subpanel_range(text);

    Some(CaptionRef {
        kind,
        namespace: namespace.as_str().to_string(),
        number,
        raw_label_token: token,
        is_continuation: is_cont,
        subpanel_range,
    })
}

// ---------------------------------------------------------------------------
// Deterministic caption-to-cluster & cross-page table family pairing
// ---------------------------------------------------------------------------

fn namespace_rank(ns: &str) -> u8 {
    match ns {
        "main" => 0,
        "extended_data" => 1,
        "supplementary" => 2,
        "appendix" => 3,
        _ => 4,
    }
}

fn is_figure_kind(kind: &str) -> bool {
    matches!(kind, "figure" | "chart" | "scheme" | "plate")
}

fn pair_affinity(cap: BBox, clu: BBox) -> f64 {
    let dx = (cap.x0 - clu.x1).max(clu.x0 - cap.x1).max(0.0);
    let dy = (cap.y0 - clu.y1).max(clu.y0 - cap.y1).max(0.0);
    let gap = (dx * dx + dy * dy).sqrt();
    let inter_x = (cap.x1.min(clu.x1) - cap.x0.max(clu.x0)).max(0.0);
    let denom = cap.width().min(clu.width()).max(1e-6);
    let h_ov = (inter_x / denom).clamp(0.0, 1.0);
    let prox = (1.0 - gap / 0.35).clamp(0.0, 1.0);
    0.70 * prox + 0.30 * h_ov
}

fn union_boxes(boxes: &[BBox]) -> Option<BBox> {
    let first = *boxes.first()?;
    let mut x0 = first.x0;
    let mut y0 = first.y0;
    let mut x1 = first.x1;
    let mut y1 = first.y1;
    for b in &boxes[1..] {
        x0 = x0.min(b.x0);
        y0 = y0.min(b.y0);
        x1 = x1.max(b.x1);
        y1 = y1.max(b.y1);
    }
    Some(BBox::from_xyxy(x0, y0, x1, y1))
}

/// Deterministically pair formal captions against grouped page clusters,
/// linking cross-page continuation tables into unified table families.
pub fn pair_captions_to_objects(
    captions: &[CaptionUnit],
    clusters: &[ObjectCluster],
) -> PairedObjectsOutput {
    let mut fig_caps: Vec<(&CaptionUnit, CaptionRef)> = Vec::new();
    let mut tbl_caps: Vec<(&CaptionUnit, CaptionRef)> = Vec::new();

    for cap in captions {
        let cref = cap
            .caption_ref
            .clone()
            .or_else(|| parse_caption_ref(&cap.text));
        let Some(cref) = cref else {
            continue;
        };
        if cref.kind == "table" {
            tbl_caps.push((cap, cref));
        } else if is_figure_kind(&cref.kind) {
            fig_caps.push((cap, cref));
        }
    }

    let sort_key = |cap: &CaptionUnit, cref: &CaptionRef| {
        (
            namespace_rank(&cref.namespace),
            cref.number,
            if cref.is_continuation { 1u8 } else { 0u8 },
            cap.page,
            (cap.bbox.y0 * 10_000.0).round() as i64,
            (cap.bbox.x0 * 10_000.0).round() as i64,
            cap.caption_id.clone(),
        )
    };
    fig_caps.sort_by_key(|a| sort_key(a.0, &a.1));
    tbl_caps.sort_by_key(|a| sort_key(a.0, &a.1));

    let mut used_clusters: BTreeSet<String> = BTreeSet::new();

    // --- Figure pairing (same-page first, then adjacent page fallback) ---
    let mut matched_figures: Vec<FigureEntry> = Vec::new();
    let mut fig_idx = 0usize;
    for (cap, cref) in &fig_caps {
        let mut best: Option<(f64, &ObjectCluster)> = None;
        for clu in clusters {
            if used_clusters.contains(&clu.cluster_id) {
                continue;
            }
            if clu.profile.semantic_kind == "table" && clu.profile.composition != "embedded_table" {
                continue;
            }
            if clu.page != cap.page {
                continue;
            }
            let sc = pair_affinity(cap.bbox, clu.bbox);
            let better = match best {
                None => sc > 0.05,
                Some((bs, bc)) => sc > bs || (sc == bs && clu.cluster_id < bc.cluster_id),
            };
            if better {
                best = Some((sc, clu));
            }
        }
        // Adjacent-page fallback for float-page figures.
        if best.is_none() {
            for clu in clusters {
                if used_clusters.contains(&clu.cluster_id) {
                    continue;
                }
                if clu.profile.semantic_kind == "table"
                    && clu.profile.composition != "embedded_table"
                {
                    continue;
                }
                if (clu.page - cap.page).abs() != 1 {
                    continue;
                }
                let sc = pair_affinity(cap.bbox, clu.bbox) * 0.75;
                let better = match best {
                    None => sc > 0.10,
                    Some((bs, bc)) => sc > bs || (sc == bs && clu.cluster_id < bc.cluster_id),
                };
                if better {
                    best = Some((sc, clu));
                }
            }
        }
        let Some((score, clu)) = best else {
            continue;
        };
        used_clusters.insert(clu.cluster_id.clone());
        fig_idx += 1;
        let figure_id = format!("fig_{fig_idx:03}");
        let mut matched_assets = Vec::with_capacity(clu.assets.len());
        let mut asset_block_ids = Vec::new();
        let mut asset_pages_set = BTreeSet::new();
        for a in &clu.assets {
            let bid = a
                .source_block_ids
                .first()
                .cloned()
                .unwrap_or_else(|| a.proposal_id.clone());
            matched_assets.push(MatchedAsset {
                block_id: bid.clone(),
                page: Some(a.page),
                bbox: a.bbox.to_array().to_vec(),
            });
            asset_block_ids.push(bid);
            asset_pages_set.insert(a.page);
        }
        let cbox = clu.bbox.to_array().to_vec();
        matched_figures.push(FigureEntry {
            figure_id,
            page: Some(cap.page),
            legend_page: Some(cap.page),
            legend_block_id: cap
                .source_block_ids
                .first()
                .cloned()
                .unwrap_or_else(|| cap.caption_id.clone()),
            text: cap.text.clone(),
            figure_number: Some(cref.number),
            namespace: Some(cref.namespace.clone()),
            matched_assets,
            asset_block_ids,
            asset_pages: asset_pages_set.into_iter().collect(),
            cluster_bbox: cbox.clone(),
            crop_bbox: cbox.clone(),
            asset_bbox: cbox,
            match_score: (score * 10_000.0).round() / 10_000.0,
            consumed_block_ids: Vec::new(),
            associated_text_block_ids: Vec::new(),
            association_status: Some("MATCHED".to_string()),
            hold_reason: None,
        });
    }

    // --- Table pairing with cross-page multi-asset family linking ---
    let mut tables: Vec<TableEntry> = Vec::new();
    let mut primary_id_by_family: std::collections::BTreeMap<(String, i32), String> =
        std::collections::BTreeMap::new();
    let mut table_idx = 0usize;

    for (cap, cref) in &tbl_caps {
        let fam_key = (cref.namespace.clone(), cref.number);
        let parent_id = if cref.is_continuation {
            primary_id_by_family.get(&fam_key).cloned()
        } else {
            None
        };

        let mut best: Option<(f64, &ObjectCluster)> = None;
        for clu in clusters {
            if used_clusters.contains(&clu.cluster_id) {
                continue;
            }
            if clu.page != cap.page {
                continue;
            }
            let is_tbl_like = clu.profile.semantic_kind == "table"
                || clu.profile.representation == "html_table"
                || clu.assets.iter().any(|a| a.has_table_html);
            let sc = pair_affinity(cap.bbox, clu.bbox) + if is_tbl_like { 0.25 } else { 0.0 };
            let better = match best {
                None => is_tbl_like || sc > 0.25,
                Some((bs, bc)) => sc > bs || (sc == bs && clu.cluster_id < bc.cluster_id),
            };
            if better {
                best = Some((sc, clu));
            }
        }

        // Cross-page continuation segment pickup on the next page.
        let mut extra_segments: Vec<TableSegment> = Vec::new();
        let mut primary_asset_id = String::new();
        let mut primary_asset_page: Option<i32> = None;
        let mut primary_bbox = Vec::new();
        let mut score_val = 0.0;
        let mut all_boxes = Vec::new();

        if let Some((sc, clu)) = best {
            used_clusters.insert(clu.cluster_id.clone());
            score_val = (sc.min(1.0) * 10_000.0).round() / 10_000.0;
            if let Some(first_a) = clu.assets.first() {
                primary_asset_id = first_a
                    .source_block_ids
                    .first()
                    .cloned()
                    .unwrap_or_else(|| first_a.proposal_id.clone());
                primary_asset_page = Some(first_a.page);
                primary_bbox = first_a.bbox.to_array().to_vec();
            }
            for (ai, a) in clu.assets.iter().enumerate() {
                let bid = a
                    .source_block_ids
                    .first()
                    .cloned()
                    .unwrap_or_else(|| a.proposal_id.clone());
                extra_segments.push(TableSegment {
                    page: a.page,
                    asset_block_id: bid,
                    asset_bbox: a.bbox.to_array().to_vec(),
                    is_continuation: cref.is_continuation || ai > 0,
                });
                all_boxes.push(a.bbox);
            }
        }

        let has_asset = !primary_asset_id.is_empty();
        let render_bbox = union_boxes(&all_boxes)
            .map(|b| b.to_array().to_vec())
            .unwrap_or_default();

        if let Some(pid) = parent_id {
            // Append cross-page continuation segment to the existing table family entry.
            if let Some(parent) = tables.iter_mut().find(|t| t.table_id == pid) {
                for seg in extra_segments {
                    if !parent.consumed_block_ids.contains(&seg.asset_block_id) {
                        parent.consumed_block_ids.push(seg.asset_block_id.clone());
                    }
                    parent.segments.push(seg);
                }
                if !cap.source_block_ids.is_empty() {
                    let cbid = &cap.source_block_ids[0];
                    if !parent.consumed_block_ids.contains(cbid) {
                        parent.consumed_block_ids.push(cbid.clone());
                    }
                }
                continue;
            }
        }

        table_idx += 1;
        let table_id = format!("table_{table_idx:03}");
        if !cref.is_continuation {
            primary_id_by_family
                .entry(fam_key)
                .or_insert_with(|| table_id.clone());
        }
        tables.push(TableEntry {
            table_id,
            page: Some(cap.page),
            asset_page: primary_asset_page,
            caption_block_id: cap
                .source_block_ids
                .first()
                .cloned()
                .unwrap_or_else(|| cap.caption_id.clone()),
            caption_text: cap.text.clone(),
            asset_block_id: primary_asset_id,
            asset_bbox: primary_bbox,
            render_bbox,
            segments: extra_segments,
            has_asset,
            is_continuation: cref.is_continuation,
            match_score: score_val,
            match_status: if has_asset {
                "matched".to_string()
            } else {
                "unmatched".to_string()
            },
            consumed_block_ids: Vec::new(),
        });
    }

    let official_figure_count = matched_figures.len();
    let official_table_count = tables
        .iter()
        .filter(|t| t.has_asset && !t.is_continuation)
        .count();

    PairedObjectsOutput {
        figure_inventory: FigureInventory {
            matched_figures,
            held_figures: Vec::new(),
            unresolved_clusters: Vec::new(),
            official_figure_count,
            ownership_resolutions: Vec::new(),
            ownership_conflicts: Vec::new(),
        },
        table_inventory: TableInventory {
            tables,
            official_table_count,
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_arabic_roman_supp_appendix_and_rejects_inline() {
        let f1 = parse_caption_ref("Figure 2. Architecture overview (a-d).").unwrap();
        assert_eq!(f1.kind, "figure");
        assert_eq!(f1.namespace, "main");
        assert_eq!(f1.number, 2);
        assert_eq!(f1.subpanel_range.as_deref(), Some("a-d"));

        let t_rom = parse_caption_ref("Table IV: Baseline characteristics.").unwrap();
        assert_eq!(t_rom.kind, "table");
        assert_eq!(t_rom.number, 4);

        assert!(parse_caption_ref("Table IIII: Invalid roman.").is_none());

        let s1 = parse_caption_ref("Fig. S3 (cont.) Kaplan-Meier curves").unwrap();
        assert_eq!(s1.namespace, "supplementary");
        assert_eq!(s1.number, 3);
        assert!(s1.is_continuation);

        let a1 = parse_caption_ref("Table A1. Sensitivity analysis.").unwrap();
        assert_eq!(a1.namespace, "appendix");
        assert_eq!(a1.number, 1);

        let zh = parse_caption_ref("注：(a) 示意图\n图 5 模型性能对比").unwrap();
        assert_eq!(zh.kind, "figure");
        assert_eq!(zh.number, 5);

        assert!(parse_caption_ref("Figure 2 shows improved recall.").is_none());
        assert!(parse_caption_ref("Table 1 summarizes cohort demographics.").is_none());
        assert!(parse_caption_ref("图 1 显示显著差异。").is_none());
    }
}
