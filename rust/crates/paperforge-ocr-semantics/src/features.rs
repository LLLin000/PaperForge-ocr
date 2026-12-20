//! Deterministic feature extractors for `paperforge-ocr-arbiter`'s Seam 1 heads:
//! - `extract_seam1_block_features`: exact 51-dim block feature vector matching `arbiter/hybrid.py`
//! - `extract_meta_callout_features`: exact 65-dim topology/container/callout feature vector
//! - `build_mc_stack_inputs`: `(seq_ids, container_ids)` matching `McNeighborhoodStacker::apply`
//! - `resolve_structured_meta_role`: maps `meta_structured` predictions to fine metadata roles

use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

use paperforge_ocr_layout::structural_cues::{
    re_fig_cap, re_h1_num, re_h2_num, re_tbl_cap, re_top_level_anchor,
};
use regex::Regex;

use crate::normalize::{build_blueprint_summary, extract_block_style, BlueprintSummary};
use crate::seed_roles::{infer_page_dims, is_cjk_char, norm_box, SemanticBlock};

/// Exact dimensionality of `extract_seam1_block_features` (`seam1_role` head).
pub const SEAM1_BLOCK_FEAT_DIM: usize = 51;

/// Exact dimensionality of `extract_meta_callout_features` (`seam1_meta_callout` head).
pub const META_CALLOUT_FEAT_DIM: usize = 65;

/// Canonical class order for `seam1_meta_callout`.
pub const META_CALLOUT_CLASSES: &[&str] = &[
    "body_prose",
    "meta_structured",
    "meta_noise",
    "callout_box",
    "heading",
];

const ROLE_RAW_VOCAB: &[&str] = &[
    "text",
    "paragraph_title",
    "doc_title",
    "figure_title",
    "table_title",
    "image",
    "chart",
    "figure",
    "table",
    "header",
    "footer",
    "number",
    "footnote",
    "reference",
    "reference_content",
    "abstract",
    "aside_text",
    "formula",
    "formula_number",
    "algorithm",
    "seal",
    "vision_footnote",
    "content",
    "caption",
    "other",
];

const ROLE_RAW_OTHER_ID: usize = 24;

#[inline]
fn role_raw_id(label: &str) -> usize {
    let lower = label.to_ascii_lowercase();
    ROLE_RAW_VOCAB
        .iter()
        .position(|&k| k == lower)
        .unwrap_or(ROLE_RAW_OTHER_ID)
}

fn re_num_head() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*\d+(?:\.\d+){0,3}\.?\s+[A-Za-z\u{4e00}-\u{9fff}]")
            .expect("valid re_num_head")
    })
}

fn re_roman_head() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*[IVX]{1,4}\.\s+[A-Z]").expect("valid re_roman_head"))
}

fn re_std_head() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^\s*(?:abstract|introduction|background|methods?|materials?\s+and\s+methods?|patients?\s+and\s+methods?|experimental|results?|discussion|conclusions?|acknowledg(?:e)?ments?|references|funding|ethics|limitations|statistical\s+analysis|引言|前言|摘要|摘\s*要|材料与方法|结果|讨论|结论|参考文献)\s*\.?\s*$",
        )
        .expect("valid re_std_head")
    })
}

fn re_bib() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\bet\s+al\.|\bdoi\s*:|\b(?:19|20)\d{2}\s*[;:,]\s*\d+|\[\d+\]\s+[A-Z]|\d{4};\s*\d+\(\d+\))",
        )
        .expect("valid re_bib")
    })
}

fn re_mc_doi_url() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:10\.\d{4,9}/\S+|\borcid\b|https?://|www\.|\bdoi\s*:|\bpii\s*:|\bissn\b)",
        )
        .expect("valid re_mc_doi_url")
    })
}

fn re_mc_copyright() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:©|\(c\)\s*\d{4}|\bcopyright\b|\ball\s+rights\s+reserved\b|\bcreative\s+commons\b|\bopen\s+access\b|\bdistributed\s+under\s+the\s+terms\b|\belsevier\b|\bspringer\b|\bwiley\b)",
        )
        .expect("valid re_mc_copyright")
    })
}

fn re_mc_dates() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?is)(?:\barticle\s+history\b|\bcontents\s+lists\s+available\b|\bjournal\s+homepage\b|\b(?:received|revised|accepted|published|available\s+online)\b.{0,80}\b(?:19|20)\d{2}\b)",
        )
        .expect("valid re_mc_dates")
    })
}

fn re_mc_affil() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:\bdepartment\s+of\b|\buniversity\b|\bhospital\b|\binstitute\b|\bschool\s+of\b|\bcollege\b|\bcenter\s+for\b|\bcentre\s+for\b|\blaboratory\b|\bfaculty\s+of\b|学院|大学|医院|研究所|实验室)",
        )
        .expect("valid re_mc_affil")
    })
}

fn re_mc_keywords() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^\s*(?:keywords?|key\s+words?|index\s+terms?|关键词|关键字)\s*[:：]?")
            .expect("valid re_mc_keywords")
    })
}

fn re_mc_funding_coi() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)\b(?:funding|conflicts?\s+of\s+interest|competing\s+interests?|acknowledg?ments?|author\s+contributions?|correspond(?:ence|ing)|ethics\s+approval|data\s+availability|financial\s+support|grant\s+(?:no|number))\b",
        )
        .expect("valid re_mc_funding_coi")
    })
}

fn re_mc_callout_kv() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?im)(?:^\s*(?:•|▪|■|►|\*\s+|\-\s+|(?:Question|Findings|Meaning)(?:\s*:|\s+(?-i:[A-Z]))|(?:Key\s+points?|Highlights?|Research\s+in\s+context|Added\s+value|Clinical\s+perspective|Box\s+\d+)\b))",
        )
        .expect("valid re_mc_callout_kv")
    })
}

fn re_bullet_start() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*(?:[•▪■►●]|[-*]\s+)").expect("valid re_bullet_start"))
}

fn re_list_num_line() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*(?:[•▪■►●]|[-*]\s+|\d+[\.\)]\s+)").expect("valid re_list_num_line")
    })
}

fn re_author_part() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^[A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.?(?:[A-Z]\.?)?|\s+[A-Z][a-zA-Z'\-]+)")
            .expect("valid re_author_part")
    })
}

fn re_author_sup() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"[a-zA-Z]\s*[,*†‡§\d]{1,3}(?:[,;\s]|$)").expect("valid re_author_sup")
    })
}

fn re_bold_leadin_fallback() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:Question|Findings|Meaning|Evidence\s+before|Added\s+value|Implications)\b",
        )
        .expect("valid re_bold_leadin_fallback")
    })
}

fn re_correspond() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\bcorrespond(?:ence|ing)\b").expect("valid re_correspond"))
}

/// Detect structured author-byline blocks matching `hybrid.py:_is_author_list_cue`.
pub fn is_author_list_cue(text: &str) -> bool {
    if text.is_empty() || text.chars().count() > 500 || text.ends_with('.') {
        return false;
    }
    if re_mc_dates().is_match(text) || re_mc_affil().is_match(text) {
        return false;
    }
    let parts: Vec<&str> = text
        .split([',', ';'])
        .map(str::trim)
        .filter(|p| !p.is_empty())
        .collect();
    if parts.len() < 2 {
        return false;
    }
    let name_hits = parts
        .iter()
        .filter(|p| re_author_part().is_match(p))
        .count();
    let has_sup = re_author_sup().is_match(text);
    name_hits >= 2 && (parts.len() >= 3 || has_sup)
}

/// Map predicted `meta_structured` to the finest compatible engine metadata role.
pub fn resolve_structured_meta_role(text: &str) -> &'static str {
    if re_mc_keywords().is_match(text) {
        "keywords"
    } else if text.contains('@') || re_correspond().is_match(text) {
        "correspondence"
    } else if re_mc_doi_url().is_match(text) && text.chars().count() <= 200 {
        "doi"
    } else if re_mc_affil().is_match(text) {
        "affiliation"
    } else if is_author_list_cue(text) {
        "authors"
    } else {
        "frontmatter_support"
    }
}

fn median_f64(vals: &mut [f64], fallback: f64) -> f64 {
    if vals.is_empty() {
        return fallback;
    }
    vals.sort_by(f64::total_cmp);
    let mid = vals.len() / 2;
    if vals.len() % 2 == 1 {
        vals[mid]
    } else {
        (vals[mid - 1] + vals[mid]) * 0.5
    }
}

struct PageLayoutStats {
    by_page: BTreeMap<i32, Vec<usize>>,
    page_dims: BTreeMap<i32, (f64, f64)>,
    page_med_h: BTreeMap<i32, f64>,
    page_med_w: BTreeMap<i32, f64>,
}

fn compute_page_layout_stats(blocks: &[SemanticBlock]) -> PageLayoutStats {
    let mut by_page: BTreeMap<i32, Vec<usize>> = BTreeMap::new();
    for (i, b) in blocks.iter().enumerate() {
        by_page.entry(b.page.max(1)).or_default().push(i);
    }
    let mut page_dims = BTreeMap::new();
    let mut page_med_h = BTreeMap::new();
    let mut page_med_w = BTreeMap::new();
    for (&pg, idxs) in &by_page {
        let refs: Vec<&SemanticBlock> = idxs.iter().map(|&i| &blocks[i]).collect();
        let (fpw, fph) = infer_page_dims(&refs);
        page_dims.insert(pg, (fpw, fph));
        let mut hs = Vec::new();
        let mut ws = Vec::new();
        for &idx in idxs {
            let [x0, y0, x1, y1] = norm_box(&blocks[idx], fpw, fph);
            if x1 > x0 && y1 > y0 {
                ws.push(x1 - x0);
                hs.push(y1 - y0);
            }
        }
        page_med_h.insert(pg, median_f64(&mut hs, 0.03));
        page_med_w.insert(pg, median_f64(&mut ws, 0.40));
    }
    PageLayoutStats {
        by_page,
        page_dims,
        page_med_h,
        page_med_w,
    }
}

/// Extract the exact 51-dim `seam1_role` block feature matrix (matches `hybrid.py`).
///
/// Returns one `[f32; 51]` row per index in `indices` (or all blocks when `None`).
pub fn extract_seam1_block_features(
    blocks: &[SemanticBlock],
    blueprint: Option<&BlueprintSummary>,
    indices: Option<&[usize]>,
) -> Vec<[f32; SEAM1_BLOCK_FEAT_DIM]> {
    let owned_bp;
    let bp = match blueprint {
        Some(b) => b,
        None => {
            owned_bp = build_blueprint_summary(blocks);
            &owned_bp
        }
    };
    let all_idx: Vec<usize> = (0..blocks.len()).collect();
    let target_indices = indices.unwrap_or(&all_idx);
    if target_indices.is_empty() {
        return Vec::new();
    }

    let max_page = bp.total_pages.max(1);
    let stats = compute_page_layout_stats(blocks);
    let mut out = Vec::with_capacity(target_indices.len());

    for &i in target_indices {
        let b = &blocks[i];
        let pg = b.page.max(1);
        let (fpw, fph) = stats.page_dims[&pg];
        let [x0, y0, x1, y1] = norm_box(b, fpw, fph);
        let w = (x1 - x0).max(0.0);
        let h = (y1 - y0).max(0.0);

        let mut gap_above = 1.0_f64;
        let mut gap_below = 1.0_f64;
        let mut prev_rl = ROLE_RAW_OTHER_ID;
        let mut next_rl = ROLE_RAW_OTHER_ID;
        let mut prev_len = 0.0_f64;
        let mut next_len = 0.0_f64;

        if i > 0 && blocks[i - 1].page.max(1) == pg {
            let [_, _, _, py1] = norm_box(&blocks[i - 1], fpw, fph);
            gap_above = (y0 - py1).clamp(-0.2, 1.0);
            prev_rl = role_raw_id(&blocks[i - 1].raw_label);
            prev_len = (blocks[i - 1].text.chars().count() as f64).ln_1p();
        }
        if i + 1 < blocks.len() && blocks[i + 1].page.max(1) == pg {
            let [_, ny0, _, _] = norm_box(&blocks[i + 1], fpw, fph);
            gap_below = (ny0 - y1).clamp(-0.2, 1.0);
            next_rl = role_raw_id(&blocks[i + 1].raw_label);
            next_len = (blocks[i + 1].text.chars().count() as f64).ln_1p();
        }

        let text = b.text.trim();
        let n_chars = text.chars().count();
        let n_words = text.split_whitespace().count();
        let mut alpha = 0usize;
        let mut upper = 0usize;
        let mut digits = 0usize;
        let mut has_cjk = false;
        for ch in text.chars() {
            if ch.is_alphabetic() {
                alpha += 1;
                if ch.is_uppercase() {
                    upper += 1;
                }
            }
            if ch.is_ascii_digit() {
                digits += 1;
            }
            if is_cjk_char(ch) {
                has_cjk = true;
            }
        }
        let rl_str = b.raw_label.to_ascii_lowercase();
        let rl_id = role_raw_id(&rl_str);

        let st = extract_block_style(b);
        let fs_ratio = if let Some(rel) = st.rel_override {
            rel
        } else if let (Some(fs), true, Some(bfs)) =
            (st.font_size, bp.has_body_style, bp.body_font_size)
        {
            (fs / bfs).clamp(0.4, 3.5)
        } else {
            1.0
        };
        let is_bold = if st.is_bold && !bp.body_is_bold {
            1.0
        } else {
            0.0
        };
        let is_italic = if st.is_italic && !bp.body_is_italic {
            1.0
        } else {
            0.0
        };
        let is_colored = if st.is_colored && !bp.body_is_colored {
            1.0
        } else {
            0.0
        };

        let key = (pg, b.block_id.clone());
        let cluster_spread = bp
            .cluster_by_key
            .get(&key)
            .and_then(|cid| bp.cluster_page_spread.get(cid))
            .map(|&cnt| cnt as f64 / max_page as f64)
            .unwrap_or(0.0);
        let matches_body = if bp.matches_body_style(b) { 1.0 } else { 0.0 };
        let matches_cap = if bp.matches_caption_style(b) {
            1.0
        } else {
            0.0
        };
        let is_chrome = if bp.chrome.repeating_chrome_keys.contains(&key) {
            1.0
        } else {
            0.0
        };
        let after_ref = if bp.ref_start_page.is_some_and(|rsp| pg >= rsp) {
            1.0
        } else {
            0.0
        };

        let p_idxs = &stats.by_page[&pg];
        let pos_in_page = if p_idxs.len() > 1 {
            let local_pos = p_idxs.iter().position(|&pi| pi == i).unwrap_or(0);
            local_pos as f64 / (p_idxs.len() - 1) as f64
        } else {
            0.5
        };

        let ends_sent = text
            .chars()
            .last()
            .map(|c| matches!(c, '.' | '!' | '?'))
            .unwrap_or(false);
        let bib_hits = re_bib().find_iter(text).count().min(4);

        let row: [f32; SEAM1_BLOCK_FEAT_DIM] = [
            rl_id as f32,
            if rl_str == "text" { 1.0 } else { 0.0 },
            if rl_str == "paragraph_title" {
                1.0
            } else {
                0.0
            },
            if matches!(rl_str.as_str(), "figure_title" | "caption") {
                1.0
            } else {
                0.0
            },
            if rl_str == "table_title" { 1.0 } else { 0.0 },
            if matches!(rl_str.as_str(), "reference" | "reference_content") {
                1.0
            } else {
                0.0
            },
            if matches!(rl_str.as_str(), "image" | "chart" | "figure" | "table") {
                1.0
            } else {
                0.0
            },
            if matches!(
                rl_str.as_str(),
                "header" | "footer" | "number" | "footnote" | "aside_text"
            ) {
                1.0
            } else {
                0.0
            },
            x0 as f32,
            y0 as f32,
            x1 as f32,
            y1 as f32,
            w as f32,
            h as f32,
            (w * h) as f32,
            (w / h.max(0.001)) as f32,
            (h / stats.page_med_h[&pg].max(0.001)) as f32,
            (w / stats.page_med_w[&pg].max(0.001)) as f32,
            ((x0 + x1) * 0.5 - 0.5).abs() as f32,
            (pg as f64 / max_page as f64) as f32,
            if pg == 1 { 1.0 } else { 0.0 },
            if pg >= (max_page - 1).max(2) {
                1.0
            } else {
                0.0
            },
            pos_in_page as f32,
            if b.in_visual_container { 1.0 } else { 0.0 },
            gap_above as f32,
            gap_below as f32,
            prev_rl as f32,
            next_rl as f32,
            prev_len as f32,
            next_len as f32,
            fs_ratio as f32,
            is_bold,
            is_italic,
            (n_chars as f64).ln_1p() as f32,
            (n_words as f64).ln_1p() as f32,
            if ends_sent { 1.0 } else { 0.0 },
            if alpha > 0 {
                (upper as f64 / alpha.max(1) as f64) as f32
            } else {
                0.0
            },
            (digits as f64 / n_chars.max(1) as f64) as f32,
            if re_fig_cap().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_tbl_cap().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_num_head().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_roman_head().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_std_head().is_match(text) {
                1.0
            } else {
                0.0
            },
            bib_hits as f32,
            if has_cjk { 1.0 } else { 0.0 },
            is_colored,
            matches_body,
            matches_cap,
            cluster_spread as f32,
            is_chrome,
            after_ref,
        ];
        out.push(row);
    }

    out
}

fn same_col(a: [f64; 4], b: [f64; 4]) -> bool {
    if (a[0] - b[0]).abs() <= 0.08 {
        return true;
    }
    let wa = (a[2] - a[0]).max(1e-6);
    let wb = (b[2] - b[0]).max(1e-6);
    let ov = (a[2].min(b[2]) - a[0].max(b[0])).max(0.0);
    (ov / wa.min(wb)) >= 0.50
}

fn is_bullet_or_question(text: &str) -> bool {
    re_bullet_start().is_match(text) || text.ends_with('?') || text.ends_with('？')
}

/// Extract the exact 65-dim `seam1_meta_callout` feature matrix (matches `hybrid.py`).
pub fn extract_meta_callout_features(
    blocks: &[SemanticBlock],
    blueprint: Option<&BlueprintSummary>,
    indices: Option<&[usize]>,
) -> Vec<[f32; META_CALLOUT_FEAT_DIM]> {
    let owned_bp;
    let bp = match blueprint {
        Some(b) => b,
        None => {
            owned_bp = build_blueprint_summary(blocks);
            &owned_bp
        }
    };
    let all_idx: Vec<usize> = (0..blocks.len()).collect();
    let target_indices = indices.unwrap_or(&all_idx);
    if target_indices.is_empty() {
        return Vec::new();
    }

    let max_page = bp.total_pages.max(1);
    let stats = compute_page_layout_stats(blocks);
    let styles: Vec<_> = blocks.iter().map(extract_block_style).collect();

    let mut abs_anchor_idx: HashMap<i32, usize> = HashMap::new();
    let mut page_callout_cue: HashMap<i32, f32> = HashMap::new();
    for (g_idx, blk) in blocks.iter().enumerate() {
        let pg_g = blk.page.max(1);
        if !abs_anchor_idx.contains_key(&pg_g)
            && (blk.role == "abstract_heading" || blk.raw_label.eq_ignore_ascii_case("abstract"))
        {
            abs_anchor_idx.insert(pg_g, g_idx);
        }
        if blk.in_visual_container || re_mc_callout_kv().is_match(blk.text.trim()) {
            page_callout_cue.insert(pg_g, 1.0);
        }
    }

    let nb_cue = |nb: &SemanticBlock, nb_txt: &str| -> f32 {
        if re_mc_callout_kv().is_match(nb_txt)
            || nb.in_visual_container
            || re_bullet_start().is_match(nb_txt)
            || nb_txt.ends_with('?')
            || nb_txt.ends_with('？')
        {
            1.0
        } else {
            0.0
        }
    };

    let neighbor_feats = |nb_idx: Option<usize>,
                          cur_pg: i32,
                          cur_x0: f64,
                          cur_w: f64,
                          dims: (f64, f64)|
     -> [f32; 5] {
        let Some(idx) = nb_idx else {
            return [0.0; 5];
        };
        if idx >= blocks.len() || blocks[idx].page.max(1) != cur_pg {
            return [0.0; 5];
        }
        let nb = &blocks[idx];
        let [nb_x0, _, nb_x1, _] = norm_box(nb, dims.0, dims.1);
        let nb_w = (nb_x1 - nb_x0).max(0.0);
        let nb_txt = nb.text.trim();
        let nb_rl = nb.raw_label.to_ascii_lowercase();
        let nb_st = &styles[idx];
        let n_chars = nb_txt.chars().count();
        [
            if (cur_x0 - nb_x0).abs() <= 0.04 {
                1.0
            } else {
                0.0
            },
            if (cur_w - nb_w).abs() <= 0.10 {
                1.0
            } else {
                0.0
            },
            nb_cue(nb, nb_txt),
            if nb_rl == "paragraph_title" || (nb_st.is_bold && n_chars > 0 && n_chars <= 60) {
                1.0
            } else {
                0.0
            },
            if matches!(nb.role.as_str(), "abstract_heading" | "abstract_body")
                || nb_rl == "abstract"
            {
                1.0
            } else {
                0.0
            },
        ]
    };

    let mut out = Vec::with_capacity(target_indices.len());
    for &i in target_indices {
        let b = &blocks[i];
        let pg = b.page.max(1);
        let dims = stats.page_dims[&pg];
        let [x0, y0, x1, y1] = norm_box(b, dims.0, dims.1);
        let w = (x1 - x0).max(0.0);
        let h = (y1 - y0).max(0.0);
        let cur_box = [x0, y0, x1, y1];

        let mut gap_above = 1.0_f64;
        let mut gap_below = 1.0_f64;
        if i > 0 && blocks[i - 1].page.max(1) == pg {
            let [_, _, _, py1] = norm_box(&blocks[i - 1], dims.0, dims.1);
            gap_above = (y0 - py1).clamp(-0.2, 1.0);
        }
        if i + 1 < blocks.len() && blocks[i + 1].page.max(1) == pg {
            let [_, ny0, _, _] = norm_box(&blocks[i + 1], dims.0, dims.1);
            gap_below = (ny0 - y1).clamp(-0.2, 1.0);
        }

        let text = b.text.trim();
        let n_chars = text.chars().count();
        let n_words = text.split_whitespace().count();
        let lines: Vec<&str> = text.lines().filter(|ln| !ln.trim().is_empty()).collect();
        let n_lines = if text.is_empty() {
            0
        } else {
            lines.len().max(1)
        };

        let st = &styles[i];
        let fs_ratio = if let Some(rel) = st.rel_override {
            rel
        } else if let (Some(fs), true, Some(bfs)) =
            (st.font_size, bp.has_body_style, bp.body_font_size)
        {
            (fs / bfs).clamp(0.4, 3.5)
        } else {
            1.0
        };
        let is_bold = if st.is_bold && !bp.body_is_bold {
            1.0
        } else {
            0.0
        };
        let is_italic = if st.is_italic && !bp.body_is_italic {
            1.0
        } else {
            0.0
        };
        let is_colored = if st.is_colored && !bp.body_is_colored {
            1.0
        } else {
            0.0
        };
        let key = (pg, b.block_id.clone());
        let cluster_spread = bp
            .cluster_by_key
            .get(&key)
            .and_then(|cid| bp.cluster_page_spread.get(cid))
            .map(|&cnt| cnt as f64 / max_page as f64)
            .unwrap_or(0.0);

        let zone = bp.macro_zone_for(b);
        let rl_str = b.raw_label.to_ascii_lowercase();

        let is_question = if text.ends_with('?') || text.ends_with('？') {
            1.0
        } else {
            0.0
        };
        let is_bullet_start = if re_bullet_start().is_match(text) {
            1.0
        } else {
            0.0
        };
        let bullet_line_ratio = if !lines.is_empty() {
            lines
                .iter()
                .filter(|ln| re_list_num_line().is_match(ln))
                .count() as f64
                / lines.len() as f64
        } else {
            0.0
        };
        let is_short_title_like = if (3..=48).contains(&n_chars)
            && n_lines == 1
            && !text.ends_with('.')
            && !text.ends_with('。')
        {
            1.0
        } else {
            0.0
        };
        let is_abstract_rl = if rl_str == "abstract" { 1.0 } else { 0.0 };
        let rel_to_abstract = match abs_anchor_idx.get(&pg) {
            Some(&ai) if i < ai => -1.0,
            Some(&ai) if i > ai => 1.0,
            _ => 0.0,
        };

        let prev1_f = neighbor_feats(i.checked_sub(1), pg, x0, w, dims);
        let next1_f = neighbor_feats(Some(i + 1), pg, x0, w, dims);
        let prev2_cue = if i >= 2 && blocks[i - 2].page.max(1) == pg {
            nb_cue(&blocks[i - 2], blocks[i - 2].text.trim())
        } else {
            0.0
        };
        let next2_cue = if i + 2 < blocks.len() && blocks[i + 2].page.max(1) == pg {
            nb_cue(&blocks[i + 2], blocks[i + 2].text.trim())
        } else {
            0.0
        };

        // Callout anchor shadow.
        let mut in_callout_anchor_shadow = 0.0_f32;
        let mut prev_top_y0 = y0;
        let mut steps_back = 0usize;
        for back_j in (0..i).rev() {
            let ab = &blocks[back_j];
            if ab.page.max(1) != pg {
                break;
            }
            let ab_txt = ab.text.trim();
            if ab.role == "abstract_heading"
                || re_h1_num().is_match(ab_txt)
                || re_h2_num().is_match(ab_txt)
                || re_top_level_anchor().is_match(ab_txt)
            {
                break;
            }
            let abb = norm_box(ab, dims.0, dims.1);
            if !same_col(cur_box, abb) {
                continue;
            }
            if prev_top_y0 - abb[3] > 0.08 {
                break;
            }
            steps_back += 1;
            if re_mc_callout_kv().is_match(ab_txt) || ab.in_visual_container {
                in_callout_anchor_shadow = 1.0 / (1.0 + steps_back as f32);
                break;
            }
            prev_top_y0 = abb[1];
            if steps_back >= 8 {
                break;
            }
        }

        // Same-column contiguous bullet/Q&A run length.
        let mut bullet_run_cnt = if is_bullet_or_question(text) {
            1usize
        } else {
            0
        };
        if bullet_run_cnt > 0 {
            for step_dir in [-1_isize, 1_isize] {
                let mut steps_s = 0usize;
                let mut ref_y0 = y0;
                let mut ref_y1 = y1;
                let mut j_cur = i as isize + step_dir;
                while j_cur >= 0 && (j_cur as usize) < blocks.len() && steps_s < 4 {
                    let nb_s = &blocks[j_cur as usize];
                    if nb_s.page.max(1) != pg {
                        break;
                    }
                    let nbb = norm_box(nb_s, dims.0, dims.1);
                    j_cur += step_dir;
                    if !same_col(cur_box, nbb) {
                        continue;
                    }
                    let vgap = if step_dir == -1 {
                        ref_y0 - nbb[3]
                    } else {
                        nbb[1] - ref_y1
                    };
                    if vgap > 0.06 || vgap < -0.02 {
                        break;
                    }
                    if !is_bullet_or_question(nb_s.text.trim()) {
                        break;
                    }
                    bullet_run_cnt += 1;
                    steps_s += 1;
                    ref_y0 = nbb[1];
                    ref_y1 = nbb[3];
                }
            }
        }
        let same_col_bullet_run_len = (bullet_run_cnt as f32 / 5.0).min(1.0);

        let spans_raw: Vec<_> = b
            .span_metadata
            .iter()
            .filter(|s| !s.text.trim().is_empty())
            .collect();
        let has_bold_leadin_phrase = if spans_raw.len() >= 2 && n_chars >= 45 {
            let first_len = spans_raw[0].text.trim().chars().count();
            let tail = &spans_raw[1..];
            let tail_bold_ratio =
                tail.iter().filter(|s| s.is_bold).count() as f64 / tail.len() as f64;
            if spans_raw[0].is_bold && (3..=45).contains(&first_len) && tail_bold_ratio <= 0.25 {
                1.0
            } else {
                0.0
            }
        } else if re_bold_leadin_fallback().is_match(text) {
            1.0
        } else {
            0.0
        };
        let has_page_callout = page_callout_cue.get(&pg).copied().unwrap_or(0.0);

        let ends_sent_mc = text
            .chars()
            .last()
            .map(|c| matches!(c, '.' | '!' | '?' | '。'))
            .unwrap_or(false);
        let has_container_ref = b.container_of.is_some() || b.container_text.is_some();

        let row: [f32; META_CALLOUT_FEAT_DIM] = [
            if zone == "FRONTMATTER" { 1.0 } else { 0.0 },
            if zone == "ABSTRACT" { 1.0 } else { 0.0 },
            if zone == "BODY" { 1.0 } else { 0.0 },
            if zone == "REFERENCES" { 1.0 } else { 0.0 },
            if bp.is_before_first_body_section(b) {
                1.0
            } else {
                0.0
            },
            if bp.is_backmatter_meta_region(b) {
                1.0
            } else {
                0.0
            },
            ((pg - 1) as f64 / (max_page - 1).max(1) as f64) as f32,
            x0 as f32,
            y0 as f32,
            x1 as f32,
            y1 as f32,
            w as f32,
            h as f32,
            (w * h) as f32,
            (h / stats.page_med_h[&pg].max(0.001)) as f32,
            (w / stats.page_med_w[&pg].max(0.001)) as f32,
            if w <= 0.36 && (x1 <= 0.42 || x0 >= 0.58) {
                1.0
            } else {
                0.0
            },
            if b.in_visual_container { 1.0 } else { 0.0 },
            if has_container_ref { 1.0 } else { 0.0 },
            gap_above as f32,
            gap_below as f32,
            if bp.matches_body_style(b) { 1.0 } else { 0.0 },
            fs_ratio as f32,
            is_bold,
            is_italic,
            is_colored,
            cluster_spread as f32,
            (n_chars as f64).ln_1p() as f32,
            (n_words as f64).ln_1p() as f32,
            (n_lines as f64).ln_1p() as f32,
            (n_words as f64 / n_lines.max(1) as f64).ln_1p() as f32,
            if ends_sent_mc { 1.0 } else { 0.0 },
            if text.contains('@') { 1.0 } else { 0.0 },
            if re_mc_doi_url().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_mc_copyright().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_mc_dates().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_mc_affil().is_match(text) {
                1.0
            } else {
                0.0
            },
            if is_author_list_cue(text) { 1.0 } else { 0.0 },
            if re_mc_keywords().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_mc_funding_coi().is_match(text) {
                1.0
            } else {
                0.0
            },
            if re_mc_callout_kv().is_match(text) {
                1.0
            } else {
                0.0
            },
            if rl_str == "paragraph_title" {
                1.0
            } else {
                0.0
            },
            if rl_str == "doc_title" { 1.0 } else { 0.0 },
            is_question,
            is_bullet_start,
            bullet_line_ratio as f32,
            is_short_title_like,
            is_abstract_rl,
            rel_to_abstract,
            prev1_f[0],
            prev1_f[1],
            prev1_f[2],
            prev1_f[3],
            prev1_f[4],
            next1_f[0],
            next1_f[1],
            next1_f[2],
            next1_f[3],
            next1_f[4],
            prev2_cue,
            next2_cue,
            in_callout_anchor_shadow,
            same_col_bullet_run_len,
            has_bold_leadin_phrase,
            has_page_callout,
        ];
        out.push(row);
    }

    out
}

/// Build `(seq_ids, container_ids)` vectors for `paperforge_ocr_arbiter::McNeighborhoodStacker::apply`.
pub fn build_mc_stack_inputs(doc_id: &str, blocks: &[SemanticBlock]) -> (Vec<String>, Vec<String>) {
    let mut seq_ids = Vec::with_capacity(blocks.len());
    let mut container_ids = Vec::with_capacity(blocks.len());
    for b in blocks {
        let seq = format!("{doc_id}:p{}", b.page.max(1));
        let cont = if let Some(ref cid) = b.container_of {
            format!("{seq}:c:{cid}")
        } else if b.in_visual_container {
            format!("{seq}:vc")
        } else {
            seq.clone()
        };
        seq_ids.push(seq);
        container_ids.push(cont);
    }
    (seq_ids, container_ids)
}
