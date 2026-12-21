//! Pure L5 GFM / Obsidian Markdown renderer, LaTeX math normalizer, HTML-to-GFM table
//! converter, and deterministic `render-map.json` / `structure-tree.json` / `role-index.json`
//! projections.
//!
//! Core PaperForge invariant (Design Rule 3):
//! `figure_inner_text` blocks are NEVER emitted as separate body text. Figure blocks render
//! strictly as `![Figure N](assets/...)` + Legend ONLY.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;

use paperforge_ocr_ir::{
    BlockRole, MarkdownExport, ResolvedBlock, ResolvedDocument, ResolvedFigure, ResolvedTable,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

/// Rendering options controlling asset path prefixes and output flavor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderOptions {
    pub figure_asset_prefix: String,
    pub table_asset_prefix: String,
    pub obsidian_embeds: bool,
    pub include_page_markers: bool,
    pub default_image_ext: String,
}

impl Default for RenderOptions {
    fn default() -> Self {
        Self {
            figure_asset_prefix: "assets/figures".to_string(),
            table_asset_prefix: "assets/tables".to_string(),
            obsidian_embeds: false,
            include_page_markers: true,
            default_image_ext: "png".to_string(),
        }
    }
}

/// Heading event recorded for `render-map.json` and `structure-tree.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HeadingEvent {
    pub line_number: usize,
    pub markdown_level: usize,
    pub title: String,
    pub page: i32,
    pub block_id: String,
    pub emitted_order: usize,
}

/// Emitted block span recorded for `render-map.json` and consistency auditing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EmittedBlockEvent {
    pub emitted_order: usize,
    pub line_start: usize,
    pub line_end: usize,
    pub page: i32,
    pub block_id: String,
    pub role: String,
    pub emitted_as: String,
}

/// Figure reference emitted in `render-map.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FigureRef {
    pub figure_id: String,
    pub figure_number: Option<i32>,
    pub page: i32,
    pub asset_ref: Option<String>,
}

/// Table reference emitted in `render-map.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TableRef {
    pub table_id: String,
    pub table_number: Option<i32>,
    pub page: i32,
    pub asset_ref: Option<String>,
}

/// Complete L5 projection output produced by `render_fulltext_markdown`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RenderOutput {
    pub markdown: String,
    pub heading_events: Vec<HeadingEvent>,
    pub emitted_block_events: Vec<EmittedBlockEvent>,
    pub figure_refs: Vec<FigureRef>,
    pub table_refs: Vec<TableRef>,
    pub asset_refs: Vec<String>,
    pub block_count: usize,
}

impl RenderOutput {
    pub fn to_markdown_export(&self, doc_id: &str) -> MarkdownExport {
        MarkdownExport {
            doc_id: doc_id.to_string(),
            markdown: self.markdown.clone(),
            asset_refs: self.asset_refs.clone(),
            block_count: self.block_count,
        }
    }

    pub fn to_render_map_json(&self) -> Value {
        build_render_map(self)
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// Math delimiter & prose boundary normalization (ported from math_text.py)
// ─────────────────────────────────────────────────────────────────────────────

fn re_relop() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?:\\geq|\\leq|\\sim|\\approx|\\gg|\\ll|>|<)\s*$").expect("valid regex")
    })
}

fn re_greek_only() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\\[a-zA-Z]+$").expect("valid regex"))
}

fn re_math_op_hint() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[\\^_{}=<>±×÷∑∏∫√∞≈≠≤≥]").expect("valid regex"))
}

fn re_sup_after_letter() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\$\^\{([^}]+)\}([A-Za-z])").expect("valid regex"))
}

fn re_sup_open_ws() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\$\^\{\s+").expect("valid regex"))
}

fn re_sup_close_ws() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s+\}\$").expect("valid regex"))
}

fn re_sub_open_ws() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\$\s*_\{\s*").expect("valid regex"))
}

fn re_sub_close_ws() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"\s*\}\s*\$").expect("valid regex"))
}

fn re_ascii_word2() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"[A-Za-z]{2,}").expect("valid regex"))
}

fn re_heading_num_depth() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"^\s*(\d+(?:\.\d+)*)").expect("valid regex"))
}

fn re_table_tag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<table[^>]*>.*?</table>").expect("valid regex"))
}

fn re_html_tag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"<[^>]+>").expect("valid regex"))
}

fn re_tr_tag() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?is)<tr[^>]*>(.*?)</tr>").expect("valid regex"))
}

fn is_escaped(bytes: &[u8], idx: usize) -> bool {
    let mut backslashes = 0_usize;
    let mut j = idx;
    while j > 0 && bytes[j - 1] == b'\\' {
        backslashes += 1;
        j -= 1;
    }
    (backslashes % 2) == 1
}

fn find_closing_display(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let limit = text[start..]
        .find("\n\n")
        .map(|off| start + off)
        .unwrap_or(bytes.len());
    let mut i = start;
    while i + 1 < limit {
        if bytes[i] == b'$' && bytes[i + 1] == b'$' && !is_escaped(bytes, i) {
            return Some(i);
        }
        i += 1;
    }
    None
}

fn find_closing_inline(text: &str, start: usize) -> Option<usize> {
    let bytes = text.as_bytes();
    let limit = text[start..]
        .find("\n\n")
        .map(|off| start + off)
        .unwrap_or(bytes.len());
    let mut i = start;
    while i < limit {
        if bytes[i] == b'$' && !is_escaped(bytes, i) {
            if i + 1 < limit && bytes[i + 1] == b'$' {
                i += 2;
                continue;
            }
            return Some(i);
        }
        i += 1;
    }
    None
}

fn looks_like_currency_span(text: &str, open_idx: usize, close_idx: usize) -> bool {
    let inner = &text[open_idx + 1..close_idx];
    if inner.is_empty() {
        return true;
    }
    if re_math_op_hint().is_match(inner) {
        return false;
    }
    let stripped = inner.trim();
    if stripped.is_empty() {
        return true;
    }
    if text[close_idx + 1..]
        .chars()
        .next()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(false)
    {
        return true;
    }
    if stripped
        .chars()
        .next()
        .map(|c| c.is_ascii_digit())
        .unwrap_or(false)
    {
        if matches!(stripped.chars().last(), Some(',' | ';' | ':' | '.')) {
            return true;
        }
        if stripped.contains(' ') && re_ascii_word2().is_match(stripped) {
            return true;
        }
    }
    false
}

/// Normalize superscript citation tokens like `$^{1}Text` -> `$^{1}$ Text`.
pub fn normalize_superscript_citations(text: &str) -> String {
    let step1 = re_sup_after_letter().replace_all(text, "$$^{${1}}$$ ${2}");
    let step2 = re_sup_open_ws().replace_all(&step1, regex::NoExpand("$^{"));
    re_sup_close_ws()
        .replace_all(&step2, regex::NoExpand("}$"))
        .into_owned()
}

/// Separate adjacent inline `$$` into `$ $` and trim interior whitespace inside `$ ... $`.
pub fn normalize_inline_math_delimiters(text: &str) -> String {
    if !text.contains('$') {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0_usize;
    let mut in_inline = false;

    while i < n {
        if bytes[i] == b'$' && !is_escaped(bytes, i) {
            if i + 1 < n && bytes[i + 1] == b'$' {
                if in_inline {
                    trim_trailing_hws(&mut out);
                    out.push_str("$ $");
                    i += 2;
                    while i < n && matches!(bytes[i], b' ' | b'\t') {
                        i += 1;
                    }
                    continue;
                }
                if let Some(close_disp) = find_closing_display(text, i + 2) {
                    let inner = text[i + 2..close_disp].trim();
                    out.push_str("$$");
                    out.push_str(inner);
                    out.push_str("$$");
                    i = close_disp + 2;
                    continue;
                }
                out.push_str("$$");
                i += 2;
                continue;
            }

            if in_inline {
                trim_trailing_hws(&mut out);
                out.push('$');
                in_inline = false;
                i += 1;
                continue;
            }

            if let Some(close_inl) = find_closing_inline(text, i + 1) {
                if !looks_like_currency_span(text, i, close_inl) {
                    in_inline = true;
                    out.push('$');
                    i += 1;
                    while i < close_inl && matches!(bytes[i], b' ' | b'\t') {
                        i += 1;
                    }
                    continue;
                }
            }

            out.push('$');
            i += 1;
            continue;
        }

        if in_inline && bytes[i] == b'\n' && i + 1 < n && bytes[i + 1] == b'\n' {
            in_inline = false;
        }

        if in_inline {
            let mut j = i;
            while j < n && bytes[j] != b'$' {
                if bytes[j] == b'\n' && j + 1 < n && bytes[j + 1] == b'\n' {
                    break;
                }
                j += 1;
            }
            out.push_str(&text[i..j]);
            i = j;
        } else {
            let ch = text[i..].chars().next().expect("valid utf8 boundary");
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    let s1 = re_sub_open_ws().replace_all(&out, regex::NoExpand("$_{"));
    re_sub_close_ws()
        .replace_all(&s1, regex::NoExpand("}$"))
        .into_owned()
}

fn trim_trailing_hws(buf: &mut String) {
    while buf.ends_with(' ') || buf.ends_with('\t') {
        buf.pop();
    }
}

/// Trim interior whitespace inside genuine `$$...$$` display math blocks.
pub fn normalize_display_math(text: &str) -> String {
    if !text.contains("$$") {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0_usize;
    let mut in_inline = false;

    while i < n {
        if bytes[i] == b'$' && !is_escaped(bytes, i) {
            if i + 1 < n && bytes[i + 1] == b'$' {
                if !in_inline {
                    if let Some(close_disp) = find_closing_display(text, i + 2) {
                        let inner = text[i + 2..close_disp].trim();
                        out.push_str("$$");
                        out.push_str(inner);
                        out.push_str("$$");
                        i = close_disp + 2;
                        continue;
                    }
                }
                out.push_str("$$");
                i += 2;
                continue;
            }
            if in_inline {
                in_inline = false;
            } else if let Some(close_inl) = find_closing_inline(text, i + 1) {
                if !looks_like_currency_span(text, i, close_inl) {
                    in_inline = true;
                }
            }
            out.push('$');
            i += 1;
            continue;
        }
        if in_inline && bytes[i] == b'\n' && i + 1 < n && bytes[i + 1] == b'\n' {
            in_inline = false;
        }
        let ch = text[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Ensure clean spacing between inline `$ ... $` math spans and adjacent prose tokens.
pub fn normalize_math_prose_boundaries(text: &str) -> String {
    if !text.contains('$') {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n + 8);
    let mut i = 0_usize;

    while i < n {
        if bytes[i] == b'$' && !is_escaped(bytes, i) {
            if i + 1 < n && bytes[i + 1] == b'$' {
                if let Some(close_disp) = find_closing_display(text, i + 2) {
                    out.push_str(&text[i..close_disp + 2]);
                    i = close_disp + 2;
                    continue;
                }
                out.push_str("$$");
                i += 2;
                continue;
            }
            if let Some(close_inl) = find_closing_inline(text, i + 1) {
                if !looks_like_currency_span(text, i, close_inl) {
                    if let Some(prev) = out.chars().last() {
                        if prev.is_alphanumeric() && !matches!(prev, '-' | '–' | '—') {
                            out.push(' ');
                        }
                    }
                    let content = &text[i + 1..close_inl];
                    out.push('$');
                    out.push_str(content);
                    out.push('$');
                    if let Some(nxt) = text[close_inl + 1..].chars().next() {
                        if nxt.is_alphanumeric() {
                            let need_space = if nxt.is_ascii_digit() || re_relop().is_match(content)
                            {
                                true
                            } else if re_greek_only().is_match(content.trim()) {
                                false
                            } else {
                                nxt.is_lowercase()
                            };
                            if need_space {
                                out.push(' ');
                            }
                            out.push(nxt);
                            i = close_inl + 1 + nxt.len_utf8();
                            continue;
                        }
                    }
                    i = close_inl + 1;
                    continue;
                }
            }
            out.push('$');
            i += 1;
            continue;
        }
        let ch = text[i..].chars().next().expect("valid utf8 boundary");
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Full OCR math normalization pipeline matching `paperforge_ocr.materialization.math_text`.
pub fn normalize_ocr_math_text(text: &str) -> String {
    let s = normalize_inline_math_delimiters(text);
    let s = normalize_display_math(&s);
    let s = normalize_superscript_citations(&s);
    normalize_math_prose_boundaries(&s)
}

// ─────────────────────────────────────────────────────────────────────────────
// HTML Table -> GFM / pipe lines (pure DFA + linear tag scanner, no backrefs)
// ─────────────────────────────────────────────────────────────────────────────

/// Decode common HTML named and numeric character references.
pub fn unescape_html_entities(input: &str) -> String {
    if !input.contains('&') {
        return input.to_string();
    }
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while let Some(amp) = rest.find('&') {
        out.push_str(&rest[..amp]);
        let after_amp = &rest[amp + 1..];
        if let Some(semi) = after_amp.find(';').filter(|&p| p <= 12) {
            let entity = &after_amp[..semi];
            let decoded: Option<char> = match entity {
                "amp" => Some('&'),
                "lt" => Some('<'),
                "gt" => Some('>'),
                "quot" => Some('"'),
                "apos" => Some('\''),
                "nbsp" => Some(' '),
                e if e.starts_with("#x") || e.starts_with("#X") => u32::from_str_radix(&e[2..], 16)
                    .ok()
                    .and_then(char::from_u32),
                e if e.starts_with('#') => e[1..].parse::<u32>().ok().and_then(char::from_u32),
                _ => None,
            };
            if let Some(ch) = decoded {
                out.push(ch);
                rest = &after_amp[semi + 1..];
                continue;
            }
        }
        out.push('&');
        rest = after_amp;
    }
    out.push_str(rest);
    out
}

fn extract_row_cells(row_html: &str) -> Vec<String> {
    let lower = row_html.to_ascii_lowercase();
    let bytes = lower.as_bytes();
    let mut cells = Vec::new();
    let mut pos = 0_usize;

    while pos < bytes.len() {
        let Some(lt_rel) = lower[pos..].find('<') else {
            break;
        };
        let lt = pos + lt_rel;
        if lt + 3 > bytes.len() {
            break;
        }
        let tag_kind = if &bytes[lt..lt + 3] == b"<td" {
            Some("td")
        } else if &bytes[lt..lt + 3] == b"<th" {
            Some("th")
        } else {
            None
        };
        let Some(kind) = tag_kind else {
            pos = lt + 1;
            continue;
        };
        // Ensure tag boundary (next char is whitespace, '>' or '/').
        if lt + 3 < bytes.len()
            && !matches!(bytes[lt + 3], b' ' | b'\t' | b'\n' | b'\r' | b'>' | b'/')
        {
            pos = lt + 1;
            continue;
        }
        let Some(gt_rel) = lower[lt + 3..].find('>') else {
            break;
        };
        let content_start = lt + 3 + gt_rel + 1;
        let close_needle = format!("</{kind}");
        let Some(close_rel) = lower[content_start..].find(&close_needle) else {
            break;
        };
        let content_end = content_start + close_rel;
        let after_close = content_end + close_needle.len();
        let next_pos = lower[after_close..]
            .find('>')
            .map(|rel| after_close + rel + 1)
            .unwrap_or(bytes.len());

        // Safe slice: tags are ASCII, so positions in lower match original only if ASCII-casefolded
        // without byte-length change; find UTF-8-safe indices via helper.
        let body =
            if row_html.is_char_boundary(content_start) && row_html.is_char_boundary(content_end) {
                &row_html[content_start..content_end]
            } else {
                pos = next_pos;
                continue;
            };
        let stripped = re_html_tag().replace_all(body, " ");
        let unescaped = unescape_html_entities(&stripped);
        let collapsed: String = unescaped.split_whitespace().collect::<Vec<_>>().join(" ");
        cells.push(collapsed);
        pos = next_pos;
    }

    cells
}

/// Convert an HTML `<table>` fragment into pipe-delimited plain lines (`table_format.py`).
pub fn table_html_to_lines(text: &str) -> Vec<String> {
    let mut lines = Vec::new();
    for cap in re_tr_tag().captures_iter(text) {
        let Some(row_html) = cap.get(1) else {
            continue;
        };
        let cells: Vec<String> = extract_row_cells(row_html.as_str())
            .into_iter()
            .filter(|c| !c.is_empty())
            .collect();
        if cells.is_empty() {
            continue;
        }
        if cells.len() == 1 {
            lines.push(cells[0].clone());
        } else {
            lines.push(cells.join(" | "));
        }
    }
    lines
}

/// Convert an HTML `<table>` fragment into clean GFM pipe-table Markdown lines.
pub fn html_table_to_gfm(html_text: &str) -> Vec<String> {
    let mut parsed_rows: Vec<Vec<String>> = Vec::new();
    for cap in re_tr_tag().captures_iter(html_text) {
        let Some(row_html) = cap.get(1) else {
            continue;
        };
        let cells: Vec<String> = extract_row_cells(row_html.as_str())
            .into_iter()
            .map(|c| normalize_ocr_math_text(&c).replace('|', "\\|"))
            .collect();
        if cells.iter().any(|c| !c.is_empty()) {
            parsed_rows.push(cells);
        }
    }

    if parsed_rows.is_empty() {
        return table_html_to_lines(html_text)
            .into_iter()
            .map(|ln| normalize_ocr_math_text(&ln))
            .filter(|ln| !ln.trim().is_empty())
            .collect();
    }

    let max_cols = parsed_rows.iter().map(Vec::len).max().unwrap_or(0);
    if max_cols <= 1 {
        return parsed_rows
            .into_iter()
            .map(|r| r.join(" ").trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
    }

    for row in &mut parsed_rows {
        row.resize(max_cols, String::new());
    }

    let mut lines = Vec::with_capacity(parsed_rows.len() + 1);
    lines.push(format!("| {} |", parsed_rows[0].join(" | ")));
    let sep = vec!["---"; max_cols].join(" | ");
    lines.push(format!("| {sep} |"));
    for row in &parsed_rows[1..] {
        lines.push(format!("| {} |", row.join(" | ")));
    }
    lines
}

// ─────────────────────────────────────────────────────────────────────────────
// Fulltext GFM / Obsidian Markdown renderer
// ─────────────────────────────────────────────────────────────────────────────

fn is_non_render_role(role: BlockRole) -> bool {
    matches!(
        role,
        BlockRole::PageHeader
            | BlockRole::PageFooter
            | BlockRole::Watermark
            | BlockRole::FrontmatterNoise
            | BlockRole::FrontmatterHeading
            | BlockRole::Footnote
            | BlockRole::FigureAsset
            | BlockRole::TableAsset
            | BlockRole::FigureInnerText
            | BlockRole::AbstractHeading
            | BlockRole::AbstractBody
    )
}

fn heading_role_depth(role: BlockRole) -> Option<usize> {
    match role {
        BlockRole::SectionHeading => Some(0),
        BlockRole::SubsectionHeading => Some(1),
        BlockRole::SubSubsectionHeading => Some(2),
        _ => None,
    }
}

fn heading_number_depth(text: &str) -> usize {
    match re_heading_num_depth().captures(text.trim()) {
        Some(cap) => cap[1].matches('.').count() + 1,
        None => 0,
    }
}

fn emitted_as_for_role(role: BlockRole) -> &'static str {
    match role {
        BlockRole::BodyParagraph => "body",
        BlockRole::AbstractBody => "abstract",
        BlockRole::BackmatterBody => "backmatter",
        BlockRole::CalloutBox => "callout_box",
        BlockRole::BackmatterHeading => "backmatter_heading",
        BlockRole::ReferenceHeading
        | BlockRole::SectionHeading
        | BlockRole::SubsectionHeading
        | BlockRole::SubSubsectionHeading => "heading",
        BlockRole::ReferenceItem => "reference",
        BlockRole::FigureCaption => "figure_caption",
        BlockRole::TableCaption => "table_caption",
        _ => "other",
    }
}

pub(crate) fn role_wire_name(role: BlockRole) -> &'static str {
    match role {
        BlockRole::BodyParagraph => "body_paragraph",
        BlockRole::AbstractHeading => "abstract_heading",
        BlockRole::AbstractBody => "abstract_body",
        BlockRole::SectionHeading => "section_heading",
        BlockRole::SubsectionHeading => "subsection_heading",
        BlockRole::SubSubsectionHeading => "sub_subsection_heading",
        BlockRole::FigureCaption => "figure_caption",
        BlockRole::TableCaption => "table_caption",
        BlockRole::FigureAsset => "figure_asset",
        BlockRole::TableAsset => "table_asset",
        BlockRole::FigureInnerText => "figure_inner_text",
        BlockRole::Formula => "formula",
        BlockRole::ReferenceHeading => "reference_heading",
        BlockRole::ReferenceItem => "reference_item",
        BlockRole::BackmatterHeading => "backmatter_heading",
        BlockRole::BackmatterBody => "backmatter_body",
        BlockRole::FrontmatterNoise => "frontmatter_noise",
        BlockRole::FrontmatterHeading => "frontmatter_heading",
        BlockRole::CalloutBox => "callout_box",
        BlockRole::PageHeader => "page_header",
        BlockRole::PageFooter => "page_footer",
        BlockRole::Watermark => "watermark",
        BlockRole::Footnote => "footnote",
        BlockRole::Unknown => "unknown",
    }
}

fn figure_label(fig: &ResolvedFigure) -> String {
    if let Some(num) = fig.figure_number {
        return format!("Figure {num}");
    }
    if fig.figure_id.starts_with("unresolved_cluster_") || fig.figure_id.starts_with("cluster_") {
        return "Unresolved Figure Candidate".to_string();
    }
    if fig.figure_id.starts_with("orphan_") {
        return "Orphan Media".to_string();
    }
    let digits: String = fig
        .figure_id
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if let Ok(num) = digits.parse::<i32>() {
        return format!("Figure {num}");
    }
    "Figure".to_string()
}

fn table_label(tbl: &ResolvedTable) -> String {
    if let Some(num) = tbl.table_number {
        return format!("Table {num}");
    }
    let digits: String = tbl
        .table_id
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    if let Ok(num) = digits.parse::<i32>() {
        return format!("Table {num}");
    }
    "Table".to_string()
}

fn figure_asset_ref(fig: &ResolvedFigure, options: &RenderOptions) -> Option<String> {
    if let Some(ref p) = fig.image_path {
        if !p.trim().is_empty() {
            return Some(p.clone());
        }
    }
    let has_visual = !fig.asset_block_ids.is_empty() || fig.crop_bbox.is_some();
    if !has_visual {
        return None;
    }
    let prefix = options.figure_asset_prefix.trim_end_matches('/');
    let ext = options.default_image_ext.trim_start_matches('.');
    Some(format!("{prefix}/{}.{ext}", fig.figure_id))
}

fn table_asset_ref(tbl: &ResolvedTable, options: &RenderOptions) -> Option<String> {
    if let Some(ref p) = tbl.image_path {
        if !p.trim().is_empty() {
            return Some(p.clone());
        }
    }
    let has_visual = !tbl.asset_block_ids.is_empty() || tbl.crop_bbox.is_some();
    if !has_visual {
        return None;
    }
    let prefix = options.table_asset_prefix.trim_end_matches('/');
    let ext = options.default_image_ext.trim_start_matches('.');
    Some(format!("{prefix}/{}.{ext}", tbl.table_id))
}

fn is_suppressed_figure_status(status: &str) -> bool {
    matches!(status, "RESERVED" | "HOLD")
}

/// Purely project a `ResolvedDocument` into clean GFM or Obsidian Markdown plus audit events.
///
/// Preserves exact input block ordering, never mutates the input document, and guarantees
/// `figure_inner_text` blocks are NEVER emitted as body text.
pub fn render_fulltext_markdown(doc: &ResolvedDocument, options: &RenderOptions) -> RenderOutput {
    let mut lines: Vec<String> = Vec::new();
    let mut heading_events: Vec<HeadingEvent> = Vec::new();
    let mut emitted_block_events: Vec<EmittedBlockEvent> = Vec::new();
    let mut figure_refs: Vec<FigureRef> = Vec::new();
    let mut table_refs: Vec<TableRef> = Vec::new();
    let mut asset_refs: Vec<String> = Vec::new();

    // Build consumed & inner_text block key sets across all active figures/tables.
    let mut consumed_keys: BTreeSet<(i32, String)> = BTreeSet::new();
    let mut figures_by_page: BTreeMap<i32, Vec<&ResolvedFigure>> = BTreeMap::new();
    let mut figure_by_legend_key: BTreeMap<(i32, String), &ResolvedFigure> = BTreeMap::new();

    for fig in &doc.figures {
        if is_suppressed_figure_status(&fig.status) {
            continue;
        }
        if let Some(ref lbid) = fig.legend_block_id {
            consumed_keys.insert((fig.page, lbid.clone()));
            figure_by_legend_key.insert((fig.page, lbid.clone()), fig);
        }
        for abid in &fig.asset_block_ids {
            consumed_keys.insert((fig.page, abid.clone()));
        }
        for ibid in &fig.inner_text_block_ids {
            consumed_keys.insert((fig.page, ibid.clone()));
        }
        figures_by_page.entry(fig.page).or_default().push(fig);
    }

    let mut tables_by_page: BTreeMap<i32, Vec<&ResolvedTable>> = BTreeMap::new();
    let mut table_by_caption_key: BTreeMap<(i32, String), &ResolvedTable> = BTreeMap::new();
    for tbl in &doc.tables {
        if let Some(ref cbid) = tbl.caption_block_id {
            consumed_keys.insert((tbl.page, cbid.clone()));
            table_by_caption_key.insert((tbl.page, cbid.clone()), tbl);
        }
        for abid in &tbl.asset_block_ids {
            consumed_keys.insert((tbl.page, abid.clone()));
        }
        tables_by_page.entry(tbl.page).or_default().push(tbl);
    }

    let mut emitted_fig_ids: BTreeSet<String> = BTreeSet::new();
    let mut emitted_tbl_ids: BTreeSet<String> = BTreeSet::new();

    let mut record_block =
        |blk: &ResolvedBlock, line_start: usize, line_end: usize, emitted_as: &str| -> usize {
            let emitted_order = emitted_block_events.len();
            emitted_block_events.push(EmittedBlockEvent {
                emitted_order,
                line_start,
                line_end,
                page: blk.page,
                block_id: blk.block_id.clone(),
                role: role_wire_name(blk.role).to_string(),
                emitted_as: emitted_as.to_string(),
            });
            emitted_order
        };

    // 1. Abstract section (emitted once before body stream)
    let abstract_blocks: Vec<&ResolvedBlock> = doc
        .blocks
        .iter()
        .filter(|b| {
            matches!(b.role, BlockRole::AbstractHeading | BlockRole::AbstractBody) && !b.consumed
        })
        .collect();
    if !abstract_blocks.is_empty() {
        lines.push("## Abstract".to_string());
        lines.push(String::new());
        for blk in &abstract_blocks {
            if blk.role == BlockRole::AbstractHeading {
                continue;
            }
            let txt = blk.text.trim();
            if txt.is_empty() {
                continue;
            }
            let start_ln = lines.len();
            for ln in normalize_ocr_math_text(txt).lines() {
                if !ln.trim().is_empty() {
                    lines.push(ln.to_string());
                }
            }
            lines.push(String::new());
            record_block(blk, start_ln, lines.len(), "abstract");
        }
    }

    let emit_figure = |fig: &ResolvedFigure,
                       lines: &mut Vec<String>,
                       emitted_fig_ids: &mut BTreeSet<String>,
                       figure_refs: &mut Vec<FigureRef>,
                       asset_refs: &mut Vec<String>| {
        if !emitted_fig_ids.insert(fig.figure_id.clone()) {
            return;
        }
        let label = figure_label(fig);
        let asset_ref = figure_asset_ref(fig, options);
        if let Some(ref href) = asset_ref {
            if options.obsidian_embeds {
                lines.push(format!("![[render/figures/{}.md]]", fig.figure_id));
            } else {
                lines.push(format!("![{label}]({href})"));
            }
            lines.push(String::new());
            asset_refs.push(href.clone());
        }
        let cap = fig.caption_text.trim();
        if !cap.is_empty() {
            lines.push(normalize_ocr_math_text(cap));
            lines.push(String::new());
        }
        figure_refs.push(FigureRef {
            figure_id: fig.figure_id.clone(),
            figure_number: fig.figure_number,
            page: fig.page,
            asset_ref,
        });
    };

    let emit_table = |tbl: &ResolvedTable,
                      lines: &mut Vec<String>,
                      emitted_tbl_ids: &mut BTreeSet<String>,
                      table_refs: &mut Vec<TableRef>,
                      asset_refs: &mut Vec<String>| {
        if !emitted_tbl_ids.insert(tbl.table_id.clone()) {
            return;
        }
        let label = table_label(tbl);
        let cap = tbl.caption_text.trim();
        if !cap.is_empty() {
            lines.push(format!("**{}**", normalize_ocr_math_text(cap)));
            lines.push(String::new());
        }
        let asset_ref = table_asset_ref(tbl, options);
        if let Some(ref href) = asset_ref {
            if options.obsidian_embeds {
                lines.push(format!("![[render/tables/{}.md]]", tbl.table_id));
            } else {
                lines.push(format!("![{label}]({href})"));
            }
            lines.push(String::new());
            asset_refs.push(href.clone());
        }
        if let Some(ref html_body) = tbl.html_content {
            let trimmed = html_body.trim();
            if !trimmed.is_empty() {
                if trimmed.to_ascii_lowercase().starts_with("<table") {
                    let gfm_rows = html_table_to_gfm(trimmed);
                    if !gfm_rows.is_empty() {
                        lines.extend(gfm_rows);
                        lines.push(String::new());
                    }
                } else {
                    lines.push(normalize_ocr_math_text(trimmed));
                    lines.push(String::new());
                }
            }
        }
        table_refs.push(TableRef {
            table_id: tbl.table_id.clone(),
            table_number: tbl.table_number,
            page: tbl.page,
            asset_ref,
        });
    };

    let emit_page_remaining = |pg: i32,
                               lines: &mut Vec<String>,
                               emitted_fig_ids: &mut BTreeSet<String>,
                               emitted_tbl_ids: &mut BTreeSet<String>,
                               figure_refs: &mut Vec<FigureRef>,
                               table_refs: &mut Vec<TableRef>,
                               asset_refs: &mut Vec<String>| {
        if let Some(figs) = figures_by_page.get(&pg) {
            for fig in figs {
                emit_figure(fig, lines, emitted_fig_ids, figure_refs, asset_refs);
            }
        }
        if let Some(tbls) = tables_by_page.get(&pg) {
            for tbl in tbls {
                emit_table(tbl, lines, emitted_tbl_ids, table_refs, asset_refs);
            }
        }
    };

    let min_heading_depth = doc
        .blocks
        .iter()
        .filter_map(|b| heading_role_depth(b.role))
        .min()
        .unwrap_or(0);

    let mut current_page: Option<i32> = None;
    let mut emitted_pages: BTreeSet<i32> = BTreeSet::new();

    // 2. Pure sequential block projection (ZERO reordering, ZERO role mutation)
    for blk in &doc.blocks {
        let pg = blk.page;
        if current_page != Some(pg) {
            if let Some(prev_pg) = current_page {
                emit_page_remaining(
                    prev_pg,
                    &mut lines,
                    &mut emitted_fig_ids,
                    &mut emitted_tbl_ids,
                    &mut figure_refs,
                    &mut table_refs,
                    &mut asset_refs,
                );
                emitted_pages.insert(prev_pg);
            }
            if options.include_page_markers {
                let start_pg = current_page.map(|p| p + 1).unwrap_or(pg);
                for missing_pg in start_pg..pg {
                    lines.push(format!("<!-- page {missing_pg} -->"));
                    lines.push(String::new());
                    emit_page_remaining(
                        missing_pg,
                        &mut lines,
                        &mut emitted_fig_ids,
                        &mut emitted_tbl_ids,
                        &mut figure_refs,
                        &mut table_refs,
                        &mut asset_refs,
                    );
                    emitted_pages.insert(missing_pg);
                }
                lines.push(format!("<!-- page {pg} -->"));
                lines.push(String::new());
            }
            current_page = Some(pg);
            emitted_pages.insert(pg);
        }

        let bkey = (pg, blk.block_id.clone());

        // Inline object emission at caption position
        if blk.role == BlockRole::FigureCaption {
            if let Some(fig) = figure_by_legend_key.get(&bkey) {
                let start_ln = lines.len();
                emit_figure(
                    fig,
                    &mut lines,
                    &mut emitted_fig_ids,
                    &mut figure_refs,
                    &mut asset_refs,
                );
                if lines.len() > start_ln {
                    record_block(blk, start_ln, lines.len(), "figure_caption");
                }
                continue;
            }
        }
        if blk.role == BlockRole::TableCaption {
            if let Some(tbl) = table_by_caption_key.get(&bkey) {
                let start_ln = lines.len();
                emit_table(
                    tbl,
                    &mut lines,
                    &mut emitted_tbl_ids,
                    &mut table_refs,
                    &mut asset_refs,
                );
                if lines.len() > start_ln {
                    record_block(blk, start_ln, lines.len(), "table_caption");
                }
                continue;
            }
        }

        // Core PaperForge invariant: NEVER emit figure_inner_text or consumed blocks.
        if blk.role == BlockRole::FigureInnerText || blk.consumed {
            continue;
        }
        if consumed_keys.contains(&bkey) {
            continue;
        }
        if is_non_render_role(blk.role) {
            continue;
        }

        let normalized = normalize_ocr_math_text(&blk.text);
        let cleaned = re_table_tag().replace_all(&normalized, "");
        let text = cleaned.trim();
        if text.is_empty() {
            continue;
        }

        if matches!(
            blk.role,
            BlockRole::BackmatterHeading | BlockRole::ReferenceHeading
        ) {
            if blk.role == BlockRole::ReferenceHeading {
                emit_page_remaining(
                    pg,
                    &mut lines,
                    &mut emitted_fig_ids,
                    &mut emitted_tbl_ids,
                    &mut figure_refs,
                    &mut table_refs,
                    &mut asset_refs,
                );
            }
            let start_ln = lines.len();
            lines.push(format!("## {text}"));
            lines.push(String::new());
            let emitted_order =
                record_block(blk, start_ln, lines.len(), emitted_as_for_role(blk.role));
            heading_events.push(HeadingEvent {
                line_number: start_ln + 1,
                markdown_level: 2,
                title: text.to_string(),
                page: pg,
                block_id: blk.block_id.clone(),
                emitted_order,
            });
        } else if let Some(role_depth) = heading_role_depth(blk.role) {
            let mut depth = role_depth;
            let num_depth = heading_number_depth(text);
            if num_depth > 0 {
                depth = depth.max(min_heading_depth + num_depth - 1);
            }
            let level = if let Some(hl) = blk.heading_level {
                (hl as usize).clamp(2, 6)
            } else {
                (2 + depth.saturating_sub(min_heading_depth)).min(6)
            };
            let prefix = "#".repeat(level);
            let start_ln = lines.len();
            lines.push(format!("{prefix} {text}"));
            lines.push(String::new());
            let emitted_order = record_block(blk, start_ln, lines.len(), "heading");
            heading_events.push(HeadingEvent {
                line_number: start_ln + 1,
                markdown_level: level,
                title: text.to_string(),
                page: pg,
                block_id: blk.block_id.clone(),
                emitted_order,
            });
        } else if blk.role == BlockRole::CalloutBox {
            let raw_lines: Vec<String> = blk
                .text
                .lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .map(normalize_ocr_math_text)
                .collect();
            if !raw_lines.is_empty() {
                let start_ln = lines.len();
                if raw_lines.len() >= 2 {
                    lines.push(format!("> **{}**", raw_lines[0]));
                    for l in &raw_lines[1..] {
                        lines.push(format!("> {l}"));
                    }
                } else {
                    lines.push(format!("> {}", raw_lines[0]));
                }
                lines.push(String::new());
                record_block(blk, start_ln, lines.len(), "callout_box");
            }
        } else if blk.role == BlockRole::TableCaption {
            let start_ln = lines.len();
            lines.push(format!("**{text}**"));
            lines.push(String::new());
            record_block(blk, start_ln, lines.len(), "table_caption");
        } else {
            let start_ln = lines.len();
            lines.push(text.to_string());
            lines.push(String::new());
            record_block(blk, start_ln, lines.len(), emitted_as_for_role(blk.role));
        }
    }

    if let Some(last_pg) = current_page {
        emit_page_remaining(
            last_pg,
            &mut lines,
            &mut emitted_fig_ids,
            &mut emitted_tbl_ids,
            &mut figure_refs,
            &mut table_refs,
            &mut asset_refs,
        );
        emitted_pages.insert(last_pg);
    }

    // Emit any remaining objects anchored to pages with no body blocks.
    let mut extra_pages: BTreeSet<i32> = BTreeSet::new();
    for pg in figures_by_page.keys() {
        if !emitted_pages.contains(pg) {
            extra_pages.insert(*pg);
        }
    }
    for pg in tables_by_page.keys() {
        if !emitted_pages.contains(pg) {
            extra_pages.insert(*pg);
        }
    }
    for pg in extra_pages {
        if options.include_page_markers {
            lines.push(format!("<!-- page {pg} -->"));
            lines.push(String::new());
        }
        emit_page_remaining(
            pg,
            &mut lines,
            &mut emitted_fig_ids,
            &mut emitted_tbl_ids,
            &mut figure_refs,
            &mut table_refs,
            &mut asset_refs,
        );
    }

    let markdown = if lines.is_empty() {
        String::new()
    } else {
        let mut s = lines.join("\n").trim().to_string();
        s.push('\n');
        s
    };

    let block_count = emitted_block_events.len();
    RenderOutput {
        markdown,
        heading_events,
        emitted_block_events,
        figure_refs,
        table_refs,
        asset_refs,
        block_count,
    }
}

/// Build deterministic `render-map.json` projection.
pub fn build_render_map(output: &RenderOutput) -> Value {
    json!({
        "schema_version": "1.0.0",
        "headings": output.heading_events,
        "emitted_blocks": output.emitted_block_events,
        "figures": output.figure_refs,
        "tables": output.table_refs,
    })
}

/// Build deterministic `role-index.json` projection grouping blocks by canonical role buckets.
pub fn build_role_index(doc: &ResolvedDocument) -> Value {
    let mut body = Vec::new();
    let mut captions = Vec::new();
    let mut tables = Vec::new();
    let mut references = Vec::new();
    let mut all_blocks = Vec::with_capacity(doc.blocks.len());

    for blk in &doc.blocks {
        let entry = json!({
            "doc_id": doc.doc_id,
            "page": blk.page,
            "block_id": blk.block_id,
            "role": role_wire_name(blk.role),
            "text": blk.text,
        });
        all_blocks.push(entry.clone());
        match blk.role {
            BlockRole::BodyParagraph
            | BlockRole::SectionHeading
            | BlockRole::SubsectionHeading
            | BlockRole::SubSubsectionHeading
            | BlockRole::AbstractBody
            | BlockRole::AbstractHeading => body.push(entry),
            BlockRole::FigureCaption => captions.push(entry),
            BlockRole::TableCaption => tables.push(entry),
            BlockRole::ReferenceItem | BlockRole::ReferenceHeading => references.push(entry),
            _ => {}
        }
    }

    json!({
        "body": body,
        "captions": captions,
        "tables": tables,
        "metadata": [],
        "references": references,
        "all_blocks": all_blocks,
    })
}

#[derive(Debug, Clone)]
struct TreeNode {
    node_id: String,
    title: String,
    level: usize,
    block_id: String,
    page: i32,
    page_span: [i32; 2],
    emitted_order: usize,
    own_block_ids: Vec<String>,
    subtree_block_ids: Vec<String>,
    children: Vec<TreeNode>,
}

impl TreeNode {
    fn assign_intervals(&mut self, next_sibling_order: usize, emitted: &[EmittedBlockEvent]) {
        self.subtree_block_ids.clear();
        for ev in emitted {
            if ev.emitted_order >= self.emitted_order && ev.emitted_order < next_sibling_order {
                self.subtree_block_ids
                    .push(format!("p{}:{}", ev.page, ev.block_id));
                self.page_span[0] = self.page_span[0].min(ev.page);
                self.page_span[1] = self.page_span[1].max(ev.page);
            }
        }
        let child_orders: Vec<usize> = self.children.iter().map(|c| c.emitted_order).collect();
        for (idx, child) in self.children.iter_mut().enumerate() {
            let child_end = child_orders
                .get(idx + 1)
                .copied()
                .unwrap_or(next_sibling_order);
            child.assign_intervals(child_end, emitted);
        }
        let mut excluded: BTreeSet<String> = BTreeSet::new();
        excluded.insert(format!("p{}:{}", self.page, self.block_id));
        for child in &self.children {
            for bid in &child.subtree_block_ids {
                excluded.insert(bid.clone());
            }
        }
        self.own_block_ids = self
            .subtree_block_ids
            .iter()
            .filter(|bid| !excluded.contains(*bid))
            .cloned()
            .collect();
    }

    fn to_json(&self) -> Value {
        json!({
            "node_id": self.node_id,
            "kind": "section",
            "title": self.title,
            "level": self.level,
            "block_id": self.block_id,
            "page": self.page,
            "page_span": self.page_span,
            "own_block_ids": self.own_block_ids,
            "subtree_block_ids": self.subtree_block_ids,
            "children": self.children.iter().map(TreeNode::to_json).collect::<Vec<_>>(),
            "objects": [],
        })
    }
}

/// Build deterministic nested `structure-tree.json` projection from heading & emitted events.
pub fn build_structure_tree(doc: &ResolvedDocument, output: &RenderOutput) -> Value {
    if output.heading_events.is_empty() {
        let block_ids: Vec<String> = doc
            .blocks
            .iter()
            .map(|b| format!("p{}:{}", b.page, b.block_id))
            .collect();
        if block_ids.is_empty() {
            return json!({
                "doc_id": doc.doc_id,
                "nodes": [],
            });
        }
        return json!({
            "doc_id": doc.doc_id,
            "nodes": [{
                "node_id": "root",
                "title": "",
                "section_title": "",
                "section_level": 0,
                "level": 0,
                "kind": "section",
                "children": [],
                "synthetic": true,
                "own_block_ids": block_ids,
                "subtree_block_ids": block_ids,
            }],
        });
    }

    let mut ordered = output.heading_events.clone();
    ordered.sort_by_key(|h| h.emitted_order);

    let mut roots: Vec<TreeNode> = Vec::new();
    let mut stack: Vec<Vec<usize>> = Vec::new();
    let mut seen_ids: BTreeSet<String> = BTreeSet::new();

    for h in &ordered {
        let base_id = format!("sec:p{}:{}", h.page, h.block_id);
        let node_id = if seen_ids.insert(base_id.clone()) {
            base_id
        } else {
            let alt = format!("{base_id}:order{}", h.emitted_order);
            seen_ids.insert(alt.clone());
            alt
        };
        let node = TreeNode {
            node_id,
            title: h.title.clone(),
            level: h.markdown_level,
            block_id: h.block_id.clone(),
            page: h.page,
            page_span: [h.page, h.page],
            emitted_order: h.emitted_order,
            own_block_ids: Vec::new(),
            subtree_block_ids: Vec::new(),
            children: Vec::new(),
        };

        while let Some(top_path) = stack.last() {
            let top_level = get_node(&roots, top_path).level;
            if top_level >= h.markdown_level {
                stack.pop();
            } else {
                break;
            }
        }

        if let Some(parent_path) = stack.last().cloned() {
            let parent = get_node_mut(&mut roots, &parent_path);
            let idx = parent.children.len();
            parent.children.push(node);
            let mut path = parent_path;
            path.push(idx);
            stack.push(path);
        } else {
            let idx = roots.len();
            roots.push(node);
            stack.push(vec![idx]);
        }
    }

    let root_orders: Vec<usize> = roots.iter().map(|r| r.emitted_order).collect();
    for (idx, root) in roots.iter_mut().enumerate() {
        let next_end = root_orders.get(idx + 1).copied().unwrap_or(usize::MAX);
        root.assign_intervals(next_end, &output.emitted_block_events);
    }

    json!({
        "doc_id": doc.doc_id,
        "nodes": roots.iter().map(TreeNode::to_json).collect::<Vec<_>>(),
    })
}

fn get_node<'a>(roots: &'a [TreeNode], path: &[usize]) -> &'a TreeNode {
    let mut cur = &roots[path[0]];
    for &idx in &path[1..] {
        cur = &cur.children[idx];
    }
    cur
}

fn get_node_mut<'a>(roots: &'a mut [TreeNode], path: &[usize]) -> &'a mut TreeNode {
    let mut cur = &mut roots[path[0]];
    for &idx in &path[1..] {
        cur = &mut cur.children[idx];
    }
    cur
}
