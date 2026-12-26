//! Zero-API offline born-digital PDF L1 provider backed directly by
//! `paperforge-ocr-evidence` PDFium spans, lines, vector layout, and images.

use std::collections::BTreeMap;
use std::path::Path;
use std::sync::OnceLock;

use paperforge_ocr_evidence::{
    CachedEvidenceBundle, ExtractOptions, PageImageBox, PdfiumBackend, DEFAULT_MAX_FORM_DEPTH,
};
use paperforge_ocr_ir::{
    BBox, CoordinateSpace, PdfCharSpan, PdfLineEvidence, RawBlock, RawDocument, RawPage, SpaceBBox,
    IR_SCHEMA_VERSION,
};
use regex::Regex;
use serde_json::json;

use crate::base::{compute_raw_hash, ProviderError};

/// Options for offline born-digital PDF extraction.
#[derive(Debug, Clone)]
pub struct NativePdfOptions {
    pub pdfium_lib: Option<std::path::PathBuf>,
    pub max_form_depth: usize,
    pub collect_vectors: bool,
    pub collect_images: bool,
}

impl Default for NativePdfOptions {
    fn default() -> Self {
        Self {
            pdfium_lib: None,
            max_form_depth: DEFAULT_MAX_FORM_DEPTH,
            collect_vectors: true,
            collect_images: true,
        }
    }
}

/// Zero-API offline PDF provider converting PDFium spans/lines/vectors/images to L1 `RawDocument`.
#[derive(Debug, Clone)]
pub struct NativePdfProvider {
    version: String,
}

impl Default for NativePdfProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl NativePdfProvider {
    pub fn new() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    /// Open `pdf_path` once via PDFium and return both L1 `RawDocument` and L2 `CachedEvidenceBundle`.
    pub fn parse_pdf(
        &self,
        pdf_path: &Path,
        doc_id: &str,
        opts: &NativePdfOptions,
    ) -> Result<(RawDocument, CachedEvidenceBundle), ProviderError> {
        let backend = match &opts.pdfium_lib {
            Some(p) => PdfiumBackend::with_library_path(p),
            None => PdfiumBackend::new(),
        };
        let handle = backend.open(pdf_path)?;
        let (evidence, page_spans, page_images) = handle.extract_document(
            doc_id.to_string(),
            ExtractOptions {
                max_form_depth: opts.max_form_depth,
                collect_vectors: opts.collect_vectors,
                collect_images: opts.collect_images,
            },
        )?;
        let cached = CachedEvidenceBundle {
            evidence,
            page_spans,
            page_images,
        };
        let raw_doc = self.from_evidence(doc_id, &cached);
        Ok((raw_doc, cached))
    }

    /// Convert an already-extracted `CachedEvidenceBundle` into an L1 `RawDocument`.
    pub fn from_evidence(&self, doc_id: &str, bundle: &CachedEvidenceBundle) -> RawDocument {
        let body_font_size = estimate_body_font_size(&bundle.page_spans);
        let mut pages = Vec::with_capacity(bundle.evidence.pages.len());
        let mut in_references = false;

        for (pidx, pe) in bundle.evidence.pages.iter().enumerate() {
            let pw = pe.page_width_pt.max(1.0);
            let ph = pe.page_height_pt.max(1.0);
            let spans = bundle
                .page_spans
                .get(pidx)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let images = bundle
                .page_images
                .get(pidx)
                .map(Vec::as_slice)
                .unwrap_or(&[]);
            let v_rules: Vec<BBox> = pe
                .vector_layout
                .as_ref()
                .map(|vl| vl.v_rules.iter().map(|r| r.bbox.as_bbox()).collect())
                .unwrap_or_default();

            let mut blocks = Vec::new();
            let mut order: i32 = 0;

            // 1. Merge horizontal PDF lines into column-coherent paragraphs.
            let line_infos: Vec<LineWithStyle<'_>> = pe
                .lines
                .iter()
                .filter(|ln| !ln.text.trim().is_empty())
                .map(|ln| {
                    let (font_size, is_bold) = line_style_from_spans(ln, spans, pw, ph);
                    LineWithStyle {
                        line: ln,
                        font_size,
                        is_bold,
                        is_vertical: is_vertical_line(ln),
                    }
                })
                .collect();

            let paragraphs = merge_lines_to_paragraphs(&line_infos, &v_rules, body_font_size);
            for para in paragraphs {
                if is_reference_section_heading(&para.text) {
                    in_references = true;
                } else if in_references && is_post_reference_heading(&para.text) {
                    in_references = false;
                }
                let raw_label = classify_paragraph_label(
                    pe.page,
                    &para.text,
                    para.bbox,
                    para.font_size,
                    para.is_bold,
                    body_font_size,
                    para.is_vertical,
                    in_references,
                );
                let mut extra = BTreeMap::new();
                extra.insert("source".to_string(), json!("native_pdf"));
                if para.font_size > 0.0 {
                    extra.insert(
                        "font_size_pt".to_string(),
                        json!((para.font_size * 100.0).round() / 100.0),
                    );
                }
                if para.is_bold {
                    extra.insert("is_bold".to_string(), json!(true));
                }
                blocks.push(RawBlock {
                    block_id: format!("p{}_b{order}", pe.page),
                    page: pe.page,
                    text: para.text,
                    raw_label: raw_label.to_string(),
                    raw_order: order,
                    bbox: SpaceBBox::from_bbox(para.bbox, CoordinateSpace::PageNormalized),
                    raw_bbox: None,
                    confidence: Some(1.0),
                    extra,
                });
                order += 1;
            }

            // 2. Emit vector table bands as `table` asset blocks (deduplicated).
            if let Some(ref vl) = pe.vector_layout {
                let mut seen_tbl: Vec<BBox> = Vec::new();
                for tb in &vl.table_bands {
                    let Ok(norm) = tb.ensure_normalized(pw, ph, true) else {
                        continue;
                    };
                    let b = norm.as_bbox();
                    if b.area() < 0.008 || seen_tbl.iter().any(|p| p.iou(b) > 0.6) {
                        continue;
                    }
                    seen_tbl.push(b);
                    let mut extra = BTreeMap::new();
                    extra.insert("source".to_string(), json!("native_pdf_vector_table"));
                    blocks.push(RawBlock {
                        block_id: format!("p{}_b{order}", pe.page),
                        page: pe.page,
                        text: String::new(),
                        raw_label: "table".to_string(),
                        raw_order: order,
                        bbox: norm,
                        raw_bbox: None,
                        confidence: Some(0.9),
                        extra,
                    });
                    order += 1;
                }
            }

            // 3. Emit non-trivial PDF image placements as `image` asset blocks.
            let mut seen_img: Vec<BBox> = Vec::new();
            for img in normalize_page_images(images, pw, ph) {
                if img.area() < 0.005 || seen_img.iter().any(|p| p.iou(img) > 0.75) {
                    continue;
                }
                seen_img.push(img);
                let mut extra = BTreeMap::new();
                extra.insert("source".to_string(), json!("native_pdf_image"));
                blocks.push(RawBlock {
                    block_id: format!("p{}_b{order}", pe.page),
                    page: pe.page,
                    text: String::new(),
                    raw_label: "image".to_string(),
                    raw_order: order,
                    bbox: SpaceBBox::from_bbox(img, CoordinateSpace::PageNormalized),
                    raw_bbox: None,
                    confidence: Some(1.0),
                    extra,
                });
                order += 1;
            }

            pages.push(RawPage {
                page: pe.page,
                width: pw,
                height: ph,
                blocks,
                rotation: pe.rotation,
            });
        }

        let raw_hash = compute_raw_hash(&pages);
        let mut metadata = BTreeMap::new();
        metadata.insert("extraction_mode".to_string(), json!("offline_native_pdf"));
        metadata.insert(
            "body_font_size_pt".to_string(),
            json!((body_font_size * 100.0).round() / 100.0),
        );

        RawDocument {
            doc_id: doc_id.to_string(),
            provider_name: "native_pdf".to_string(),
            provider_version: self.version.clone(),
            schema_version: IR_SCHEMA_VERSION.to_string(),
            raw_hash,
            pages,
            metadata,
        }
    }
}

struct LineWithStyle<'a> {
    line: &'a PdfLineEvidence,
    font_size: f64,
    is_bold: bool,
    is_vertical: bool,
}

struct MergedParagraph {
    text: String,
    bbox: BBox,
    font_size: f64,
    is_bold: bool,
    is_vertical: bool,
}

fn is_vertical_line(ln: &PdfLineEvidence) -> bool {
    let dx = ln.direction[0].abs();
    let dy = ln.direction[1].abs();
    dy > 0.7 && dy > dx * 1.5
}

fn normalize_page_images(images: &[PageImageBox], pw: f64, ph: f64) -> Vec<BBox> {
    let mut out = Vec::with_capacity(images.len());
    for img in images {
        if let Ok(norm) = img.visible_bbox.ensure_normalized(pw, ph, true) {
            let b = norm.as_bbox();
            if !b.is_empty() {
                out.push(b);
            }
        }
    }
    out
}

fn estimate_body_font_size(page_spans: &[Vec<PdfCharSpan>]) -> f64 {
    let mut weighted: Vec<(i32, usize)> = Vec::new();
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for spans in page_spans {
        for sp in spans {
            let n = sp.text.trim().chars().count();
            if n == 0 || !sp.size.is_finite() || sp.size < 4.0 || sp.size > 72.0 {
                continue;
            }
            let bucket = (sp.size * 2.0).round() as i32; // 0.5 pt resolution
            *counts.entry(bucket).or_insert(0) += n;
        }
    }
    weighted.extend(counts);
    weighted
        .into_iter()
        .max_by_key(|&(_, count)| count)
        .map(|(bucket, _)| bucket as f64 / 2.0)
        .unwrap_or(10.0)
}

fn line_style_from_spans(
    ln: &PdfLineEvidence,
    spans: &[PdfCharSpan],
    pw: f64,
    ph: f64,
) -> (f64, bool) {
    let lb = ln.bbox.as_bbox();
    let mut size_sum = 0.0_f64;
    let mut char_total = 0_usize;
    let mut bold_chars = 0_usize;
    for sp in spans {
        let Some(sb_raw) = sp.bbox else {
            continue;
        };
        let Ok(sb_norm) = sb_raw.ensure_normalized(pw, ph, true) else {
            continue;
        };
        let sb = sb_norm.as_bbox();
        let (_, cy) = sb.center();
        if cy < lb.y0 - 0.004 || cy > lb.y1 + 0.004 {
            continue;
        }
        let ix = lb.x1.min(sb.x1) - lb.x0.max(sb.x0);
        if ix <= -0.004 {
            continue;
        }
        let n = sp.text.trim().chars().count();
        if n == 0 {
            continue;
        }
        if sp.size.is_finite() && sp.size > 0.0 {
            size_sum += sp.size * n as f64;
            char_total += n;
        }
        if sp.is_bold {
            bold_chars += n;
        }
    }
    if char_total == 0 {
        (0.0, false)
    } else {
        (size_sum / char_total as f64, bold_chars * 2 >= char_total)
    }
}

fn re_starts_new_block() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:fig(?:ure)?|table|tbl|scheme|appendix|supplementary)\s*(?:s|ed|extended\s+data)?\s*(?:\d+|[ivx]+)\b|(?:abstract|references|bibliography|acknowledg(?:e)?ments?|methods|introduction|results|discussion|conclusions?)\s*[:.]?$|\[\d+\]\s+|(?:\d+\.)+\s+[A-Z]|图\s*\d+|表\s*\d+|摘要|参考文献)",
        )
        .expect("valid block-start regex")
    })
}

fn re_reference_item() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:\[\d+\]\s+\S|\d{1,3}\.\s+[A-Z][a-z]+)").expect("valid ref item regex")
    })
}

fn re_bibliographic_cue() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:\b(?:19|20)\d{2}\b|\bet\s+al\.?\b|\bdoi\s*:|\bpp?\.\s*\d|\bvol\.?\s*\d|\d+\s*:\s*\d+\s*[-–—]\s*\d+)")
            .expect("valid bibliographic cue regex")
    })
}

fn re_imrad_section_heading() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:\d+(?:\.\d+){0,2}\.?|[IVX]+\.)\s+)?(?:abstract|summary|introduction|background|methods|materials\s+and\s+methods|patients\s+and\s+methods|experimental(?:\s+section)?|results|results\s+and\s+discussion|discussion|conclusions?|acknowledg(?:e)?ments?|references|bibliography|funding|conflict(?:s)?\s+of\s+interest|ethics\s+statement|data\s+availability|supplementary\s+(?:material|information|data)|appendix(?:\s+[A-Z0-9]+)?)\s*[:.]?$",
        )
        .expect("valid imrad section regex")
    })
}

fn is_reference_section_heading(text: &str) -> bool {
    let t = text.trim();
    if matches!(t, "参考文献") {
        return true;
    }
    let stripped = t
        .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c.is_whitespace())
        .trim_end_matches([':', '.'])
        .trim()
        .to_ascii_lowercase();
    matches!(stripped.as_str(), "references" | "bibliography")
}

fn is_post_reference_heading(text: &str) -> bool {
    let stripped = text
        .trim()
        .trim_start_matches(|c: char| c.is_ascii_digit() || c == '.' || c.is_whitespace())
        .trim_end_matches([':', '.'])
        .trim()
        .to_ascii_lowercase();
    stripped.starts_with("appendix")
        || stripped.starts_with("supplementary")
        || matches!(
            stripped.as_str(),
            "acknowledgments" | "acknowledgements" | "funding" | "data availability"
        )
}

fn has_bibliographic_cue(text: &str) -> bool {
    re_bibliographic_cue().is_match(text)
}

fn re_caption_prefix() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:(?:supplementary|extended\s+data)\s+)?(?:fig(?:ure)?|table|tbl|图|表)\s*(?:[a-z]?\d+|[ivx]+)[\s.:–—-]")
            .expect("valid caption regex")
    })
}

fn re_formal_figure_or_table() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)^(?:(?:supplementary|extended\s+data)\s+)?(?:fig(?:ure)?|table|tbl)\s*[s]?\s*(?:\d+|[ivx]+)\s*[.:–—-]")
            .expect("valid formal cap regex")
    })
}

fn re_numbered_heading() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^(?:\d+(?:\.\d+){0,2}\.?|[IVX]+\.)\s+[A-Z][^\n]{1,100}$")
            .expect("valid heading regex")
    })
}

fn crosses_v_rule(prev: BBox, curr: BBox, v_rules: &[BBox]) -> bool {
    let x_left = prev.center().0.min(curr.center().0);
    let x_right = prev.center().0.max(curr.center().0);
    let y_top = prev.y0.min(curr.y0);
    let y_bot = prev.y1.max(curr.y1);
    for vr in v_rules {
        let vx = vr.center().0;
        if vx > x_left && vx < x_right && vr.y1 > y_top && vr.y0 < y_bot {
            return true;
        }
    }
    false
}

fn should_merge_lines(
    prev: &MergedParagraph,
    curr: &LineWithStyle<'_>,
    v_rules: &[BBox],
    body_font_size: f64,
) -> bool {
    if prev.is_vertical != curr.is_vertical || prev.is_vertical {
        return false;
    }
    let cb = curr.line.bbox.as_bbox();
    let pb = prev.bbox;

    // Never merge across top/bottom chrome margins.
    if (pb.y1 < 0.065) != (cb.y1 < 0.065) || (pb.y0 > 0.935) != (cb.y0 > 0.935) {
        return false;
    }
    if crosses_v_rule(pb, cb, v_rules) {
        return false;
    }

    // Horizontal alignment / overlap check keeps multi-column lines separate.
    let inter_x = (pb.x1.min(cb.x1) - pb.x0.max(cb.x0)).max(0.0);
    let min_w = pb.width().min(cb.width()).max(1e-6);
    let left_aligned = (pb.x0 - cb.x0).abs() <= 0.045;
    if inter_x / min_w < 0.35 && !left_aligned {
        return false;
    }

    // Vertical proximity check.
    let line_h = cb.height().max(0.008);
    let v_gap = cb.y0 - pb.y1;
    if v_gap < -line_h * 0.6 || v_gap > (line_h * 1.45).max(0.022) {
        return false;
    }

    // Font style jump indicates heading/body transition.
    if prev.font_size > 0.0 && curr.font_size > 0.0 && (prev.font_size - curr.font_size).abs() > 1.5
    {
        return false;
    }
    let prev_trimmed = prev.text.trim();
    if re_imrad_section_heading().is_match(prev_trimmed)
        || (re_numbered_heading().is_match(prev_trimmed)
            && !prev_trimmed.ends_with('.')
            && prev_trimmed.len() < 80
            && !has_bibliographic_cue(prev_trimmed))
    {
        return false;
    }
    let prev_looks_heading = prev.is_bold
        && prev.text.len() < 100
        && !prev.text.ends_with('.')
        && prev.font_size >= body_font_size * 0.95;
    if prev_looks_heading && !curr.is_bold {
        return false;
    }

    // Explicit new-block cues (headings, captions, list/reference entries).
    let ct = curr.line.text.trim();
    !re_starts_new_block().is_match(ct)
}

fn join_paragraph_text(prev: &str, next: &str) -> String {
    let p = prev.trim_end();
    let n = next.trim_start();
    if p.is_empty() {
        return n.to_string();
    }
    if n.is_empty() {
        return p.to_string();
    }
    // De-hyphenate wrapped ASCII line breaks cleanly (`hy-\nphen` -> `hyphen`).
    if p.ends_with('-')
        && !p.ends_with("--")
        && p.len() >= 2
        && p.as_bytes()[p.len() - 2].is_ascii_alphabetic()
        && n.as_bytes()[0].is_ascii_lowercase()
    {
        let mut out = String::with_capacity(p.len() + n.len());
        out.push_str(&p[..p.len() - 1]);
        out.push_str(n);
        return out;
    }
    let mut out = String::with_capacity(p.len() + 1 + n.len());
    out.push_str(p);
    out.push(' ');
    out.push_str(n);
    out
}

fn merge_lines_to_paragraphs(
    lines: &[LineWithStyle<'_>],
    v_rules: &[BBox],
    body_font_size: f64,
) -> Vec<MergedParagraph> {
    if lines.is_empty() {
        return Vec::new();
    }
    // Group order: approximate reading bands so 2-column pages don't interleave before merge.
    let mut ordered: Vec<&LineWithStyle<'_>> = lines.iter().collect();
    ordered.sort_by(|a, b| {
        let ab = a.line.bbox.as_bbox();
        let bb = b.line.bbox.as_bbox();
        let ay = (ab.y0 * 200.0).round() as i32;
        let by = (bb.y0 * 200.0).round() as i32;
        ay.cmp(&by)
            .then_with(|| ab.x0.total_cmp(&bb.x0))
            .then_with(|| a.line.text.cmp(&b.line.text))
    });

    let mut paras: Vec<MergedParagraph> = Vec::new();
    for item in ordered {
        let text = item.line.text.trim();
        let cb = item.line.bbox.as_bbox();

        // Find the best recent active paragraph in the same column band to attach to.
        let match_idx = paras
            .iter()
            .enumerate()
            .rev()
            .take(6)
            .find(|(_, p)| should_merge_lines(p, item, v_rules, body_font_size))
            .map(|(idx, _)| idx);

        if let Some(idx) = match_idx {
            let p = &mut paras[idx];
            p.text = join_paragraph_text(&p.text, text);
            p.bbox = p.bbox.union(cb);
            if p.font_size == 0.0 && item.font_size > 0.0 {
                p.font_size = item.font_size;
            }
            p.is_bold = p.is_bold && item.is_bold;
        } else {
            paras.push(MergedParagraph {
                text: text.to_string(),
                bbox: cb,
                font_size: item.font_size,
                is_bold: item.is_bold,
                is_vertical: item.is_vertical,
            });
        }
    }
    paras
}

#[allow(clippy::too_many_arguments)]
fn classify_paragraph_label(
    page: i32,
    text: &str,
    bbox: BBox,
    font_size: f64,
    is_bold: bool,
    body_font_size: f64,
    is_vertical: bool,
    in_references: bool,
) -> &'static str {
    let t = text.trim();
    if is_vertical {
        return "aside_text";
    }
    if bbox.y1 < 0.06 {
        return "header";
    }
    if bbox.y0 > 0.94 {
        if t.len() <= 6 && t.chars().all(|c| c.is_ascii_digit() || c == '-') {
            return "number";
        }
        return "footer";
    }
    if re_imrad_section_heading().is_match(t)
        || matches!(
            t,
            "摘要" | "引言" | "方法" | "结果" | "讨论" | "结论" | "参考文献"
        )
    {
        return "paragraph_title";
    }
    if re_formal_figure_or_table().is_match(t)
        || (re_caption_prefix().is_match(t)
            && t.len() < 400
            && (t.contains('.') || t.contains(':')))
    {
        return "text";
    }
    if page == 1 && bbox.y0 < 0.30 && font_size >= body_font_size * 1.35 && t.len() <= 240 {
        return "doc_title";
    }
    if !in_references {
        if font_size >= body_font_size * 1.15 && t.len() <= 160 && !t.ends_with('.') {
            return "paragraph_title";
        }
        if (is_bold && t.len() <= 120 && !t.ends_with('.'))
            || (re_numbered_heading().is_match(t) && !t.ends_with('.') && !has_bibliographic_cue(t))
        {
            return "paragraph_title";
        }
    }
    if re_reference_item().is_match(t) {
        let is_bracketed = t.starts_with('[');
        if (in_references && t.len() > 20)
            || (is_bracketed && t.len() > 25 && (page >= 2 || has_bibliographic_cue(t)))
            || (page >= 2 && t.len() > 35 && has_bibliographic_cue(t))
        {
            return "reference";
        }
    }
    if font_size >= body_font_size * 1.15 && t.len() <= 160 && !t.ends_with('.') {
        return "paragraph_title";
    }
    if is_bold && t.len() <= 120 && !t.ends_with('.') {
        return "paragraph_title";
    }
    "text"
}
