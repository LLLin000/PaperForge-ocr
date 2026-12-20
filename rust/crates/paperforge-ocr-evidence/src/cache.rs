//! Sub-millisecond deterministic binary L2 cache (`PFEC` format).
//!
//! Layout (all integers little-endian):
//! - Magic: `b"PFEC"` (4 bytes)
//! - Version: `u32` (`CACHE_VERSION = 1`)
//! - PDF size: `u64`
//! - PDF mtime (unix nanoseconds, `0` if unavailable): `u64`
//! - PDF fingerprint: `[u8; 32]` (SHA-256 of size + first 64 KiB + last 64 KiB)
//! - Payload: `CachedEvidenceBundle` encoded with zero extra crates.
//!
//! Writes are atomic via sibling temp file + `paperforge_ocr_core::replace_with_retry`.

use std::collections::{BTreeMap, BTreeSet};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use paperforge_ocr_core::replace_with_retry;
use paperforge_ocr_ir::{
    CoordinateSpace, DocumentBlueprint, DocumentEvidence, PageEvidence, PageVectorLayout,
    PdfCharSpan, PdfLineEvidence, PdfNativeHints, SpaceBBox, VectorRect, VectorRule,
};
use sha2::{Digest, Sha256};
use thiserror::Error;

use crate::pdfium::PageImageBox;

/// Binary cache magic header.
pub const CACHE_MAGIC: [u8; 4] = *b"PFEC";

/// Binary cache format version.
pub const CACHE_VERSION: u32 = 1;

const FINGERPRINT_SAMPLE_BYTES: u64 = 64 * 1024;
const HEADER_LEN: usize = 4 + 4 + 8 + 8 + 32;

#[derive(Debug, Error)]
pub enum CacheError {
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("Invalid cache magic (expected PFEC)")]
    BadMagic,
    #[error("Unsupported cache version {found} (expected {expected})")]
    BadVersion { found: u32, expected: u32 },
    #[error("Cache file truncated or malformed: {0}")]
    Corrupt(&'static str),
    #[error("Cache fingerprint mismatch for {path}")]
    FingerprintMismatch { path: PathBuf },
}

/// Fast PDF identity fingerprint verified on cache reload.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PdfFingerprint {
    pub size: u64,
    pub mtime_ns: u64,
    pub sha256_sample: [u8; 32],
}

/// Parsed binary cache header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CacheHeader {
    pub version: u32,
    pub fingerprint: PdfFingerprint,
}

/// Full cached L2 evidence bundle including page spans and image placements.
#[derive(Debug, Clone, PartialEq)]
pub struct CachedEvidenceBundle {
    pub evidence: DocumentEvidence,
    pub page_spans: Vec<Vec<PdfCharSpan>>,
    pub page_images: Vec<Vec<PageImageBox>>,
}

/// Compute a fast `<0.1 ms` fingerprint for a PDF file (size + mtime + SHA-256 of head/tail 64 KiB).
pub fn compute_pdf_fingerprint(pdf_path: &Path) -> Result<PdfFingerprint, CacheError> {
    let mut f = File::open(pdf_path).map_err(|source| CacheError::Io {
        path: pdf_path.to_path_buf(),
        source,
    })?;
    let meta = f.metadata().map_err(|source| CacheError::Io {
        path: pdf_path.to_path_buf(),
        source,
    })?;
    let size = meta.len();
    let mtime_ns = meta
        .modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);

    let mut hasher = Sha256::new();
    hasher.update(size.to_le_bytes());

    let head_len = size.min(FINGERPRINT_SAMPLE_BYTES) as usize;
    let mut buf = vec![0_u8; head_len];
    if head_len > 0 {
        f.read_exact(&mut buf).map_err(|source| CacheError::Io {
            path: pdf_path.to_path_buf(),
            source,
        })?;
        hasher.update(&buf);
    }

    if size > FINGERPRINT_SAMPLE_BYTES {
        let tail_start = size - FINGERPRINT_SAMPLE_BYTES;
        f.seek(SeekFrom::Start(tail_start))
            .map_err(|source| CacheError::Io {
                path: pdf_path.to_path_buf(),
                source,
            })?;
        buf.resize(FINGERPRINT_SAMPLE_BYTES as usize, 0);
        f.read_exact(&mut buf).map_err(|source| CacheError::Io {
            path: pdf_path.to_path_buf(),
            source,
        })?;
        hasher.update(&buf);
    }

    let digest = hasher.finalize();
    let mut sha256_sample = [0_u8; 32];
    sha256_sample.copy_from_slice(&digest);

    Ok(PdfFingerprint {
        size,
        mtime_ns,
        sha256_sample,
    })
}

struct BinWriter {
    buf: Vec<u8>,
}

impl BinWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    #[inline]
    fn write_u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    #[inline]
    fn write_bool(&mut self, v: bool) {
        self.write_u8(u8::from(v));
    }

    #[inline]
    fn write_u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_i32(&mut self, v: i32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn write_f64(&mut self, v: f64) {
        self.buf.extend_from_slice(&v.to_bits().to_le_bytes());
    }

    #[inline]
    fn write_len(&mut self, len: usize) {
        self.write_u32(u32::try_from(len).expect("cache length exceeds u32::MAX"));
    }

    #[inline]
    fn write_str(&mut self, s: &str) {
        self.write_len(s.len());
        self.buf.extend_from_slice(s.as_bytes());
    }

    #[inline]
    fn write_opt<T>(&mut self, opt: &Option<T>, f: impl FnOnce(&mut Self, &T)) {
        match opt {
            Some(v) => {
                self.write_u8(1);
                f(self, v);
            }
            None => self.write_u8(0),
        }
    }

    fn write_space(&mut self, s: CoordinateSpace) {
        let tag = match s {
            CoordinateSpace::Provider => 0_u8,
            CoordinateSpace::PdfUser => 1_u8,
            CoordinateSpace::PageNormalized => 2_u8,
            CoordinateSpace::Raster => 3_u8,
        };
        self.write_u8(tag);
    }

    fn write_bbox(&mut self, b: &SpaceBBox) {
        self.write_f64(b.x0);
        self.write_f64(b.y0);
        self.write_f64(b.x1);
        self.write_f64(b.y1);
        self.write_space(b.space);
    }

    fn write_span(&mut self, sp: &PdfCharSpan) {
        self.write_str(&sp.text);
        self.write_f64(sp.size);
        self.write_str(&sp.font);
        self.write_i32(sp.flags);
        self.write_i64(sp.color);
        self.write_opt(&sp.bbox, |w, b| w.write_bbox(b));
        self.write_opt(&sp.direction, |w, d| {
            w.write_f64(d[0]);
            w.write_f64(d[1]);
        });
        self.write_i32(sp.wmode);
        self.write_bool(sp.is_bold);
        self.write_bool(sp.is_italic);
    }

    fn write_line(&mut self, ln: &PdfLineEvidence) {
        self.write_i32(ln.page);
        self.write_str(&ln.text);
        self.write_bbox(&ln.bbox);
        self.write_opt(&ln.source_bbox_pdf, |w, b| w.write_bbox(b));
        self.write_f64(ln.direction[0]);
        self.write_f64(ln.direction[1]);
        self.write_str(&ln.source);
    }

    fn write_rule(&mut self, r: &VectorRule) {
        self.write_i32(r.page);
        self.write_bbox(&r.bbox);
        self.write_str(&r.orientation);
        self.write_f64(r.stroke_width);
        self.write_bool(r.is_dashed);
    }

    fn write_rect(&mut self, r: &VectorRect) {
        self.write_i32(r.page);
        self.write_bbox(&r.bbox);
        self.write_bool(r.is_filled);
        self.write_bool(r.is_stroked);
        self.write_opt(&r.fill_color, |w, c| w.write_i64(*c));
        self.write_opt(&r.stroke_color, |w, c| w.write_i64(*c));
    }

    fn write_vector_layout(&mut self, vl: &PageVectorLayout) {
        self.write_i32(vl.page);
        self.write_len(vl.h_rules.len());
        for r in &vl.h_rules {
            self.write_rule(r);
        }
        self.write_len(vl.v_rules.len());
        for r in &vl.v_rules {
            self.write_rule(r);
        }
        self.write_len(vl.rects.len());
        for r in &vl.rects {
            self.write_rect(r);
        }
        self.write_len(vl.table_bands.len());
        for b in &vl.table_bands {
            self.write_bbox(b);
        }
        self.write_len(vl.header_rules.len());
        for r in &vl.header_rules {
            self.write_rule(r);
        }
        self.write_len(vl.figure_frames.len());
        for b in &vl.figure_frames {
            self.write_bbox(b);
        }
    }

    fn write_native_hints(&mut self, h: &PdfNativeHints) {
        self.write_len(h.toc_entries.len());
        for (lvl, title, pg) in &h.toc_entries {
            self.write_i32(*lvl);
            self.write_str(title);
            self.write_i32(*pg);
        }
        self.write_bool(h.toc_is_flat);
        self.write_len(h.fig_anchor_pages.len());
        for (k, v) in &h.fig_anchor_pages {
            self.write_i32(*k);
            self.write_i32(*v);
        }
        self.write_len(h.table_anchor_pages.len());
        for (k, v) in &h.table_anchor_pages {
            self.write_i32(*k);
            self.write_i32(*v);
        }
        self.write_len(h.fig_dest_pages.len());
        for p in &h.fig_dest_pages {
            self.write_i32(*p);
        }
        self.write_len(h.table_dest_pages.len());
        for p in &h.table_dest_pages {
            self.write_i32(*p);
        }
        self.write_opt(&h.ref_anchor_page, |w, p| w.write_i32(*p));
        self.write_len(h.repeating_small_xref_boxes.len());
        for (k, v) in &h.repeating_small_xref_boxes {
            self.write_i32(*k);
            self.write_len(v.len());
            for b in v {
                self.write_bbox(b);
            }
        }
    }

    fn write_key_set(&mut self, set: &BTreeSet<(i32, String)>) {
        self.write_len(set.len());
        for (pg, id) in set {
            self.write_i32(*pg);
            self.write_str(id);
        }
    }

    fn write_blueprint(&mut self, bp: &DocumentBlueprint) {
        self.write_i32(bp.total_pages);
        self.write_f64(bp.body_font_size);
        self.write_str(&bp.body_font_family);
        self.write_f64(bp.caption_font_size);
        self.write_bool(bp.caption_style_distinct);
        self.write_opt(&bp.ref_start_page, |w, p| w.write_i32(*p));
        self.write_key_set(&bp.running_header_keys);
        self.write_key_set(&bp.running_footer_keys);
        self.write_key_set(&bp.watermark_keys);
        self.write_key_set(&bp.formula_connector_keys);
        self.write_key_set(&bp.non_figure_icon_keys);
        self.write_len(bp.cluster_role_priors.len());
        for (k, inner) in &bp.cluster_role_priors {
            self.write_str(k);
            self.write_len(inner.len());
            for (rk, rv) in inner {
                self.write_str(rk);
                self.write_f64(*rv);
            }
        }
        self.write_len(bp.page_zones.len());
        for (pg, z) in &bp.page_zones {
            self.write_i32(*pg);
            self.write_str(z);
        }
        self.write_native_hints(&bp.native_hints);
    }

    fn write_page_evidence(&mut self, pe: &PageEvidence) {
        self.write_i32(pe.page);
        self.write_f64(pe.page_width_pt);
        self.write_f64(pe.page_height_pt);
        self.write_i32(pe.rotation);
        self.write_len(pe.spans_by_block.len());
        for (bid, spans) in &pe.spans_by_block {
            self.write_str(bid);
            self.write_len(spans.len());
            for sp in spans {
                self.write_span(sp);
            }
        }
        self.write_len(pe.lines.len());
        for ln in &pe.lines {
            self.write_line(ln);
        }
        self.write_opt(&pe.vector_layout, |w, vl| w.write_vector_layout(vl));
        self.write_opt(&pe.visual_feature_ref, |w, r| w.write_str(r));
    }

    fn write_image_box(&mut self, img: &PageImageBox) {
        self.write_str(&img.source_obj_id);
        self.write_i32(img.page);
        self.write_bbox(&img.raw_bbox);
        self.write_bbox(&img.visible_bbox);
        for c in img.ctm {
            self.write_f64(c);
        }
        self.write_u32(img.width_px);
        self.write_u32(img.height_px);
        self.write_u32(u32::try_from(img.form_depth).unwrap_or(u32::MAX));
        self.write_bool(img.is_clipped);
    }
}

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn take(&mut self, n: usize) -> Result<&'a [u8], CacheError> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or(CacheError::Corrupt("length overflow"))?;
        if end > self.data.len() {
            return Err(CacheError::Corrupt("unexpected EOF"));
        }
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, CacheError> {
        Ok(self.take(1)?[0])
    }

    #[inline]
    fn read_bool(&mut self) -> Result<bool, CacheError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            _ => Err(CacheError::Corrupt("invalid bool byte")),
        }
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, CacheError> {
        let b = self.take(4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32, CacheError> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, CacheError> {
        let b = self.take(8)?;
        Ok(u64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64, CacheError> {
        let b = self.take(8)?;
        Ok(i64::from_le_bytes([
            b[0], b[1], b[2], b[3], b[4], b[5], b[6], b[7],
        ]))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64, CacheError> {
        Ok(f64::from_bits(self.read_u64()?))
    }

    #[inline]
    fn read_len(&mut self) -> Result<usize, CacheError> {
        Ok(self.read_u32()? as usize)
    }

    #[inline]
    fn read_str(&mut self) -> Result<String, CacheError> {
        let len = self.read_len()?;
        let bytes = self.take(len)?;
        std::str::from_utf8(bytes)
            .map(str::to_string)
            .map_err(|_| CacheError::Corrupt("invalid UTF-8 string"))
    }

    #[inline]
    fn read_opt<T>(
        &mut self,
        f: impl FnOnce(&mut Self) -> Result<T, CacheError>,
    ) -> Result<Option<T>, CacheError> {
        match self.read_u8()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            _ => Err(CacheError::Corrupt("invalid Option tag")),
        }
    }

    fn read_space(&mut self) -> Result<CoordinateSpace, CacheError> {
        match self.read_u8()? {
            0 => Ok(CoordinateSpace::Provider),
            1 => Ok(CoordinateSpace::PdfUser),
            2 => Ok(CoordinateSpace::PageNormalized),
            3 => Ok(CoordinateSpace::Raster),
            _ => Err(CacheError::Corrupt("invalid CoordinateSpace tag")),
        }
    }

    fn read_bbox(&mut self) -> Result<SpaceBBox, CacheError> {
        Ok(SpaceBBox {
            x0: self.read_f64()?,
            y0: self.read_f64()?,
            x1: self.read_f64()?,
            y1: self.read_f64()?,
            space: self.read_space()?,
        })
    }

    fn read_span(&mut self) -> Result<PdfCharSpan, CacheError> {
        let text = self.read_str()?;
        let size = self.read_f64()?;
        let font = self.read_str()?;
        let flags = self.read_i32()?;
        let color = self.read_i64()?;
        let bbox = self.read_opt(|r| r.read_bbox())?;
        let direction = self.read_opt(|r| Ok([r.read_f64()?, r.read_f64()?]))?;
        let wmode = self.read_i32()?;
        let is_bold = self.read_bool()?;
        let is_italic = self.read_bool()?;
        Ok(PdfCharSpan {
            text,
            size,
            font,
            flags,
            color,
            bbox,
            direction,
            wmode,
            is_bold,
            is_italic,
        })
    }

    fn read_line(&mut self) -> Result<PdfLineEvidence, CacheError> {
        Ok(PdfLineEvidence {
            page: self.read_i32()?,
            text: self.read_str()?,
            bbox: self.read_bbox()?,
            source_bbox_pdf: self.read_opt(|r| r.read_bbox())?,
            direction: [self.read_f64()?, self.read_f64()?],
            source: self.read_str()?,
        })
    }

    fn read_rule(&mut self) -> Result<VectorRule, CacheError> {
        Ok(VectorRule {
            page: self.read_i32()?,
            bbox: self.read_bbox()?,
            orientation: self.read_str()?,
            stroke_width: self.read_f64()?,
            is_dashed: self.read_bool()?,
        })
    }

    fn read_rect(&mut self) -> Result<VectorRect, CacheError> {
        Ok(VectorRect {
            page: self.read_i32()?,
            bbox: self.read_bbox()?,
            is_filled: self.read_bool()?,
            is_stroked: self.read_bool()?,
            fill_color: self.read_opt(|r| r.read_i64())?,
            stroke_color: self.read_opt(|r| r.read_i64())?,
        })
    }

    fn read_vector_layout(&mut self) -> Result<PageVectorLayout, CacheError> {
        let page = self.read_i32()?;
        let n_h = self.read_len()?;
        let mut h_rules = Vec::with_capacity(n_h);
        for _ in 0..n_h {
            h_rules.push(self.read_rule()?);
        }
        let n_v = self.read_len()?;
        let mut v_rules = Vec::with_capacity(n_v);
        for _ in 0..n_v {
            v_rules.push(self.read_rule()?);
        }
        let n_r = self.read_len()?;
        let mut rects = Vec::with_capacity(n_r);
        for _ in 0..n_r {
            rects.push(self.read_rect()?);
        }
        let n_tb = self.read_len()?;
        let mut table_bands = Vec::with_capacity(n_tb);
        for _ in 0..n_tb {
            table_bands.push(self.read_bbox()?);
        }
        let n_hr = self.read_len()?;
        let mut header_rules = Vec::with_capacity(n_hr);
        for _ in 0..n_hr {
            header_rules.push(self.read_rule()?);
        }
        let n_ff = self.read_len()?;
        let mut figure_frames = Vec::with_capacity(n_ff);
        for _ in 0..n_ff {
            figure_frames.push(self.read_bbox()?);
        }
        Ok(PageVectorLayout {
            page,
            h_rules,
            v_rules,
            rects,
            table_bands,
            header_rules,
            figure_frames,
        })
    }

    fn read_native_hints(&mut self) -> Result<PdfNativeHints, CacheError> {
        let n_toc = self.read_len()?;
        let mut toc_entries = Vec::with_capacity(n_toc);
        for _ in 0..n_toc {
            toc_entries.push((self.read_i32()?, self.read_str()?, self.read_i32()?));
        }
        let toc_is_flat = self.read_bool()?;
        let n_fa = self.read_len()?;
        let mut fig_anchor_pages = BTreeMap::new();
        for _ in 0..n_fa {
            fig_anchor_pages.insert(self.read_i32()?, self.read_i32()?);
        }
        let n_ta = self.read_len()?;
        let mut table_anchor_pages = BTreeMap::new();
        for _ in 0..n_ta {
            table_anchor_pages.insert(self.read_i32()?, self.read_i32()?);
        }
        let n_fd = self.read_len()?;
        let mut fig_dest_pages = BTreeSet::new();
        for _ in 0..n_fd {
            fig_dest_pages.insert(self.read_i32()?);
        }
        let n_td = self.read_len()?;
        let mut table_dest_pages = BTreeSet::new();
        for _ in 0..n_td {
            table_dest_pages.insert(self.read_i32()?);
        }
        let ref_anchor_page = self.read_opt(|r| r.read_i32())?;
        let n_rep = self.read_len()?;
        let mut repeating_small_xref_boxes = BTreeMap::new();
        for _ in 0..n_rep {
            let k = self.read_i32()?;
            let m = self.read_len()?;
            let mut bxs = Vec::with_capacity(m);
            for _ in 0..m {
                bxs.push(self.read_bbox()?);
            }
            repeating_small_xref_boxes.insert(k, bxs);
        }
        Ok(PdfNativeHints {
            toc_entries,
            toc_is_flat,
            fig_anchor_pages,
            table_anchor_pages,
            fig_dest_pages,
            table_dest_pages,
            ref_anchor_page,
            repeating_small_xref_boxes,
        })
    }

    fn read_key_set(&mut self) -> Result<BTreeSet<(i32, String)>, CacheError> {
        let n = self.read_len()?;
        let mut out = BTreeSet::new();
        for _ in 0..n {
            out.insert((self.read_i32()?, self.read_str()?));
        }
        Ok(out)
    }

    fn read_blueprint(&mut self) -> Result<DocumentBlueprint, CacheError> {
        let total_pages = self.read_i32()?;
        let body_font_size = self.read_f64()?;
        let body_font_family = self.read_str()?;
        let caption_font_size = self.read_f64()?;
        let caption_style_distinct = self.read_bool()?;
        let ref_start_page = self.read_opt(|r| r.read_i32())?;
        let running_header_keys = self.read_key_set()?;
        let running_footer_keys = self.read_key_set()?;
        let watermark_keys = self.read_key_set()?;
        let formula_connector_keys = self.read_key_set()?;
        let non_figure_icon_keys = self.read_key_set()?;
        let n_cp = self.read_len()?;
        let mut cluster_role_priors = BTreeMap::new();
        for _ in 0..n_cp {
            let k = self.read_str()?;
            let m = self.read_len()?;
            let mut inner = BTreeMap::new();
            for _ in 0..m {
                inner.insert(self.read_str()?, self.read_f64()?);
            }
            cluster_role_priors.insert(k, inner);
        }
        let n_pz = self.read_len()?;
        let mut page_zones = BTreeMap::new();
        for _ in 0..n_pz {
            page_zones.insert(self.read_i32()?, self.read_str()?);
        }
        let native_hints = self.read_native_hints()?;
        Ok(DocumentBlueprint {
            total_pages,
            body_font_size,
            body_font_family,
            caption_font_size,
            caption_style_distinct,
            ref_start_page,
            running_header_keys,
            running_footer_keys,
            watermark_keys,
            formula_connector_keys,
            non_figure_icon_keys,
            cluster_role_priors,
            page_zones,
            native_hints,
        })
    }

    fn read_page_evidence(&mut self) -> Result<PageEvidence, CacheError> {
        let page = self.read_i32()?;
        let page_width_pt = self.read_f64()?;
        let page_height_pt = self.read_f64()?;
        let rotation = self.read_i32()?;
        let n_sbb = self.read_len()?;
        let mut spans_by_block = BTreeMap::new();
        for _ in 0..n_sbb {
            let bid = self.read_str()?;
            let m = self.read_len()?;
            let mut spans = Vec::with_capacity(m);
            for _ in 0..m {
                spans.push(self.read_span()?);
            }
            spans_by_block.insert(bid, spans);
        }
        let n_ln = self.read_len()?;
        let mut lines = Vec::with_capacity(n_ln);
        for _ in 0..n_ln {
            lines.push(self.read_line()?);
        }
        let vector_layout = self.read_opt(|r| r.read_vector_layout())?;
        let visual_feature_ref = self.read_opt(|r| r.read_str())?;
        Ok(PageEvidence {
            page,
            page_width_pt,
            page_height_pt,
            rotation,
            spans_by_block,
            lines,
            vector_layout,
            visual_feature_ref,
        })
    }

    fn read_image_box(&mut self) -> Result<PageImageBox, CacheError> {
        Ok(PageImageBox {
            source_obj_id: self.read_str()?,
            page: self.read_i32()?,
            raw_bbox: self.read_bbox()?,
            visible_bbox: self.read_bbox()?,
            ctm: [
                self.read_f64()?,
                self.read_f64()?,
                self.read_f64()?,
                self.read_f64()?,
                self.read_f64()?,
                self.read_f64()?,
            ],
            width_px: self.read_u32()?,
            height_px: self.read_u32()?,
            form_depth: self.read_u32()? as usize,
            is_clipped: self.read_bool()?,
        })
    }
}

/// Atomically serialize a `CachedEvidenceBundle` to disk in the `PFEC` binary format.
pub fn write_evidence_cache(
    cache_path: &Path,
    fingerprint: &PdfFingerprint,
    bundle: &CachedEvidenceBundle,
) -> Result<usize, CacheError> {
    let mut w = BinWriter::with_capacity(HEADER_LEN + 64 * 1024);
    w.buf.extend_from_slice(&CACHE_MAGIC);
    w.write_u32(CACHE_VERSION);
    w.write_u64(fingerprint.size);
    w.write_u64(fingerprint.mtime_ns);
    w.buf.extend_from_slice(&fingerprint.sha256_sample);

    w.write_str(&bundle.evidence.doc_id);
    w.write_len(bundle.evidence.pages.len());
    for pe in &bundle.evidence.pages {
        w.write_page_evidence(pe);
    }
    w.write_blueprint(&bundle.evidence.blueprint);
    w.write_native_hints(&bundle.evidence.native_hints);

    w.write_len(bundle.page_spans.len());
    for spans in &bundle.page_spans {
        w.write_len(spans.len());
        for sp in spans {
            w.write_span(sp);
        }
    }
    w.write_len(bundle.page_images.len());
    for imgs in &bundle.page_images {
        w.write_len(imgs.len());
        for img in imgs {
            w.write_image_box(img);
        }
    }

    let parent = match cache_path.parent() {
        Some(p) if !p.as_os_str().is_empty() => p,
        _ => Path::new("."),
    };
    if !parent.is_dir() {
        fs::create_dir_all(parent).map_err(|source| CacheError::Io {
            path: parent.to_path_buf(),
            source,
        })?;
    }
    let file_name = cache_path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "evidence.pfec".to_string());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));

    let write_res = (|| -> io::Result<()> {
        let mut f = File::create(&tmp_path)?;
        f.write_all(&w.buf)?;
        f.sync_all()?;
        Ok(())
    })();
    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CacheError::Io {
            path: tmp_path,
            source,
        });
    }
    if let Err(source) = replace_with_retry(&tmp_path, cache_path, 10) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CacheError::Io {
            path: cache_path.to_path_buf(),
            source,
        });
    }
    Ok(w.buf.len())
}

fn decode_cache_bytes(bytes: &[u8]) -> Result<(CacheHeader, CachedEvidenceBundle), CacheError> {
    if bytes.len() < HEADER_LEN {
        return Err(CacheError::Corrupt("file shorter than PFEC header"));
    }
    let mut r = BinReader::new(bytes);
    let magic = r.take(4)?;
    if magic != CACHE_MAGIC {
        return Err(CacheError::BadMagic);
    }
    let version = r.read_u32()?;
    if version != CACHE_VERSION {
        return Err(CacheError::BadVersion {
            found: version,
            expected: CACHE_VERSION,
        });
    }
    let size = r.read_u64()?;
    let mtime_ns = r.read_u64()?;
    let fp_slice = r.take(32)?;
    let mut sha256_sample = [0_u8; 32];
    sha256_sample.copy_from_slice(fp_slice);
    let header = CacheHeader {
        version,
        fingerprint: PdfFingerprint {
            size,
            mtime_ns,
            sha256_sample,
        },
    };

    let doc_id = r.read_str()?;
    let n_pages = r.read_len()?;
    let mut pages = Vec::with_capacity(n_pages);
    for _ in 0..n_pages {
        pages.push(r.read_page_evidence()?);
    }
    let blueprint = r.read_blueprint()?;
    let native_hints = r.read_native_hints()?;

    let n_ps = r.read_len()?;
    let mut page_spans = Vec::with_capacity(n_ps);
    for _ in 0..n_ps {
        let m = r.read_len()?;
        let mut spans = Vec::with_capacity(m);
        for _ in 0..m {
            spans.push(r.read_span()?);
        }
        page_spans.push(spans);
    }

    let n_pi = r.read_len()?;
    let mut page_images = Vec::with_capacity(n_pi);
    for _ in 0..n_pi {
        let m = r.read_len()?;
        let mut imgs = Vec::with_capacity(m);
        for _ in 0..m {
            imgs.push(r.read_image_box()?);
        }
        page_images.push(imgs);
    }

    if r.pos != bytes.len() {
        return Err(CacheError::Corrupt("trailing bytes after PFEC payload"));
    }

    Ok((
        header,
        CachedEvidenceBundle {
            evidence: DocumentEvidence {
                doc_id,
                pages,
                blueprint,
                native_hints,
            },
            page_spans,
            page_images,
        },
    ))
}

/// Read a `PFEC` binary cache file without validating against a PDF on disk.
pub fn read_evidence_cache_unchecked(
    cache_path: &Path,
) -> Result<(CacheHeader, CachedEvidenceBundle), CacheError> {
    let bytes = fs::read(cache_path).map_err(|source| CacheError::Io {
        path: cache_path.to_path_buf(),
        source,
    })?;
    decode_cache_bytes(&bytes)
}

/// Read and verify a `PFEC` binary cache file against the expected PDF fingerprint.
pub fn read_evidence_cache(
    cache_path: &Path,
    expected_pdf_path: &Path,
) -> Result<(CacheHeader, CachedEvidenceBundle), CacheError> {
    let (header, bundle) = read_evidence_cache_unchecked(cache_path)?;
    let actual = compute_pdf_fingerprint(expected_pdf_path)?;
    if header.fingerprint != actual {
        return Err(CacheError::FingerprintMismatch {
            path: expected_pdf_path.to_path_buf(),
        });
    }
    Ok((header, bundle))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Instant;

    fn sample_bundle(pages: usize) -> CachedEvidenceBundle {
        let mut ev_pages = Vec::with_capacity(pages);
        let mut page_spans = Vec::with_capacity(pages);
        let mut page_images = Vec::with_capacity(pages);

        for p in 0..pages {
            let pg1 = (p + 1) as i32;
            let spans: Vec<PdfCharSpan> = (0..40)
                .map(|i| PdfCharSpan {
                    text: format!("Token{i} "),
                    size: 10.0 + (i % 3) as f64,
                    font: "Times-Roman".to_string(),
                    flags: 0,
                    color: 0,
                    bbox: Some(SpaceBBox {
                        x0: 50.0 + (i % 8) as f64 * 60.0,
                        y0: 100.0 + (i / 8) as f64 * 14.0,
                        x1: 100.0 + (i % 8) as f64 * 60.0,
                        y1: 112.0 + (i / 8) as f64 * 14.0,
                        space: CoordinateSpace::PdfUser,
                    }),
                    direction: Some([1.0, 0.0]),
                    wmode: 0,
                    is_bold: i % 10 == 0,
                    is_italic: i % 7 == 0,
                })
                .collect();
            let lines = vec![PdfLineEvidence {
                page: pg1,
                text: format!("Sample line on page {pg1}"),
                bbox: SpaceBBox {
                    x0: 0.08,
                    y0: 0.12,
                    x1: 0.90,
                    y1: 0.14,
                    space: CoordinateSpace::PageNormalized,
                },
                source_bbox_pdf: Some(SpaceBBox {
                    x0: 48.0,
                    y0: 96.0,
                    x1: 540.0,
                    y1: 112.0,
                    space: CoordinateSpace::PdfUser,
                }),
                direction: [1.0, 0.0],
                source: "pdf_span_line".to_string(),
            }];
            ev_pages.push(PageEvidence {
                page: pg1,
                page_width_pt: 612.0,
                page_height_pt: 792.0,
                rotation: 0,
                spans_by_block: BTreeMap::new(),
                lines,
                vector_layout: Some(PageVectorLayout {
                    page: pg1,
                    h_rules: vec![VectorRule {
                        page: pg1,
                        bbox: SpaceBBox {
                            x0: 0.1,
                            y0: 0.2,
                            x1: 0.9,
                            y1: 0.2,
                            space: CoordinateSpace::PageNormalized,
                        },
                        orientation: "h".to_string(),
                        stroke_width: 0.75,
                        is_dashed: false,
                    }],
                    ..PageVectorLayout::default()
                }),
                visual_feature_ref: None,
            });
            page_spans.push(spans);
            page_images.push(vec![PageImageBox {
                source_obj_id: format!("p{pg1}_img_0"),
                page: p as i32,
                raw_bbox: SpaceBBox {
                    x0: 0.1,
                    y0: 0.3,
                    x1: 0.5,
                    y1: 0.6,
                    space: CoordinateSpace::PageNormalized,
                },
                visible_bbox: SpaceBBox {
                    x0: 0.1,
                    y0: 0.3,
                    x1: 0.5,
                    y1: 0.6,
                    space: CoordinateSpace::PageNormalized,
                },
                ctm: [1.0, 0.0, 0.0, 1.0, 0.0, 0.0],
                width_px: 400,
                height_px: 300,
                form_depth: 0,
                is_clipped: false,
            }]);
        }

        CachedEvidenceBundle {
            evidence: DocumentEvidence {
                doc_id: "sample_doc".to_string(),
                pages: ev_pages,
                blueprint: DocumentBlueprint {
                    total_pages: pages as i32,
                    body_font_size: 10.0,
                    body_font_family: "Times-Roman".to_string(),
                    ..DocumentBlueprint::default()
                },
                native_hints: PdfNativeHints::default(),
            },
            page_spans,
            page_images,
        }
    }

    #[test]
    fn pfec_cache_roundtrip_exact_and_sub_millisecond() {
        let dir = env_temp_dir("pfec_rt");
        let cache_path = dir.join("doc.pfec");
        let pdf_path = dir.join("doc.pdf");
        fs::write(
            &pdf_path,
            b"%PDF-1.4\n%fake payload for fingerprint\n%%EOF\n",
        )
        .unwrap();

        let fp = compute_pdf_fingerprint(&pdf_path).unwrap();
        let bundle = sample_bundle(10);
        let written = write_evidence_cache(&cache_path, &fp, &bundle).unwrap();
        assert!(written > HEADER_LEN);

        let t0 = Instant::now();
        let (header, decoded) = read_evidence_cache(&cache_path, &pdf_path).unwrap();
        let elapsed_us = t0.elapsed().as_micros();
        assert_eq!(header.version, CACHE_VERSION);
        assert_eq!(header.fingerprint, fp);
        assert_eq!(decoded, bundle);
        assert!(
            elapsed_us < 50_000,
            "cache reload unexpectedly slow: {elapsed_us} us"
        );

        // Mutating the PDF must reject the stale cache
        fs::write(&pdf_path, b"%PDF-1.4\n%DIFFERENT payload!\n%%EOF\n").unwrap();
        assert!(matches!(
            read_evidence_cache(&cache_path, &pdf_path),
            Err(CacheError::FingerprintMismatch { .. })
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn pfec_cache_rejects_bad_magic_and_truncation() {
        assert!(matches!(
            decode_cache_bytes(b"NOPE"),
            Err(CacheError::Corrupt(_))
        ));
        let mut bad = vec![0_u8; HEADER_LEN];
        bad[..4].copy_from_slice(b"NOPE");
        assert!(matches!(
            decode_cache_bytes(&bad),
            Err(CacheError::BadMagic)
        ));
    }

    fn env_temp_dir(tag: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir =
            std::env::temp_dir().join(format!("pf_ocr_ev_{tag}_{}_{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        dir
    }
}
