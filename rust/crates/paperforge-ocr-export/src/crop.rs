//! Figure/table crop bbox expansion, bounded 2-page LRU bitmap cache, zero-copy RGB cropping,
//! pure-Rust PNG/PPM encoding, and Windows-safe atomic asset writes.

use std::collections::{BTreeSet, VecDeque};
use std::fs;
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use flate2::write::ZlibEncoder;
use flate2::Compression;
use paperforge_ocr_core::{replace_with_retry, CoreError};
use paperforge_ocr_evidence::{PdfiumDocumentHandle, PdfiumError, RenderedBitmap};
use paperforge_ocr_ir::{
    BBox, BlockRole, CoordinateSpace, ResolvedBlock, ResolvedFigure, ResolvedTable, SpaceBBox,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default capacity of the in-memory page raster LRU cache.
pub const DEFAULT_BITMAP_CACHE_CAPACITY: usize = 2;

/// PNG 8-byte file signature.
pub const PNG_SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Errors produced by crop bbox computation, rasterization, encoding, or atomic writes.
#[derive(Debug, Error)]
pub enum CropError {
    #[error("Invalid or empty crop bounding box")]
    InvalidBBox,
    #[error("Coordinate space mismatch: expected {expected:?}, got {actual:?}")]
    SpaceMismatch {
        expected: CoordinateSpace,
        actual: CoordinateSpace,
    },
    #[error("Invalid bitmap dimensions or stride ({width}x{height}, stride={stride}, len={len})")]
    InvalidBitmap {
        width: u32,
        height: u32,
        stride: u32,
        len: usize,
    },
    #[error("PDFium error: {0}")]
    Pdfium(#[from] PdfiumError),
    #[error("Core error: {0}")]
    Core(#[from] CoreError),
    #[error("I/O error at {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("Image encoding error: {0}")]
    Encode(String),
}

/// Asymmetric crop padding expressed in the same coordinate space as the bbox.
#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct CropPadding {
    pub left: f64,
    pub top: f64,
    pub right: f64,
    pub bottom: f64,
}

impl CropPadding {
    pub const ZERO: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };

    pub const fn uniform(pad: f64) -> Self {
        Self {
            left: pad,
            top: pad,
            right: pad,
            bottom: pad,
        }
    }

    pub const fn new(left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }
}

/// Clamped integer pixel rectangle `[x0, x1) x [y0, y1)` in raster space.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct PixelRect {
    pub x0: u32,
    pub y0: u32,
    pub x1: u32,
    pub y1: u32,
}

impl PixelRect {
    pub fn width(self) -> u32 {
        self.x1.saturating_sub(self.x0)
    }

    pub fn height(self) -> u32 {
        self.y1.saturating_sub(self.y0)
    }

    pub fn is_empty(self) -> bool {
        self.x1 <= self.x0 || self.y1 <= self.y0
    }
}

/// Provenance record describing the outcome of materializing a single asset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CropMaterializationRecord {
    pub object_id: String,
    pub kind: String,
    pub status: String,
    pub stage: String,
    pub reason: String,
    pub asset_path: String,
    pub width_px: u32,
    pub height_px: u32,
}

#[inline]
fn is_valid_space_bbox(b: &SpaceBBox) -> bool {
    b.x0.is_finite()
        && b.y0.is_finite()
        && b.x1.is_finite()
        && b.y1.is_finite()
        && b.x1 > b.x0
        && b.y1 > b.y0
}

fn clamp_to_page(bbox: BBox, space: CoordinateSpace, page_width: f64, page_height: f64) -> BBox {
    match space {
        CoordinateSpace::PageNormalized => bbox.clamped(0.0, 0.0, 1.0, 1.0),
        _ => {
            if page_width > 0.0 && page_height > 0.0 {
                bbox.clamped(0.0, 0.0, page_width, page_height)
            } else {
                bbox.clamped(0.0, 0.0, f64::MAX, f64::MAX)
            }
        }
    }
}

fn apply_padding(
    bbox: BBox,
    padding: CropPadding,
    space: CoordinateSpace,
    page_width: f64,
    page_height: f64,
) -> BBox {
    let expanded = BBox::from_xyxy(
        bbox.x0 - padding.left.max(0.0),
        bbox.y0 - padding.top.max(0.0),
        bbox.x1 + padding.right.max(0.0),
        bbox.y1 + padding.bottom.max(0.0),
    );
    clamp_to_page(expanded, space, page_width, page_height)
}

fn union_same_space(acc: &mut Option<SpaceBBox>, candidate: SpaceBBox) {
    if !is_valid_space_bbox(&candidate) {
        return;
    }
    match acc {
        None => *acc = Some(candidate),
        Some(existing) => {
            if existing.space == candidate.space {
                let merged = existing.as_bbox().union(candidate.as_bbox());
                *existing = SpaceBBox::from_bbox(merged, existing.space);
            }
        }
    }
}

/// Compute the exact union crop bbox for a figure, expanding to include ALL owned
/// `figure_inner_text` blocks (both contained and side-adjacent) on the same page.
///
/// Applies `padding` and clamps strictly to page bounds. Returns `None` if no valid
/// geometry exists for the figure.
pub fn expand_figure_crop_bbox(
    figure: &ResolvedFigure,
    blocks: &[ResolvedBlock],
    padding: CropPadding,
    page_width: f64,
    page_height: f64,
) -> Option<SpaceBBox> {
    let mut union_box: Option<SpaceBBox> = None;

    if let Some(cb) = figure.crop_bbox {
        if is_valid_space_bbox(&cb) {
            union_box = Some(cb);
        }
    }

    let asset_ids: BTreeSet<&str> = figure.asset_block_ids.iter().map(String::as_str).collect();
    if union_box.is_none() && !asset_ids.is_empty() {
        for blk in blocks {
            if blk.page == figure.page && asset_ids.contains(blk.block_id.as_str()) {
                union_same_space(&mut union_box, blk.bbox);
            }
        }
    }

    let base = union_box?;
    let inner_ids: BTreeSet<&str> = figure
        .inner_text_block_ids
        .iter()
        .map(String::as_str)
        .collect();

    let mut expanded = base;
    for blk in blocks {
        if blk.page != figure.page {
            continue;
        }
        let owned_by_fig = blk.owner_id.as_deref() == Some(figure.figure_id.as_str());
        let is_inner_role = blk.role == BlockRole::FigureInnerText;
        let in_inner_list = inner_ids.contains(blk.block_id.as_str());
        let owned_family_is_fig = blk.owner_family.as_deref().unwrap_or("figure") == "figure";
        if (owned_by_fig && owned_family_is_fig && is_inner_role)
            || (in_inner_list && (owned_by_fig || blk.owner_id.is_none()))
            || (owned_by_fig && owned_family_is_fig && blk.role == BlockRole::FigureAsset)
        {
            let mut acc = Some(expanded);
            union_same_space(&mut acc, blk.bbox);
            if let Some(next) = acc {
                expanded = next;
            }
        }
    }

    let padded = apply_padding(
        expanded.as_bbox(),
        padding,
        expanded.space,
        page_width,
        page_height,
    );
    if padded.is_empty() {
        return None;
    }
    Some(SpaceBBox::from_bbox(padded, expanded.space))
}

/// Compute the union crop bbox for a table, including all owned table asset blocks on the page.
pub fn expand_table_crop_bbox(
    table: &ResolvedTable,
    blocks: &[ResolvedBlock],
    padding: CropPadding,
    page_width: f64,
    page_height: f64,
) -> Option<SpaceBBox> {
    let mut union_box: Option<SpaceBBox> = None;

    if let Some(cb) = table.crop_bbox {
        if is_valid_space_bbox(&cb) {
            union_box = Some(cb);
        }
    }

    let asset_ids: BTreeSet<&str> = table.asset_block_ids.iter().map(String::as_str).collect();
    if union_box.is_none() && !asset_ids.is_empty() {
        for blk in blocks {
            if blk.page == table.page && asset_ids.contains(blk.block_id.as_str()) {
                union_same_space(&mut union_box, blk.bbox);
            }
        }
    }

    let base = union_box?;
    let padded = apply_padding(base.as_bbox(), padding, base.space, page_width, page_height);
    if padded.is_empty() {
        return None;
    }
    Some(SpaceBBox::from_bbox(padded, base.space))
}

/// Convert a `SpaceBBox` into a clamped pixel rectangle within a `bitmap_w x bitmap_h` raster.
pub fn to_pixel_rect(
    bbox: SpaceBBox,
    bitmap_w: u32,
    bitmap_h: u32,
    page_width_pt: f64,
    page_height_pt: f64,
) -> Result<PixelRect, CropError> {
    if !is_valid_space_bbox(&bbox) || bitmap_w == 0 || bitmap_h == 0 {
        return Err(CropError::InvalidBBox);
    }

    let (fx0, fy0, fx1, fy1) = match bbox.space {
        CoordinateSpace::PageNormalized => (
            bbox.x0 * f64::from(bitmap_w),
            bbox.y0 * f64::from(bitmap_h),
            bbox.x1 * f64::from(bitmap_w),
            bbox.y1 * f64::from(bitmap_h),
        ),
        CoordinateSpace::Raster => (bbox.x0, bbox.y0, bbox.x1, bbox.y1),
        CoordinateSpace::PdfUser | CoordinateSpace::Provider => {
            if page_width_pt <= 0.0 || page_height_pt <= 0.0 {
                return Err(CropError::InvalidBBox);
            }
            let sx = f64::from(bitmap_w) / page_width_pt;
            let sy = f64::from(bitmap_h) / page_height_pt;
            (bbox.x0 * sx, bbox.y0 * sy, bbox.x1 * sx, bbox.y1 * sy)
        }
    };

    let x0 = fx0.floor().max(0.0).min(f64::from(bitmap_w)) as u32;
    let y0 = fy0.floor().max(0.0).min(f64::from(bitmap_h)) as u32;
    let x1 = fx1.ceil().max(0.0).min(f64::from(bitmap_w)) as u32;
    let y1 = fy1.ceil().max(0.0).min(f64::from(bitmap_h)) as u32;

    let rect = PixelRect { x0, y0, x1, y1 };
    if rect.is_empty() {
        return Err(CropError::InvalidBBox);
    }
    Ok(rect)
}

/// Zero-copy borrowed view of a cropped sub-rectangle inside a `RenderedBitmap`.
#[derive(Debug, Clone, Copy)]
pub struct CropView<'a> {
    bitmap: &'a RenderedBitmap,
    rect: PixelRect,
}

impl<'a> CropView<'a> {
    /// Validate bounds and construct a zero-copy crop view.
    pub fn new(bitmap: &'a RenderedBitmap, rect: PixelRect) -> Result<Self, CropError> {
        let min_stride = bitmap
            .width
            .checked_mul(3)
            .ok_or(CropError::InvalidBitmap {
                width: bitmap.width,
                height: bitmap.height,
                stride: bitmap.stride,
                len: bitmap.bytes.len(),
            })?;
        let required_len = (bitmap.stride as usize)
            .checked_mul(bitmap.height as usize)
            .ok_or(CropError::InvalidBitmap {
                width: bitmap.width,
                height: bitmap.height,
                stride: bitmap.stride,
                len: bitmap.bytes.len(),
            })?;
        if bitmap.stride < min_stride || bitmap.bytes.len() < required_len {
            return Err(CropError::InvalidBitmap {
                width: bitmap.width,
                height: bitmap.height,
                stride: bitmap.stride,
                len: bitmap.bytes.len(),
            });
        }
        if rect.is_empty() || rect.x1 > bitmap.width || rect.y1 > bitmap.height {
            return Err(CropError::InvalidBBox);
        }
        Ok(Self { bitmap, rect })
    }

    #[inline]
    pub fn width(&self) -> u32 {
        self.rect.width()
    }

    #[inline]
    pub fn height(&self) -> u32 {
        self.rect.height()
    }

    #[inline]
    pub fn rect(&self) -> PixelRect {
        self.rect
    }

    /// True when the backing bitmap stores RGB byte order (`FPDF_REVERSE_BYTE_ORDER`).
    #[inline]
    pub fn is_rgb(&self) -> bool {
        self.bitmap.reverse_byte_order
    }

    /// Borrow one raw scanline slice (`width * 3` bytes) directly from the backing bitmap.
    #[inline]
    pub fn raw_row(&self, local_y: u32) -> &'a [u8] {
        let abs_y = self.rect.y0 + local_y;
        let row_start = (abs_y as usize) * (self.bitmap.stride as usize);
        let col_start = (self.rect.x0 as usize) * 3;
        let col_len = (self.rect.width() as usize) * 3;
        &self.bitmap.bytes[row_start + col_start..row_start + col_start + col_len]
    }

    /// Materialize a tightly-packed RGB byte buffer (`width * height * 3`).
    pub fn to_rgb_bytes(&self) -> Vec<u8> {
        let w = self.width() as usize;
        let h = self.height() as usize;
        let mut out = Vec::with_capacity(w * h * 3);
        let rgb = self.is_rgb();
        for y in 0..self.height() {
            let src = self.raw_row(y);
            if rgb {
                out.extend_from_slice(src);
            } else {
                #[allow(clippy::chunks_exact_to_as_chunks)]
                for px in src.chunks_exact(3) {
                    out.push(px[2]);
                    out.push(px[1]);
                    out.push(px[0]);
                }
            }
        }
        out
    }
}

/// Bounded LRU page raster cache backed by `PdfiumDocumentHandle::render_page_bgr`.
///
/// Defaults to 2 cached pages to keep resident memory tightly bounded during export.
pub struct PageBitmapCache {
    capacity: usize,
    entries: VecDeque<(usize, u64, RenderedBitmap)>,
}

impl Default for PageBitmapCache {
    fn default() -> Self {
        Self::new(DEFAULT_BITMAP_CACHE_CAPACITY)
    }
}

impl PageBitmapCache {
    pub fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: VecDeque::with_capacity(capacity.max(1)),
        }
    }

    pub fn capacity(&self) -> usize {
        self.capacity
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Insert a pre-rendered bitmap into the LRU cache, evicting the oldest entry if full.
    pub fn insert(
        &mut self,
        page_index: usize,
        scale: f64,
        bitmap: RenderedBitmap,
    ) -> &RenderedBitmap {
        let key_scale = scale.to_bits();
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(p, s, _)| *p == page_index && *s == key_scale)
        {
            self.entries.remove(pos);
        }
        while self.entries.len() >= self.capacity {
            self.entries.pop_front();
        }
        self.entries.push_back((page_index, key_scale, bitmap));
        &self.entries.back().expect("just pushed").2
    }

    /// Look up a cached bitmap and promote it to most-recently-used position.
    pub fn get(&mut self, page_index: usize, scale: f64) -> Option<&RenderedBitmap> {
        let key_scale = scale.to_bits();
        let pos = self
            .entries
            .iter()
            .position(|(p, s, _)| *p == page_index && *s == key_scale)?;
        if pos + 1 != self.entries.len() {
            if let Some(entry) = self.entries.remove(pos) {
                self.entries.push_back(entry);
            }
        }
        Some(&self.entries.back().expect("non-empty").2)
    }

    /// Return a cached bitmap or render the page via PDFium (`reverse_byte_order = true`).
    pub fn get_or_render(
        &mut self,
        handle: &PdfiumDocumentHandle,
        page_index: usize,
        scale: f64,
    ) -> Result<&RenderedBitmap, CropError> {
        let key_scale = scale.to_bits();
        if let Some(pos) = self
            .entries
            .iter()
            .position(|(p, s, _)| *p == page_index && *s == key_scale)
        {
            if pos + 1 != self.entries.len() {
                if let Some(entry) = self.entries.remove(pos) {
                    self.entries.push_back(entry);
                }
            }
            return Ok(&self.entries.back().expect("non-empty").2);
        }
        let rendered = handle.render_page_bgr(page_index, scale, true)?;
        Ok(self.insert(page_index, scale, rendered))
    }
}

/// Pluggable image encoder operating directly on a zero-copy `CropView`.
pub trait ImageEncoder {
    /// Lowercase file extension without leading dot (e.g. `"png"`, `"ppm"`).
    fn extension(&self) -> &'static str;

    /// Encode the cropped region into image bytes.
    fn encode(&self, view: &CropView<'_>) -> Result<Vec<u8>, CropError>;
}

/// Compute IEEE 802.3 CRC32 (used in PNG chunk checksums).
pub fn crc32_ieee(bytes: &[u8]) -> u32 {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &b in bytes {
        crc ^= u32::from(b);
        for _ in 0..8 {
            if (crc & 1) != 0 {
                crc = (crc >> 1) ^ 0xEDB8_8320;
            } else {
                crc >>= 1;
            }
        }
    }
    !crc
}

fn write_png_chunk(out: &mut Vec<u8>, chunk_type: &[u8; 4], data: &[u8]) {
    let len = u32::try_from(data.len()).expect("PNG chunk exceeds u32::MAX");
    out.extend_from_slice(&len.to_be_bytes());
    let crc_start = out.len();
    out.extend_from_slice(chunk_type);
    out.extend_from_slice(data);
    let crc = crc32_ieee(&out[crc_start..]);
    out.extend_from_slice(&crc.to_be_bytes());
}

/// Pure-Rust lossless RGB PNG encoder powered by `flate2` zlib compression.
#[derive(Debug, Clone, Copy)]
pub struct PngEncoder {
    /// Zlib compression level (0..=9). Default is `Compression::fast()` (level 1).
    pub compression: Compression,
}

impl Default for PngEncoder {
    fn default() -> Self {
        Self {
            compression: Compression::fast(),
        }
    }
}

impl PngEncoder {
    pub const fn new(compression: Compression) -> Self {
        Self { compression }
    }
}

impl ImageEncoder for PngEncoder {
    fn extension(&self) -> &'static str {
        "png"
    }

    fn encode(&self, view: &CropView<'_>) -> Result<Vec<u8>, CropError> {
        let w = view.width();
        let h = view.height();
        let row_bytes = (w as usize) * 3;
        let is_rgb = view.is_rgb();

        let mut encoder = ZlibEncoder::new(
            Vec::with_capacity((row_bytes * h as usize) / 3),
            self.compression,
        );
        let mut scratch = if is_rgb {
            Vec::new()
        } else {
            Vec::with_capacity(row_bytes)
        };

        for y in 0..h {
            encoder
                .write_all(&[0_u8])
                .map_err(|e| CropError::Encode(e.to_string()))?;
            let src = view.raw_row(y);
            if is_rgb {
                encoder
                    .write_all(src)
                    .map_err(|e| CropError::Encode(e.to_string()))?;
            } else {
                scratch.clear();
                #[allow(clippy::chunks_exact_to_as_chunks)]
                for px in src.chunks_exact(3) {
                    scratch.push(px[2]);
                    scratch.push(px[1]);
                    scratch.push(px[0]);
                }
                encoder
                    .write_all(&scratch)
                    .map_err(|e| CropError::Encode(e.to_string()))?;
            }
        }
        let idat = encoder
            .finish()
            .map_err(|e| CropError::Encode(e.to_string()))?;

        let mut out = Vec::with_capacity(PNG_SIGNATURE.len() + 25 + 12 + idat.len() + 12);
        out.extend_from_slice(&PNG_SIGNATURE);

        let mut ihdr = [0_u8; 13];
        ihdr[0..4].copy_from_slice(&w.to_be_bytes());
        ihdr[4..8].copy_from_slice(&h.to_be_bytes());
        ihdr[8] = 8; // bit depth
        ihdr[9] = 2; // color type: truecolor RGB
        ihdr[10] = 0; // compression method: deflate
        ihdr[11] = 0; // filter method: adaptive
        ihdr[12] = 0; // interlace: none
        write_png_chunk(&mut out, b"IHDR", &ihdr);
        write_png_chunk(&mut out, b"IDAT", &idat);
        write_png_chunk(&mut out, b"IEND", &[]);
        Ok(out)
    }
}

/// Pure-Rust binary RGB PPM (`P6`) encoder for zero-overhead uncompressed debugging.
#[derive(Debug, Clone, Copy, Default)]
pub struct PpmEncoder;

impl ImageEncoder for PpmEncoder {
    fn extension(&self) -> &'static str {
        "ppm"
    }

    fn encode(&self, view: &CropView<'_>) -> Result<Vec<u8>, CropError> {
        let w = view.width();
        let h = view.height();
        let header = format!("P6\n{w} {h}\n255\n");
        let mut out = Vec::with_capacity(header.len() + (w as usize) * (h as usize) * 3);
        out.extend_from_slice(header.as_bytes());
        let is_rgb = view.is_rgb();
        for y in 0..h {
            let src = view.raw_row(y);
            if is_rgb {
                out.extend_from_slice(src);
            } else {
                #[allow(clippy::chunks_exact_to_as_chunks)]
                for px in src.chunks_exact(3) {
                    out.push(px[2]);
                    out.push(px[1]);
                    out.push(px[0]);
                }
            }
        }
        Ok(out)
    }
}

/// Atomically write raw bytes via sibling temporary file and `paperforge_ocr_core::replace_with_retry`.
pub fn write_bytes_atomic(path: &Path, bytes: &[u8]) -> Result<(), CropError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(|source| CropError::Io {
        path: parent.to_path_buf(),
        source,
    })?;
    let file_name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "asset".to_string());
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let tmp_path = parent.join(format!(".{file_name}.{}.{nanos}.tmp", std::process::id()));

    let write_res = (|| -> io::Result<()> {
        let mut f = fs::File::create(&tmp_path)?;
        f.write_all(bytes)?;
        f.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_res {
        let _ = fs::remove_file(&tmp_path);
        return Err(CropError::Io {
            path: tmp_path,
            source,
        });
    }

    if let Err(source) = replace_with_retry(&tmp_path, path, 10) {
        let _ = fs::remove_file(&tmp_path);
        return Err(CropError::Io {
            path: path.to_path_buf(),
            source,
        });
    }
    Ok(())
}

/// Crop a region from a `RenderedBitmap`, encode it with `encoder`, and atomically write to `dst`.
pub fn crop_and_write_asset<E: ImageEncoder>(
    bitmap: &RenderedBitmap,
    rect: PixelRect,
    dst: &Path,
    encoder: &E,
    object_id: &str,
    kind: &str,
    asset_relpath: &str,
) -> Result<CropMaterializationRecord, CropError> {
    let view = CropView::new(bitmap, rect)?;
    let encoded = encoder.encode(&view)?;
    write_bytes_atomic(dst, &encoded)?;
    Ok(CropMaterializationRecord {
        object_id: object_id.to_string(),
        kind: kind.to_string(),
        status: "materialized".to_string(),
        stage: "materialize".to_string(),
        reason: "success".to_string(),
        asset_path: asset_relpath.to_string(),
        width_px: view.width(),
        height_px: view.height(),
    })
}
