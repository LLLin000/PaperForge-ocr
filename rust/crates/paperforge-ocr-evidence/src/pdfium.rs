//! Dynamic PDFium FFI loader with process-global single-thread guard.
//!
//! Loads `pdfium.dll` / `libpdfium.so` / `libpdfium.dylib` at runtime via `libloading`
//! (ISC license, zero C++ toolchain, zero AGPL/PyMuPDF dependency).
//!
//! Search order:
//! 1. Explicit `lib_path` parameter
//! 2. `PAPERFORGE_PDFIUM_PATH` environment variable
//! 3. Sibling of the current executable
//! 4. System dynamic library name (`pdfium.dll` / `libpdfium.so` / `libpdfium.dylib`)
//!
//! All `FPDF_*` calls are serialized through a process-global `Mutex` because
//! PDFium maintains non-thread-safe global C state.

use std::collections::{BTreeMap, HashMap};
use std::env;
use std::ffi::{c_char, c_double, c_float, c_int, c_uint, c_void, CString};
use std::fs;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock};

use libloading::Library;
use paperforge_ocr_ir::{
    CoordinateSpace, DocumentBlueprint, DocumentEvidence, PageEvidence, PageVectorLayout,
    PdfCharSpan, PdfLineEvidence, PdfNativeHints, SpaceBBox, VectorRect, VectorRule,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// Default maximum recursion depth for Form XObject CTM walks (matches Python `pdfium.py`).
pub const DEFAULT_MAX_FORM_DEPTH: usize = 6;

const FPDF_PAGEOBJ_PATH: c_int = 2;
const FPDF_PAGEOBJ_IMAGE: c_int = 3;
const FPDF_PAGEOBJ_FORM: c_int = 5;

const FPDF_BITMAP_BGR: c_int = 2;
const FPDF_ANNOT: c_int = 1;
const FPDF_REVERSE_BYTE_ORDER: c_int = 16;

const CROP_ROUND_EPS: f64 = 1e-6;
const DEFAULT_CHAR_DIR: [f64; 2] = [1.0, -0.0];

type FpdfDoc = *mut c_void;
type FpdfPage = *mut c_void;
type FpdfTextPage = *mut c_void;
type FpdfPageObj = *mut c_void;
type FpdfFont = *mut c_void;
type FpdfBitmap = *mut c_void;

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
struct FsMatrix {
    a: c_float,
    b: c_float,
    c: c_float,
    d: c_float,
    e: c_float,
    f: c_float,
}

#[derive(Debug, Error)]
pub enum PdfiumError {
    #[error("PDFium dynamic library not found (searched: {searched:?})")]
    LibraryNotFound { searched: Vec<String> },
    #[error("Failed to load PDFium library at {path}: {reason}")]
    LibraryLoad { path: PathBuf, reason: String },
    #[error("Missing PDFium symbol `{symbol}`: {reason}")]
    MissingSymbol {
        symbol: &'static str,
        reason: String,
    },
    #[error("Failed to open PDF {path} (PDFium error code {code})")]
    OpenDocument { path: PathBuf, code: u32 },
    #[error("I/O error reading PDF {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("Page index {index} out of range [0, {count})")]
    PageOutOfRange { index: usize, count: usize },
    #[error("Failed to load PDF page {index}")]
    LoadPage { index: usize },
    #[error("Failed to load PDF textpage for page {index}")]
    LoadTextPage { index: usize },
    #[error("Failed to create PDFium bitmap ({width}x{height})")]
    BitmapCreate { width: i32, height: i32 },
    #[error("Document handle is closed")]
    Closed,
    #[error("PDFium global mutex was poisoned")]
    LockPoisoned,
}

/// Information about the resolved/loaded PDFium shared library.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PdfiumLibInfo {
    pub path: String,
    pub loaded: bool,
}

/// Options controlling L2 PDFium extraction.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ExtractOptions {
    /// Maximum recursion depth for Form XObject CTM traversal.
    pub max_form_depth: usize,
    /// Whether to collect vector rules/rects/table bands/figure frames.
    pub collect_vectors: bool,
    /// Whether to collect image placement bounding boxes.
    pub collect_images: bool,
}

impl Default for ExtractOptions {
    fn default() -> Self {
        Self {
            max_form_depth: DEFAULT_MAX_FORM_DEPTH,
            collect_vectors: true,
            collect_images: true,
        }
    }
}

/// Native PDF image placement discovered during recursive Form XObject walk.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageImageBox {
    pub source_obj_id: String,
    pub page: i32,
    pub raw_bbox: SpaceBBox,
    pub visible_bbox: SpaceBBox,
    pub ctm: [f64; 6],
    pub width_px: u32,
    pub height_px: u32,
    pub form_depth: usize,
    pub is_clipped: bool,
}

/// Full L2 extraction output for a single page (including raw coalesced page spans).
#[derive(Debug, Clone, PartialEq)]
pub struct PdfiumPageExtraction {
    pub evidence: PageEvidence,
    pub spans: Vec<PdfCharSpan>,
    pub images: Vec<PageImageBox>,
}

/// Intermediate vector drawing item before distillation into `PageVectorLayout`.
#[derive(Debug, Clone, PartialEq)]
pub struct RawVectorItem {
    pub rect: [f64; 4],
    pub stroke_width: f64,
    pub is_dashed: bool,
    pub is_filled: bool,
    pub is_stroked: bool,
    pub fill_color: Option<i64>,
    pub stroke_color: Option<i64>,
}

/// Rasterized page bitmap buffer returned by `render_page_bgr`.
///
/// When `reverse_byte_order` is `true` (default, matching Python `pdfium.py`),
/// `FPDF_REVERSE_BYTE_ORDER` swaps channel order from BGR to RGB in place.
#[derive(Debug, Clone)]
pub struct RenderedBitmap {
    pub width: u32,
    pub height: u32,
    pub stride: u32,
    pub bytes: Vec<u8>,
    pub reverse_byte_order: bool,
}

struct PdfiumApi {
    _library: Library,
    fpdf_init_library: unsafe extern "C" fn(),
    fpdf_load_document: unsafe extern "C" fn(*const c_char, *const c_char) -> FpdfDoc,
    fpdf_load_mem_document: unsafe extern "C" fn(*const c_void, c_int, *const c_char) -> FpdfDoc,
    fpdf_close_document: unsafe extern "C" fn(FpdfDoc),
    fpdf_get_last_error: unsafe extern "C" fn() -> u32,
    fpdf_get_page_count: unsafe extern "C" fn(FpdfDoc) -> c_int,
    fpdf_load_page: unsafe extern "C" fn(FpdfDoc, c_int) -> FpdfPage,
    fpdf_close_page: unsafe extern "C" fn(FpdfPage),
    fpdf_get_page_width_f: unsafe extern "C" fn(FpdfPage) -> c_float,
    fpdf_get_page_height_f: unsafe extern "C" fn(FpdfPage) -> c_float,
    fpdf_page_get_rotation: unsafe extern "C" fn(FpdfPage) -> c_int,
    fpdf_page_get_crop_box: unsafe extern "C" fn(
        FpdfPage,
        *mut c_float,
        *mut c_float,
        *mut c_float,
        *mut c_float,
    ) -> c_int,
    fpdf_page_get_media_box: unsafe extern "C" fn(
        FpdfPage,
        *mut c_float,
        *mut c_float,
        *mut c_float,
        *mut c_float,
    ) -> c_int,
    fpdf_text_load_page: unsafe extern "C" fn(FpdfPage) -> FpdfTextPage,
    fpdf_text_close_page: unsafe extern "C" fn(FpdfTextPage),
    fpdf_text_count_chars: unsafe extern "C" fn(FpdfTextPage) -> c_int,
    fpdf_text_get_unicode: unsafe extern "C" fn(FpdfTextPage, c_int) -> c_uint,
    fpdf_text_get_char_box: unsafe extern "C" fn(
        FpdfTextPage,
        c_int,
        *mut c_double,
        *mut c_double,
        *mut c_double,
        *mut c_double,
    ) -> c_int,
    fpdf_text_get_font_size: unsafe extern "C" fn(FpdfTextPage, c_int) -> c_double,
    fpdf_text_get_matrix: unsafe extern "C" fn(FpdfTextPage, c_int, *mut FsMatrix) -> c_int,
    fpdf_text_get_text_object: unsafe extern "C" fn(FpdfTextPage, c_int) -> FpdfPageObj,
    fpdf_text_obj_get_font: unsafe extern "C" fn(FpdfPageObj) -> FpdfFont,
    fpdf_font_get_base_font_name: unsafe extern "C" fn(FpdfFont, *mut c_char, usize) -> usize,
    fpdf_font_get_flags: unsafe extern "C" fn(FpdfFont) -> c_int,
    fpdf_font_get_weight: unsafe extern "C" fn(FpdfFont) -> c_int,
    fpdf_font_get_italic_angle: unsafe extern "C" fn(FpdfFont, *mut c_int) -> c_int,
    fpdf_page_count_objects: unsafe extern "C" fn(FpdfPage) -> c_int,
    fpdf_page_get_object: unsafe extern "C" fn(FpdfPage, c_int) -> FpdfPageObj,
    fpdf_page_obj_get_type: unsafe extern "C" fn(FpdfPageObj) -> c_int,
    fpdf_page_obj_get_matrix: unsafe extern "C" fn(FpdfPageObj, *mut FsMatrix) -> c_int,
    fpdf_page_obj_get_bounds: unsafe extern "C" fn(
        FpdfPageObj,
        *mut c_float,
        *mut c_float,
        *mut c_float,
        *mut c_float,
    ) -> c_int,
    fpdf_form_obj_count_objects: unsafe extern "C" fn(FpdfPageObj) -> c_int,
    fpdf_form_obj_get_object: unsafe extern "C" fn(FpdfPageObj, c_uint) -> FpdfPageObj,
    fpdf_path_get_draw_mode: unsafe extern "C" fn(FpdfPageObj, *mut c_int, *mut c_int) -> c_int,
    fpdf_page_obj_get_stroke_width: unsafe extern "C" fn(FpdfPageObj, *mut c_float) -> c_int,
    fpdf_page_obj_get_fill_color: unsafe extern "C" fn(
        FpdfPageObj,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
    ) -> c_int,
    fpdf_page_obj_get_stroke_color: unsafe extern "C" fn(
        FpdfPageObj,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
        *mut c_uint,
    ) -> c_int,
    fpdf_page_obj_get_dash_count: unsafe extern "C" fn(FpdfPageObj) -> c_int,
    fpdf_image_obj_get_pixel_size:
        Option<unsafe extern "C" fn(FpdfPageObj, *mut c_uint, *mut c_uint) -> c_int>,
    fpdf_bitmap_create_ex:
        unsafe extern "C" fn(c_int, c_int, c_int, *mut c_void, c_int) -> FpdfBitmap,
    fpdf_bitmap_fill_rect:
        unsafe extern "C" fn(FpdfBitmap, c_int, c_int, c_int, c_int, u32) -> c_int,
    fpdf_bitmap_destroy: unsafe extern "C" fn(FpdfBitmap),
    fpdf_render_page_bitmap:
        unsafe extern "C" fn(FpdfBitmap, FpdfPage, c_int, c_int, c_int, c_int, c_int, c_int),
}

// SAFETY: Every access to `PdfiumApi` function pointers is serialized behind the
// process-global `PDFIUM_GLOBAL` mutex.
unsafe impl Send for PdfiumApi {}
unsafe impl Sync for PdfiumApi {}

macro_rules! load_sym {
    ($lib:expr, $name:expr, $ty:ty) => {{
        // SAFETY: Caller guarantees the C ABI signature `$ty` matches PDFium's public header.
        let sym: libloading::Symbol<$ty> =
            unsafe { $lib.get($name.as_bytes()) }.map_err(|e| PdfiumError::MissingSymbol {
                symbol: $name,
                reason: e.to_string(),
            })?;
        *sym
    }};
}

impl PdfiumApi {
    fn load(path: &Path) -> Result<Self, PdfiumError> {
        // SAFETY: Loading a dynamic library executes its loader init routines; PDFium is a
        // trusted C library located through explicit path / env / exe sibling / system name.
        let lib = unsafe { Library::new(path) }.map_err(|e| PdfiumError::LibraryLoad {
            path: path.to_path_buf(),
            reason: e.to_string(),
        })?;

        let fpdf_init_library = load_sym!(lib, "FPDF_InitLibrary\0", unsafe extern "C" fn());
        let fpdf_load_document = load_sym!(
            lib,
            "FPDF_LoadDocument\0",
            unsafe extern "C" fn(*const c_char, *const c_char) -> FpdfDoc
        );
        let fpdf_load_mem_document = load_sym!(
            lib,
            "FPDF_LoadMemDocument\0",
            unsafe extern "C" fn(*const c_void, c_int, *const c_char) -> FpdfDoc
        );
        let fpdf_close_document =
            load_sym!(lib, "FPDF_CloseDocument\0", unsafe extern "C" fn(FpdfDoc));
        let fpdf_get_last_error =
            load_sym!(lib, "FPDF_GetLastError\0", unsafe extern "C" fn() -> u32);
        let fpdf_get_page_count = load_sym!(
            lib,
            "FPDF_GetPageCount\0",
            unsafe extern "C" fn(FpdfDoc) -> c_int
        );
        let fpdf_load_page = load_sym!(
            lib,
            "FPDF_LoadPage\0",
            unsafe extern "C" fn(FpdfDoc, c_int) -> FpdfPage
        );
        let fpdf_close_page = load_sym!(lib, "FPDF_ClosePage\0", unsafe extern "C" fn(FpdfPage));
        let fpdf_get_page_width_f = load_sym!(
            lib,
            "FPDF_GetPageWidthF\0",
            unsafe extern "C" fn(FpdfPage) -> c_float
        );
        let fpdf_get_page_height_f = load_sym!(
            lib,
            "FPDF_GetPageHeightF\0",
            unsafe extern "C" fn(FpdfPage) -> c_float
        );
        let fpdf_page_get_rotation = load_sym!(
            lib,
            "FPDFPage_GetRotation\0",
            unsafe extern "C" fn(FpdfPage) -> c_int
        );
        let fpdf_page_get_crop_box = load_sym!(
            lib,
            "FPDFPage_GetCropBox\0",
            unsafe extern "C" fn(
                FpdfPage,
                *mut c_float,
                *mut c_float,
                *mut c_float,
                *mut c_float,
            ) -> c_int
        );
        let fpdf_page_get_media_box = load_sym!(
            lib,
            "FPDFPage_GetMediaBox\0",
            unsafe extern "C" fn(
                FpdfPage,
                *mut c_float,
                *mut c_float,
                *mut c_float,
                *mut c_float,
            ) -> c_int
        );
        let fpdf_text_load_page = load_sym!(
            lib,
            "FPDFText_LoadPage\0",
            unsafe extern "C" fn(FpdfPage) -> FpdfTextPage
        );
        let fpdf_text_close_page = load_sym!(
            lib,
            "FPDFText_ClosePage\0",
            unsafe extern "C" fn(FpdfTextPage)
        );
        let fpdf_text_count_chars = load_sym!(
            lib,
            "FPDFText_CountChars\0",
            unsafe extern "C" fn(FpdfTextPage) -> c_int
        );
        let fpdf_text_get_unicode = load_sym!(
            lib,
            "FPDFText_GetUnicode\0",
            unsafe extern "C" fn(FpdfTextPage, c_int) -> c_uint
        );
        let fpdf_text_get_char_box = load_sym!(
            lib,
            "FPDFText_GetCharBox\0",
            unsafe extern "C" fn(
                FpdfTextPage,
                c_int,
                *mut c_double,
                *mut c_double,
                *mut c_double,
                *mut c_double,
            ) -> c_int
        );
        let fpdf_text_get_font_size = load_sym!(
            lib,
            "FPDFText_GetFontSize\0",
            unsafe extern "C" fn(FpdfTextPage, c_int) -> c_double
        );
        let fpdf_text_get_matrix = load_sym!(
            lib,
            "FPDFText_GetMatrix\0",
            unsafe extern "C" fn(FpdfTextPage, c_int, *mut FsMatrix) -> c_int
        );
        let fpdf_text_get_text_object = load_sym!(
            lib,
            "FPDFText_GetTextObject\0",
            unsafe extern "C" fn(FpdfTextPage, c_int) -> FpdfPageObj
        );
        let fpdf_text_obj_get_font = load_sym!(
            lib,
            "FPDFTextObj_GetFont\0",
            unsafe extern "C" fn(FpdfPageObj) -> FpdfFont
        );
        let fpdf_font_get_base_font_name = load_sym!(
            lib,
            "FPDFFont_GetBaseFontName\0",
            unsafe extern "C" fn(FpdfFont, *mut c_char, usize) -> usize
        );
        let fpdf_font_get_flags = load_sym!(
            lib,
            "FPDFFont_GetFlags\0",
            unsafe extern "C" fn(FpdfFont) -> c_int
        );
        let fpdf_font_get_weight = load_sym!(
            lib,
            "FPDFFont_GetWeight\0",
            unsafe extern "C" fn(FpdfFont) -> c_int
        );
        let fpdf_font_get_italic_angle = load_sym!(
            lib,
            "FPDFFont_GetItalicAngle\0",
            unsafe extern "C" fn(FpdfFont, *mut c_int) -> c_int
        );
        let fpdf_page_count_objects = load_sym!(
            lib,
            "FPDFPage_CountObjects\0",
            unsafe extern "C" fn(FpdfPage) -> c_int
        );
        let fpdf_page_get_object = load_sym!(
            lib,
            "FPDFPage_GetObject\0",
            unsafe extern "C" fn(FpdfPage, c_int) -> FpdfPageObj
        );
        let fpdf_page_obj_get_type = load_sym!(
            lib,
            "FPDFPageObj_GetType\0",
            unsafe extern "C" fn(FpdfPageObj) -> c_int
        );
        let fpdf_page_obj_get_matrix = load_sym!(
            lib,
            "FPDFPageObj_GetMatrix\0",
            unsafe extern "C" fn(FpdfPageObj, *mut FsMatrix) -> c_int
        );
        let fpdf_page_obj_get_bounds = load_sym!(
            lib,
            "FPDFPageObj_GetBounds\0",
            unsafe extern "C" fn(
                FpdfPageObj,
                *mut c_float,
                *mut c_float,
                *mut c_float,
                *mut c_float,
            ) -> c_int
        );
        let fpdf_form_obj_count_objects = load_sym!(
            lib,
            "FPDFFormObj_CountObjects\0",
            unsafe extern "C" fn(FpdfPageObj) -> c_int
        );
        let fpdf_form_obj_get_object = load_sym!(
            lib,
            "FPDFFormObj_GetObject\0",
            unsafe extern "C" fn(FpdfPageObj, c_uint) -> FpdfPageObj
        );
        let fpdf_path_get_draw_mode = load_sym!(
            lib,
            "FPDFPath_GetDrawMode\0",
            unsafe extern "C" fn(FpdfPageObj, *mut c_int, *mut c_int) -> c_int
        );
        let fpdf_page_obj_get_stroke_width = load_sym!(
            lib,
            "FPDFPageObj_GetStrokeWidth\0",
            unsafe extern "C" fn(FpdfPageObj, *mut c_float) -> c_int
        );
        let fpdf_page_obj_get_fill_color = load_sym!(
            lib,
            "FPDFPageObj_GetFillColor\0",
            unsafe extern "C" fn(
                FpdfPageObj,
                *mut c_uint,
                *mut c_uint,
                *mut c_uint,
                *mut c_uint,
            ) -> c_int
        );
        let fpdf_page_obj_get_stroke_color = load_sym!(
            lib,
            "FPDFPageObj_GetStrokeColor\0",
            unsafe extern "C" fn(
                FpdfPageObj,
                *mut c_uint,
                *mut c_uint,
                *mut c_uint,
                *mut c_uint,
            ) -> c_int
        );
        let fpdf_page_obj_get_dash_count = load_sym!(
            lib,
            "FPDFPageObj_GetDashCount\0",
            unsafe extern "C" fn(FpdfPageObj) -> c_int
        );
        // SAFETY: Optional symbol; missing returns None cleanly.
        let fpdf_image_obj_get_pixel_size = unsafe {
            lib.get::<unsafe extern "C" fn(FpdfPageObj, *mut c_uint, *mut c_uint) -> c_int>(
                b"FPDFImageObj_GetImagePixelSize\0",
            )
            .ok()
            .map(|s| *s)
        };
        let fpdf_bitmap_create_ex = load_sym!(
            lib,
            "FPDFBitmap_CreateEx\0",
            unsafe extern "C" fn(c_int, c_int, c_int, *mut c_void, c_int) -> FpdfBitmap
        );
        let fpdf_bitmap_fill_rect = load_sym!(
            lib,
            "FPDFBitmap_FillRect\0",
            unsafe extern "C" fn(FpdfBitmap, c_int, c_int, c_int, c_int, u32) -> c_int
        );
        let fpdf_bitmap_destroy = load_sym!(
            lib,
            "FPDFBitmap_Destroy\0",
            unsafe extern "C" fn(FpdfBitmap)
        );
        let fpdf_render_page_bitmap = load_sym!(
            lib,
            "FPDF_RenderPageBitmap\0",
            unsafe extern "C" fn(FpdfBitmap, FpdfPage, c_int, c_int, c_int, c_int, c_int, c_int)
        );

        Ok(Self {
            _library: lib,
            fpdf_init_library,
            fpdf_load_document,
            fpdf_load_mem_document,
            fpdf_close_document,
            fpdf_get_last_error,
            fpdf_get_page_count,
            fpdf_load_page,
            fpdf_close_page,
            fpdf_get_page_width_f,
            fpdf_get_page_height_f,
            fpdf_page_get_rotation,
            fpdf_page_get_crop_box,
            fpdf_page_get_media_box,
            fpdf_text_load_page,
            fpdf_text_close_page,
            fpdf_text_count_chars,
            fpdf_text_get_unicode,
            fpdf_text_get_char_box,
            fpdf_text_get_font_size,
            fpdf_text_get_matrix,
            fpdf_text_get_text_object,
            fpdf_text_obj_get_font,
            fpdf_font_get_base_font_name,
            fpdf_font_get_flags,
            fpdf_font_get_weight,
            fpdf_font_get_italic_angle,
            fpdf_page_count_objects,
            fpdf_page_get_object,
            fpdf_page_obj_get_type,
            fpdf_page_obj_get_matrix,
            fpdf_page_obj_get_bounds,
            fpdf_form_obj_count_objects,
            fpdf_form_obj_get_object,
            fpdf_path_get_draw_mode,
            fpdf_page_obj_get_stroke_width,
            fpdf_page_obj_get_fill_color,
            fpdf_page_obj_get_stroke_color,
            fpdf_page_obj_get_dash_count,
            fpdf_image_obj_get_pixel_size,
            fpdf_bitmap_create_ex,
            fpdf_bitmap_fill_rect,
            fpdf_bitmap_destroy,
            fpdf_render_page_bitmap,
        })
    }
}

struct PdfiumGlobalState {
    loaded: Option<(PathBuf, Arc<PdfiumApi>)>,
}

static PDFIUM_GLOBAL: OnceLock<Mutex<PdfiumGlobalState>> = OnceLock::new();

fn global_mutex() -> &'static Mutex<PdfiumGlobalState> {
    PDFIUM_GLOBAL.get_or_init(|| Mutex::new(PdfiumGlobalState { loaded: None }))
}

#[cfg(target_os = "windows")]
fn system_pdfium_name() -> &'static str {
    "pdfium.dll"
}

#[cfg(target_os = "macos")]
fn system_pdfium_name() -> &'static str {
    "libpdfium.dylib"
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn system_pdfium_name() -> &'static str {
    "libpdfium.so"
}

fn candidate_library_paths(explicit_lib_path: Option<&Path>) -> Vec<PathBuf> {
    let mut cands = Vec::new();
    if let Some(p) = explicit_lib_path {
        cands.push(p.to_path_buf());
    }
    if let Ok(env_path) = env::var("PAPERFORGE_PDFIUM_PATH") {
        let trimmed = env_path.trim();
        if !trimmed.is_empty() {
            cands.push(PathBuf::from(trimmed));
        }
    }
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            cands.push(dir.join(system_pdfium_name()));
        }
    }
    cands.push(PathBuf::from(system_pdfium_name()));
    cands
}

/// Resolve the PDFium shared library path without loading it into memory.
///
/// Order: explicit `lib_path` -> `PAPERFORGE_PDFIUM_PATH` -> sibling of executable
/// -> system library name (returned only if file exists; probe attempts loader search).
pub fn resolve_pdfium_library_path(explicit_lib_path: Option<&Path>) -> Option<PathBuf> {
    let cands = candidate_library_paths(explicit_lib_path);
    for (idx, cand) in cands.iter().enumerate() {
        let is_system_bare = idx + 1 == cands.len() && cand.components().count() == 1;
        if is_system_bare {
            if cand.is_file() {
                return Some(cand.clone());
            }
            continue;
        }
        if cand.is_file() {
            return Some(cand.clone());
        }
    }
    None
}

fn ensure_loaded_locked(
    state: &mut PdfiumGlobalState,
    explicit_lib_path: Option<&Path>,
) -> Result<(PathBuf, Arc<PdfiumApi>), PdfiumError> {
    if let Some((ref path, ref api)) = state.loaded {
        return Ok((path.clone(), Arc::clone(api)));
    }

    let cands = candidate_library_paths(explicit_lib_path);
    let mut searched = Vec::with_capacity(cands.len());
    let mut last_load_err: Option<PdfiumError> = None;

    for (idx, cand) in cands.iter().enumerate() {
        let is_system_bare = idx + 1 == cands.len() && cand.components().count() == 1;
        searched.push(cand.display().to_string());
        if !is_system_bare && !cand.is_file() {
            continue;
        }
        match PdfiumApi::load(cand) {
            Ok(api) => {
                // SAFETY: Protected by process-global `PDFIUM_GLOBAL` mutex and called once per load.
                unsafe {
                    (api.fpdf_init_library)();
                }
                let arc = Arc::new(api);
                state.loaded = Some((cand.clone(), Arc::clone(&arc)));
                return Ok((cand.clone(), arc));
            }
            Err(err) => {
                last_load_err = Some(err);
            }
        }
    }

    Err(last_load_err.unwrap_or(PdfiumError::LibraryNotFound { searched }))
}

/// Probe whether PDFium is available and loadable via the standard search order.
pub fn probe_pdfium_library(explicit_lib_path: Option<&Path>) -> Option<PdfiumLibInfo> {
    let mut guard = global_mutex().lock().ok()?;
    if let Some((ref path, _)) = guard.loaded {
        return Some(PdfiumLibInfo {
            path: path.display().to_string(),
            loaded: true,
        });
    }
    match ensure_loaded_locked(&mut guard, explicit_lib_path) {
        Ok((path, _)) => Some(PdfiumLibInfo {
            path: path.display().to_string(),
            loaded: true,
        }),
        Err(_) => None,
    }
}

/// Strip a 6-character uppercase PDF subset prefix such as `ABCDEF+CharisSIL`.
pub fn strip_font_subset_prefix(font_name: &str) -> String {
    if let Some((prefix, rest)) = font_name.split_once('+') {
        if prefix.len() == 6 && prefix.bytes().all(|b| b.is_ascii_uppercase()) {
            return rest.to_string();
        }
    }
    font_name.to_string()
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[inline]
fn py_round_i64(v: f64) -> i64 {
    v.round_ties_even() as i64
}

#[inline]
fn compose_ctm(parent: [f64; 6], child: [f64; 6]) -> [f64; 6] {
    let [pa, pb, pc, pd, pe, pf] = parent;
    let [ca, cb, cc, cd, ce, cf] = child;
    [
        pa * ca + pc * cb,
        pb * ca + pd * cb,
        pa * cc + pc * cd,
        pb * cc + pd * cd,
        pa * ce + pc * cf + pe,
        pb * ce + pd * cf + pf,
    ]
}

type RuleKey = (i64, i64, i64);
type RuleEntry = (f64, f64, f64, f64, bool);

/// Extracted document evidence along with per-page spans and image placements.
pub type DocumentExtraction = (
    DocumentEvidence,
    Vec<Vec<PdfCharSpan>>,
    Vec<Vec<PageImageBox>>,
);

#[inline]
#[allow(clippy::too_many_arguments)]
fn transform_bounds_to_top_left(
    l_val: f64,
    b_val: f64,
    r_val: f64,
    t_val: f64,
    ctm: [f64; 6],
    crop_x0: f64,
    crop_y0: f64,
    unrot_w: f64,
    unrot_h: f64,
    rotation: i32,
) -> [f64; 4] {
    let [a, b, c, d, e, f] = ctm;
    let (x0, x1, y0_top, y1_top) =
        if a == 1.0 && b == 0.0 && c == 0.0 && d == 1.0 && e == 0.0 && f == 0.0 {
            let (lx, rx) = if l_val <= r_val {
                (l_val, r_val)
            } else {
                (r_val, l_val)
            };
            let (by, ty) = if b_val <= t_val {
                (b_val, t_val)
            } else {
                (t_val, b_val)
            };
            (
                lx - crop_x0,
                rx - crop_x0,
                unrot_h - (ty - crop_y0),
                unrot_h - (by - crop_y0),
            )
        } else {
            let ux_lb = a * l_val + c * b_val + e - crop_x0;
            let uy_lb = b * l_val + d * b_val + f - crop_y0;
            let ux_rb = a * r_val + c * b_val + e - crop_x0;
            let uy_rb = b * r_val + d * b_val + f - crop_y0;
            let ux_rt = a * r_val + c * t_val + e - crop_x0;
            let uy_rt = b * r_val + d * t_val + f - crop_y0;
            let ux_lt = a * l_val + c * t_val + e - crop_x0;
            let uy_lt = b * l_val + d * t_val + f - crop_y0;
            let x0 = ux_lb.min(ux_rb).min(ux_rt).min(ux_lt);
            let x1 = ux_lb.max(ux_rb).max(ux_rt).max(ux_lt);
            let y0_bot = uy_lb.min(uy_rb).min(uy_rt).min(uy_lt);
            let y1_bot = uy_lb.max(uy_rb).max(uy_rt).max(uy_lt);
            (x0, x1, unrot_h - y1_bot, unrot_h - y0_bot)
        };

    match rotation.rem_euclid(360) {
        0 => [x0, y0_top, x1, y1_top],
        90 => [unrot_h - y1_top, x0, unrot_h - y0_top, x1],
        180 => [
            unrot_w - x1,
            unrot_h - y1_top,
            unrot_w - x0,
            unrot_h - y0_top,
        ],
        _ => [y0_top, unrot_w - x1, y1_top, unrot_w - x0],
    }
}

#[derive(Debug, Clone)]
struct FontMeta {
    font: String,
    flags: i32,
    is_bold: bool,
    is_italic: bool,
    color: i64,
}

#[derive(Debug, Clone)]
struct RawCharItem {
    ch: char,
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    fs: f64,
    meta: FontMeta,
    meta_ptr: usize,
    direction: [f64; 2],
}

#[inline]
fn make_pdf_bbox(x0: f64, y0: f64, x1: f64, y1: f64) -> SpaceBBox {
    SpaceBBox {
        x0,
        y0,
        x1,
        y1,
        space: CoordinateSpace::PdfUser,
    }
}

#[inline]
fn make_norm_bbox(x0: f64, y0: f64, x1: f64, y1: f64) -> SpaceBBox {
    SpaceBBox {
        x0,
        y0,
        x1,
        y1,
        space: CoordinateSpace::PageNormalized,
    }
}

fn spans_from_raw_chars(chars: &[RawCharItem]) -> Vec<PdfCharSpan> {
    if chars.is_empty() {
        return Vec::new();
    }

    let mut merged: Vec<PdfCharSpan> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_meta: Option<&FontMeta> = None;
    let mut cur_meta_ptr: usize = 0;
    let mut cur_fs = 0.0_f64;
    let mut cur_dir = DEFAULT_CHAR_DIR;
    let (mut cur_x0, mut cur_y0, mut cur_x1, mut cur_y1) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);

    let flush = |merged: &mut Vec<PdfCharSpan>,
                 cur_text: &mut String,
                 cur_meta: &mut Option<&FontMeta>,
                 cur_fs: f64,
                 cur_dir: [f64; 2],
                 cur_x0: f64,
                 cur_y0: f64,
                 cur_x1: f64,
                 cur_y1: f64| {
        if let Some(meta) = cur_meta.take() {
            if cur_text.chars().any(|c| !c.is_whitespace()) {
                merged.push(PdfCharSpan {
                    text: std::mem::take(cur_text),
                    size: cur_fs,
                    font: meta.font.clone(),
                    flags: meta.flags,
                    color: meta.color,
                    bbox: Some(make_pdf_bbox(cur_x0, cur_y0, cur_x1, cur_y1)),
                    direction: Some(cur_dir),
                    wmode: 0,
                    is_bold: meta.is_bold,
                    is_italic: meta.is_italic,
                });
            } else {
                cur_text.clear();
            }
        }
    };

    for item in chars {
        if item.ch.is_whitespace() {
            if cur_meta.is_some() {
                let is_synthetic_space = item.x1 <= item.x0 && item.y1 <= item.y0;
                let tol_y = (cur_fs * 0.6).max(4.0);
                let same_line = (item.y1 - cur_y1).abs() <= tol_y
                    || (item.y0 - cur_y0).abs() <= tol_y
                    || (item.y0 <= cur_y1 + 1.0 && item.y1 >= cur_y0 - 1.0);
                let max_gap = (cur_fs * 1.5).max(6.0);
                let close_x = (item.x0 - cur_x1) <= max_gap && item.x0 >= cur_x0 - 2.0;
                if is_synthetic_space || (same_line && close_x) {
                    cur_text.push(item.ch);
                    if item.x1 > cur_x1 {
                        cur_x1 = item.x1;
                    }
                    continue;
                }
                flush(
                    &mut merged,
                    &mut cur_text,
                    &mut cur_meta,
                    cur_fs,
                    cur_dir,
                    cur_x0,
                    cur_y0,
                    cur_x1,
                    cur_y1,
                );
            }
            continue;
        }

        let Some(prev_meta) = cur_meta else {
            cur_text.clear();
            cur_text.push(item.ch);
            cur_meta = Some(&item.meta);
            cur_meta_ptr = item.meta_ptr;
            cur_fs = item.fs;
            cur_dir = item.direction;
            cur_x0 = item.x0;
            cur_y0 = item.y0;
            cur_x1 = item.x1;
            cur_y1 = item.y1;
            continue;
        };

        let same_font = (cur_meta_ptr != 0 && cur_meta_ptr == item.meta_ptr)
            || (prev_meta.font == item.meta.font
                && prev_meta.flags == item.meta.flags
                && prev_meta.color == item.meta.color);
        let same_style = same_font && (cur_fs - item.fs).abs() <= 0.05;
        let tol_y = (cur_fs * 0.5).max(3.0);
        let same_line = (item.y1 - cur_y1).abs() <= tol_y
            || (item.y0 - cur_y0).abs() <= tol_y
            || (item.y0 <= cur_y1 + 1.0 && item.y1 >= cur_y0 - 1.0);
        let max_gap = (cur_fs * 1.2).max(4.0);
        let close_x = (item.x0 - cur_x1) <= max_gap && item.x0 >= cur_x0 - 2.0;

        if same_style && same_line && close_x {
            cur_text.push(item.ch);
            if item.x0 < cur_x0 {
                cur_x0 = item.x0;
            }
            if item.y0 < cur_y0 {
                cur_y0 = item.y0;
            }
            if item.x1 > cur_x1 {
                cur_x1 = item.x1;
            }
            if item.y1 > cur_y1 {
                cur_y1 = item.y1;
            }
        } else {
            flush(
                &mut merged,
                &mut cur_text,
                &mut cur_meta,
                cur_fs,
                cur_dir,
                cur_x0,
                cur_y0,
                cur_x1,
                cur_y1,
            );
            cur_text.push(item.ch);
            cur_meta = Some(&item.meta);
            cur_meta_ptr = item.meta_ptr;
            cur_fs = item.fs;
            cur_dir = item.direction;
            cur_x0 = item.x0;
            cur_y0 = item.y0;
            cur_x1 = item.x1;
            cur_y1 = item.y1;
        }
    }

    flush(
        &mut merged,
        &mut cur_text,
        &mut cur_meta,
        cur_fs,
        cur_dir,
        cur_x0,
        cur_y0,
        cur_x1,
        cur_y1,
    );
    merged
}

fn lines_from_raw_chars(
    chars: &[RawCharItem],
    page_index: usize,
    disp_w: f64,
    disp_h: f64,
) -> Vec<PdfLineEvidence> {
    if chars.is_empty() {
        return Vec::new();
    }
    let pw = disp_w.max(1.0);
    let ph = disp_h.max(1.0);
    let col_thresh = (pw * 0.08).max(40.0);

    let mut line_groups: Vec<Vec<&RawCharItem>> = Vec::new();
    for item in chars {
        if line_groups.is_empty() {
            if item.ch.is_whitespace() {
                continue;
            }
            line_groups.push(vec![item]);
            continue;
        }
        let prev_group = line_groups.last_mut().expect("non-empty");
        let prev = prev_group.last().expect("non-empty");
        let py_mid = 0.5 * (prev.y0 + prev.y1);
        let cy_mid = 0.5 * (item.y0 + item.y1);
        let tol_y = (prev.fs * 0.5).max(3.0);
        let col_jump = (item.x0 - prev.x1).abs() > col_thresh && item.x0 < prev.x0;
        if (cy_mid - py_mid).abs() <= tol_y && !col_jump {
            prev_group.push(item);
        } else {
            line_groups.push(vec![item]);
        }
    }

    let pg1 = (page_index + 1) as i32;
    let mut lines = Vec::with_capacity(line_groups.len());
    for grp in line_groups {
        let first = grp[0];
        let mut text = String::with_capacity(grp.len());
        let (mut gx0, mut gy0, mut gx1, mut gy1) = (first.x0, first.y0, first.x1, first.y1);
        for t in &grp {
            text.push(t.ch);
            if t.x0 < gx0 {
                gx0 = t.x0;
            }
            if t.y0 < gy0 {
                gy0 = t.y0;
            }
            if t.x1 > gx1 {
                gx1 = t.x1;
            }
            if t.y1 > gy1 {
                gy1 = t.y1;
            }
        }
        let trimmed = text.trim();
        if trimmed.is_empty() || gx1 <= gx0 || gy1 <= gy0 {
            continue;
        }
        let pdf_box = make_pdf_bbox(gx0, gy0, gx1, gy1);
        let norm_box = make_norm_bbox(
            (gx0 / pw).clamp(0.0, 1.0),
            (gy0 / ph).clamp(0.0, 1.0),
            (gx1 / pw).clamp(0.0, 1.0),
            (gy1 / ph).clamp(0.0, 1.0),
        );
        lines.push(PdfLineEvidence {
            page: pg1,
            text: trimmed.to_string(),
            bbox: norm_box,
            source_bbox_pdf: Some(pdf_box),
            direction: first.direction,
            source: "pdf_span_line".to_string(),
        });
    }
    lines
}

/// Distill raw vector path primitives into normalized IR `PageVectorLayout`.
///
/// Matches `paperforge_ocr.pdf.backend.distill_page_vector_layout`.
pub fn distill_page_vector_layout(
    page: i32,
    raw_items: &[RawVectorItem],
    page_w: f64,
    page_h: f64,
) -> PageVectorLayout {
    let pw = page_w.max(1.0);
    let ph = page_h.max(1.0);

    let mut raw_h: Vec<(f64, f64, f64, f64, bool)> = Vec::new();
    let mut raw_v: Vec<(f64, f64, f64, f64, bool)> = Vec::new();
    let mut raw_rects: Vec<VectorRect> = Vec::new();

    for d in raw_items {
        let [rx0, ry0, rx1, ry1] = d.rect;
        let x0 = (rx0 / pw).clamp(0.0, 1.0);
        let y0 = (ry0 / ph).clamp(0.0, 1.0);
        let x1 = (rx1 / pw).clamp(x0, 1.0);
        let y1 = (ry1 / ph).clamp(y0, 1.0);
        let w = x1 - x0;
        let h = y1 - y0;
        let sw = if d.stroke_width == 0.0 {
            0.5
        } else {
            d.stroke_width
        };

        if w >= 0.18 && h <= 0.008 {
            raw_h.push((x0, 0.5 * (y0 + y1), x1, sw, d.is_dashed));
        } else if h >= 0.15 && w <= 0.008 {
            raw_v.push((0.5 * (x0 + x1), y0, y1, sw, d.is_dashed));
        } else if (0.01..=0.96).contains(&w)
            && (0.008..=0.85).contains(&h)
            && (d.is_filled || d.is_stroked)
        {
            raw_rects.push(VectorRect {
                page,
                bbox: make_norm_bbox(x0, y0, x1, y1),
                is_filled: d.is_filled,
                is_stroked: d.is_stroked,
                fill_color: d.fill_color,
                stroke_color: d.stroke_color,
            });
        }
    }

    let mut h_dedup: HashMap<RuleKey, RuleEntry> = HashMap::new();
    for (x0, y, x1, sw, dashed) in raw_h {
        let key = (
            py_round_i64(y * 250.0),
            py_round_i64(x0 * 40.0),
            py_round_i64(x1 * 40.0),
        );
        match h_dedup.get(&key) {
            Some(prev) if (x1 - x0) <= (prev.2 - prev.0) => {}
            _ => {
                h_dedup.insert(key, (x0, y, x1, sw, dashed));
            }
        }
    }
    let mut h_sorted: Vec<_> = h_dedup.into_values().collect();
    h_sorted.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.total_cmp(&b.0)));
    let h_rules: Vec<VectorRule> = h_sorted
        .into_iter()
        .map(|(x0, y, x1, sw, dashed)| VectorRule {
            page,
            bbox: make_norm_bbox(x0, y, x1, y),
            orientation: "h".to_string(),
            stroke_width: sw,
            is_dashed: dashed,
        })
        .collect();

    let mut v_dedup: HashMap<RuleKey, RuleEntry> = HashMap::new();
    for (x, y0, y1, sw, dashed) in raw_v {
        let key = (
            py_round_i64(x * 250.0),
            py_round_i64(y0 * 40.0),
            py_round_i64(y1 * 40.0),
        );
        match v_dedup.get(&key) {
            Some(prev) if (y1 - y0) <= (prev.2 - prev.1) => {}
            _ => {
                v_dedup.insert(key, (x, y0, y1, sw, dashed));
            }
        }
    }
    let mut v_sorted: Vec<_> = v_dedup.into_values().collect();
    v_sorted.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));
    let v_rules: Vec<VectorRule> = v_sorted
        .into_iter()
        .map(|(x, y0, y1, sw, dashed)| VectorRule {
            page,
            bbox: make_norm_bbox(x, y0, x, y1),
            orientation: "v".to_string(),
            stroke_width: sw,
            is_dashed: dashed,
        })
        .collect();

    let mut header_candidates: Vec<&VectorRule> = Vec::new();
    let mut footer_candidates: Vec<&VectorRule> = Vec::new();
    for hr in &h_rules {
        let span_w = hr.bbox.x1 - hr.bbox.x0;
        let y = hr.bbox.y0;
        if span_w >= 0.55 {
            if (0.03..=0.13).contains(&y) {
                header_candidates.push(hr);
            } else if (0.87..=0.97).contains(&y) {
                footer_candidates.push(hr);
            }
        }
    }
    let mut header_rules: Vec<VectorRule> = Vec::new();
    if let Some(hdr) = header_candidates
        .into_iter()
        .max_by(|a, b| a.bbox.y0.total_cmp(&b.bbox.y0))
    {
        header_rules.push(hdr.clone());
    }
    if let Some(ftr) = footer_candidates
        .into_iter()
        .min_by(|a, b| a.bbox.y0.total_cmp(&b.bbox.y0))
    {
        header_rules.push(ftr.clone());
    }

    // Three-line academic table bands
    let body_h: Vec<(f64, f64, f64)> = h_rules
        .iter()
        .filter(|r| (r.bbox.x1 - r.bbox.x0) >= 0.28 && (0.08..=0.92).contains(&r.bbox.y0))
        .map(|r| (r.bbox.x0, r.bbox.y0, r.bbox.x1))
        .collect();
    let mut bands: Vec<SpaceBBox> = Vec::new();
    let mut used = vec![false; body_h.len()];
    for i in 0..body_h.len() {
        if used[i] {
            continue;
        }
        let (x0, y0, x1) = body_h[i];
        let mut group_idxs = vec![i];
        let (mut gx0, gy0, mut gx1, mut gy1) = (x0, y0, x1, y0);
        for (j, &(bx0, by, bx1)) in body_h.iter().enumerate().skip(i + 1) {
            if used[j] {
                continue;
            }
            if by - gy1 > 0.45 {
                break;
            }
            let ov_x = (gx1.min(bx1) - gx0.max(bx0)).max(0.0);
            let min_w = (gx1 - gx0).min(bx1 - bx0).max(1e-4);
            if ov_x / min_w >= 0.72 {
                group_idxs.push(j);
                gx0 = gx0.min(bx0);
                gx1 = gx1.max(bx1);
                gy1 = by;
            }
        }
        if group_idxs.len() >= 2 && (0.04..=0.80).contains(&(gy1 - gy0)) {
            for idx in group_idxs {
                used[idx] = true;
            }
            bands.push(make_norm_bbox(gx0, gy0, gx1, gy1));
        }
    }

    let mut frame_seen: HashMap<(i64, i64, i64, i64), ()> = HashMap::new();
    let mut figure_frames: Vec<SpaceBBox> = Vec::new();
    for vr in &raw_rects {
        let bb = vr.bbox;
        let w = bb.x1 - bb.x0;
        let h = bb.y1 - bb.y0;
        if (0.22..=0.96).contains(&w) && (0.035..=0.85).contains(&h) {
            let key = (
                py_round_i64(bb.x0 * 30.0),
                py_round_i64(bb.y0 * 30.0),
                py_round_i64(bb.x1 * 30.0),
                py_round_i64(bb.y1 * 30.0),
            );
            if frame_seen.insert(key, ()).is_none() {
                figure_frames.push(bb);
            }
        }
    }

    PageVectorLayout {
        page,
        h_rules,
        v_rules,
        rects: raw_rects,
        table_bands: bands,
        header_rules,
        figure_frames,
    }
}

struct PageGuard<'a> {
    api: &'a PdfiumApi,
    page: FpdfPage,
}

impl Drop for PageGuard<'_> {
    fn drop(&mut self) {
        if !self.page.is_null() {
            // SAFETY: Valid page handle acquired from `fpdf_load_page` under global lock.
            unsafe {
                (self.api.fpdf_close_page)(self.page);
            }
        }
    }
}

struct TextPageGuard<'a> {
    api: &'a PdfiumApi,
    tp: FpdfTextPage,
}

impl Drop for TextPageGuard<'_> {
    fn drop(&mut self) {
        if !self.tp.is_null() {
            // SAFETY: Valid textpage handle acquired from `fpdf_text_load_page` under global lock.
            unsafe {
                (self.api.fpdf_text_close_page)(self.tp);
            }
        }
    }
}

struct BitmapGuard<'a> {
    api: &'a PdfiumApi,
    bm: FpdfBitmap,
}

impl Drop for BitmapGuard<'_> {
    fn drop(&mut self) {
        if !self.bm.is_null() {
            // SAFETY: Valid bitmap handle acquired from `fpdf_bitmap_create_ex` under global lock.
            unsafe {
                (self.api.fpdf_bitmap_destroy)(self.bm);
            }
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PageGeom {
    disp_w: f64,
    disp_h: f64,
    rot_deg: i32,
    crop: [f64; 4],
}

fn read_page_geom(api: &PdfiumApi, page: FpdfPage) -> PageGeom {
    // SAFETY: Caller holds `PDFIUM_GLOBAL` mutex and `page` is a valid page handle.
    let disp_w = unsafe { (api.fpdf_get_page_width_f)(page) } as f64;
    let disp_h = unsafe { (api.fpdf_get_page_height_f)(page) } as f64;
    let rot_idx = unsafe { (api.fpdf_page_get_rotation)(page) };
    let rot_deg = rot_idx.rem_euclid(4) * 90;

    let (mut l, mut b, mut r, mut t) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    // SAFETY: Valid out-pointers for CropBox/MediaBox under global lock.
    let has_box = unsafe {
        (api.fpdf_page_get_crop_box)(page, &mut l, &mut b, &mut r, &mut t) != 0
            || (api.fpdf_page_get_media_box)(page, &mut l, &mut b, &mut r, &mut t) != 0
    };
    let crop = if has_box {
        [l as f64, b as f64, r as f64, t as f64]
    } else {
        [0.0, 0.0, disp_w, disp_h]
    };

    PageGeom {
        disp_w,
        disp_h,
        rot_deg,
        crop,
    }
}

fn read_text_object_meta(api: &PdfiumApi, tobj: FpdfPageObj, font_buf: &mut [u8]) -> FontMeta {
    let mut fname = String::new();
    let mut fflags: c_int = 0;
    let mut fweight: c_int = 0;
    let mut italic_angle: c_int = 0;
    let mut color: i64 = 0;

    if !tobj.is_null() {
        // SAFETY: Caller holds global lock and `tobj` is a valid PDFium text page object.
        let font = unsafe { (api.fpdf_text_obj_get_font)(tobj) };
        if !font.is_null() {
            // SAFETY: `font_buf` is a writable slice of length `font_buf.len()`.
            let blen = unsafe {
                (api.fpdf_font_get_base_font_name)(
                    font,
                    font_buf.as_mut_ptr().cast::<c_char>(),
                    font_buf.len(),
                )
            };
            if blen > 0 {
                let end = blen.min(font_buf.len());
                let nul_end = font_buf[..end].iter().position(|&b| b == 0).unwrap_or(end);
                let raw_name = String::from_utf8_lossy(&font_buf[..nul_end]);
                fname = strip_font_subset_prefix(&raw_name);
            }
            // SAFETY: Valid font handle under global lock.
            fflags = unsafe { (api.fpdf_font_get_flags)(font) };
            fweight = unsafe { (api.fpdf_font_get_weight)(font) };
            let mut ia: c_int = 0;
            if unsafe { (api.fpdf_font_get_italic_angle)(font, &mut ia) } != 0 {
                italic_angle = ia;
            }
        }

        let (mut cr, mut cg, mut cb, mut ca) = (0_u32, 0_u32, 0_u32, 0_u32);
        // SAFETY: Valid page object and out-pointers under global lock.
        if unsafe { (api.fpdf_page_obj_get_fill_color)(tobj, &mut cr, &mut cg, &mut cb, &mut ca) }
            != 0
        {
            color = (((cr as i64) << 16) | ((cg as i64) << 8) | (cb as i64)) & 0xFF_FFFF;
        }
    }

    let is_italic = (fflags & (1 << 6)) != 0 || italic_angle != 0;
    let is_bold = (fflags & (1 << 18)) != 0
        || fweight >= 600
        || (fweight <= 0 && fname.to_ascii_lowercase().contains("bold"));
    let mut pymupdf_flags = 0_i32;
    if is_italic {
        pymupdf_flags |= 1 << 1;
    }
    if (fflags & 0x02) != 0 {
        pymupdf_flags |= 1 << 2;
    }
    if (fflags & 0x01) != 0 {
        pymupdf_flags |= 1 << 3;
    }
    if is_bold {
        pymupdf_flags |= 1 << 4;
    }

    FontMeta {
        font: fname,
        flags: pymupdf_flags,
        is_bold,
        is_italic,
        color,
    }
}

fn extract_raw_chars(api: &PdfiumApi, tp: FpdfTextPage, geom: PageGeom) -> Vec<RawCharItem> {
    // SAFETY: Caller holds global lock and `tp` is a valid textpage handle.
    let nchars = unsafe { (api.fpdf_text_count_chars)(tp) };
    if nchars <= 0 {
        return Vec::new();
    }

    let [crop_x0, crop_y0, crop_x1, crop_y1] = geom.crop;
    let unrot_w = (crop_x1 - crop_x0).max(1.0);
    let unrot_h = (crop_y1 - crop_y0).max(1.0);
    let rot_mod = geom.rot_deg.rem_euclid(360);

    let mut obj_cache: HashMap<usize, FontMeta> = HashMap::new();
    let mut font_buf = [0_u8; 256];
    let mut mat = FsMatrix::default();
    let mut out = Vec::with_capacity(nchars as usize);

    for i in 0..nchars {
        // SAFETY: Valid textpage handle and char index `0 <= i < nchars` under global lock.
        let ucode = unsafe { (api.fpdf_text_get_unicode)(tp, i) };
        if ucode == 0 || (0xD800..=0xDFFF).contains(&ucode) || ucode > 0x10_FFFF {
            continue;
        }
        let Some(ch) = char::from_u32(ucode) else {
            continue;
        };
        if ch == '\r' || ch == '\n' || ch == '\0' {
            continue;
        }

        let (mut lv, mut rv, mut bv, mut tv) = (0.0_f64, 0.0_f64, 0.0_f64, 0.0_f64);
        // SAFETY: Valid textpage handle, char index, and out-pointers.
        if unsafe { (api.fpdf_text_get_char_box)(tp, i, &mut lv, &mut rv, &mut bv, &mut tv) } == 0 {
            continue;
        }

        let (lx, rx) = if lv <= rv { (lv, rv) } else { (rv, lv) };
        let (by, ty) = if bv <= tv { (bv, tv) } else { (tv, bv) };
        let ux0 = lx - crop_x0;
        let ux1 = rx - crop_x0;
        let uy0_top = unrot_h - (ty - crop_y0);
        let uy1_top = unrot_h - (by - crop_y0);
        let (x0, y0, x1, y1) = match rot_mod {
            0 => (ux0, uy0_top, ux1, uy1_top),
            90 => (unrot_h - uy1_top, ux0, unrot_h - uy0_top, ux1),
            180 => (
                unrot_w - ux1,
                unrot_h - uy1_top,
                unrot_w - ux0,
                unrot_h - uy0_top,
            ),
            _ => (uy0_top, unrot_w - ux1, uy1_top, unrot_w - ux0),
        };

        // Optimization 1: TeX font-size matrix scaling
        // SAFETY: Valid textpage handle and char index.
        let mut fs = unsafe { (api.fpdf_text_get_font_size)(tp, i) };
        let mut direction = DEFAULT_CHAR_DIR;
        if unsafe { (api.fpdf_text_get_matrix)(tp, i, &mut mat) } != 0 {
            let (ma, mb, mc, md) = (mat.a as f64, mat.b as f64, mat.c as f64, mat.d as f64);
            if mb == 0.0 && mc == 0.0 && ma > 0.0 && md > 0.0 {
                fs *= md;
            } else {
                let mut scale = mc.hypot(md);
                if scale <= 0.0 {
                    scale = ma.hypot(mb);
                }
                if scale > 0.0 {
                    fs *= scale;
                }
                let d_len = ma.hypot(mb);
                if d_len > 1e-6 {
                    direction = [round4(ma / d_len), round4(-mb / d_len)];
                }
            }
        }

        // Optimization 2: FPDFText_GetTextObject pointer cache
        // SAFETY: Valid textpage handle and char index.
        let tobj = unsafe { (api.fpdf_text_get_text_object)(tp, i) };
        let ptr_key = tobj as usize;
        let meta = obj_cache
            .entry(ptr_key)
            .or_insert_with(|| read_text_object_meta(api, tobj, &mut font_buf))
            .clone();

        out.push(RawCharItem {
            ch,
            x0,
            y0,
            x1,
            y1,
            fs,
            meta,
            meta_ptr: ptr_key,
            direction,
        });
    }

    out
}

#[allow(clippy::too_many_arguments)]
fn walk_page_object(
    api: &PdfiumApi,
    obj: FpdfPageObj,
    ctm: [f64; 6],
    depth: usize,
    path_sig: &str,
    page_index: usize,
    geom: PageGeom,
    opts: ExtractOptions,
    raw_items: &mut Vec<RawVectorItem>,
    images: &mut Vec<PageImageBox>,
) {
    if obj.is_null() || depth > opts.max_form_depth {
        return;
    }
    let [crop_x0, crop_y0, crop_x1, crop_y1] = geom.crop;
    let unrot_w = (crop_x1 - crop_x0).max(1.0);
    let unrot_h = (crop_y1 - crop_y0).max(1.0);

    // SAFETY: Caller holds global lock and `obj` is non-null.
    let otype = unsafe { (api.fpdf_page_obj_get_type)(obj) };
    if otype == FPDF_PAGEOBJ_FORM {
        let mut fmat = FsMatrix::default();
        // SAFETY: Valid form object and out-pointer.
        let nctm = if unsafe { (api.fpdf_page_obj_get_matrix)(obj, &mut fmat) } != 0 {
            compose_ctm(
                ctm,
                [
                    fmat.a as f64,
                    fmat.b as f64,
                    fmat.c as f64,
                    fmat.d as f64,
                    fmat.e as f64,
                    fmat.f as f64,
                ],
            )
        } else {
            ctm
        };
        // SAFETY: Valid form object under global lock.
        let cnt = unsafe { (api.fpdf_form_obj_count_objects)(obj) };
        for j in 0..cnt.max(0) {
            let child = unsafe { (api.fpdf_form_obj_get_object)(obj, j as c_uint) };
            let child_sig = format!("{path_sig}.{j}");
            walk_page_object(
                api,
                child,
                nctm,
                depth + 1,
                &child_sig,
                page_index,
                geom,
                opts,
                raw_items,
                images,
            );
        }
        return;
    }

    if otype == FPDF_PAGEOBJ_IMAGE && opts.collect_images {
        let (mut l, mut b, mut r, mut t) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
        // SAFETY: Valid image object and out-pointers.
        if unsafe { (api.fpdf_page_obj_get_bounds)(obj, &mut l, &mut b, &mut r, &mut t) } == 0 {
            return;
        }
        let rect = transform_bounds_to_top_left(
            l as f64,
            b as f64,
            r as f64,
            t as f64,
            ctm,
            crop_x0,
            crop_y0,
            unrot_w,
            unrot_h,
            geom.rot_deg,
        );
        let dw = geom.disp_w.max(1.0);
        let dh = geom.disp_h.max(1.0);
        let raw_bbox = make_norm_bbox(rect[0] / dw, rect[1] / dh, rect[2] / dw, rect[3] / dh);
        let vx0 = raw_bbox.x0.clamp(0.0, 1.0);
        let vy0 = raw_bbox.y0.clamp(0.0, 1.0);
        let vx1 = raw_bbox.x1.clamp(vx0, 1.0);
        let vy1 = raw_bbox.y1.clamp(vy0, 1.0);
        if vx1 <= vx0 || vy1 <= vy0 {
            return;
        }
        let visible_bbox = make_norm_bbox(vx0, vy0, vx1, vy1);
        let mut fmat = FsMatrix::default();
        let own = if unsafe { (api.fpdf_page_obj_get_matrix)(obj, &mut fmat) } != 0 {
            [
                fmat.a as f64,
                fmat.b as f64,
                fmat.c as f64,
                fmat.d as f64,
                fmat.e as f64,
                fmat.f as f64,
            ]
        } else {
            [1.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        };
        let (mut width_px, mut height_px) = (0_u32, 0_u32);
        if let Some(get_px) = api.fpdf_image_obj_get_pixel_size {
            // SAFETY: Valid image object and out-pointers.
            unsafe {
                let _ = get_px(obj, &mut width_px, &mut height_px);
            }
        }
        images.push(PageImageBox {
            source_obj_id: format!("p{}_img_{path_sig}", page_index + 1),
            page: page_index as i32,
            raw_bbox,
            visible_bbox,
            ctm: compose_ctm(ctm, own),
            width_px,
            height_px,
            form_depth: depth,
            is_clipped: visible_bbox != raw_bbox,
        });
        return;
    }

    if otype != FPDF_PAGEOBJ_PATH || !opts.collect_vectors {
        return;
    }

    let (mut fill_mode, mut stroke_flag) = (0_i32, 0_i32);
    // SAFETY: Valid path object and out-pointers.
    unsafe {
        let _ = (api.fpdf_path_get_draw_mode)(obj, &mut fill_mode, &mut stroke_flag);
    }
    let mut is_filled = fill_mode != 0;
    let mut is_stroked = stroke_flag != 0;
    if !is_filled && !is_stroked {
        return;
    }

    let (mut l, mut b, mut r, mut t) = (0.0_f32, 0.0_f32, 0.0_f32, 0.0_f32);
    // SAFETY: Valid path object and out-pointers.
    if unsafe { (api.fpdf_page_obj_get_bounds)(obj, &mut l, &mut b, &mut r, &mut t) } == 0 {
        return;
    }
    let rect = transform_bounds_to_top_left(
        l as f64,
        b as f64,
        r as f64,
        t as f64,
        ctm,
        crop_x0,
        crop_y0,
        unrot_w,
        unrot_h,
        geom.rot_deg,
    );

    let mut sw: c_float = 0.0;
    if is_stroked {
        // SAFETY: Valid path object and out-pointer.
        unsafe {
            let _ = (api.fpdf_page_obj_get_stroke_width)(obj, &mut sw);
        }
    }
    let stroke_width = if is_stroked { sw as f64 } else { 0.0 };

    let mut fill_color: Option<i64> = None;
    if is_filled {
        let (mut cr, mut cg, mut cb, mut ca) = (0_u32, 0_u32, 0_u32, 0_u32);
        if unsafe { (api.fpdf_page_obj_get_fill_color)(obj, &mut cr, &mut cg, &mut cb, &mut ca) }
            != 0
        {
            if ca == 0 || (cr >= 248 && cg >= 248 && cb >= 248 && !is_stroked) {
                is_filled = false;
            } else {
                fill_color = Some(((cr as i64) << 16) | ((cg as i64) << 8) | (cb as i64));
            }
        }
    }

    let mut stroke_color: Option<i64> = None;
    if is_stroked {
        let (mut cr, mut cg, mut cb, mut ca) = (0_u32, 0_u32, 0_u32, 0_u32);
        if unsafe { (api.fpdf_page_obj_get_stroke_color)(obj, &mut cr, &mut cg, &mut cb, &mut ca) }
            != 0
        {
            if ca == 0 {
                is_stroked = false;
            } else {
                stroke_color = Some(((cr as i64) << 16) | ((cg as i64) << 8) | (cb as i64));
            }
        }
    }

    if !is_filled && !is_stroked {
        return;
    }
    let dash_cnt = unsafe { (api.fpdf_page_obj_get_dash_count)(obj) };
    raw_items.push(RawVectorItem {
        rect,
        stroke_width,
        is_dashed: dash_cnt > 0,
        is_filled,
        is_stroked,
        fill_color,
        stroke_color,
    });
}

/// Dynamic PDFium backend factory.
#[derive(Debug, Clone, Default)]
pub struct PdfiumBackend {
    lib_path: Option<PathBuf>,
}

impl PdfiumBackend {
    pub fn new() -> Self {
        Self { lib_path: None }
    }

    pub fn with_library_path(lib_path: impl Into<PathBuf>) -> Self {
        Self {
            lib_path: Some(lib_path.into()),
        }
    }

    pub fn open(&self, pdf_path: &Path) -> Result<PdfiumDocumentHandle, PdfiumError> {
        let mut guard = global_mutex()
            .lock()
            .map_err(|_| PdfiumError::LockPoisoned)?;
        let (_loaded_path, api) = ensure_loaded_locked(&mut guard, self.lib_path.as_deref())?;

        let path_str = pdf_path.to_string_lossy();
        let mut mem_buf: Option<Vec<u8>> = None;

        // Use FPDF_LoadDocument for clean ASCII paths; load via memory buffer for non-ASCII
        // paths so Windows ANSI codepage quirks never break Unicode filenames.
        let doc = if path_str.is_ascii() {
            if let Ok(c_path) = CString::new(path_str.as_bytes()) {
                // SAFETY: Valid NUL-terminated ASCII path under global lock.
                let handle = unsafe { (api.fpdf_load_document)(c_path.as_ptr(), ptr::null()) };
                if !handle.is_null() {
                    handle
                } else {
                    let bytes = fs::read(pdf_path).map_err(|source| PdfiumError::Io {
                        path: pdf_path.to_path_buf(),
                        source,
                    })?;
                    let len = c_int::try_from(bytes.len()).unwrap_or(c_int::MAX);
                    let d = unsafe {
                        (api.fpdf_load_mem_document)(
                            bytes.as_ptr().cast::<c_void>(),
                            len,
                            ptr::null(),
                        )
                    };
                    mem_buf = Some(bytes);
                    d
                }
            } else {
                ptr::null_mut()
            }
        } else {
            let bytes = fs::read(pdf_path).map_err(|source| PdfiumError::Io {
                path: pdf_path.to_path_buf(),
                source,
            })?;
            let len = c_int::try_from(bytes.len()).unwrap_or(c_int::MAX);
            // SAFETY: `bytes` is moved into `mem_buf` and kept alive until `FPDF_CloseDocument`.
            let d = unsafe {
                (api.fpdf_load_mem_document)(bytes.as_ptr().cast::<c_void>(), len, ptr::null())
            };
            mem_buf = Some(bytes);
            d
        };

        if doc.is_null() {
            let code = unsafe { (api.fpdf_get_last_error)() };
            return Err(PdfiumError::OpenDocument {
                path: pdf_path.to_path_buf(),
                code,
            });
        }

        let page_count = unsafe { (api.fpdf_get_page_count)(doc) }.max(0) as usize;
        Ok(PdfiumDocumentHandle {
            api,
            doc,
            page_count,
            path: pdf_path.to_path_buf(),
            mem_buf,
            closed: false,
        })
    }
}

/// Single-open PDFium document handle. All operations acquire the process-global mutex.
pub struct PdfiumDocumentHandle {
    api: Arc<PdfiumApi>,
    doc: FpdfDoc,
    page_count: usize,
    path: PathBuf,
    // Keeps backing buffer alive when opened with `FPDF_LoadMemDocument`.
    #[allow(dead_code)]
    mem_buf: Option<Vec<u8>>,
    closed: bool,
}

// SAFETY: `doc` is only ever dereferenced while holding `PDFIUM_GLOBAL` mutex.
unsafe impl Send for PdfiumDocumentHandle {}

impl PdfiumDocumentHandle {
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn page_count(&self) -> usize {
        self.page_count
    }

    pub fn page_geometry(&self, page_index: usize) -> Result<(f64, f64, i32), PdfiumError> {
        if self.closed {
            return Err(PdfiumError::Closed);
        }
        if page_index >= self.page_count {
            return Err(PdfiumError::PageOutOfRange {
                index: page_index,
                count: self.page_count,
            });
        }
        let _guard = global_mutex()
            .lock()
            .map_err(|_| PdfiumError::LockPoisoned)?;
        let page = unsafe { (self.api.fpdf_load_page)(self.doc, page_index as c_int) };
        if page.is_null() {
            return Err(PdfiumError::LoadPage { index: page_index });
        }
        let page_guard = PageGuard {
            api: &self.api,
            page,
        };
        let geom = read_page_geom(&self.api, page_guard.page);
        Ok((geom.disp_w, geom.disp_h, geom.rot_deg))
    }

    pub fn extract_page(
        &self,
        page_index: usize,
        opts: ExtractOptions,
    ) -> Result<PdfiumPageExtraction, PdfiumError> {
        if self.closed {
            return Err(PdfiumError::Closed);
        }
        if page_index >= self.page_count {
            return Err(PdfiumError::PageOutOfRange {
                index: page_index,
                count: self.page_count,
            });
        }
        let _guard = global_mutex()
            .lock()
            .map_err(|_| PdfiumError::LockPoisoned)?;
        let page = unsafe { (self.api.fpdf_load_page)(self.doc, page_index as c_int) };
        if page.is_null() {
            return Err(PdfiumError::LoadPage { index: page_index });
        }
        let page_guard = PageGuard {
            api: &self.api,
            page,
        };
        let geom = read_page_geom(&self.api, page_guard.page);

        let tp = unsafe { (self.api.fpdf_text_load_page)(page_guard.page) };
        if tp.is_null() {
            return Err(PdfiumError::LoadTextPage { index: page_index });
        }
        let tp_guard = TextPageGuard { api: &self.api, tp };
        let raw_chars = extract_raw_chars(&self.api, tp_guard.tp, geom);
        let spans = spans_from_raw_chars(&raw_chars);
        let lines = lines_from_raw_chars(&raw_chars, page_index, geom.disp_w, geom.disp_h);
        drop(tp_guard);

        let mut raw_vec_items = Vec::new();
        let mut images = Vec::new();
        if opts.collect_vectors || opts.collect_images {
            let nobj = unsafe { (self.api.fpdf_page_count_objects)(page_guard.page) };
            let identity = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
            for idx in 0..nobj.max(0) {
                let obj = unsafe { (self.api.fpdf_page_get_object)(page_guard.page, idx) };
                let sig = idx.to_string();
                walk_page_object(
                    &self.api,
                    obj,
                    identity,
                    0,
                    &sig,
                    page_index,
                    geom,
                    opts,
                    &mut raw_vec_items,
                    &mut images,
                );
            }
        }

        let vector_layout = if opts.collect_vectors {
            Some(distill_page_vector_layout(
                (page_index + 1) as i32,
                &raw_vec_items,
                geom.disp_w,
                geom.disp_h,
            ))
        } else {
            None
        };

        let evidence = PageEvidence {
            page: (page_index + 1) as i32,
            page_width_pt: geom.disp_w,
            page_height_pt: geom.disp_h,
            rotation: geom.rot_deg,
            spans_by_block: BTreeMap::new(),
            lines,
            vector_layout,
            visual_feature_ref: None,
        };

        Ok(PdfiumPageExtraction {
            evidence,
            spans,
            images,
        })
    }

    pub fn extract_document(
        &self,
        doc_id: impl Into<String>,
        opts: ExtractOptions,
    ) -> Result<DocumentExtraction, PdfiumError> {
        let mut pages = Vec::with_capacity(self.page_count);
        let mut page_spans = Vec::with_capacity(self.page_count);
        let mut page_images = Vec::with_capacity(self.page_count);

        for pno in 0..self.page_count {
            let ext = self.extract_page(pno, opts)?;
            pages.push(ext.evidence);
            page_spans.push(ext.spans);
            page_images.push(ext.images);
        }

        let doc_ev = DocumentEvidence {
            doc_id: doc_id.into(),
            pages,
            blueprint: DocumentBlueprint {
                total_pages: self.page_count as i32,
                ..DocumentBlueprint::default()
            },
            native_hints: PdfNativeHints::default(),
        };
        Ok((doc_ev, page_spans, page_images))
    }

    /// Rasterize one page to a packed 3-channel bitmap at `scale` (pixels per PDF point).
    ///
    /// Uses `FPDFBitmap_CreateEx(..., FPDFBitmap_BGR, ...)` + `FPDF_RenderPageBitmap`.
    /// When `reverse_byte_order` is `true`, passes `FPDF_REVERSE_BYTE_ORDER` so bytes
    /// are returned in RGB order (matching Python `pdfium.py`).
    pub fn render_page_bgr(
        &self,
        page_index: usize,
        scale: f64,
        reverse_byte_order: bool,
    ) -> Result<RenderedBitmap, PdfiumError> {
        if self.closed {
            return Err(PdfiumError::Closed);
        }
        if page_index >= self.page_count {
            return Err(PdfiumError::PageOutOfRange {
                index: page_index,
                count: self.page_count,
            });
        }
        let _guard = global_mutex()
            .lock()
            .map_err(|_| PdfiumError::LockPoisoned)?;
        let page = unsafe { (self.api.fpdf_load_page)(self.doc, page_index as c_int) };
        if page.is_null() {
            return Err(PdfiumError::LoadPage { index: page_index });
        }
        let page_guard = PageGuard {
            api: &self.api,
            page,
        };
        let geom = read_page_geom(&self.api, page_guard.page);
        let safe_scale = scale.max(1e-3);
        let px_w = ((geom.disp_w * safe_scale - CROP_ROUND_EPS).ceil() as i32).max(1);
        let px_h = ((geom.disp_h * safe_scale - CROP_ROUND_EPS).ceil() as i32).max(1);
        let stride = ((px_w * 3) + 3) & !3;
        let mut bytes = vec![255_u8; (stride as usize) * (px_h as usize)];

        let bm = unsafe {
            (self.api.fpdf_bitmap_create_ex)(
                px_w,
                px_h,
                FPDF_BITMAP_BGR,
                bytes.as_mut_ptr().cast::<c_void>(),
                stride,
            )
        };
        if bm.is_null() {
            return Err(PdfiumError::BitmapCreate {
                width: px_w,
                height: px_h,
            });
        }
        let bm_guard = BitmapGuard { api: &self.api, bm };
        // SAFETY: Valid bitmap and page handles under global lock; `bytes` outlives `bm_guard`.
        unsafe {
            let _ = (self.api.fpdf_bitmap_fill_rect)(bm_guard.bm, 0, 0, px_w, px_h, 0xFFFF_FFFF);
            let mut flags = FPDF_ANNOT;
            if reverse_byte_order {
                flags |= FPDF_REVERSE_BYTE_ORDER;
            }
            (self.api.fpdf_render_page_bitmap)(
                bm_guard.bm,
                page_guard.page,
                0,
                0,
                px_w,
                px_h,
                0,
                flags,
            );
        }
        drop(bm_guard);
        drop(page_guard);

        Ok(RenderedBitmap {
            width: px_w as u32,
            height: px_h as u32,
            stride: stride as u32,
            bytes,
            reverse_byte_order,
        })
    }

    pub fn close(&mut self) {
        if !self.closed {
            self.closed = true;
            if !self.doc.is_null() {
                if let Ok(_guard) = global_mutex().lock() {
                    // SAFETY: `self.doc` is valid and closed exactly once under global lock.
                    unsafe {
                        (self.api.fpdf_close_document)(self.doc);
                    }
                    self.doc = ptr::null_mut();
                }
            }
            self.mem_buf = None;
        }
    }
}

impl Drop for PdfiumDocumentHandle {
    fn drop(&mut self) {
        self.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_font_subset_prefix_matches_python() {
        assert_eq!(strip_font_subset_prefix("ABCDEF+CharisSIL"), "CharisSIL");
        assert_eq!(
            strip_font_subset_prefix("abcDEF+CharisSIL"),
            "abcDEF+CharisSIL"
        );
        assert_eq!(
            strip_font_subset_prefix("ABCDE+CharisSIL"),
            "ABCDE+CharisSIL"
        );
        assert_eq!(strip_font_subset_prefix("TimesNewRoman"), "TimesNewRoman");
    }

    #[test]
    fn distill_vector_layout_extracts_rules_table_bands_and_frames() {
        let items = vec![
            RawVectorItem {
                rect: [50.0, 100.0, 550.0, 101.0],
                stroke_width: 1.0,
                is_dashed: false,
                is_filled: false,
                is_stroked: true,
                fill_color: None,
                stroke_color: Some(0),
            },
            RawVectorItem {
                rect: [50.0, 260.0, 550.0, 261.0],
                stroke_width: 1.0,
                is_dashed: false,
                is_filled: false,
                is_stroked: true,
                fill_color: None,
                stroke_color: Some(0),
            },
            RawVectorItem {
                rect: [300.0, 300.0, 301.0, 600.0],
                stroke_width: 0.75,
                is_dashed: false,
                is_filled: false,
                is_stroked: true,
                fill_color: None,
                stroke_color: Some(0),
            },
            RawVectorItem {
                rect: [80.0, 320.0, 420.0, 520.0],
                stroke_width: 1.0,
                is_dashed: false,
                is_filled: false,
                is_stroked: true,
                fill_color: None,
                stroke_color: Some(0),
            },
        ];
        let vl = distill_page_vector_layout(1, &items, 600.0, 800.0);
        assert_eq!(vl.h_rules.len(), 2);
        assert_eq!(vl.v_rules.len(), 1);
        assert_eq!(vl.table_bands.len(), 1);
        assert_eq!(vl.figure_frames.len(), 1);
        assert_eq!(vl.header_rules.len(), 1);
    }

    #[test]
    fn transform_bounds_handles_all_rotations() {
        let id = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let r0 =
            transform_bounds_to_top_left(10.0, 20.0, 50.0, 80.0, id, 0.0, 0.0, 100.0, 200.0, 0);
        assert_eq!(r0, [10.0, 120.0, 50.0, 180.0]);
        let r90 =
            transform_bounds_to_top_left(10.0, 20.0, 50.0, 80.0, id, 0.0, 0.0, 100.0, 200.0, 90);
        assert_eq!(r90, [20.0, 10.0, 80.0, 50.0]);
        let r180 =
            transform_bounds_to_top_left(10.0, 20.0, 50.0, 80.0, id, 0.0, 0.0, 100.0, 200.0, 180);
        assert_eq!(r180, [50.0, 20.0, 90.0, 80.0]);
        let r270 =
            transform_bounds_to_top_left(10.0, 20.0, 50.0, 80.0, id, 0.0, 0.0, 100.0, 200.0, 270);
        assert_eq!(r270, [120.0, 50.0, 180.0, 90.0]);
    }
}
