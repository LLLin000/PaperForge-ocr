//! L2 PDF evidence extraction via dynamic PDFium FFI and sub-millisecond binary cache.

pub mod cache;
pub mod pdfium;

pub use cache::{
    compute_pdf_fingerprint, read_evidence_cache, read_evidence_cache_unchecked,
    write_evidence_cache, CacheError, CacheHeader, CachedEvidenceBundle, PdfFingerprint,
    CACHE_MAGIC, CACHE_VERSION,
};
pub use pdfium::{
    distill_page_vector_layout, probe_pdfium_library, resolve_pdfium_library_path,
    strip_font_subset_prefix, ExtractOptions, PageImageBox, PdfiumBackend, PdfiumDocumentHandle,
    PdfiumError, PdfiumLibInfo, PdfiumPageExtraction, RawVectorItem, RenderedBitmap,
    DEFAULT_MAX_FORM_DEPTH,
};
