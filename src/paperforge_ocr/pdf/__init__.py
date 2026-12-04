"""PDF backend abstraction and default Apache-2.0 PdfiumBackend."""

from __future__ import annotations

from paperforge_ocr.pdf.backend import PdfBackend, PdfDocumentHandle
from paperforge_ocr.pdf.pdfium import PdfiumBackend, PdfiumDocumentHandle
from paperforge_ocr.pdf.pymupdf import PyMuPDFBackend, PyMuPDFDocumentHandle


def get_pdf_backend(name: str = "pdfium") -> PdfBackend:
    """Resolve a PDF backend by name ('pdfium' default, or optional 'pymupdf')."""
    key = (name or "pdfium").strip().lower()
    if key in ("pdfium", "pypdfium2"):
        return PdfiumBackend()
    if key in ("pymupdf", "fitz"):
        return PyMuPDFBackend()
    raise ValueError(f"Unknown PDF backend: {name!r}")


__all__ = [
    "PdfBackend",
    "PdfDocumentHandle",
    "PdfiumBackend",
    "PdfiumDocumentHandle",
    "PyMuPDFBackend",
    "PyMuPDFDocumentHandle",
    "get_pdf_backend",
]
