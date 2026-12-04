"""PaperForge-ocr: standalone academic document parsing and arbitration engine."""

from paperforge_ocr.runtime import (
    BundleResult,
    EngineOptions,
    derive_document,
    parse_document,
)
from paperforge_ocr.storage import DocumentBundle

__version__ = "0.1.0"

__all__ = [
    "BundleResult",
    "DocumentBundle",
    "EngineOptions",
    "__version__",
    "derive_document",
    "parse_document",
]
