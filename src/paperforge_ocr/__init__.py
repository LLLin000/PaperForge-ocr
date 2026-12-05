"""PaperForge-ocr: standalone academic document parsing and arbitration engine."""

from paperforge_ocr.export import ProjectionResult, project_bundle
from paperforge_ocr.runtime import (
    BundleResult,
    EngineOptions,
    derive_document,
    parse_document,
)
from paperforge_ocr.storage import DocumentBundle

__version__ = "0.1.1"

__all__ = [
    "BundleResult",
    "DocumentBundle",
    "EngineOptions",
    "ProjectionResult",
    "__version__",
    "derive_document",
    "parse_document",
    "project_bundle",
]
