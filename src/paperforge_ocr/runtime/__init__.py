"""Phase 4 unified runtime: ``parse_document``, ``derive_document``, options, and errors."""

from paperforge_ocr.runtime.errors import (
    BundleCorruptionError,
    ModelUnavailableError,
    OCRError,
    OCRFatalError,
    OCRRecoverableError,
    ProviderRateLimitError,
    classify_ocr_error,
)
from paperforge_ocr.runtime.pipeline import (
    BundleResult,
    EngineOptions,
    derive_document,
    parse_document,
)

__all__ = [
    "BundleCorruptionError",
    "BundleResult",
    "EngineOptions",
    "ModelUnavailableError",
    "OCRError",
    "OCRFatalError",
    "OCRRecoverableError",
    "ProviderRateLimitError",
    "classify_ocr_error",
    "derive_document",
    "parse_document",
]
