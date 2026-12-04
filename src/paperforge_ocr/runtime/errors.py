"""Typed exception taxonomy and error classification for PaperForge-ocr runtime."""

from __future__ import annotations

from typing import Any


class OCRError(Exception):
    """Base exception for all PaperForge-ocr runtime errors."""


class OCRRecoverableError(OCRError):
    """Transient error that may succeed on retry (network, rate limit, remote schema)."""


class OCRFatalError(OCRError):
    """Non-retryable error requiring intervention or configuration fix."""


class ProviderRateLimitError(OCRRecoverableError):
    """Remote OCR provider rejected or throttled request due to rate limiting."""


class ModelUnavailableError(OCRFatalError):
    """Required ML arbiter bundle or ONNX runtime artifact is missing or corrupt."""


class BundleCorruptionError(OCRFatalError):
    """DocumentBundle invariants, immutable raw/ contract, or atomic journal failed."""


def classify_ocr_error(exc: Exception, *, stage: str) -> dict[str, Any]:
    """Classify an exception into a structured retryable/fatal diagnostic dict."""
    retryable = isinstance(exc, OCRRecoverableError)
    return {
        "status": "retryable_error" if retryable else "fatal_error",
        "error_type": exc.__class__.__name__,
        "error_stage": stage,
        "retryable": retryable,
        "last_error": str(exc),
    }
