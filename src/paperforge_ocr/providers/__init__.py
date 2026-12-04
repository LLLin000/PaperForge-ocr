"""Pluggable OCR provider contracts, adapters, and registry."""

from paperforge_ocr.providers.base import (
    ExecutionMode,
    OCRProvider,
    ProviderCapabilities,
    ProviderStatus,
    compute_raw_hash,
    list_providers,
    register_provider,
    resolve_provider,
)
from paperforge_ocr.providers.paddleocr import (
    PaddleOCRProvider,
    PaddleOCRProviderError,
    PaddleOCRTransport,
    normalize_paddleocr_payload,
)
from paperforge_ocr.providers.preparsed import PreParsedProvider

register_provider("paddleocr", PaddleOCRProvider, aliases=("paddle",))
register_provider("preparsed", PreParsedProvider, aliases=("raw", "jsonl"))

__all__ = [
    "ExecutionMode",
    "OCRProvider",
    "PaddleOCRProvider",
    "PaddleOCRProviderError",
    "PaddleOCRTransport",
    "PreParsedProvider",
    "ProviderCapabilities",
    "ProviderStatus",
    "compute_raw_hash",
    "list_providers",
    "normalize_paddleocr_payload",
    "register_provider",
    "resolve_provider",
]
