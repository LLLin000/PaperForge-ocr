"""Pluggable OCR provider contracts, adapters, and registry."""

from paperforge_ocr.providers.base import (
    ExecutionMode,
    OCRProvider,
    ProviderCancelled,
    ProviderCapabilities,
    ProviderStatus,
    compute_raw_hash,
    list_providers,
    provider_aliases,
    register_provider,
    resolve_provider,
)
from paperforge_ocr.providers.mineru import (
    MinerUProvider,
    MinerUProviderError,
    normalize_mineru_payload,
)
from paperforge_ocr.providers.mineru_api import MinerUApiProvider, MinerUApiProviderError
from paperforge_ocr.providers.paddleocr import (
    PaddleOCRProvider,
    PaddleOCRProviderError,
    PaddleOCRTransport,
    normalize_paddleocr_payload,
)
from paperforge_ocr.providers.preparsed import PreParsedProvider
from paperforge_ocr.providers.status import (
    canonical_provider_name,
    default_provider_for,
    provider_status,
    provider_statuses,
)

register_provider("paddleocr", PaddleOCRProvider, aliases=("paddle",))
register_provider("mineru", MinerUProvider, aliases=("magic-pdf",))
register_provider("mineru-api", MinerUApiProvider, aliases=("mineru-cloud",))
register_provider("preparsed", PreParsedProvider, aliases=("raw", "jsonl"))

__all__ = [
    "ExecutionMode",
    "MinerUProvider",
    "MinerUProviderError",
    "MinerUApiProvider",
    "MinerUApiProviderError",
    "OCRProvider",
    "PaddleOCRProvider",
    "PaddleOCRProviderError",
    "PaddleOCRTransport",
    "PreParsedProvider",
    "ProviderCancelled",
    "ProviderCapabilities",
    "ProviderStatus",
    "canonical_provider_name",
    "default_provider_for",
    "provider_status",
    "provider_aliases",
    "provider_statuses",
    "compute_raw_hash",
    "list_providers",
    "normalize_mineru_payload",
    "normalize_paddleocr_payload",
    "register_provider",
    "resolve_provider",
]
