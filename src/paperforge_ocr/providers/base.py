"""Pluggable OCR provider protocol, capabilities, and registry."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

from paperforge_ocr.ir.geometry import CoordinateSpace
from paperforge_ocr.ir.layers import RawDocument, RawPage


class ExecutionMode(StrEnum):
    """Execution model of an OCR provider."""

    SYNC_LOCAL = "sync_local"
    ASYNC_REMOTE = "async_remote"
    PREPARSED_IMPORT = "preparsed_import"


class ProviderCancelled(RuntimeError):
    """Raised when a provider operation is cancelled."""


class ProviderStatus(StrEnum):
    """Normalized provider job state."""

    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ProviderCapabilities:
    """Declared capabilities of an OCR provider adapter."""

    provider_name: str
    provider_version: str = "1.0.0"
    execution_mode: ExecutionMode = ExecutionMode.SYNC_LOCAL
    coordinate_space: CoordinateSpace = CoordinateSpace.PROVIDER
    supports_tables: bool = True
    supports_formulas: bool = True
    supports_reading_order: bool = True
    max_batch_pages: int = 0


def compute_raw_hash(pages: Sequence[RawPage]) -> str:
    """Compute a deterministic SHA-256 digest over canonical normalized L1 observation pages."""
    canonical = [
        {
            "page": p.page,
            "width": round(p.width, 4),
            "height": round(p.height, 4),
            "rotation": p.rotation,
            "blocks": [
                {
                    "block_id": b.block_id,
                    "page": b.page,
                    "raw_label": b.raw_label,
                    "raw_order": b.raw_order,
                    "bbox": [round(v, 6) for v in b.bbox.to_tuple()],
                    "text": b.text,
                }
                for b in p.blocks
            ],
        }
        for p in sorted(pages, key=lambda pg: pg.page)
    ]
    payload = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@runtime_checkable
class OCRProvider(Protocol):
    """Model-agnostic OCR provider contract emitting immutable L1 RawDocument."""

    @property
    def capabilities(self) -> ProviderCapabilities: ...

    def parse_document(
        self,
        source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        doc_id: str | None = None,
        **kwargs: Any,
    ) -> RawDocument: ...

    def normalize_to_raw_observation(
        self,
        raw_payload: Any,
        *,
        doc_id: str,
    ) -> RawDocument: ...


_PROVIDER_REGISTRY: dict[str, Callable[..., OCRProvider]] = {}
_PROVIDER_ALIASES: dict[str, str] = {}


def register_provider(
    name: str,
    factory: Callable[..., OCRProvider],
    *,
    aliases: Sequence[str] = (),
) -> None:
    """Register an OCR provider factory by canonical name and optional aliases."""
    key = name.strip().lower()
    if not key:
        raise ValueError("Provider name cannot be empty")
    _PROVIDER_REGISTRY[key] = factory
    for alias in aliases:
        ak = alias.strip().lower()
        if ak:
            _PROVIDER_ALIASES[ak] = key


def resolve_provider(name: str, **kwargs: Any) -> OCRProvider:
    """Instantiate a registered OCR provider by name or alias."""
    key = (name or "").strip().lower()
    canonical = _PROVIDER_ALIASES.get(key, key)
    factory = _PROVIDER_REGISTRY.get(canonical)
    if factory is None:
        available = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise ValueError(f"Unknown OCR provider {name!r}; registered: [{available}]")
    return factory(**kwargs)


def list_providers() -> tuple[str, ...]:
    """Return sorted tuple of canonical registered provider names."""
    return tuple(sorted(_PROVIDER_REGISTRY.keys()))


def provider_aliases() -> dict[str, str]:
    """Return a copy of the alias -> canonical provider name mapping."""
    return dict(_PROVIDER_ALIASES)
