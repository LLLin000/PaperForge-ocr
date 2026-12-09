"""Scientific OCR Gold Evaluation, Dual-VLM Consensus, Anti-Swallow Gate, and Error Gallery."""

from __future__ import annotations

from .evidence import (
    EVIDENCE_TIERS,
    METRIC_EVIDENCE_REGISTRY,
    format_evidence_badge,
)
from .manifest import build_run_manifest, file_sha256

__all__ = [
    "EVIDENCE_TIERS",
    "METRIC_EVIDENCE_REGISTRY",
    "build_run_manifest",
    "file_sha256",
    "format_evidence_badge",
]
