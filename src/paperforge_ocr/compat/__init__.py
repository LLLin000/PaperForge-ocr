"""Opt-in downstream host compatibility exporters (zero core engine coupling)."""

from paperforge_ocr.compat.paperforge_v2 import (
    V2_RESULT_HASH_ARTIFACTS,
    V2ExportResult,
    export_paperforge_v2,
)

__all__ = [
    "V2ExportResult",
    "V2_RESULT_HASH_ARTIFACTS",
    "export_paperforge_v2",
]
