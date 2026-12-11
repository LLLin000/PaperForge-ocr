"""PaperForge-ocr: standalone academic document parsing and arbitration engine."""

from paperforge_ocr.export import ProjectionResult, project_bundle
from paperforge_ocr.runtime import (
    BundleResult,
    EngineOptions,
    derive_document,
    parse_document,
)
from paperforge_ocr.storage import DocumentBundle
from paperforge_ocr.versioning import (
    HAS_SIGNAL_FINGERPRINT,
    SIGNAL_BITS,
    SIGNAL_MASKS,
    compute_paper_signal_flags,
    derive_signal_flags_from_health,
    get_stage_versions,
    get_upgrade_rules,
    load_engine_manifest,
)

__version__ = "0.1.5"

__all__ = [
    "BundleResult",
    "DocumentBundle",
    "EngineOptions",
    "HAS_SIGNAL_FINGERPRINT",
    "ProjectionResult",
    "SIGNAL_BITS",
    "SIGNAL_MASKS",
    "__version__",
    "compute_paper_signal_flags",
    "derive_document",
    "derive_signal_flags_from_health",
    "get_stage_versions",
    "get_upgrade_rules",
    "load_engine_manifest",
    "parse_document",
    "project_bundle",
]
