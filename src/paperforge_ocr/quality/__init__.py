"""Phase 4 quality health, 6-indicator readiness, feedback sidecar, and IR-native audit."""

from paperforge_ocr.quality.audit import (
    audit_bundle_consistency,
    consistency_report_to_dict,
    write_consistency_report,
)
from paperforge_ocr.quality.feedback import (
    SCHEMA_VERSION as FEEDBACK_SCHEMA_VERSION,
)
from paperforge_ocr.quality.feedback import (
    append_mark,
    read_feedback,
    resolve_human_validation,
    write_feedback,
)
from paperforge_ocr.quality.health import (
    audit_rendered_text_coverage,
    build_ocr_health,
    build_ocr_raw_integrity_health,
    build_span_coverage_health,
    to_health_summary,
)
from paperforge_ocr.quality.readiness import (
    DEFAULT_READINESS_POLICY,
    build_quality_indicators,
    compute_use_cases,
    evaluate_readiness,
    load_readiness_policy,
)

__all__ = [
    "DEFAULT_READINESS_POLICY",
    "FEEDBACK_SCHEMA_VERSION",
    "append_mark",
    "audit_bundle_consistency",
    "audit_rendered_text_coverage",
    "build_ocr_health",
    "build_ocr_raw_integrity_health",
    "build_quality_indicators",
    "build_span_coverage_health",
    "compute_use_cases",
    "consistency_report_to_dict",
    "evaluate_readiness",
    "load_readiness_policy",
    "read_feedback",
    "resolve_human_validation",
    "to_health_summary",
    "write_consistency_report",
    "write_feedback",
]
