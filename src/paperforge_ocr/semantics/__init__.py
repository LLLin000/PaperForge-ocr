"""ML-First semantic seed roles, structural gates, decisions, and normalization."""

from paperforge_ocr.semantics.decisions import (
    DECISION_STATUSES,
    collect_decisions,
    record_decision,
    strip_decision_logs,
    summarize_decisions,
    to_decision_records,
    write_decision_log,
)
from paperforge_ocr.semantics.gates import (
    build_document_abstract_span,
    evaluate_structural_gate,
)
from paperforge_ocr.semantics.normalize import (
    DocumentStructure,
    _inventory_claimed_roles,
    _reassert_claimed_roles,
    _sync_render_index_defaults,
    post_match_normalize,
    pre_match_normalize,
)
from paperforge_ocr.semantics.seed_roles import (
    CANDIDATE_ROLES,
    RoleAssignment,
    annotate_cover_page_drop,
    assign_seed_role,
    assign_seed_roles,
    has_figure_prefix,
    has_nonpreproof_cover_page_one,
    has_preproof_cover_page_one,
    has_table_prefix,
    is_preproof_marker,
    merge_adjacent_headings,
)

__all__ = [
    "CANDIDATE_ROLES",
    "DECISION_STATUSES",
    "DocumentStructure",
    "RoleAssignment",
    "_inventory_claimed_roles",
    "_reassert_claimed_roles",
    "_sync_render_index_defaults",
    "annotate_cover_page_drop",
    "assign_seed_role",
    "assign_seed_roles",
    "build_document_abstract_span",
    "collect_decisions",
    "evaluate_structural_gate",
    "has_figure_prefix",
    "has_nonpreproof_cover_page_one",
    "has_preproof_cover_page_one",
    "has_table_prefix",
    "is_preproof_marker",
    "merge_adjacent_headings",
    "post_match_normalize",
    "pre_match_normalize",
    "record_decision",
    "strip_decision_logs",
    "summarize_decisions",
    "to_decision_records",
    "write_decision_log",
]
