"""L2 PDF Evidence extraction and Layer-0 DocumentBlueprint."""

from paperforge_ocr.evidence.blueprint import (
    ROLE_CLASSES,
    BlueprintAnalysis,
    build_document_blueprint,
    count_h_rules_in_box,
    decode_macro_zones,
    detect_split_paragraph_continuations,
    extract_pdf_native_hints,
    extract_pdf_style,
    has_separator_between,
    infer_authoritative_heading_level,
    norm_box,
    overlaps_table_band,
    parse_pdf_native_hints_raw,
    xy_cut_plus_order,
)
from paperforge_ocr.evidence.float_regions import compute_pair_float_features, propose_float_regions
from paperforge_ocr.evidence.pdf_spans import (
    backfill_missing_text_from_pdf,
    backfill_span_metadata_from_pdf,
    extract_document_evidence,
    extract_page_evidence,
    extract_pdf_lines_normalized,
    extract_pdf_spans_for_block,
    pdf_lines_from_evidences,
)

__all__ = [
    "BlueprintAnalysis",
    "ROLE_CLASSES",
    "backfill_missing_text_from_pdf",
    "backfill_span_metadata_from_pdf",
    "build_document_blueprint",
    "compute_pair_float_features",
    "count_h_rules_in_box",
    "decode_macro_zones",
    "detect_split_paragraph_continuations",
    "extract_document_evidence",
    "extract_page_evidence",
    "extract_pdf_lines_normalized",
    "extract_pdf_native_hints",
    "extract_pdf_spans_for_block",
    "extract_pdf_style",
    "has_separator_between",
    "infer_authoritative_heading_level",
    "norm_box",
    "overlaps_table_band",
    "parse_pdf_native_hints_raw",
    "pdf_lines_from_evidences",
    "propose_float_regions",
    "xy_cut_plus_order",
]
