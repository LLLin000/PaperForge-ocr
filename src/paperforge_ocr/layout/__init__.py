"""Fast geometric layout ordering & read-only geometry diagnostics."""

from paperforge_ocr.layout.diagnostics import (
    DIAG_BBOX_OVERLAP,
    DIAG_CROSS_COLUMN_JUMP,
    DIAG_MISSING_GEOMETRY,
    LayoutDiagnostic,
    diagnose_document_layout,
    diagnose_page_layout,
)
from paperforge_ocr.layout.ordering import (
    merge_box_content,
    order_document_blocks,
    order_page_blocks,
    quantize_row_key,
    split_merged_heading_blocks,
)

__all__ = [
    "DIAG_BBOX_OVERLAP",
    "DIAG_CROSS_COLUMN_JUMP",
    "DIAG_MISSING_GEOMETRY",
    "LayoutDiagnostic",
    "diagnose_document_layout",
    "diagnose_page_layout",
    "merge_box_content",
    "order_document_blocks",
    "order_page_blocks",
    "quantize_row_key",
    "split_merged_heading_blocks",
]
