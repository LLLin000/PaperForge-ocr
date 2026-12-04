"""Phase 3: Transactional PDF object cropping, inner_text expansion, and markdown materialization."""

from paperforge_ocr.materialization.math_text import normalize_ocr_math_text
from paperforge_ocr.materialization.objects import (
    CropResult,
    MaterializationCollisionError,
    MaterializationCommitError,
    MaterializationError,
    PageRenderContext,
    _build_object_tasks,
    _crop_asset_from_pdf,
    _finalize_cross_page_delivery,
    _recover_materialization_journal,
    crop_block_asset,
    extract_and_write_objects,
    render_figure_object_markdown,
    render_pdf_page_cached,
    render_table_object_markdown,
    render_workers_default,
)
from paperforge_ocr.materialization.table_format import table_html_to_lines

__all__ = [
    "CropResult",
    "MaterializationCollisionError",
    "MaterializationCommitError",
    "MaterializationError",
    "PageRenderContext",
    "_build_object_tasks",
    "_crop_asset_from_pdf",
    "_finalize_cross_page_delivery",
    "_recover_materialization_journal",
    "crop_block_asset",
    "extract_and_write_objects",
    "normalize_ocr_math_text",
    "render_figure_object_markdown",
    "render_pdf_page_cached",
    "render_table_object_markdown",
    "render_workers_default",
    "table_html_to_lines",
]
