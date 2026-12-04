"""Phase 4 pure L5 projection exporters (GFM Markdown, indexes, structure tree)."""

from paperforge_ocr.export.indexes import (
    build_role_index,
    build_structure_tree,
    extract_frontmatter_candidates,
)
from paperforge_ocr.export.markdown import (
    RenderOutput,
    build_render_map,
    render_figure_markdown,
    render_fulltext_markdown,
    render_table_markdown,
)

__all__ = [
    "RenderOutput",
    "build_render_map",
    "build_role_index",
    "build_structure_tree",
    "extract_frontmatter_candidates",
    "render_figure_markdown",
    "render_fulltext_markdown",
    "render_table_markdown",
]
