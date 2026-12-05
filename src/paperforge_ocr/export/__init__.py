"""Phase 4 pure L5 projection exporters (GFM Markdown, indexes, structure tree, generic projection)."""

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
from paperforge_ocr.export.project import (
    ProjectionResult,
    project_bundle,
)

__all__ = [
    "ProjectionResult",
    "RenderOutput",
    "build_render_map",
    "build_role_index",
    "build_structure_tree",
    "extract_frontmatter_candidates",
    "project_bundle",
    "render_figure_markdown",
    "render_fulltext_markdown",
    "render_table_markdown",
]
