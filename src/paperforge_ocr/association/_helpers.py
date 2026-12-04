"""Shared association helpers and ArbiterProtocol contract.

Consolidates ``resource_page`` and ``match_role`` in a single module and defines
the typing protocol for Layer-2 ML arbitration without coupling to ``arbiter/``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol, runtime_checkable

from paperforge_ocr.evidence.blueprint import (
    count_h_rules_in_box,
    has_separator_between,
    overlaps_table_band,
)
from paperforge_ocr.ir.layers import PageVectorLayout


def resource_page(block: Mapping[str, Any]) -> int | None:
    """Extract 1-based page number from a block or group dict (``page`` or ``page_num``)."""
    page = block.get("page")
    if page is None:
        page = block.get("page_num")
    if page is None:
        return None
    try:
        return int(page)
    except (TypeError, ValueError):
        return None


def match_role(block: Mapping[str, Any]) -> str:
    """Resolve the role used during matching: ``role_candidate`` > ``role`` > ``seed_role``."""
    return str(block.get("role_candidate") or block.get("role") or block.get("seed_role") or "")


def infer_page_dims(
    blocks: Sequence[Mapping[str, Any]],
    *,
    default_width: float = 1200.0,
    default_height: float = 1600.0,
) -> tuple[float, float]:
    """Infer ``(page_width, page_height)`` from block metadata or bounding boxes."""
    max_x = 0.0
    max_y = 0.0
    for b in blocks:
        pw = float(b.get("page_width", 0.0) or 0.0)
        ph = float(b.get("page_height", 0.0) or 0.0)
        if pw > 1.0 and ph > 1.0:
            return (pw, ph)
        bb = b.get("bbox") or b.get("block_bbox")
        if isinstance(bb, (list, tuple)) and len(bb) >= 4:
            max_x = max(max_x, float(bb[2]))
            max_y = max(max_y, float(bb[3]))
    if 0.0 < max_x <= 1.0 and 0.0 < max_y <= 1.0:
        return (1.0, 1.0)
    return (
        max(1.0, max_x) if max_x > 1.0 else default_width,
        max(1.0, max_y) if max_y > 1.0 else default_height,
    )


@runtime_checkable
class ArbiterProtocol(Protocol):
    """Unified Layer-2 ML arbitration interface consumed by Phase 3 association."""

    mode: str

    def prepare_document(self, structured_blocks: list[dict[str, Any]]) -> Any: ...

    def get_blueprint(self) -> Any: ...

    def get_page_vector_layout(self, page: int) -> PageVectorLayout | None: ...

    def score_same_figure_batch(
        self,
        page: int,
        pairs: list[tuple[dict[str, Any], dict[str, Any]]],
        page_blocks: list[dict[str, Any]],
    ) -> list[float] | None: ...

    def score_caption_match_batch(
        self,
        page: int,
        items: list[tuple[dict[str, Any], list[dict[str, Any]]]],
        page_blocks: list[dict[str, Any]],
    ) -> list[float | None] | None: ...

    def score_inner_text_batch(
        self,
        page: int,
        text_blocks: list[dict[str, Any]],
        figure: dict[str, Any],
        page_blocks: list[dict[str, Any]],
    ) -> list[float] | None: ...

    def score_assets_real_figure_batch(
        self,
        page: int,
        assets: list[dict[str, Any]],
        page_blocks: list[dict[str, Any]],
        total_pages: int = 1,
    ) -> list[float] | None: ...

    def score_assets_is_table_batch(
        self,
        page: int,
        assets: list[dict[str, Any]],
        page_blocks: list[dict[str, Any]],
        vlayout: PageVectorLayout | None = None,
    ) -> list[float] | None: ...

    def record_shadow_event(self, event: dict[str, Any]) -> None: ...


def resolve_arbiter_method(arbiter: Any, *names: str) -> Any | None:
    """Return the first callable attribute matching ``names`` on ``arbiter``."""
    if arbiter is None:
        return None
    for name in names:
        fn = getattr(arbiter, name, None)
        if callable(fn):
            return fn
    return None


def vec_has_separator_between(vlayout: Any, box_a: Any, box_b: Any) -> bool:
    """Check whether ``vlayout`` contains a vector rule separating ``box_a`` and ``box_b``."""
    if vlayout is None:
        return False
    method = getattr(vlayout, "has_separator_between", None)
    if callable(method):
        return bool(method(box_a, box_b))
    if isinstance(vlayout, PageVectorLayout):
        return has_separator_between(vlayout, box_a, box_b)
    return False


def vec_overlaps_table_band(vlayout: Any, box: Any) -> bool:
    """Check whether ``box`` overlaps a distilled three-line table band."""
    if vlayout is None:
        return False
    method = getattr(vlayout, "overlaps_table_band", None)
    if callable(method):
        return bool(method(box))
    if isinstance(vlayout, PageVectorLayout):
        return overlaps_table_band(vlayout, box)
    return False


def vec_count_h_rules_in_box(vlayout: Any, box: Any) -> int:
    """Count horizontal vector rules spanning inside ``box``."""
    if vlayout is None:
        return 0
    method = getattr(vlayout, "count_h_rules_in_box", None)
    if callable(method):
        return int(method(box))
    if isinstance(vlayout, PageVectorLayout):
        return count_h_rules_in_box(vlayout, box)
    return 0


def bp_fig_anchor_pages(bp: Any) -> dict[int, int]:
    """Extract PDF figure named-destination anchor pages from BlueprintAnalysis or IR DocumentBlueprint."""
    if bp is None:
        return {}
    anchors = getattr(bp, "pdf_fig_anchor_pages", None)
    if anchors:
        return dict(anchors)
    hints = getattr(bp, "native_hints", None)
    if hints is not None:
        fig_anchors = getattr(hints, "fig_anchor_pages", None)
        if fig_anchors:
            return dict(fig_anchors)
    return {}


def bp_table_anchor_pages(bp: Any) -> dict[int, int]:
    """Extract PDF table named-destination anchor pages from BlueprintAnalysis or IR DocumentBlueprint."""
    if bp is None:
        return {}
    anchors = getattr(bp, "pdf_table_anchor_pages", None)
    if anchors:
        return dict(anchors)
    hints = getattr(bp, "native_hints", None)
    if hints is not None:
        tbl_anchors = getattr(hints, "table_anchor_pages", None)
        if tbl_anchors:
            return dict(tbl_anchors)
    return {}


def record_arbiter_event(arbiter: Any, event: dict[str, Any]) -> None:
    """Safely record an arbitration event if ``arbiter.record_shadow_event`` exists."""
    fn = resolve_arbiter_method(arbiter, "record_shadow_event")
    if fn is not None:
        fn(event)
