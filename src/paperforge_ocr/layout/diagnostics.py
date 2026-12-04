"""Optional read-only geometry conflict diagnostics for layout ordering.

Pure diagnostic surface: reports `missing_geometry`, `bbox_overlap`, and
`cross_column_jump` observations without ever emitting HOLDs or mutating blocks.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from paperforge_ocr.evidence.blueprint import norm_box
from paperforge_ocr.layout.ordering import _bbox_tuple, _get, _page_dims

DIAG_MISSING_GEOMETRY = "missing_geometry"
DIAG_BBOX_OVERLAP = "bbox_overlap"
DIAG_CROSS_COLUMN_JUMP = "cross_column_jump"


@dataclass(frozen=True, slots=True)
class LayoutDiagnostic:
    """Single read-only geometry observation on a page."""

    page: int
    kind: str
    severity: str
    block_ids: tuple[str, ...]
    detail: str


def _iou_norm(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    if ix1 <= ix0 or iy1 <= iy0:
        return 0.0
    inter = (ix1 - ix0) * (iy1 - iy0)
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1e-9, area_a + area_b - inter)


def diagnose_page_layout(
    blocks: Sequence[Any],
    *,
    page: int = 1,
    overlap_iou_threshold: float = 0.25,
) -> tuple[LayoutDiagnostic, ...]:
    """Inspect a single ordered page for missing geometry, overlap, or cross-column jumps."""
    if not blocks:
        return ()

    pw, ph = _page_dims(blocks)
    diags: list[LayoutDiagnostic] = []
    normed: list[tuple[str, tuple[float, float, float, float], int]] = []

    for blk in blocks:
        bid = str(_get(blk, "block_id", "") or "")
        bb = _bbox_tuple(blk)
        if bb is None:
            diags.append(
                LayoutDiagnostic(
                    page=page,
                    kind=DIAG_MISSING_GEOMETRY,
                    severity="warn",
                    block_ids=(bid,),
                    detail="block bbox missing or degenerate",
                )
            )
            continue
        nb = norm_box(blk, pw, ph)
        w = nb[2] - nb[0]
        if w >= 0.58:
            col = 0
        elif nb[2] <= 0.53:
            col = -1
        elif nb[0] >= 0.47:
            col = 1
        else:
            col = 0
        normed.append((bid, nb, col))

    # Pairwise overlap check among non-container sibling blocks
    for i in range(len(normed)):
        bid_a, nb_a, _ = normed[i]
        for j in range(i + 1, len(normed)):
            bid_b, nb_b, _ = normed[j]
            iou = _iou_norm(nb_a, nb_b)
            if iou >= overlap_iou_threshold:
                diags.append(
                    LayoutDiagnostic(
                        page=page,
                        kind=DIAG_BBOX_OVERLAP,
                        severity="info",
                        block_ids=(bid_a, bid_b),
                        detail=f"iou={iou:.3f}",
                    )
                )

    # Cross-column ping-pong check (left -> right -> left without spanning band)
    seen_right_in_band = False
    prev_bid = ""
    for bid, _nb, col in normed:
        if col == 0:
            seen_right_in_band = False
        elif col == 1:
            seen_right_in_band = True
        elif col == -1 and seen_right_in_band:
            diags.append(
                LayoutDiagnostic(
                    page=page,
                    kind=DIAG_CROSS_COLUMN_JUMP,
                    severity="info",
                    block_ids=(prev_bid, bid),
                    detail="returned to left column after right column without spanning separator",
                )
            )
            seen_right_in_band = False
        prev_bid = bid

    return tuple(diags)


def diagnose_document_layout(blocks: Sequence[Any]) -> tuple[LayoutDiagnostic, ...]:
    """Run read-only layout diagnostics across every page of a document."""
    by_page: dict[int, list[Any]] = defaultdict(list)
    for b in blocks:
        by_page[int(_get(b, "page", 1) or 1)].append(b)
    out: list[LayoutDiagnostic] = []
    for pg in sorted(by_page):
        out.extend(diagnose_page_layout(by_page[pg], page=pg))
    return tuple(out)
