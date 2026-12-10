"""Soft float-region proposals (VOE Phase 1 / P0-C).

Pure-Python, deterministic, <2 ms/page typical. Reads an immutable
``PageEvidenceBundle`` and emits ``FloatRegionProposal`` objects used
*strictly* as soft ML features — never as hard vetoes. Never mutates input.

Method: gather visual seeds (PDF images, non-tiny vector rects/paths,
vector-layout bands/frames, visual blocks), cluster seeds that are
spatially proximate/aligned and not separated by a confirmed prose wall
or a full-width horizontal separator rule, expand each cluster by a
small whitespace cushion clipped against prose walls / page margins,
then score exact coverages. Clusters require visual/graphic support, so
margins, inter-column gutters and paragraph gaps never become regions.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.voe.schema import (
    ColumnContext,
    EvidenceBlock,
    FloatRegionProposal,
    PageEvidenceBundle,
)

_Rect = tuple[float, float, float, float]  # x0, y0, x1, y1

_CUSHION = 0.012
_GAP = 0.06
_GAP_ALIGNED = 0.09
_ALIGN_TOL = 0.012
_NON_PROSE_TOKENS = (
    "caption",
    "header",
    "footer",
    "footnote",
    "label",
    "title",
    "heading",
    "chrome",
    "noise",
)


@dataclass(frozen=True, slots=True)
class _Seed:
    rect: _Rect
    kind: str  # "image" | "path" | "band" | "frame" | "vrect" | "visual"
    sid: str | None


def _clamp(bbox: BBox) -> _Rect | None:
    x0 = min(max(float(bbox.x0), 0.0), 1.0)
    y0 = min(max(float(bbox.y0), 0.0), 1.0)
    x1 = min(max(float(bbox.x1), 0.0), 1.0)
    y1 = min(max(float(bbox.y1), 0.0), 1.0)
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _area(r: _Rect) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _inter(a: _Rect, b: _Rect) -> _Rect | None:
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


def _union_area(rects: Sequence[_Rect]) -> float:
    """Exact union area via X-sweep + merged Y-intervals (O(N^2), sub-ms)."""
    valid = [r for r in rects if r[2] > r[0] and r[3] > r[1]]
    if not valid:
        return 0.0
    if len(valid) == 1:
        return _area(valid[0])
    xs = sorted({r[0] for r in valid} | {r[2] for r in valid})
    total = 0.0
    for i in range(len(xs) - 1):
        x0, x1 = xs[i], xs[i + 1]
        dx = x1 - x0
        if dx <= 0.0:
            continue
        mx = (x0 + x1) * 0.5
        intervals = sorted((r[1], r[3]) for r in valid if r[0] <= mx <= r[2])
        if not intervals:
            continue
        cur_y0, cur_y1 = intervals[0]
        covered_y = 0.0
        for y0, y1 in intervals[1:]:
            if y0 <= cur_y1:
                if y1 > cur_y1:
                    cur_y1 = y1
            else:
                covered_y += cur_y1 - cur_y0
                cur_y0, cur_y1 = y0, y1
        covered_y += cur_y1 - cur_y0
        total += dx * covered_y
    return total

def _coverage(region: _Rect, rects: Sequence[_Rect]) -> float:
    ra = _area(region)
    if ra <= 0.0:
        return 0.0
    clipped = [c for r in rects if (c := _inter(region, r)) is not None]
    return min(1.0, _union_area(clipped) / ra)


def _is_prose_wall(block: EvidenceBlock) -> bool:
    if block.is_visual or block.bbox.is_empty:
        return False
    role = f"{block.seed_role} {block.current_role} {block.raw_label}".lower()
    if any(tok in role for tok in _NON_PROSE_TOKENS):
        return False
    text = block.text.strip()
    words = len(text.split())
    if words == 0:
        return False
    if ("body" in role or "paragraph" in role) and len(text) >= 30 and words >= 5:
        return True
    w, h = block.bbox.width, block.bbox.height
    # Long text run, or a multi-word block of prose-like extent. Short
    # panel labels / captions stay below both bars and don't fracture floats.
    if len(text) >= 100 and words >= 15:
        return True
    return len(text) >= 60 and words >= 10 and h >= 0.02 and w >= 0.15


def _overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _separated(a: _Rect, b: _Rect, wall: _Rect) -> bool:
    """True if `wall` lies strictly between a and b on one axis and
    substantially overlaps both boxes on the perpendicular axis."""
    # Horizontal wall between vertically stacked boxes.
    low, high = (a, b) if a[3] <= b[1] else (b, a)
    if low[3] <= wall[1] + 1e-9 and wall[3] <= high[1] + 1e-9:
        if (
            _overlap_len(wall[0], wall[2], low[0], low[2])
            >= 0.5 * min(low[2] - low[0], wall[2] - wall[0])
            and _overlap_len(wall[0], wall[2], high[0], high[2])
            >= 0.5 * min(high[2] - high[0], wall[2] - wall[0])
        ):
            return True
    # Vertical wall between side-by-side boxes.
    low, high = (a, b) if a[2] <= b[0] else (b, a)
    if low[2] <= wall[0] + 1e-9 and wall[2] <= high[0] + 1e-9:
        if (
            _overlap_len(wall[1], wall[3], low[1], low[3])
            >= 0.5 * min(low[3] - low[1], wall[3] - wall[1])
            and _overlap_len(wall[1], wall[3], high[1], high[3])
            >= 0.5 * min(high[3] - high[1], wall[3] - wall[1])
        ):
            return True
    return False


def _proximate(a: _Rect, b: _Rect) -> bool:
    dx = max(b[0] - a[2], a[0] - b[2], 0.0)
    dy = max(b[1] - a[3], a[1] - b[3], 0.0)
    if dx == 0.0 and dy == 0.0:
        return True
    aligned = (
        abs(a[0] - b[0]) <= _ALIGN_TOL
        or abs(a[2] - b[2]) <= _ALIGN_TOL
        or abs(a[1] - b[1]) <= _ALIGN_TOL
        or abs(a[3] - b[3]) <= _ALIGN_TOL
    )
    thr = _GAP_ALIGNED if aligned else _GAP
    return dx <= thr and dy <= thr


def _gather_seeds(bundle: PageEvidenceBundle) -> list[_Seed]:
    seeds: list[_Seed] = []
    for img in bundle.pdf_images:
        r = _clamp(img.visible_bbox)
        if r and (r[2] - r[0]) >= 0.005 and (r[3] - r[1]) >= 0.005:
            seeds.append(_Seed(r, "image", img.source_obj_id))
    for p in bundle.pdf_paths:
        if p.kind not in ("rect", "path"):
            continue
        r = _clamp(p.bbox)
        if r and (r[2] - r[0]) >= 0.015 and (r[3] - r[1]) >= 0.015 and _area(r) >= 0.0004:
            seeds.append(_Seed(r, "path", p.source_obj_id))
    layout = bundle.vector_layout
    if layout is not None:
        for kind, boxes in (("band", layout.table_bands), ("frame", layout.figure_frames)):
            for bb in boxes:
                r = _clamp(bb)
                if r and (r[2] - r[0]) >= 0.015 and (r[3] - r[1]) >= 0.01:
                    seeds.append(_Seed(r, kind, None))
        for vr in layout.rects:
            r = _clamp(vr.bbox)
            if r and (r[2] - r[0]) >= 0.015 and (r[3] - r[1]) >= 0.015 and _area(r) >= 0.0004:
                seeds.append(_Seed(r, "vrect", None))
    for blk in bundle.visual_blocks:
        r = _clamp(blk.bbox)
        if r and (r[2] - r[0]) >= 0.005 and (r[3] - r[1]) >= 0.005:
            seeds.append(_Seed(r, "visual", blk.block_id))
    seeds.sort(key=lambda s: (round(s.rect[1], 4), round(s.rect[0], 4), round(s.rect[3], 4), round(s.rect[2], 4), s.kind, s.sid or ""))
    return seeds


def _vector_rects(bundle: PageEvidenceBundle) -> list[_Rect]:
    rects: list[_Rect] = []
    for p in bundle.pdf_paths:
        if p.kind in ("rect", "path"):
            if (r := _clamp(p.bbox)) is not None:
                rects.append(r)
    layout = bundle.vector_layout
    if layout is not None:
        for bb in (*layout.table_bands, *layout.figure_frames):
            if (r := _clamp(bb)) is not None:
                rects.append(r)
        for vr in layout.rects:
            if (r := _clamp(vr.bbox)) is not None:
                rects.append(r)
    return rects


def _separator_rects(bundle: PageEvidenceBundle) -> list[_Rect]:
    seps: list[_Rect] = []
    for p in bundle.pdf_paths:
        if p.kind == "h_rule":
            r = _clamp(p.bbox)
            if r and (r[2] - r[0]) >= 0.7:
                seps.append(r)
    layout = bundle.vector_layout
    if layout is not None:
        for rule in layout.h_rules:
            r = _clamp(rule.bbox)
            if r and (r[2] - r[0]) >= 0.7:
                seps.append(r)
    return seps


def _expand(rect: _Rect, walls: Sequence[_Rect], seps: Sequence[_Rect]) -> _Rect:
    x0 = max(0.0, rect[0] - _CUSHION)
    y0 = max(0.0, rect[1] - _CUSHION)
    x1 = min(1.0, rect[2] + _CUSHION)
    y1 = min(1.0, rect[3] + _CUSHION)
    for w in (*walls, *seps):
        if w[3] <= rect[1] and _overlap_len(w[0], w[2], x0, x1) > 0 and w[3] > y0:
            y0 = w[3]
        elif w[1] >= rect[3] and _overlap_len(w[0], w[2], x0, x1) > 0 and w[1] < y1:
            y1 = w[1]
        if w[2] <= rect[0] and _overlap_len(w[1], w[3], y0, y1) > 0 and w[2] > x0:
            x0 = w[2]
        elif w[0] >= rect[2] and _overlap_len(w[1], w[3], y0, y1) > 0 and w[0] < x1:
            x1 = w[0]
    # Monotonic guard: clipping must never invert the box.
    return (min(x0, rect[0]), min(y0, rect[1]), max(x1, rect[2]), max(y1, rect[3]))


def _whitespace_score(region: _Rect, text_rects: Sequence[_Rect]) -> float:
    mx0, my0 = max(0.0, region[0] - 0.025), max(0.0, region[1] - 0.025)
    mx1, my1 = min(1.0, region[2] + 0.025), min(1.0, region[3] + 0.025)
    ring_area = (mx1 - mx0) * (my1 - my0) - _area(region)
    if ring_area <= 0.0:
        return 0.0
    strips = [
        (mx0, my0, mx1, region[1]),
        (mx0, region[3], mx1, my1),
        (mx0, region[1], region[0], region[3]),
        (region[2], region[1], mx1, region[3]),
    ]
    covered = 0.0
    for s in strips:
        if _area(s) > 0:
            clipped = [c for t in text_rects if (c := _inter(s, t)) is not None]
            covered += _union_area(clipped)
    return min(1.0, max(0.0, 1.0 - covered / ring_area))


def _column_context(region: _Rect, columns: int) -> ColumnContext:
    w = region[2] - region[0]
    if w >= 0.8:
        return "full"
    if columns >= 2:
        cx = (region[0] + region[2]) * 0.5
        if cx < 0.5 and region[2] <= 0.56:
            return "left"
        if cx >= 0.5 and region[0] >= 0.44:
            return "right"
        return "spanning"
    return "spanning"


def propose_float_regions(bundle: PageEvidenceBundle) -> tuple[FloatRegionProposal, ...]:
    """Propose soft float regions for one page. Input is never mutated."""
    seeds = _gather_seeds(bundle)
    if not seeds:
        return ()

    walls: list[_Rect] = []
    for blk in bundle.text_blocks:
        if _is_prose_wall(blk) and (r := _clamp(blk.bbox)) is not None:
            walls.append(r)
    seps = _separator_rects(bundle)
    barriers = (*walls, *seps)

    # Union-find over deterministically sorted seeds.
    parent = list(range(len(seeds)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            a, b = seeds[i].rect, seeds[j].rect
            if not _proximate(a, b):
                continue
            if any(_separated(a, b, w) for w in barriers):
                continue
            ri, rj = find(i), find(j)
            if ri != rj:
                parent[max(ri, rj)] = min(ri, rj)

    clusters: dict[int, list[_Seed]] = {}
    for i, s in enumerate(seeds):
        clusters.setdefault(find(i), []).append(s)

    image_rects: list[_Rect] = []
    image_ids: dict[str, _Rect] = {}
    for img in bundle.pdf_images:
        if (r := _clamp(img.visible_bbox)) is not None:
            image_rects.append(r)
            image_ids[img.source_obj_id] = r
    vector_rects = _vector_rects(bundle)
    text_rects: list[_Rect] = []
    visual_rects: dict[str, _Rect] = {}
    for blk in bundle.text_blocks:
        if (r := _clamp(blk.bbox)) is not None:
            text_rects.append(r)
    for blk in bundle.visual_blocks:
        if (r := _clamp(blk.bbox)) is not None:
            visual_rects[blk.block_id] = r

    proposals: list[tuple[_Rect, FloatRegionProposal]] = []
    for members in clusters.values():
        raw = (
            min(s.rect[0] for s in members),
            min(s.rect[1] for s in members),
            max(s.rect[2] for s in members),
            max(s.rect[3] for s in members),
        )
        region = _expand(raw, walls, seps)
        if _area(region) <= 0.0:
            continue
        img_cov = _coverage(region, image_rects)
        vec_cov = _coverage(region, vector_rects)
        sup_images = tuple(sorted(i for i, r in image_ids.items() if _inter(region, r)))
        sup_paths = tuple(
            sorted(
                p.source_obj_id
                for p in bundle.pdf_paths
                if p.kind in ("rect", "path")
                and (r := _clamp(p.bbox)) is not None
                and _inter(region, r)
            )
        )
        sup_blocks = tuple(sorted(b for b, r in visual_rects.items() if _inter(region, r)))
        # Reject whitespace-only boxes: need real visual/graphic support.
        if img_cov == 0.0 and vec_cov == 0.0 and not sup_blocks:
            continue
        if not (sup_images or sup_paths or sup_blocks):
            continue
        bbox = BBox(region[0], region[1], region[2], region[3], space=CoordinateSpace.PAGE_NORMALIZED)
        proposals.append(
            (
                region,
                FloatRegionProposal(
                    region_id="fr_tmp",  # placeholder, assigned after deterministic sort
                    page=bundle.page,
                    bbox=bbox,
                    image_coverage=img_cov,
                    vector_coverage=vec_cov,
                    text_density=_coverage(region, text_rects),
                    whitespace_score=_whitespace_score(region, text_rects),
                    column_context=_column_context(region, bundle.geometry.column_count_est),
                    supporting_image_ids=sup_images,
                    supporting_path_ids=sup_paths,
                    supporting_block_ids=sup_blocks,
                ),
            )
        )

    proposals.sort(key=lambda t: (round(t[0][1], 4), round(t[0][0], 4), round(t[0][3], 4), round(t[0][2], 4)))
    out: list[FloatRegionProposal] = []
    seen: dict[tuple[float, float, float, float], int] = {}
    for idx, (region, prop) in enumerate(proposals):
        key = (round(region[0], 4), round(region[1], 4), round(region[2], 4), round(region[3], 4))
        if key in seen:  # duplicate expanded box from overlapping seeds
            continue
        seen[key] = idx
        out.append(
            FloatRegionProposal(
                region_id=f"fr_p{bundle.page}_{len(out)}",
                page=prop.page,
                bbox=prop.bbox,
                image_coverage=prop.image_coverage,
                vector_coverage=prop.vector_coverage,
                text_density=prop.text_density,
                whitespace_score=prop.whitespace_score,
                column_context=prop.column_context,
                supporting_image_ids=prop.supporting_image_ids,
                supporting_path_ids=prop.supporting_path_ids,
                supporting_block_ids=prop.supporting_block_ids,
            )
        )
    return tuple(out)


def _containment(box: _Rect, region: _Rect) -> float:
    ba = _area(box)
    if ba <= 0.0:
        return 0.0
    inter = _inter(box, region)
    return (_area(inter) / ba) if inter else 0.0


def _host(box: _Rect, regions: Sequence[FloatRegionProposal]) -> tuple[FloatRegionProposal | None, float]:
    best: FloatRegionProposal | None = None
    best_c = 0.0
    for reg in regions:
        rr = _clamp(reg.bbox)
        if rr is None:
            continue
        cx, cy = (box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5
        c = _containment(box, rr)
        center_in = rr[0] <= cx <= rr[2] and rr[1] <= cy <= rr[3]
        if c > best_c or (center_in and best is None):
            if c > 0.0 or center_in:
                best, best_c = reg, max(c, best_c)
    return best, best_c


def compute_pair_float_features(
    box_a: BBox,
    box_b: BBox,
    regions: Sequence[FloatRegionProposal],
) -> dict[str, float]:
    """Soft pair features from float regions. Never a hard veto."""
    a = _clamp(box_a)
    b = _clamp(box_b)
    if a is None or b is None:
        return {
            "same_float_region_score": 0.0,
            "max_shared_region_iou": 0.0,
            "min_float_whitespace_score": 0.0,
            "shared_column_context_match": 0.0,
        }
    reg_a, ca = _host(a, regions)
    reg_b, cb = _host(b, regions)

    if reg_a is not None and reg_a is reg_b:
        same_score = 0.75 + 0.25 * min(ca if ca > 0 else 1.0, cb if cb > 0 else 1.0)
        shared_iou = 1.0
    elif reg_a is not None and reg_b is not None:
        ra, rb = _clamp(reg_a.bbox), _clamp(reg_b.bbox)
        inter = _inter(ra, rb) if ra and rb else None
        ia = _area(inter) if inter else 0.0
        denom = (_area(ra) + _area(rb) - ia) if ra and rb else 0.0
        shared_iou = ia / denom if denom > 0 else 0.0
        dx = max(b[0] - a[2], a[0] - b[2], 0.0)
        dy = max(b[1] - a[3], a[1] - b[3], 0.0)
        gap = max(dx, dy)
        same_score = 0.2 * math.exp(-gap / 0.03) if gap < 0.15 else 0.0
    else:
        shared_iou = 0.0
        inter = _inter(a, b)
        if inter:
            same_score = 0.5 * min(_area(inter) / _area(a), _area(inter) / _area(b))
        else:
            dx = max(b[0] - a[2], a[0] - b[2], 0.0)
            dy = max(b[1] - a[3], a[1] - b[3], 0.0)
            gap = max(dx, dy)
            same_score = 0.2 * math.exp(-gap / 0.03) if gap < 0.15 else 0.0

    ws = [r.whitespace_score for r in (reg_a, reg_b) if r is not None]
    min_ws = min(ws) if ws else 0.0

    if reg_a is not None and reg_b is not None:
        col_match = 1.0 if reg_a.column_context == reg_b.column_context else 0.0
    else:
        def _col(r: _Rect) -> str:
            if (r[2] - r[0]) >= 0.8:
                return "full"
            return "left" if (r[0] + r[2]) * 0.5 < 0.5 else "right"

        col_match = 1.0 if _col(a) == _col(b) else 0.0

    clip = lambda v: min(1.0, max(0.0, float(v)))  # noqa: E731
    return {
        "same_float_region_score": clip(same_score),
        "max_shared_region_iou": clip(shared_iou),
        "min_float_whitespace_score": clip(min_ws),
        "shared_column_context_match": clip(col_match),
    }
