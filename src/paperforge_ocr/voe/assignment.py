"""Stage 3B/3C constrained inference: typed-slot caption flow + child text.

Pure Python, zero scipy/external solvers. Caption assignment is an exact
min-cost flow (successive shortest augmenting paths via SPFA) on a small
per-page graph. Child text is deterministic best-owner allocation.
"""

from __future__ import annotations

import math
import re
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.schema import (
    CaptionEdgeScore,
    CaptionSlotKind,
    CaptionUnit,
    ChildTextRef,
    ObjectProfile,
    PageEvidenceBundle,
    TextCandidate,
)

__all__ = [
    "DocumentNumberingPrior",
    "ObjectCluster",
    "assign_child_texts",
    "assign_page_captions",
]

try:  # Phase-3 peer module; frozen contract duplicated only until it lands.
    from paperforge_ocr.voe.grouping import ObjectCluster
except Exception:  # pragma: no cover - replaced when grouping.py lands

    @dataclass(frozen=True, slots=True)
    class ObjectCluster:  # type: ignore[no-redef]
        cluster_id: str
        page: int
        bbox: BBox
        assets: tuple[Any, ...]
        embedded_asset_ids: tuple[str, ...] = ()
        profile: ObjectProfile = field(default_factory=ObjectProfile)
        float_region_ids: tuple[str, ...] = ()
        grouping_reasons: tuple[str, ...] = ()
        recognizer_tags: tuple[str, ...] = ()


try:
    from paperforge_ocr.voe.doc_prior import DocumentNumberingPrior
except Exception:  # pragma: no cover - replaced when doc_prior.py lands

    @dataclass(frozen=True, slots=True)
    class DocumentNumberingPrior:  # type: ignore[no-redef]
        expected_numbers_by_kind_ns: Mapping[tuple[str, str], frozenset[int]] = field(
            default_factory=dict
        )
        continuation_links: Mapping[tuple[int, str], tuple[int, str]] = field(
            default_factory=dict
        )
        caption_prior_deltas: Mapping[tuple[int, str], float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Exact min-cost flow (SPFA successive shortest augmenting path)
# ---------------------------------------------------------------------------


@dataclass
class _Edge:
    to: int
    rev: int
    cap: int
    cost: float


def _solve_min_cost_flow(
    n_nodes: int,
    edges: Sequence[tuple[int, int, int, float]],
    source: int,
    sink: int,
    flow: int,
) -> list[tuple[int, int, int, float]]:
    """Return used forward edges ``(u, v, flow, cost)`` for exact min-cost flow.

    Deterministic: SPFA relaxes in insertion order with strict ``<`` (ties keep
    the earlier path). Handles negative forward costs (no negative cycles here).
    """
    graph: list[list[_Edge]] = [[] for _ in range(n_nodes)]
    for u, v, cap, cost in edges:
        graph[u].append(_Edge(v, len(graph[v]), int(cap), float(cost)))
        graph[v].append(_Edge(u, len(graph[u]) - 1, 0, -float(cost)))
    sent = 0
    while sent < flow:
        dist = [math.inf] * n_nodes
        prev_node = [-1] * n_nodes
        prev_edge = [-1] * n_nodes
        inqueue = [False] * n_nodes
        dist[source] = 0.0
        queue: deque[int] = deque([source])
        inqueue[source] = True
        while queue:
            u = queue.popleft()
            inqueue[u] = False
            for ei, e in enumerate(graph[u]):
                if e.cap > 0 and dist[u] + e.cost < dist[e.to] - 1e-12:
                    dist[e.to] = dist[u] + e.cost
                    prev_node[e.to] = u
                    prev_edge[e.to] = ei
                    if not inqueue[e.to]:
                        queue.append(e.to)
                        inqueue[e.to] = True
        if dist[sink] == math.inf:
            break
        add = flow - sent
        v = sink
        while v != source:
            add = min(add, graph[prev_node[v]][prev_edge[v]].cap)
            v = prev_node[v]
        v = sink
        while v != source:
            e = graph[prev_node[v]][prev_edge[v]]
            e.cap -= add
            graph[v][e.rev].cap += add
            v = prev_node[v]
        sent += add
    used: list[tuple[int, int, int, float]] = []
    for u in range(n_nodes):
        for e in graph[u]:
            rev_cap = graph[e.to][e.rev].cap
            if rev_cap > 0 and e.cost == -graph[e.to][e.rev].cost:
                used.append((u, e.to, rev_cap, e.cost))
    return used


# ---------------------------------------------------------------------------
# Geometry helpers
# ---------------------------------------------------------------------------

_Rect = tuple[float, float, float, float]
_BODY_ROLES = frozenset({"body_paragraph", "paragraph", "abstract_body", "reference_item", "body"})


def _rect(box: BBox) -> _Rect:
    return (float(box.x0), float(box.y0), float(box.x1), float(box.y1))


def _gap(a: _Rect, b: _Rect) -> float:
    dx = max(0.0, max(a[0] - b[2], b[0] - a[2]))
    dy = max(0.0, max(a[1] - b[3], b[1] - a[3]))
    return math.hypot(dx, dy)


def _hoverlap(a: _Rect, b: _Rect) -> float:
    inter = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    denom = min(a[2] - a[0], b[2] - b[0])
    return inter / denom if denom > 0 else 0.0


def _overlap_area(a: _Rect, b: _Rect) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _area(r: _Rect) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _clamp01(v: float) -> float:
    return 0.0 if v < 0.0 else 1.0 if v > 1.0 else v


def _body_rects(bundle: PageEvidenceBundle) -> list[_Rect]:
    rects: list[_Rect] = []
    for blk in bundle.text_blocks:
        role = (blk.current_role or blk.seed_role or "").strip().lower()
        text = blk.text or ""
        if role in _BODY_ROLES and len(text) > 80:
            rects.append(_rect(blk.bbox))
    return rects


def _wall_penalty(cap: _Rect, clu: _Rect, walls: Sequence[_Rect]) -> float:
    count = 0
    for w in walls:
        if _overlap_area(w, cap) > 0 or _overlap_area(w, clu) > 0:
            continue
        cy = (w[1] + w[3]) * 0.5
        if min(cap[1], clu[1]) - 1e-9 <= cy <= max(cap[3], clu[3]) + 1e-9:
            if _hoverlap(w, cap) >= 0.2 and _hoverlap(w, clu) >= 0.2:
                count += 1
    return -0.18 * count


def _bbox_list(box: BBox) -> list[float]:
    return [float(box.x0), float(box.y0), float(box.x1), float(box.y1)]


def _cluster_profile(cluster: Any) -> ObjectProfile:
    prof = getattr(cluster, "profile", None)
    return prof if isinstance(prof, ObjectProfile) else ObjectProfile()


def _cluster_is_table_html(cluster: Any) -> bool:
    prof = _cluster_profile(cluster)
    if prof.representation == "html_table":
        return True
    return any(bool(getattr(a, "has_table_html", False)) for a in getattr(cluster, "assets", ()))


def _dict_block(block_id: str, page: int, box: BBox, text: str, **extra: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "block_id": block_id,
        "page": page,
        "bbox": _bbox_list(box),
        "text": text,
        "role": "",
        "raw_label": "",
        "page_width": 1.0,
        "page_height": 1.0,
    }
    out.update(extra)
    return out


def _raw_lookup(
    bundle: PageEvidenceBundle, raw_page_blocks: Sequence[Mapping[str, Any]]
) -> dict[str, Mapping[str, Any]]:
    lookup: dict[str, Mapping[str, Any]] = {}
    for row in raw_page_blocks:
        bid = row.get("block_id")
        if bid is not None:
            lookup.setdefault(str(bid), row)
    for blk in (*bundle.text_blocks, *bundle.visual_blocks):
        if blk.block_id not in lookup:
            lookup[blk.block_id] = _dict_block(
                blk.block_id,
                blk.page,
                blk.bbox,
                blk.text or "",
                role=blk.current_role or blk.seed_role or "",
                raw_label=blk.raw_label or "",
            )
    return lookup


def _cluster_dict(cluster: Any, lookup: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    assets = tuple(getattr(cluster, "assets", ()) or ())
    first = assets[0] if assets else None
    bid = first.source_block_ids[0] if first is not None and first.source_block_ids else ""
    if bid and bid in lookup:
        return dict(lookup[bid])
    box: BBox = cluster.bbox
    return _dict_block(
        bid or str(cluster.cluster_id),
        int(cluster.page),
        box,
        "",
        raw_label=getattr(first, "raw_label", "") if first is not None else "",
        role="table_html" if _cluster_is_table_html(cluster) else "figure_asset",
        has_table_html=_cluster_is_table_html(cluster),
    )


def _arbiter_scores(
    arbiter: Any,
    page: int,
    caption: CaptionUnit,
    cluster: Any,
    lookup: Mapping[str, Mapping[str, Any]],
    page_blocks: list[dict[str, Any]],
) -> float | None:
    """One ML score for (caption, cluster) across ALL cluster assets."""
    if arbiter is None:
        return None
    cap_row = lookup.get(caption.source_block_ids[0]) if caption.source_block_ids else None
    cap_dict = dict(cap_row) if cap_row is not None else _dict_block(
        caption.source_block_ids[0] if caption.source_block_ids else caption.caption_id,
        caption.page,
        caption.bbox,
        caption.text,
        role="figure_caption" if _caption_kind(caption) != "table" else "table_caption",
    )
    asset_dicts: list[dict[str, Any]] = []
    for a in getattr(cluster, "assets", ()) or ():
        for bid in getattr(a, "source_block_ids", ()) or ():
            if bid in lookup:
                asset_dicts.append(dict(lookup[bid]))
    if not asset_dicts:
        asset_dicts = [_cluster_dict(cluster, lookup)]
    try:
        cap_k = _caption_kind(caption)
        if cap_k == "table":
            fn = getattr(arbiter, "score_table_caption_match_batch", None)
            if callable(fn):
                res = fn(page, [(cap_dict, asset_dicts)], page_blocks)
                if res and res[0] is not None:
                    return float(res[0])
        fn = getattr(arbiter, "score_caption_match_batch", None)
        if callable(fn):
            res = fn(page, [(cap_dict, asset_dicts)], page_blocks)
            if res and res[0] is not None:
                return float(res[0])
    except Exception:
        return None
    return None


def _caption_kind(caption: CaptionUnit) -> str | None:
    ref = caption.caption_ref
    return ref.kind if ref is not None else None


def _doc_delta(doc_prior: Any, caption: CaptionUnit, cluster: Any) -> float:
    deltas = getattr(doc_prior, "caption_prior_deltas", None) or {}
    kind = _caption_kind(caption) or ""
    keys: tuple[tuple[int, str], ...] = (
        (int(caption.page), caption.caption_id),
        (int(caption.page), kind),
        (int(getattr(cluster, "page", caption.page)), caption.caption_id),
        (int(getattr(cluster, "page", caption.page)), kind),
        (int(caption.page), str(getattr(cluster, "cluster_id", ""))),
    )
    for key in keys:
        if key in deltas:
            return max(-0.12, min(0.12, float(deltas[key])))
    return 0.0


_SLOTS: tuple[CaptionSlotKind, ...] = ("primary_caption", "secondary_description", "continuation")
_SLOT_CAP: dict[CaptionSlotKind, int] = {
    "primary_caption": 1,
    "secondary_description": 1,
    "continuation": 2,
}


def _eligible_slots(caption: CaptionUnit) -> tuple[tuple[CaptionSlotKind, float], ...]:
    ref = caption.caption_ref
    if ref is not None and ref.is_continuation:
        return (("continuation", 0.05),)
    if ref is not None:
        return (("primary_caption", 0.05),)
    if caption.slot_hint == "continuation":
        return (("continuation", 0.03), ("secondary_description", 0.0))
    if caption.slot_hint == "secondary_description":
        return (("secondary_description", 0.05), ("primary_caption", 0.0))
    # Unnumbered: primary preferred alone, secondary available via global flow
    # (e.g. formal label on top + descriptive sentence below same cluster).
    return (("primary_caption", 0.03), ("secondary_description", 0.0))


def _semantic_adj(caption: CaptionUnit, cluster: Any) -> float:
    kind = _caption_kind(caption)
    prof = _cluster_profile(cluster)
    prof_kind = prof.semantic_kind
    table_html = _cluster_is_table_html(cluster)
    table_prob = float(prof.kind_probs.get("table", 0.0))
    effective = prof_kind
    if effective == "unknown" and table_html:
        effective = "table"
    if kind is None or effective == "unknown":
        return 0.0
    if kind == effective:
        return 0.18
    if {kind, effective} == {"figure", "table"}:
        # Single-table Figure stays soft (-0.12); Table caption onto non-table image/chart is strongly discouraged.
        if kind == "figure" and table_html:
            return -0.12
        if kind == "table" and not table_html and table_prob < 0.35:
            return -0.45
        return -0.22
    if kind == "table" and effective in ("chart", "plate", "scheme") and not table_html and table_prob < 0.35:
        return -0.45
    if kind in ("figure", "chart", "plate") and effective in ("figure", "chart", "plate", "scheme"):
        return 0.06
    if kind == "scheme" and effective == "figure":
        return 0.04
    return -0.15
def _score_caption(
    caption: CaptionUnit,
    cluster: Any,
    slot: CaptionSlotKind,
    slot_bonus: float,
    *,
    ml: float | None,
    doc_prior: Any,
    walls: Sequence[_Rect],
) -> CaptionEdgeScore:
    cap_r, clu_r = _rect(caption.bbox), _rect(cluster.bbox)
    gap = _gap(cap_r, clu_r)
    prox = math.exp(-gap / 0.08)
    hover = _hoverlap(cap_r, clu_r)
    kind = _caption_kind(caption) or _cluster_profile(cluster).semantic_kind
    above = cap_r[3] <= clu_r[1] + 0.005
    below = cap_r[1] >= clu_r[3] - 0.005
    if kind == "table":
        direction = 0.15 if above else -0.05 if below else 0.0
    else:
        direction = 0.12 if below else 0.05 if above else 0.02
    wall = _wall_penalty(cap_r, clu_r, walls)
    geom = 0.55 * prox + 0.30 * hover + direction + wall + 0.05 * caption.style_consistency
    sem = _semantic_adj(caption, cluster)
    delta = _doc_delta(doc_prior, caption, cluster)
    if ml is not None:
        base = 0.45 * _clamp01(geom) + 0.55 * _clamp01(ml)
    else:
        base = geom
    prob = _clamp01(base + sem + delta + slot_bonus + 0.03 * caption.style_consistency)
    factors = {
        "geom_proximity": _clamp01(prox),
        "edge_gap": gap,
        "horizontal_overlap": hover,
        "direction_bonus": direction,
        "wall_penalty": wall,
        "semantic_adj": sem,
        "slot_bonus": slot_bonus,
        "ml_score": -1.0 if ml is None else _clamp01(ml),
        "style_consistency": caption.style_consistency,
    }
    return CaptionEdgeScore(
        caption_id=caption.caption_id,
        cluster_id=str(cluster.cluster_id),
        slot=slot,
        probability=prob,
        doc_prior_delta=delta,
        factors=factors,
    )


def assign_page_captions(
    bundle: PageEvidenceBundle,
    clusters: Sequence[ObjectCluster],
    captions: Sequence[CaptionUnit],
    doc_prior: DocumentNumberingPrior,
    raw_page_blocks: Sequence[Mapping[str, Any]],
    *,
    arbiter: Any = None,
    match_threshold: float = 0.50,
) -> tuple[dict[str, list[tuple[CaptionUnit, CaptionEdgeScore]]], list[CaptionUnit]]:
    clusters = tuple(clusters)
    captions = tuple(captions)
    if not captions:
        return {}, []
    lookup = _raw_lookup(bundle, raw_page_blocks)
    page_blocks = [dict(r) for r in lookup.values()]
    walls = _body_rects(bundle)
    # Node layout: 0=source, 1=sink, then captions, slots, unmatched.
    src, sink = 0, 1
    cap0 = 2
    slot0 = cap0 + len(captions)
    unmatched_node = slot0 + 3 * len(clusters)
    n_nodes = unmatched_node + 1
    edges: list[tuple[int, int, int, float]] = []
    scores: dict[tuple[int, int, CaptionSlotKind], CaptionEdgeScore] = {}
    for ci, caption in enumerate(captions):
        edges.append((src, cap0 + ci, 1, 0.0))
        is_tbl_cand = (
            _caption_kind(caption) == "table"
            or any(
                _cluster_is_table_html(c) and _gap(_rect(caption.bbox), _rect(c.bbox)) <= 0.08
                for c in clusters
            )
        )
        if caption.is_formal:
            cap_thresh = float(match_threshold)
        elif is_tbl_cand:
            cap_thresh = max(float(match_threshold), 0.52)
        else:
            cap_thresh = max(float(match_threshold), 0.62)
        edges.append((cap0 + ci, unmatched_node, 1, -cap_thresh))
        for ki, cluster in enumerate(clusters):
            ml = _arbiter_scores(arbiter, bundle.page, caption, cluster, lookup, page_blocks)
            for slot, bonus in _eligible_slots(caption):
                score = _score_caption(
                    caption, cluster, slot, bonus,
                    ml=ml, doc_prior=doc_prior, walls=walls,
                )
                if score.probability <= 0.02:
                    continue
                scores[(ci, ki, slot)] = score
                edges.append((cap0 + ci, slot0 + 3 * ki + _SLOTS.index(slot), 1, -score.probability))
    for ki in range(len(clusters)):
        for si, slot in enumerate(_SLOTS):
            edges.append((slot0 + 3 * ki + si, sink, _SLOT_CAP[slot], 0.0))
    edges.append((unmatched_node, sink, len(captions), 0.0))
    used = _solve_min_cost_flow(n_nodes, edges, src, sink, len(captions))
    assigned: dict[str, list[tuple[CaptionUnit, CaptionEdgeScore]]] = {}
    matched_caption_idx: set[int] = set()
    for u, v, _flow, _cost in used:
        if not (cap0 <= u < cap0 + len(captions)):
            continue
        if not (slot0 <= v < slot0 + 3 * len(clusters)):
            continue
        ci = u - cap0
        rel = v - slot0
        ki, si = divmod(rel, 3)
        score = scores.get((ci, ki, _SLOTS[si]))
        if score is None:
            continue
        matched_caption_idx.add(ci)
        assigned.setdefault(str(clusters[ki].cluster_id), []).append((captions[ci], score))
    for k in list(assigned.keys()):
        lst = assigned[k]
        lst.sort(key=lambda item: (_SLOTS.index(item[1].slot), item[0].bbox.y0, item[0].caption_id))
        # Keep secondary_description alongside a primary_caption ONLY when primary is a short
        # header label (e.g. "Figure 5") OR secondary is a long (>=25) caption on opposite side.
        prim = [item for item in lst if item[1].slot == "primary_caption"]
        if prim:
            p_cap = prim[0][0]
            p_short = len(str(p_cap.text or "").strip()) <= 36
            clu_obj = next((c for c in clusters if str(c.cluster_id) == k), None)
            kept = []
            for cap_item, sc_item in lst:
                if sc_item.slot != "secondary_description":
                    kept.append((cap_item, sc_item))
                    continue
                sec_txt = str(cap_item.text or "").strip()
                opp_side = False
                if clu_obj is not None:
                    p_above = p_cap.bbox.y1 <= clu_obj.bbox.y0 + 0.01
                    s_below = cap_item.bbox.y0 >= clu_obj.bbox.y1 - 0.01
                    p_below = p_cap.bbox.y0 >= clu_obj.bbox.y1 - 0.01
                    s_above = cap_item.bbox.y1 <= clu_obj.bbox.y0 + 0.01
                    opp_side = (p_above and s_below) or (p_below and s_above)
                if len(sec_txt) >= 25 and (p_short or opp_side):
                    kept.append((cap_item, sc_item))
                else:
                    # Release back so Stage 3C child text assignment can absorb short legend keys
                    for ci_idx, orig_c in enumerate(captions):
                        if orig_c.caption_id == cap_item.caption_id:
                            matched_caption_idx.discard(ci_idx)
                            break
            assigned[k] = kept
    ordered_assigned = {k: assigned[k] for k in sorted(assigned) if assigned[k]}
    unmatched = [c for i, c in enumerate(captions) if i not in matched_caption_idx]
    return ordered_assigned, unmatched


def assign_cross_page_captions(
    unmatched_clusters: Sequence[ObjectCluster],
    unmatched_captions: Sequence[CaptionUnit],
    doc_prior: DocumentNumberingPrior,
    *,
    min_cluster_area: float = 0.14,
    min_score: float = 0.55,
) -> tuple[dict[str, list[tuple[CaptionUnit, CaptionEdgeScore]]], list[CaptionUnit]]:
    """Bounded adjacent-page (|delta_page| == 1) Min-Cost Flow pairing for full-page floats."""
    elig_clusters = [
        c for c in unmatched_clusters
        if (float(c.bbox.width) * float(c.bbox.height)) >= min_cluster_area
    ]
    elig_caps = [
        cap for cap in unmatched_captions
        if cap.is_formal and cap.caption_ref is not None and cap.caption_ref.number is not None
    ]
    if not elig_clusters or not elig_caps:
        return {}, list(unmatched_captions)
    src, sink = 0, 1
    cap0 = 2
    clu0 = cap0 + len(elig_caps)
    unm_node = clu0 + len(elig_clusters)
    n_nodes = unm_node + 1
    edges: list[tuple[int, int, int, float]] = []
    scores: dict[tuple[int, int], CaptionEdgeScore] = {}
    for ci, cap in enumerate(elig_caps):
        edges.append((src, cap0 + ci, 1, 0.0))
        edges.append((cap0 + ci, unm_node, 1, -float(min_score)))
        cap_kind = _caption_kind(cap)
        for ki, clu in enumerate(elig_clusters):
            dpg = int(cap.page) - int(clu.page)
            if abs(dpg) != 1:
                continue
            prof = _cluster_profile(clu)
            is_tbl_clu = prof.semantic_kind == "table" or _cluster_is_table_html(clu)
            if cap_kind == "table" and not is_tbl_clu:
                continue
            if cap_kind != "table" and is_tbl_clu and cap_kind != "figure":
                continue
            area = float(clu.bbox.width) * float(clu.bbox.height)
            dir_bonus = 0.14 if dpg == 1 else 0.06
            area_bonus = min(0.25, area * 0.45)
            delta = _doc_delta(doc_prior, cap, clu)
            prob = _clamp01(0.45 + dir_bonus + area_bonus + delta)
            if prob < min_score:
                continue
            sc = CaptionEdgeScore(
                caption_id=cap.caption_id,
                cluster_id=str(clu.cluster_id),
                slot="primary_caption",
                probability=prob,
                doc_prior_delta=delta,
                factors={"cross_page_delta": float(dpg), "cluster_area": area},
            )
            scores[(ci, ki)] = sc
            edges.append((cap0 + ci, clu0 + ki, 1, -prob))
    for ki in range(len(elig_clusters)):
        edges.append((clu0 + ki, sink, 1, 0.0))
    edges.append((unm_node, sink, len(elig_caps), 0.0))
    used = _solve_min_cost_flow(n_nodes, edges, src, sink, len(elig_caps))
    assigned: dict[str, list[tuple[CaptionUnit, CaptionEdgeScore]]] = {}
    matched_cap_ids: set[str] = set()
    for u, v, _flow, _cost in used:
        if cap0 <= u < cap0 + len(elig_caps) and clu0 <= v < clu0 + len(elig_clusters):
            ci = u - cap0
            ki = v - clu0
            sc = scores.get((ci, ki))
            if sc is not None:
                cap = elig_caps[ci]
                matched_cap_ids.add(cap.caption_id)
                assigned.setdefault(str(elig_clusters[ki].cluster_id), []).append((cap, sc))
    remaining = [c for c in unmatched_captions if c.caption_id not in matched_cap_ids]
    return assigned, remaining


# ---------------------------------------------------------------------------
# Sub-Solver 3C — child text best-owner allocation
# ---------------------------------------------------------------------------

_ABBREV_RE = re.compile(r"^\W*\*?\s*[A-Za-z][A-Za-z0-9]{0,5}\s*=\s*.+", re.S)
_NOTE_RE = re.compile(r"^(notes?|footnote)\b", re.I)
_PVAL_RE = re.compile(r"^\*\s*p\s*[<>≤≥]")
_LEGEND_START_RE = re.compile(r"^[\s◇◆○●■□•▪▸►◦*-]+")


def _is_sentence(text: str) -> bool:
    t = text.strip()
    return bool(re.search(r"[.!?]\s*$", t)) and len(t.split()) > 6


def _classify_child(
    cand: TextCandidate, cluster: Any, contain: float, gap: float, hover: float
) -> tuple[str, float]:
    text = (cand.text or "").strip()
    prof = _cluster_profile(cluster)
    is_table = prof.semantic_kind == "table" or _cluster_is_table_html(cluster)
    below = cand.bbox.y0 >= cluster.bbox.y1 - 0.005
    cue = 0.0
    abbrev = bool(_ABBREV_RE.match(text))
    note = bool(_NOTE_RE.match(text) or _PVAL_RE.match(text))
    if abbrev:
        cue = max(cue, 0.9)
    if note:
        cue = max(cue, 0.85)
    if contain > 0.5:
        return "inner_text", max(cue, 0.8 + 0.2 * contain)
    if is_table and below and gap <= 0.10 and hover >= 0.25:
        if abbrev:
            return "abbreviation", max(cue, 0.75)
        return "table_note", max(cue, 0.65)
    if (
        not is_table
        and gap <= 0.08
        and len(text) <= 45
        and not _is_sentence(text)
        and (_LEGEND_START_RE.match(text) or hover >= 0.3)
    ):
        return "legend_key", max(cue, 0.7)
    if gap <= 0.05 and (cand.style_deviates_from_body or "inner" in cand.candidate_role.lower()):
        return "inner_text", 0.6
    return "inner_text", cue


def _inner_ml(
    arbiter: Any,
    page: int,
    cand: TextCandidate,
    cluster: Any,
    lookup: Mapping[str, Mapping[str, Any]],
    page_blocks: list[dict[str, Any]],
) -> float | None:
    if arbiter is None:
        return None
    fn = getattr(arbiter, "score_inner_text_batch", None)
    if not callable(fn):
        return None
    row = lookup.get(cand.block_id)
    cand_dict = dict(row) if row is not None else _dict_block(
        cand.block_id, cand.page, cand.bbox, cand.text, role=cand.candidate_role
    )
    matched_assets = [
        {"block_id": bid, "page": int(getattr(a, "page", page))}
        for a in getattr(cluster, "assets", ()) or ()
        for bid in getattr(a, "source_block_ids", ()) or ()
    ]
    _cb = cluster.bbox
    _is_norm = all(0.0 <= v <= 1.0 for v in (_cb.x0, _cb.y0, _cb.x1, _cb.y1))
    _pw = float(cand_dict.get("page_width") or 0.0)
    _ph = float(cand_dict.get("page_height") or 0.0)
    if _is_norm and _pw > 1.0 and _ph > 1.0:
        _cb_out = [_cb.x0 * _pw, _cb.y0 * _ph, _cb.x1 * _pw, _cb.y1 * _ph]
        _fw, _fh = _pw, _ph
    else:
        _cb_out = _bbox_list(_cb)
        _fw = 1.0 if _is_norm else (_pw or 1200.0)
        _fh = 1.0 if _is_norm else (_ph or 1600.0)
    fig_obj: dict[str, Any] = {
        "matched_assets": matched_assets,
        "cluster_bbox": _cb_out,
        "page_width": _fw,
        "page_height": _fh,
    }
    try:
        res = fn(page, [cand_dict], fig_obj, page_blocks)
        if res and res[0] is not None:
            return float(res[0])
    except Exception:
        return None
    return None


def assign_child_texts(
    bundle: PageEvidenceBundle,
    clusters: Sequence[ObjectCluster],
    assigned_captions: Mapping[str, Sequence[tuple[CaptionUnit, CaptionEdgeScore]]],
    text_candidates: Sequence[TextCandidate],
    raw_page_blocks: Sequence[Mapping[str, Any]],
    *,
    arbiter: Any = None,
) -> dict[str, list[ChildTextRef]]:
    clusters = tuple(clusters)
    if not clusters or not text_candidates:
        return {}
    claimed: set[tuple[int, str]] = set()
    for pairs in assigned_captions.values():
        for cap, _score in pairs:
            for _bid in cap.source_block_ids:
                claimed.add((int(cap.page), str(_bid)))
    lookup = _raw_lookup(bundle, raw_page_blocks)
    page_blocks = [dict(r) for r in lookup.values()]
    out: dict[str, list[ChildTextRef]] = {}
    cands = sorted(
        (c for c in text_candidates if (int(c.page), str(c.block_id)) not in claimed),
        key=lambda c: (round(c.bbox.y0, 4), round(c.bbox.x0, 4), c.block_id),
    )
    for cand in cands:
        cand_r = _rect(cand.bbox)
        best: tuple[float, float, str, str, float] | None = None  # -score, gap, cluster, kind, score
        for cluster in clusters:
            asset_rects = [_rect(a.bbox) for a in getattr(cluster, "assets", ()) or ()] or [_rect(cluster.bbox)]
            cand_area = _area(cand_r)
            # Measure containment & gap against INDIVIDUAL asset bboxes, NEVER the giant cluster union bbox!
            contain = max(
                (_overlap_area(cand_r, ar) / cand_area if cand_area > 0 else 0.0)
                for ar in asset_rects
            )
            gap = min(_gap(cand_r, ar) for ar in asset_rects)
            hover = max(_hoverlap(cand_r, ar) for ar in asset_rects)
            if gap > 0.14 and contain <= 0.0:
                continue
            if len((cand.text or "").strip()) >= 85 and _is_sentence(cand.text or "") and contain < 0.70:
                continue
            kind, cue = _classify_child(cand, cluster, contain, gap, hover)
            geom = _clamp01(
                0.45 * math.exp(-gap / 0.08) + 0.30 * contain + 0.25 * hover + 0.25 * cue - 0.05
            )
            ml = _inner_ml(arbiter, bundle.page, cand, cluster, lookup, page_blocks)
            score = _clamp01(0.45 * geom + 0.55 * ml) if ml is not None else geom
            thresh = 0.52 if ml is not None else 0.58
            entry = (-score, gap, str(cluster.cluster_id), kind, score)
            if score >= thresh and (best is None or entry < best):
                best = entry
        if best is None:
            continue
        kind = best[3]
        out.setdefault(best[2], []).append(
            ChildTextRef(
                block_id=cand.block_id,
                page=cand.page,
                attachment_kind=kind,  # type: ignore[arg-type]
                confidence=best[4],
            )
        )
    for lst in out.values():
        lst.sort(key=lambda r: r.block_id)
    return {k: out[k] for k in sorted(out)}
