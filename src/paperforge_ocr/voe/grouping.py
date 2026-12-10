"""Sub-Solver 3A: bounded deterministic asset grouping + structure recognizers.

Base algorithm is average-linkage agglomerative clustering with explicit
tie-breaking ``(-avg_score, min_cluster_id, max_cluster_id)`` where a
cluster's id-of-record during clustering is its smallest member proposal id
(deterministic regardless of input order).  Any confirmed ``hard_barrier``
pair across two clusters forbids their merge.  A soft 2-D grid completion
then merges aligned panel lattices (never hard-gated on float regions), and
pure plug-in recognizers tag composite forest plots, native tables,
multi-panel plates and scheme diagrams.

Pure Python; no external solver dependencies.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.voe.schema import (
    AssetProposal,
    CaptionUnit,
    FloatRegionProposal,
    ObjectProfile,
    PageEvidenceBundle,
    PairEdgeScore,
)

__all__ = [
    "ObjectCluster",
    "group_page_assets",
    "recognize_composite_forest_plots",
    "recognize_multipanel_plates",
    "recognize_scheme_diagrams",
    "recognize_table_structures",
]

_FILTERED_ROLES = frozenset({"decorative", "chrome_header", "watermark"})
_KIND_PRIORITY = ("table", "chart", "figure", "scheme", "plate", "unknown")


@dataclass(frozen=True, slots=True)
class ObjectCluster:
    cluster_id: str
    page: int
    bbox: BBox
    assets: tuple[AssetProposal, ...]
    embedded_asset_ids: tuple[str, ...] = ()
    profile: ObjectProfile = field(default_factory=ObjectProfile)
    float_region_ids: tuple[str, ...] = ()
    grouping_reasons: tuple[str, ...] = ()
    recognizer_tags: tuple[str, ...] = ()


# ---------------------------------------------------------------------------
# geometry helpers
# ---------------------------------------------------------------------------

def _rect(b: BBox) -> tuple[float, float, float, float]:
    return (float(b.x0), float(b.y0), float(b.x1), float(b.y1))


def _area(r: tuple[float, float, float, float]) -> float:
    return max(0.0, r[2] - r[0]) * max(0.0, r[3] - r[1])


def _inter_area(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    w = min(a[2], b[2]) - max(a[0], b[0])
    h = min(a[3], b[3]) - max(a[1], b[1])
    return w * h if w > 0 and h > 0 else 0.0


def _overlap_len(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _union_bbox(assets: Sequence[AssetProposal]) -> BBox:
    first = assets[0].bbox
    x0, y0, x1, y1 = float(first.x0), float(first.y0), float(first.x1), float(first.y1)
    for a in assets[1:]:
        x0, y0 = min(x0, a.bbox.x0), min(y0, a.bbox.y0)
        x1, y1 = max(x1, a.bbox.x1), max(y1, a.bbox.y1)
    return BBox(x0, y0, x1, y1, space=CoordinateSpace.PAGE_NORMALIZED)


def _feat(asset: AssetProposal, key: str) -> float:
    try:
        return float(asset.features.get(key, 0.0) or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _key(a: str, b: str) -> tuple[str, str]:
    return (a, b) if a <= b else (b, a)


def _edge_map(pair_edges: Sequence[PairEdgeScore]) -> dict[tuple[str, str], PairEdgeScore]:
    out: dict[tuple[str, str], PairEdgeScore] = {}
    for e in pair_edges:
        out.setdefault(_key(e.src_id, e.dst_id), e)
    return out


def _sorted_assets(assets: Sequence[AssetProposal]) -> tuple[AssetProposal, ...]:
    return tuple(sorted(assets, key=lambda a: (round(a.bbox.y0, 4), round(a.bbox.x0, 4), a.proposal_id)))


# ---------------------------------------------------------------------------
# profile derivation / cluster construction
# ---------------------------------------------------------------------------

def _derive_profile(
    assets: Sequence[AssetProposal],
    profiles: Mapping[str, ObjectProfile] | None,
) -> ObjectProfile:
    profs = [profiles.get(a.proposal_id) for a in assets] if profiles else []
    present = [p for p in profs if p is not None]
    if not present:
        return ObjectProfile()
    counts = Counter(p.semantic_kind for p in present)
    best_count = max(counts.values())
    semantic_kind = next(k for k in _KIND_PRIORITY if counts.get(k, 0) == best_count)
    reps = {p.representation for p in present}
    if len(reps) == 1:
        representation = next(iter(reps))
    elif "html_table" in reps and len(assets) > 1:
        representation = "mixed"
    else:
        representation = "mixed"
    kind_probs: dict[str, float] = {}
    role_probs: dict[str, float] = {}
    for p in present:
        for k, v in p.kind_probs.items():
            kind_probs[k] = kind_probs.get(k, 0.0) + float(v)
        for k, v in p.role_probs.items():
            role_probs[k] = role_probs.get(k, 0.0) + float(v)
    if present:
        kind_probs = {k: v / len(present) for k, v in kind_probs.items()}
        role_probs = {k: v / len(present) for k, v in role_probs.items()}
    return ObjectProfile(
        semantic_kind=semantic_kind,  # type: ignore[arg-type]
        representation=representation,  # type: ignore[arg-type]
        composition="single" if len(assets) == 1 else "multi_panel",
        role="scientific",
        kind_probs=kind_probs,
        role_probs=role_probs,
    )


def _make_cluster(
    assets: Sequence[AssetProposal],
    profiles: Mapping[str, ObjectProfile] | None,
    *,
    reasons: Sequence[str] = (),
    tags: Sequence[str] = (),
    embedded: Sequence[str] = (),
    profile: ObjectProfile | None = None,
) -> ObjectCluster:
    ordered = _sorted_assets(assets)
    float_ids = tuple(sorted({fid for a in ordered for fid in a.float_region_ids}))
    return ObjectCluster(
        cluster_id=min(a.proposal_id for a in ordered),
        page=ordered[0].page,
        bbox=_union_bbox(ordered),
        assets=ordered,
        embedded_asset_ids=tuple(sorted(set(embedded))),
        profile=profile if profile is not None else _derive_profile(ordered, profiles),
        float_region_ids=float_ids,
        grouping_reasons=tuple(dict.fromkeys(reasons)),
        recognizer_tags=tuple(dict.fromkeys(tags)),
    )


def _merge_clusters(a: ObjectCluster, b: ObjectCluster, *, reason: str,
                    profiles: Mapping[str, ObjectProfile] | None = None) -> ObjectCluster:
    return _make_cluster(
        (*a.assets, *b.assets),
        profiles,
        reasons=(*a.grouping_reasons, *b.grouping_reasons, reason),
        tags=(*a.recognizer_tags, *b.recognizer_tags),
        embedded=(*a.embedded_asset_ids, *b.embedded_asset_ids),
    )


def _min_id(cluster: ObjectCluster) -> str:
    return min(a.proposal_id for a in cluster.assets)


def _avg_score(a: ObjectCluster, b: ObjectCluster, edges: Mapping[tuple[str, str], PairEdgeScore]) -> float:
    """Top-k nearest-boundary average linkage (k=min(3, |A|*|B|)).

    Prevents far-corner dilution on dense 6-12 panel figures while remaining
    strictly blocked by any confirmed hard_barrier edge across A x B.
    """
    scores: list[float] = []
    for aa in a.assets:
        for bb in b.assets:
            e = edges.get(_key(aa.proposal_id, bb.proposal_id))
            scores.append(float(e.probability) if e is not None else 0.0)
    if not scores:
        return 0.0
    scores.sort(reverse=True)
    k = min(3, len(scores))
    return sum(scores[:k]) / k

def _has_barrier(a: ObjectCluster, b: ObjectCluster, edges: Mapping[tuple[str, str], PairEdgeScore]) -> bool:
    for aa in a.assets:
        for bb in b.assets:
            e = edges.get(_key(aa.proposal_id, bb.proposal_id))
            if e is not None and e.hard_barrier:
                return True
    return False


def _any_barrier(a: ObjectCluster, b: ObjectCluster, edges: Mapping[tuple[str, str], PairEdgeScore]) -> bool:
    return _has_barrier(a, b, edges)


# ---------------------------------------------------------------------------
# pre-merge when over max_nodes
# ---------------------------------------------------------------------------

class _UF:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, x: int) -> int:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, x: int, y: int) -> None:
        rx, ry = self.find(x), self.find(y)
        if rx != ry:
            self.p[max(rx, ry)] = min(rx, ry)


def _premerge_groups(assets: list[AssetProposal], max_nodes: int) -> list[tuple[AssetProposal, ...]]:
    """Deterministically pre-merge overlapping/contained fragments to <= max_nodes."""
    if len(assets) <= max_nodes:
        return [(a,) for a in assets]
    n = len(assets)
    pairs: list[tuple[float, str, str, int, int]] = []
    for i in range(n):
        ri = _rect(assets[i].bbox)
        for j in range(i + 1, n):
            rj = _rect(assets[j].bbox)
            inter = _inter_area(ri, rj)
            containment = inter / min(_area(ri), _area(rj)) if min(_area(ri), _area(rj)) > 0 else 0.0
            union_area = _area(ri) + _area(rj) - inter
            iou = inter / union_area if union_area > 0 else 0.0
            pairs.append((-max(containment, iou), assets[i].proposal_id, assets[j].proposal_id, i, j))
    pairs.sort()
    uf = _UF(n)

    def _count() -> int:
        return len({uf.find(k) for k in range(n)})

    for neg, _, _, i, j in pairs:
        if _count() <= max_nodes:
            break
        if -neg >= 0.5:  # overlapping / contained fragments only
            uf.union(i, j)
    # ponytail: if fragments still exceed the bound (pathological pages with
    # no overlaps), force-merge nearest groups by bbox gap until bounded.
    groups: dict[int, list[AssetProposal]] = {}
    for idx, a in enumerate(assets):
        groups.setdefault(uf.find(idx), []).append(a)
    group_list = list(groups.values())
    while len(group_list) > max_nodes:
        best: tuple[tuple[float, str, str], int, int] | None = None
        for i in range(len(group_list)):
            bi = _rect(_union_bbox(group_list[i]))
            for j in range(i + 1, len(group_list)):
                bj = _rect(_union_bbox(group_list[j]))
                dx = max(bj[0] - bi[2], bi[0] - bj[2], 0.0)
                dy = max(bj[1] - bi[3], bi[1] - bj[3], 0.0)
                gap = (dx * dx + dy * dy) ** 0.5
                id_i = min(a.proposal_id for a in group_list[i])
                id_j = min(a.proposal_id for a in group_list[j])
                cand = ((gap, id_i, id_j), i, j)
                if best is None or cand[0] < best[0]:
                    best = cand
        assert best is not None
        _, i, j = best
        group_list[i] = [*group_list[i], *group_list[j]]
        del group_list[j]
    return [tuple(g) for g in group_list]


# ---------------------------------------------------------------------------
# 2D grid completion (soft boosting, never a hard gate)
# ---------------------------------------------------------------------------

def _grid_rows(assets: Sequence[AssetProposal]) -> list[list[AssetProposal]]:
    ordered = sorted(assets, key=lambda a: (a.bbox.center[1], a.bbox.x0, a.proposal_id))
    rows: list[list[AssetProposal]] = []
    row_span: list[tuple[float, float]] = []
    for a in ordered:
        y0, y1 = float(a.bbox.y0), float(a.bbox.y1)
        placed = False
        for idx, (ry0, ry1) in enumerate(row_span):
            overlap = _overlap_len(y0, y1, ry0, ry1)
            min_h = min(y1 - y0, ry1 - ry0)
            center_diff = abs(a.bbox.center[1] - 0.5 * (ry0 + ry1))
            if (min_h > 0 and overlap / min_h >= 0.4) or center_diff <= 0.03:
                rows[idx].append(a)
                row_span[idx] = (min(ry0, y0), max(ry1, y1))
                placed = True
                break
        if not placed:
            rows.append([a])
            row_span.append((y0, y1))
    rows.sort(key=lambda r: (min(a.bbox.y0 for a in r), min(a.bbox.x0 for a in r)))
    return [sorted(r, key=lambda a: (a.bbox.x0, a.proposal_id)) for r in rows]


def _grid_completion(
    clusters: list[ObjectCluster],
    edges: Mapping[tuple[str, str], PairEdgeScore],
    profiles: Mapping[str, ObjectProfile] | None,
) -> list[ObjectCluster]:
    clusters = list(clusters)
    for _ in range(len(clusters) + 2):
        all_assets = [a for c in clusters for a in c.assets]
        rows = _grid_rows(all_assets)
        owner: dict[str, int] = {}
        for ci, c in enumerate(clusters):
            for a in c.assets:
                owner[a.proposal_id] = ci
        merged_any = False
        for ri in range(len(rows) - 1):
            top, bottom = rows[ri], rows[ri + 1]
            if len(top) != len(bottom) or len(top) < 2:
                continue
            aligned = True
            for ta, ba in zip(top, bottom, strict=True):
                if abs(float(ta.bbox.x0) - float(ba.bbox.x0)) > 0.05:
                    aligned = False
                    break
                if abs(ta.bbox.center[0] - ba.bbox.center[0]) > 0.05:
                    aligned = False
                    break
                wa, wb = ta.bbox.width, ba.bbox.width
                if wa > 0 and wb > 0 and not (0.55 <= wa / wb <= 1.8):
                    aligned = False
                    break
            if not aligned:
                continue
            top_y1 = max(a.bbox.y1 for a in top)
            bot_y0 = min(a.bbox.y0 for a in bottom)
            gap = float(bot_y0 - top_y1)
            if gap > 0.12 or gap < -0.02:
                continue
            involved_ids = {owner[a.proposal_id] for a in (*top, *bottom)}
            involved = [clusters[i] for i in sorted(involved_ids)]
            # Respect confirmed hard barriers between any two involved clusters.
            blocked = any(
                _any_barrier(involved[i], involved[j], edges)
                for i in range(len(involved))
                for j in range(i + 1, len(involved))
            )
            if blocked or len(involved) < 2:
                continue
            merged = involved[0]
            for other in involved[1:]:
                merged = _merge_clusters(merged, other, reason="grid_completion", profiles=profiles)
            rest = [c for ci, c in enumerate(clusters) if ci not in involved_ids]
            clusters = [*rest, merged]
            merged_any = True
            break
        if not merged_any:
            break
    return clusters


# ---------------------------------------------------------------------------
# Plug-in specialized structure recognizers (pure functions on clusters)
# ---------------------------------------------------------------------------

def _is_table_asset(asset: AssetProposal, profiles: Mapping[str, ObjectProfile] | None) -> bool:
    p = profiles.get(asset.proposal_id) if profiles else None
    if p is not None and p.semantic_kind == "table":
        return True
    return bool(asset.has_table_html) or _feat(asset, "has_table_html") >= 0.5 or _feat(asset, "raw_is_table") >= 0.5


def _is_chart_asset(asset: AssetProposal, profiles: Mapping[str, ObjectProfile] | None) -> bool:
    if _is_table_asset(asset, profiles):
        return False
    p = profiles.get(asset.proposal_id) if profiles else None
    if p is not None and p.semantic_kind in ("chart", "figure", "scheme", "plate"):
        return True
    return _feat(asset, "raw_is_chart") >= 0.5 or _feat(asset, "raw_is_image") >= 0.5


def _caption_ids_near(
    box: BBox, captions: Sequence[CaptionUnit], *, kinds: set[str], expand: float = 0.10,
) -> set[str]:
    out: set[str] = set()
    rx0, ry0, rx1, ry1 = box.x0 - expand, box.y0 - expand, box.x1 + expand, box.y1 + expand
    for cap in captions:
        ref = cap.caption_ref
        if ref is None or ref.kind not in kinds or ref.number is None:
            continue
        cb = cap.bbox
        if cb.x0 <= rx1 and rx0 <= cb.x1 and cb.y0 <= ry1 and ry0 <= cb.y1:
            out.add(cap.caption_id)
    return out


def _distinct_caption_claim(
    table_box: BBox, chart_box: BBox, captions: Sequence[CaptionUnit],
) -> bool:
    tbl_caps = _caption_ids_near(table_box, captions, kinds={"table"})
    # A real Table N caption on the table side means it is a standalone Table, never an embedded forest-plot table.
    if tbl_caps:
        return True
    fig_caps = _caption_ids_near(chart_box, captions, kinds={"figure", "chart", "scheme", "plate"})
    return bool(tbl_caps) and bool(fig_caps) and not (tbl_caps & fig_caps)


def _has_real_barrier(a: ObjectCluster, b: ObjectCluster, edges: Mapping[tuple[str, str], PairEdgeScore]) -> bool:
    for aa in a.assets:
        for bb in b.assets:
            e = edges.get(_key(aa.proposal_id, bb.proposal_id))
            if e is not None and e.hard_barrier and e.hard_barrier != "cross_modality_table_figure":
                return True
    return False


def _side_by_side(
    table_assets: Sequence[AssetProposal], chart_assets: Sequence[AssetProposal],
) -> bool:
    for ta in table_assets:
        for ca in chart_assets:
            overlap_h = _overlap_len(float(ta.bbox.y0), float(ta.bbox.y1), float(ca.bbox.y0), float(ca.bbox.y1))
            min_h = min(ta.bbox.height, ca.bbox.height)
            if min_h <= 0 or overlap_h / min_h < 0.55:
                continue
            dx = max(float(ca.bbox.x0) - float(ta.bbox.x1), float(ta.bbox.x0) - float(ca.bbox.x1), 0.0)
            if dx <= 0.06:
                return True
    return False

def _embedded_profile(cluster: ObjectCluster, profiles: Mapping[str, ObjectProfile] | None) -> ObjectProfile:
    base = _derive_profile(cluster.assets, profiles)
    return replace(base, semantic_kind="figure", representation="mixed", composition="embedded_table")


def recognize_composite_forest_plots(
    clusters: Sequence[ObjectCluster],
    captions: Sequence[CaptionUnit] = (),
    pair_edges: Sequence[PairEdgeScore] = (),
    profiles: Mapping[str, ObjectProfile] | None = None,
) -> tuple[ObjectCluster, ...]:
    """Merge/tag side-by-side ``table`` + ``chart`` composites (BVMXNWF6 pattern)."""
    edges = _edge_map(pair_edges)
    result: list[ObjectCluster] = []
    consumed: set[int] = set()

    # Pass 1: clusters already containing both sides (merged by base linkage).
    for idx, cl in enumerate(clusters):
        table_assets = [a for a in cl.assets if _is_table_asset(a, profiles)]
        chart_assets = [a for a in cl.assets if _is_chart_asset(a, profiles)]
        if not table_assets or not chart_assets:
            continue
        if not _side_by_side(table_assets, chart_assets):
            continue
        if _distinct_caption_claim(_union_bbox(table_assets), _union_bbox(chart_assets), captions):
            continue
        result.append(
            replace(
                cl,
                embedded_asset_ids=tuple(sorted(a.proposal_id for a in table_assets)),
                profile=_embedded_profile(cl, profiles),
                recognizer_tags=tuple(dict.fromkeys((*cl.recognizer_tags, "composite_forest_plot"))),
                grouping_reasons=tuple(dict.fromkeys((*cl.grouping_reasons, "composite_forest_plot"))),
            )
        )
        consumed.add(idx)

    # Pass 2: separate table cluster + chart cluster sharing a y-band.
    merged_into: dict[int, ObjectCluster] = {}
    used = consumed.copy()
    ordered_idx = sorted(range(len(clusters)), key=lambda i: _min_id(clusters[i]))
    for i in ordered_idx:
        if i in used or i in merged_into:
            continue
        ci = clusters[i]
        if _is_table_only(ci, profiles):
            chart_cl_idx = None
            for j in ordered_idx:
                if j == i or j in used or j in merged_into:
                    continue
                cj = clusters[j]
                if not _is_chart_only(cj, profiles):
                    continue
                if _has_real_barrier(ci, cj, edges):
                    continue
                if not _side_by_side(ci.assets, cj.assets):
                    continue
                if _distinct_caption_claim(ci.bbox, cj.bbox, captions):
                    continue
                chart_cl_idx = j
                break
            if chart_cl_idx is not None:
                cj = clusters[chart_cl_idx]
                merged = _make_cluster(
                    (*ci.assets, *cj.assets),
                    profiles,
                    reasons=(*ci.grouping_reasons, *cj.grouping_reasons, "composite_forest_plot"),
                    tags=(*ci.recognizer_tags, *cj.recognizer_tags, "composite_forest_plot"),
                    embedded=tuple(a.proposal_id for a in ci.assets if _is_table_asset(a, profiles)),
                )
                merged = replace(merged, profile=_embedded_profile(merged, profiles))
                merged_into[i] = merged
                used.add(i)
                used.add(chart_cl_idx)
    for idx, cl in enumerate(clusters):
        if idx in merged_into:
            result.append(merged_into[idx])
        elif idx not in used or idx in consumed:
            if idx not in consumed:
                result.append(cl)
    # Dedupe by member set just in case a consumed index slipped through.
    seen: set[frozenset[str]] = set()
    out: list[ObjectCluster] = []
    for cl in result:
        key = frozenset(a.proposal_id for a in cl.assets)
        if key not in seen:
            seen.add(key)
            out.append(cl)
    return tuple(out)


def _is_table_only(cl: ObjectCluster, profiles: Mapping[str, ObjectProfile] | None) -> bool:
    if not cl.assets:
        return False
    return all(_is_table_asset(a, profiles) for a in cl.assets) or (
        cl.profile.semantic_kind == "table" and not any(_is_chart_asset(a, profiles) for a in cl.assets)
    )


def _is_chart_only(cl: ObjectCluster, profiles: Mapping[str, ObjectProfile] | None) -> bool:
    if not cl.assets:
        return False
    if any(_is_table_asset(a, profiles) for a in cl.assets):
        return False
    return any(_is_chart_asset(a, profiles) for a in cl.assets) or cl.profile.semantic_kind in ("chart", "figure")


def recognize_table_structures(
    clusters: Sequence[ObjectCluster],
    profiles: Mapping[str, ObjectProfile] | None = None,
) -> tuple[ObjectCluster, ...]:
    """Tag native HTML / vector-rule tables as ``html_table`` + ``table_structure``."""
    out: list[ObjectCluster] = []
    for cl in clusters:
        if cl.profile.composition == "embedded_table":
            out.append(cl)
            continue
        is_table = any(_is_table_asset(a, profiles) for a in cl.assets) or cl.profile.semantic_kind == "table"
        has_rules = any(_feat(a, "h_rule_count") >= 2.0 for a in cl.assets)
        has_html = any(a.has_table_html or _feat(a, "has_table_html") >= 0.5 for a in cl.assets)
        if is_table and (has_html or has_rules or _feat(cl.assets[0], "raw_is_table") >= 0.5 if cl.assets else False):
            out.append(
                replace(
                    cl,
                    profile=replace(cl.profile, representation="html_table"),
                    recognizer_tags=tuple(dict.fromkeys((*cl.recognizer_tags, "table_structure"))),
                )
            )
        elif is_table and cl.profile.semantic_kind == "table":
            out.append(
                replace(
                    cl,
                    profile=replace(cl.profile, representation="html_table"),
                    recognizer_tags=tuple(dict.fromkeys((*cl.recognizer_tags, "table_structure"))),
                )
            )
        else:
            out.append(cl)
    return tuple(out)


def recognize_multipanel_plates(
    clusters: Sequence[ObjectCluster],
) -> tuple[ObjectCluster, ...]:
    """Tag non-embedded multi-asset clusters as ``multi_panel`` plates."""
    out: list[ObjectCluster] = []
    for cl in clusters:
        if len(cl.assets) >= 2 and cl.profile.composition != "embedded_table":
            out.append(
                replace(
                    cl,
                    profile=replace(cl.profile, composition="multi_panel"),
                    recognizer_tags=tuple(dict.fromkeys((*cl.recognizer_tags, "multipanel_plate"))),
                )
            )
        else:
            out.append(cl)
    return tuple(out)


def recognize_scheme_diagrams(
    clusters: Sequence[ObjectCluster],
    captions: Sequence[CaptionUnit] = (),
) -> tuple[ObjectCluster, ...]:
    """Tag vector/image clusters adjacent to ``Scheme``/``Chart`` captions."""
    out: list[ObjectCluster] = []
    for cl in clusters:
        near = _caption_ids_near(cl.bbox, captions, kinds={"scheme", "chart"})
        if near:
            out.append(
                replace(
                    cl,
                    recognizer_tags=tuple(dict.fromkeys((*cl.recognizer_tags, "scheme_diagram"))),
                )
            )
        else:
            out.append(cl)
    return tuple(out)


# ---------------------------------------------------------------------------
# group_page_assets (3A entry point)
# ---------------------------------------------------------------------------

def group_page_assets(
    bundle: PageEvidenceBundle,
    assets: Sequence[AssetProposal],
    profiles: Mapping[str, ObjectProfile],
    pair_edges: Sequence[PairEdgeScore],
    float_regions: Sequence[FloatRegionProposal],
    captions: Sequence[CaptionUnit] = (),
    *,
    max_nodes: int = 64,
    merge_threshold: float = 0.55,
) -> tuple[ObjectCluster, ...]:
    """Group one page's scientific assets into deterministic ``ObjectCluster``s."""
    kept = [
        a for a in assets
        if (profiles.get(a.proposal_id) is None or profiles[a.proposal_id].role not in _FILTERED_ROLES)
    ]
    if not kept:
        return ()
    edges = _edge_map(pair_edges)

    # Deterministic starting order independent of caller shuffle.
    kept_sorted = sorted(kept, key=lambda a: a.proposal_id)
    groups = _premerge_groups(kept_sorted, max(1, int(max_nodes)))
    clusters: list[ObjectCluster] = [
        _make_cluster(g, profiles, reasons=("premerged",) if len(g) > 1 else ())
        for g in groups
    ]

    # Average-linkage agglomerative clustering.
    while True:
        best: tuple[tuple[float, str, str], int, int] | None = None
        for i in range(len(clusters)):
            for j in range(i + 1, len(clusters)):
                if _has_barrier(clusters[i], clusters[j], edges):
                    continue
                avg = _avg_score(clusters[i], clusters[j], edges)
                if avg < merge_threshold:
                    continue
                ida, idb = sorted((_min_id(clusters[i]), _min_id(clusters[j])))
                cand = ((-avg, ida, idb), i, j)
                if best is None or cand[0] < best[0]:
                    best = cand
        if best is None:
            break
        _, i, j = best
        merged = _merge_clusters(clusters[i], clusters[j], reason="average_linkage", profiles=profiles)
        clusters = [c for k, c in enumerate(clusters) if k not in (i, j)]
        clusters.append(merged)

    clusters = _grid_completion(clusters, edges, profiles)
    clusters = list(recognize_composite_forest_plots(clusters, captions, tuple(pair_edges), profiles))
    clusters = list(recognize_table_structures(clusters, profiles))
    clusters = list(recognize_multipanel_plates(clusters))
    clusters = list(recognize_scheme_diagrams(clusters, captions))

    clusters.sort(key=lambda c: (round(float(c.bbox.y0), 4), round(float(c.bbox.x0), 4), c.cluster_id))
    out: list[ObjectCluster] = []
    for idx, cl in enumerate(clusters):
        out.append(replace(cl, cluster_id=f"clu_p{bundle.page}_{idx}"))
    return tuple(out)
