"""Tests for VOE Phase 3B-1: scoring, 3A grouping/recognizers, 3D doc prior."""

from __future__ import annotations

import random

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.doc_prior import compute_document_numbering_prior
from paperforge_ocr.voe.grouping import group_page_assets
from paperforge_ocr.voe.schema import (
    AssetProposal,
    CaptionRef,
    CaptionUnit,
    FloatRegionProposal,
    ObjectProfile,
    PageEvidenceBundle,
    PageGeometry,
    PairEdgeScore,
)
from paperforge_ocr.voe.scoring import score_asset_pair_edges, score_asset_profiles

LONG_BODY = (
    "This confirmed body paragraph discusses the experimental findings at "
    "length and occupies the full column width between the two graphics."
)


def _box(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1)


def _bundle(page: int = 1) -> PageEvidenceBundle:
    return PageEvidenceBundle(
        page=page, geometry=PageGeometry(page=page, width_pt=612.0, height_pt=792.0)
    )


def _asset(
    pid: str, box: BBox, *, raw_label: str = "image", has_table_html: bool = False,
    features: dict[str, float] | None = None,
) -> AssetProposal:
    feats = {"area_ratio": box.area}
    if features:
        feats.update(features)
    return AssetProposal(
        proposal_id=pid, page=1, bbox=box, source_block_ids=(f"blk_{pid}",),
        raw_label=raw_label, has_table_html=has_table_html, features=feats,
    )


def _profile(kind: str = "figure", rep: str = "raster", role: str = "scientific") -> ObjectProfile:
    return ObjectProfile(semantic_kind=kind, representation=rep, composition="single", role=role)


def _edge(a: str, b: str, p: float, barrier: str | None = None) -> PairEdgeScore:
    src, dst = (a, b) if a <= b else (b, a)
    return PairEdgeScore(src_id=src, dst_id=dst, probability=p, hard_barrier=barrier)


def _caption(cid: str, page: int, box: BBox, kind: str, number: int, *, cont: bool = False) -> CaptionUnit:
    return CaptionUnit(
        caption_id=cid, page=page, bbox=box, source_block_ids=(f"src_{cid}",),
        text=f"{kind} {number}.", caption_ref=CaptionRef(kind=kind, number=number, is_continuation=cont),
        is_formal=True,
    )


def _member_sets(clusters) -> list[tuple[str, ...]]:
    return sorted(tuple(sorted(a.proposal_id for a in c.assets)) for c in clusters)


PANELS = {
    "tl": _asset("P_tl", _box(0.08, 0.10, 0.46, 0.32)),
    "tr": _asset("P_tr", _box(0.52, 0.10, 0.90, 0.32)),
    "bl": _asset("P_bl", _box(0.08, 0.36, 0.46, 0.58)),
    "br": _asset("P_br", _box(0.52, 0.36, 0.90, 0.58)),
}


def _grid_edges() -> list[PairEdgeScore]:
    return [
        _edge("P_tl", "P_tr", 0.8), _edge("P_bl", "P_br", 0.8),
        _edge("P_tl", "P_bl", 0.2), _edge("P_tr", "P_br", 0.2),
        _edge("P_tl", "P_br", 0.05), _edge("P_tr", "P_bl", 0.05),
    ]


def _fig_profiles(*pids: str) -> dict[str, ObjectProfile]:
    return {pid: _profile("figure", "raster") for pid in pids}


# ---------------------------------------------------------------------------
# Determinism / tie-breaking under shuffled input
# ---------------------------------------------------------------------------

def test_average_linkage_deterministic_under_shuffle() -> None:
    assets = list(PANELS.values())
    profiles = _fig_profiles(*(a.proposal_id for a in assets))
    base = group_page_assets(_bundle(), assets, profiles, _grid_edges(), ())
    rng = random.Random(7)
    shuffled_assets = assets[:]
    shuffled_edges = _grid_edges()
    rng.shuffle(shuffled_assets)
    rng.shuffle(shuffled_edges)
    again = group_page_assets(_bundle(), shuffled_assets, profiles, shuffled_edges, ())
    assert _member_sets(base) == _member_sets(again)
    assert [c.cluster_id for c in base] == [c.cluster_id for c in again]
    assert [c.bbox for c in base] == [c.bbox for c in again]


# ---------------------------------------------------------------------------
# Confirmed prose wall blocks; arbitrary vector line does not
# ---------------------------------------------------------------------------

def _stack() -> tuple[AssetProposal, AssetProposal]:
    return (
        _asset("A_top", _box(0.10, 0.08, 0.90, 0.30)),
        _asset("B_bot", _box(0.10, 0.48, 0.90, 0.70)),
    )


def test_prose_wall_is_hard_barrier_and_blocks_grouping() -> None:
    top, bot = _stack()
    raw = [{"block_id": "wall", "text": LONG_BODY, "current_role": "body_paragraph",
            "bbox": [0.10, 0.34, 0.90, 0.44]}]
    edges = score_asset_pair_edges(_bundle(), [top, bot], (), raw)
    assert len(edges) == 1 and edges[0].hard_barrier == "prose_wall"
    clusters = group_page_assets(
        _bundle(), [top, bot], _fig_profiles(top.proposal_id, bot.proposal_id),
        [_edge(top.proposal_id, bot.proposal_id, 0.95, barrier="prose_wall")], (),
    )
    assert _member_sets(clusters) == [("A_top",), ("B_bot",)]


def test_vector_line_alone_is_not_a_barrier() -> None:
    top, bot = _stack()
    raw = [{"block_id": "rule", "text": "", "current_role": "table_rule",
            "bbox": [0.10, 0.38, 0.90, 0.385]}]
    edges = score_asset_pair_edges(_bundle(), [top, bot], (), raw)
    assert edges[0].hard_barrier is None
    clusters = group_page_assets(
        _bundle(), [top, bot], _fig_profiles(top.proposal_id, bot.proposal_id),
        [_edge(top.proposal_id, bot.proposal_id, 0.95)], (),
    )
    assert _member_sets(clusters) == [("A_top", "B_bot")]


def test_formal_caption_between_is_hard_barrier() -> None:
    top, bot = _stack()
    cap = _caption("cap_fig1", 1, _box(0.10, 0.34, 0.60, 0.40), "figure", 1)
    edges = score_asset_pair_edges(_bundle(), [top, bot], (), [], captions=[cap])
    assert edges[0].hard_barrier == "caption_separator"


# ---------------------------------------------------------------------------
# 2x2 SEM grid completion (VVKIB2EM Fig 10/14/17 pattern)
# ---------------------------------------------------------------------------

def test_2x2_grid_completion_merges_rows_despite_weak_diagonals() -> None:
    assets = list(PANELS.values())
    profiles = _fig_profiles(*(a.proposal_id for a in assets))
    clusters = group_page_assets(_bundle(), assets, profiles, _grid_edges(), ())
    assert len(clusters) == 1
    assert _member_sets(clusters) == [tuple(sorted(a.proposal_id for a in assets))]
    assert clusters[0].profile.composition == "multi_panel"
    assert "multipanel_plate" in clusters[0].recognizer_tags
    assert "grid_completion" in clusters[0].grouping_reasons


def test_2x2_grid_completion_with_singletons_no_float_region() -> None:
    assets = list(PANELS.values())
    profiles = _fig_profiles(*(a.proposal_id for a in assets))
    weak = [_edge(a, b, 0.05) for a, b in
            [("P_tl", "P_tr"), ("P_bl", "P_br"), ("P_tl", "P_bl"), ("P_tr", "P_br")]]
    clusters = group_page_assets(_bundle(), assets, profiles, weak, ())
    assert len(clusters) == 1
    assert clusters[0].profile.composition == "multi_panel"


# ---------------------------------------------------------------------------
# Composite forest plot (BVMXNWF6 pattern)
# ---------------------------------------------------------------------------

def test_composite_forest_plot_table_plus_chart() -> None:
    table = _asset("T_tbl", _box(0.08, 0.20, 0.42, 0.50), raw_label="table",
                   has_table_html=True, features={"raw_is_table": 1.0, "has_table_html": 1.0})
    chart = _asset("T_chart", _box(0.46, 0.20, 0.92, 0.50), raw_label="chart",
                   features={"raw_is_chart": 1.0})
    profiles = {
        "T_tbl": _profile("table", "html_table"),
        "T_chart": _profile("chart", "vector"),
    }
    clusters = group_page_assets(
        _bundle(), [table, chart], profiles,
        [_edge("T_tbl", "T_chart", 0.3)], (), captions=[],
    )
    assert len(clusters) == 1
    cl = clusters[0]
    assert cl.profile.composition == "embedded_table"
    assert cl.profile.semantic_kind == "figure"
    assert cl.profile.representation == "mixed"
    assert cl.embedded_asset_ids == ("T_tbl",)
    assert "composite_forest_plot" in cl.recognizer_tags


def test_distinct_table_and_figure_captions_block_composite() -> None:
    table = _asset("T_tbl", _box(0.08, 0.20, 0.42, 0.50), raw_label="table",
                   has_table_html=True, features={"raw_is_table": 1.0})
    chart = _asset("T_chart", _box(0.46, 0.20, 0.92, 0.50), raw_label="chart",
                   features={"raw_is_chart": 1.0})
    profiles = {"T_tbl": _profile("table", "html_table"), "T_chart": _profile("chart", "vector")}
    caps = [
        _caption("cap_tbl", 1, _box(0.08, 0.14, 0.42, 0.19), "table", 1),
        _caption("cap_fig", 1, _box(0.46, 0.14, 0.80, 0.19), "figure", 3),
    ]
    clusters = group_page_assets(
        _bundle(), [table, chart], profiles, [_edge("T_tbl", "T_chart", 0.3)], (), captions=caps,
    )
    assert len(clusters) == 2
    assert all("composite_forest_plot" not in c.recognizer_tags for c in clusters)


# ---------------------------------------------------------------------------
# Scoring: 4-axis profiles, decorative icons, soft float boost
# ---------------------------------------------------------------------------

def test_scoring_profiles_decorative_and_table() -> None:
    icon = _asset("icon", _box(0.45, 0.02, 0.50, 0.05), features={"pdf_image_coverage": 0.0})
    tbl = _asset("tbl", _box(0.10, 0.30, 0.90, 0.60), raw_label="table", has_table_html=True,
                 features={"raw_is_table": 1.0, "has_table_html": 1.0, "h_rule_count": 3.0})
    profiles = score_asset_profiles(_bundle(), [icon, tbl], [])
    assert profiles["icon"].role == "decorative"
    assert profiles["tbl"].semantic_kind == "table"
    assert profiles["tbl"].representation == "html_table"
    assert profiles["tbl"].role == "scientific"


def test_float_region_soft_boost_never_vetoes() -> None:
    a = _asset("fa", _box(0.10, 0.10, 0.45, 0.35))
    b = _asset("fb", _box(0.50, 0.10, 0.85, 0.35))
    region = FloatRegionProposal(
        region_id="fr1", page=1, bbox=_box(0.08, 0.08, 0.88, 0.38),
    )
    (edge,) = score_asset_pair_edges(_bundle(), [a, b], [region], [])
    geo = edge.factors["geometric"]
    assert edge.factors["same_float_region_score"] > 0
    assert edge.probability >= geo
    # No float region at all: same_float == 0 must not veto a close pair.
    (edge2,) = score_asset_pair_edges(_bundle(), [a, b], (), [])
    assert edge2.factors["same_float_region_score"] < 0.3
    assert edge2.probability > 0.2


def test_decorative_assets_filtered_from_grouping() -> None:
    icon = _asset("icon", _box(0.45, 0.02, 0.50, 0.05))
    fig = _asset("fig", _box(0.10, 0.30, 0.90, 0.60))
    profiles = {"icon": _profile(role="decorative"), "fig": _profile()}
    clusters = group_page_assets(_bundle(), [icon, fig], profiles, [_edge("fig", "icon", 0.9)], ())
    assert _member_sets(clusters) == [("fig",)]


# ---------------------------------------------------------------------------
# Document numbering prior (3D)
# ---------------------------------------------------------------------------

def test_doc_prior_bounds_continuation_and_missing_number() -> None:
    p1 = [
        _caption("cap_t1", 1, _box(0.1, 0.1, 0.5, 0.15), "table", 1),
        _caption("cap_f1", 1, _box(0.1, 0.2, 0.5, 0.25), "figure", 1),
        _caption("cap_f2", 1, _box(0.1, 0.3, 0.5, 0.35), "figure", 2),
    ]
    p2 = [
        _caption("cap_t1c", 2, _box(0.1, 0.1, 0.5, 0.15), "table", 1, cont=True),
        _caption("cap_f4", 2, _box(0.1, 0.2, 0.5, 0.25), "figure", 4),  # Figure 3 missing
    ]
    p3 = [_caption("cap_f2_dup", 3, _box(0.1, 0.1, 0.5, 0.15), "figure", 2)]
    prior = compute_document_numbering_prior({1: p1, 2: p2, 3: p3})

    assert all(-0.12 <= d <= 0.12 for d in prior.caption_prior_deltas.values())
    assert prior.continuation_links == {(2, "cap_t1c"): (1, "cap_t1")}
    # Missing Figure 3: expected sequence includes it, but no link is fabricated
    # and Figure 4 is not force-matched onto anything.
    assert 3 in prior.expected_numbers_by_kind_ns[("figure", "main")]
    assert all(key[1] != "cap_f4" for key in prior.continuation_links)
    assert prior.caption_prior_deltas[(2, "cap_f4")] == 0.06
    # Duplicate bogus number penalised; valid continuation bonused.
    assert prior.caption_prior_deltas[(3, "cap_f2_dup")] == -0.08
    assert prior.caption_prior_deltas[(2, "cap_t1c")] == 0.06
    assert prior.caption_prior_deltas[(1, "cap_f1")] == 0.06


def test_doc_prior_orphan_continuation_gets_no_link() -> None:
    caps = {2: [_caption("orphan", 2, _box(0.1, 0.1, 0.5, 0.15), "table", 7, cont=True)]}
    prior = compute_document_numbering_prior(caps)
    assert prior.continuation_links == {}
    assert prior.caption_prior_deltas[(2, "orphan")] == -0.08
    assert all(-0.12 <= d <= 0.12 for d in prior.caption_prior_deltas.values())
