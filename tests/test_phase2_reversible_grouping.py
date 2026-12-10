"""Phase 2A: reversible caption-informed grouping, calibrated Seam-3, unlabeled figures."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

from paperforge_ocr.association import build_figure_inventory
from paperforge_ocr.association.figures.passes.accounting import FinalAccountingPass
from paperforge_ocr.association.figures.passes.primary import PrimarySamePagePass
from paperforge_ocr.association.figures.scoring import (
    _cluster_semantic_page_assets,
    build_candidate_figure_groups_from_assets,
)
from paperforge_ocr.association.pairing.state import OwnershipLedger, PairingState

PAGE_W, PAGE_H = 1200.0, 1600.0


def _blk(block_id: str, bbox: list[float], *, role: str = "figure_asset", text: str = "") -> dict[str, Any]:
    return {
        "block_id": block_id,
        "page": 1,
        "page_width": PAGE_W,
        "page_height": PAGE_H,
        "role": role,
        "bbox": bbox,
        "text": text,
    }


class _Seam3Stub:
    mode = "hybrid"

    def __init__(self, p: float) -> None:
        self.p = p
        self.events: list[dict[str, Any]] = []

    def record_shadow_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def score_same_figure_batch(self, _page: Any, pairs: Any, _blocks: Any) -> list[float]:
        return [self.p for _ in pairs]

    def get_page_vector_layout(self, _page: Any) -> None:
        return None


def _cluster_ids(assets: list[dict[str, Any]], blocks: list[dict[str, Any]], p: float) -> list[frozenset[str]]:
    clusters = _cluster_semantic_page_assets(assets, blocks, PAGE_W, PAGE_H, arbiter=_Seam3Stub(p))
    return [frozenset(str(b["block_id"]) for b in grp) for grp in clusters]


def test_a_seam3_calibrated_rescue_merges_at_082_and_splits_below() -> None:
    a = _blk("a", [100.0, 100.0, 500.0, 400.0])
    b_far = _blk("b", [570.0, 100.0, 970.0, 400.0])  # h_gap=70: beyond rule (36), within rescue cap
    b_close = _blk("b", [530.0, 100.0, 970.0, 400.0])  # h_gap=30: rule merge

    # Off-rule rescue at calibrated p=0.82 (old cliff was 0.90).
    assert _cluster_ids([a, b_far], [a, b_far], 0.82) == [frozenset({"a", "b"})]
    # Low affinity still splits cleanly.
    assert set(_cluster_ids([a, b_far], [a, b_far], 0.15)) == {frozenset({"a"}), frozenset({"b"})}
    # Seam-3 veto of a rule merge at p<0.20 still applies.
    assert set(_cluster_ids([a, b_close], [a, b_close], 0.15)) == {frozenset({"a"}), frozenset({"b"})}

    # A text separator in the gap is a hard cut and wins even at p=0.82.
    sep = _blk("sep", [505.0, 150.0, 565.0, 350.0], role="body_paragraph", text="Intervening body text here.")
    assert set(_cluster_ids([a, b_far], [a, b_far, sep], 0.82)) == {frozenset({"a"}), frozenset({"b"})}


def test_a2_seam3_shared_caption_lowers_rescue_bar_and_metadata_attached() -> None:
    a = _blk("a", [100.0, 100.0, 500.0, 400.0])
    b = _blk("b", [570.0, 100.0, 970.0, 400.0])
    cap = _blk(
        "cap",
        [100.0, 420.0, 970.0, 470.0],
        role="figure_caption",
        text="Figure 1: Shared caption describing both panels in detail here.",
    )
    # p=0.72 < 0.78 general bar, but >= 0.68 shared-single-caption bar.
    assert _cluster_ids([a, b], [a, b, cap], 0.72) == [frozenset({"a", "b"})]

    groups = build_candidate_figure_groups_from_assets(
        [a, b], [a, b, cap], [cap], page_width=PAGE_W, arbiter=_Seam3Stub(0.82)
    )
    multi = [g for g in groups if g["group_type"] == "distance_cluster"]
    assert len(multi) == 1
    assert multi[0]["_pair_scores"] == {"a|b": 0.82}
    assert multi[0]["_hard_cut_pairs"] == []


def test_b_overmerged_group_split_by_competing_legends_recovers_both() -> None:
    la = _blk("la", [60.0, 80.0, 560.0, 480.0])
    ra = _blk("ra", [590.0, 80.0, 1090.0, 480.0])
    extra = _blk("extra", [700.0, 900.0, 1100.0, 1200.0])  # page asset outside the group
    c1 = _blk(
        "c1",
        [60.0, 495.0, 560.0, 555.0],
        role="figure_caption",
        text="Figure 1. The left panel shows the experimental setup in considerable detail.",
    )
    c2 = _blk(
        "c2",
        [590.0, 515.0, 1090.0, 575.0],  # slightly staggered below c1
        role="figure_caption",
        text="Figure 2. The right panel shows the measured response over the full time range.",
    )
    group = {
        "group_id": "group_0001",
        "page": 1,
        "group_type": "distance_cluster",
        "asset_block_ids": ["la", "ra"],
        "media_blocks": [la, ra],
        "cluster_bbox": [60.0, 80.0, 1090.0, 480.0],
        "safe_auto_match": False,
        "column_band": None,
    }
    corpus = SimpleNamespace(
        blocks=[la, ra, extra, c1, c2], raw_assets=[la, ra, extra], page_width=PAGE_W
    )
    candidate_index = SimpleNamespace(
        deduped_legends=[c1, c2], candidate_groups=[group], sidecar_candidates={}
    )
    state = PairingState(corpus=corpus, candidate_index=candidate_index, ledger=OwnershipLedger())

    report = PrimarySamePagePass().run(state)

    assert report.conflicts == []
    by_legend = {str(m["legend_block_id"]): set(m["asset_block_ids"]) for m in state.matches}
    assert by_legend == {"c1": {"la"}, "c2": {"ra"}}


def test_c_unlabeled_figures_projected_preserving_unresolved() -> None:
    def _asset(bid: str, bbox: list[float]) -> dict[str, Any]:
        return _blk(bid, bbox)

    legendless = {
        "group_id": "group_0007",
        "page": 1,
        "group_type": "distance_cluster",
        "asset_block_ids": ["x1", "x2"],
        "media_blocks": [_asset("x1", [80.0, 900.0, 560.0, 1200.0]), _asset("x2", [590.0, 900.0, 1090.0, 1200.0])],
        "cluster_bbox": [80.0, 900.0, 1090.0, 1200.0],
    }
    matched_group = {
        "group_id": "group_0001",
        "page": 1,
        "group_type": "distance_cluster",
        "asset_block_ids": ["m1", "m2"],
        "media_blocks": [_asset("m1", [80.0, 100.0, 560.0, 400.0]), _asset("m2", [590.0, 100.0, 1090.0, 400.0])],
        "cluster_bbox": [80.0, 100.0, 1090.0, 400.0],
    }
    unresolved_group = {
        "group_id": "group_0002",
        "page": 1,
        "group_type": "distance_cluster",
        "asset_block_ids": ["u1", "u2"],
        "media_blocks": [_asset("u1", [80.0, 450.0, 560.0, 700.0]), _asset("u2", [590.0, 450.0, 1090.0, 700.0])],
        "cluster_bbox": [80.0, 450.0, 1090.0, 700.0],
    }
    legend = _blk(
        "c1",
        [80.0, 420.0, 1090.0, 440.0],
        role="figure_caption",
        text="Figure 1. Matched legend used for the accounting projection test.",
    )
    corpus = SimpleNamespace(blocks=[legend], raw_assets=[], page_width=PAGE_W)
    candidate_index = SimpleNamespace(
        deduped_legends=[legend],
        candidate_groups=[legendless, matched_group, unresolved_group],
    )
    state = PairingState(corpus=corpus, candidate_index=candidate_index, ledger=OwnershipLedger())
    state.matches.append(
        {
            "legend_block_id": "c1",
            "page": 1,
            "figure_number": 1,
            "matched_assets": [
                {"block_id": "m1", "page": 1, "bbox": [80.0, 100.0, 560.0, 400.0]},
                {"block_id": "m2", "page": 1, "bbox": [590.0, 100.0, 1090.0, 400.0]},
            ],
            "asset_block_ids": ["m1", "m2"],
        }
    )
    unresolved_entry = {
        "cluster_id": "unresolved_cluster_001",
        "media_block_ids": ["u1", "u2"],
        "cluster_bbox": [80.0, 450.0, 1090.0, 700.0],
        "page": 1,
    }
    state.unresolved.append(unresolved_entry)

    FinalAccountingPass().run(state)

    unlabeled = state.completeness["unlabeled_figures"]
    assert unlabeled == state.unlabeled_figures
    assert unlabeled == [
        {
            "cluster_id": "group_0007",
            "page": 1,
            "asset_block_ids": ["x1", "x2"],
            "crop_bbox": [80.0, 900.0, 1090.0, 1200.0],
            "asset_count": 2,
            "reason": "no_formal_caption",
        }
    ]
    # Existing completeness keys and unresolved clusters remain intact.
    assert state.completeness["total_numbered_legends"] == 1
    assert state.completeness["accounted_for"] == 1
    assert state.unresolved == [unresolved_entry]


def test_c2_unlabeled_figures_end_to_end_inventory() -> None:
    blocks = [
        _blk("a1", [100.0, 100.0, 560.0, 500.0]),
        _blk("a2", [590.0, 100.0, 1090.0, 500.0]),
    ]
    inv = build_figure_inventory(blocks)
    unlabeled = inv["completeness"]["unlabeled_figures"]
    assert len(unlabeled) == 1
    assert unlabeled[0]["asset_block_ids"] == ["a1", "a2"]
    assert unlabeled[0]["asset_count"] == 2
    assert unlabeled[0]["reason"] == "no_formal_caption"
    assert inv["unresolved_clusters"] == []
    assert inv["matched_figures"] == []
