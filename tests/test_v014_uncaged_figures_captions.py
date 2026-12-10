"""V014: uncaged multi-panel figures, running headers, and unnumbered captions."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association.figures.domain import FigureCandidateIndex, FigureCorpus
from paperforge_ocr.association.figures.passes.primary import _split_group_by_unnumbered_captions
from paperforge_ocr.association.figures.scoring import (
    _cluster_semantic_page_assets,
    build_composite_parent_figure_groups_visual_only,
)
from paperforge_ocr.semantics.seed_roles import assign_seed_roles

PAGE_W, PAGE_H = 1200.0, 1600.0


def _blk(
    block_id: str,
    bbox: list[float],
    *,
    role: str = "figure_asset",
    text: str = "",
    page: int = 1,
    raw_label: str | None = None,
) -> dict[str, Any]:
    blk: dict[str, Any] = {
        "block_id": block_id,
        "page": page,
        "page_width": PAGE_W,
        "page_height": PAGE_H,
        "role": role,
        "bbox": bbox,
        "text": text,
    }
    if raw_label is not None:
        blk["raw_label"] = raw_label
    return blk


class _Seam3Stub:
    mode = "hybrid"

    def __init__(self, p: float) -> None:
        self.p = p

    def record_shadow_event(self, event: dict[str, Any]) -> None:
        pass

    def score_same_figure_batch(self, _page: Any, pairs: Any, _blocks: Any) -> list[float]:
        return [self.p for _ in pairs]

    def get_page_vector_layout(self, _page: Any) -> None:
        return None


def test_a_three_panel_figure_under_two_column_captions_not_amputated() -> None:
    ul = _blk("ul", [60.0, 80.0, 560.0, 380.0])
    ur = _blk("ur", [640.0, 80.0, 1140.0, 380.0])
    c11 = _blk(
        "c11",
        [60.0, 395.0, 560.0, 450.0],
        role="figure_caption",
        text="Fig. 11. Upper left figure showing the experimental setup in detail.",
    )
    c13 = _blk(
        "c13",
        [640.0, 395.0, 1140.0, 450.0],
        role="figure_caption",
        text="Fig. 13. Upper right figure showing the measured response in detail here.",
    )
    p1 = _blk("p1", [60.0, 500.0, 400.0, 750.0])
    p2 = _blk("p2", [420.0, 500.0, 760.0, 750.0])
    p3 = _blk("p3", [780.0, 500.0, 1120.0, 750.0])
    c12 = _blk(
        "c12",
        [60.0, 765.0, 1140.0, 820.0],
        role="figure_caption",
        text="Fig. 12. Three panels showing the complete measurement series in detail here.",
    )
    assets = [ul, ur, p1, p2, p3]
    blocks = [*assets, c11, c13, c12]
    clusters = _cluster_semantic_page_assets(
        assets, blocks, PAGE_W, PAGE_H, arbiter=_Seam3Stub(0.9989)
    )
    grouped = [frozenset(str(b["block_id"]) for b in grp) for grp in clusters]
    assert frozenset({"p1", "p2", "p3"}) in grouped
    assert all("p1" not in g or g == frozenset({"p1", "p2", "p3"}) for g in grouped)


def test_b_top_margin_running_header_not_promoted_to_table_caption() -> None:
    seeded = assign_seed_roles(
        [
            _blk(
                "hdr",
                [100.0, 80.0, 500.0, 112.0],
                role="",
                text="K. RO ET AL.",
                page=2,
                raw_label="figure_title",
            ),
            _blk(
                "cap",
                [100.0, 128.0, 900.0, 158.0],
                role="",
                text="Table 2. Baseline characteristics of the study cohort",
                page=2,
                raw_label="text",
            ),
            _blk(
                "tbl",
                [100.0, 165.0, 1100.0, 600.0],
                role="",
                text="<table><tr><td>A</td></tr></table>",
                page=2,
                raw_label="table",
            ),
        ]
    )
    by_id = {b["block_id"]: b for b in seeded}
    assert by_id["cap"]["role"] == "table_caption"
    assert by_id["hdr"]["role"] != "table_caption"


def test_c_near_chart_vision_footnote_unlocked_table_footnote_stays() -> None:
    seeded = assign_seed_roles(
        [
            _blk(
                "chart",
                [100.0, 200.0, 700.0, 500.0],
                role="",
                page=1,
                raw_label="chart",
            ),
            _blk(
                "cap",
                [100.0, 515.0, 700.0, 560.0],
                role="",
                text="Graph showing the histological grade distribution across treatment groups.",
                page=1,
                raw_label="vision_footnote",
            ),
            _blk(
                "tbl",
                [100.0, 200.0, 1100.0, 500.0],
                role="",
                text="<table><tr><td>A</td></tr></table>",
                page=2,
                raw_label="table",
            ),
            _blk(
                "fn",
                [100.0, 515.0, 900.0, 560.0],
                role="",
                text="NA, not applicable; SD, standard deviation of the measurements.",
                page=2,
                raw_label="vision_footnote",
            ),
        ]
    )
    by_id = {b["block_id"]: b for b in seeded}
    assert by_id["cap"]["role"] == "figure_caption_candidate"
    assert by_id["cap"]["role_confidence"] == 0.72
    assert by_id["cap"]["render_default"] is True
    assert by_id["fn"]["role"] == "footnote"


def test_d_long_caption_split_across_blocks_merges() -> None:
    asset = _blk("asset", [60.0, 80.0, 560.0, 480.0])
    cap = _blk(
        "cap1",
        [60.0, 495.0, 900.0, 540.0],
        role="figure_caption",
        text="Fig. 1. Schematic of the experimental workflow and measurement pipeline used here.",
    )
    cont = _blk(
        "cont1",
        [60.0, 545.0, 900.0, 590.0],
        role="body_paragraph",
        text="by each macromolecule is disrupted under the applied thermal stress conditions.",
    )
    corpus = FigureCorpus.from_blocks([asset, cap, cont], page_width=PAGE_W)
    index = FigureCandidateIndex.from_corpus(corpus)
    assert len(index.formal_legends) == 1
    assert "by each macromolecule is disrupted" in index.formal_legends[0]["text"]
    assert cont.get("_split_caption_continuation_of") == "cap1"


def test_e_unnumbered_caption_between_stacked_assets_is_separator() -> None:
    upper = _blk("upper", [100.0, 200.0, 700.0, 400.0])
    lower = _blk("lower", [100.0, 600.0, 700.0, 800.0])
    between = _blk(
        "between",
        [100.0, 430.0, 700.0, 480.0],
        role="figure_caption_candidate",
        text="Measurement results summarized across all enrolled participant groups.",
    )
    group = {
        "group_id": "g1",
        "media_blocks": [upper, lower],
        "asset_block_ids": ["upper", "lower"],
        "cluster_bbox": [100.0, 200.0, 700.0, 800.0],
    }
    pieces = _split_group_by_unnumbered_captions(group, [upper, lower, between])
    assert [[a["block_id"] for a in piece] for piece in pieces] == [["upper"], ["lower"]]

    atomic = [
        {
            "group_id": "g_upper",
            "page": 1,
            "group_type": "distance_cluster",
            "asset_block_ids": ["upper"],
            "cluster_bbox": [100.0, 200.0, 700.0, 400.0],
            "media_blocks": [upper],
        },
        {
            "group_id": "g_lower",
            "page": 1,
            "group_type": "distance_cluster",
            "asset_block_ids": ["lower"],
            "cluster_bbox": [100.0, 600.0, 700.0, 800.0],
            "media_blocks": [lower],
        },
    ]
    parents = build_composite_parent_figure_groups_visual_only(
        atomic, [upper, lower], [upper, lower, between], PAGE_W
    )
    assert parents == []
