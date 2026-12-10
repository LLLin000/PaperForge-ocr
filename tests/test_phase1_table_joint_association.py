from __future__ import annotations

from typing import Any

from paperforge_ocr.association.stage import run_association_stage
from paperforge_ocr.association.tables.inventory import (
    build_table_inventory,
    write_back_table_roles,
)
from paperforge_ocr.association.tables.scoring import score_table_match


def _blk(
    block_id: str,
    page: int,
    *,
    role: str,
    raw_label: str,
    bbox: list[float],
    text: str = "",
    **extra: Any,
) -> dict[str, Any]:
    return {
        "block_id": block_id,
        "page": page,
        "page_width": 1200.0,
        "page_height": 1600.0,
        "role": role,
        "raw_label": raw_label,
        "bbox": bbox,
        "text": text,
        **extra,
    }


def _table_asset(block_id: str, page: int, bbox: list[float]) -> dict[str, Any]:
    return _blk(
        block_id,
        page,
        role="table_html",
        raw_label="table",
        bbox=bbox,
        text="<table><tr><td>x</td></tr></table>",
    )


def test_a_figure_first_does_not_starve_table() -> None:
    blocks = [
        _blk(
            "fig_cap",
            1,
            role="figure_caption_candidate",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 600.0, 130.0],
            text="Figure 1. Distant chart",
        ),
        _blk(
            "tbl_cap",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 200.0, 600.0, 230.0],
            text="Table 1. Results",
        ),
        _blk(
            "media1",
            1,
            role="media_asset",
            raw_label="image",
            bbox=[100.0, 260.0, 1100.0, 600.0],
        ),
    ]
    res = run_association_stage(blocks)
    tables = [t for t in res.tables["tables"] if t.get("has_asset")]
    assert len(tables) == 1
    assert tables[0]["asset_block_id"] == "media1"
    fig_owned = {
        str(a.get("block_id"))
        for fig in res.figures.get("matched_figures", [])
        for a in (fig.get("matched_assets") or [])
    }
    assert "media1" not in fig_owned
    media = next(b for b in blocks if b["block_id"] == "media1")
    assert media.get("role") != "figure_asset"
    assert not res.figures.get("ownership_conflicts")


def test_b_bipartite_1x2_margin_no_terminal_ambiguous() -> None:
    blocks = [
        _blk(
            "cap1",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 200.0, 600.0, 230.0],
            text="Table 1. Results",
        ),
        _table_asset("a1", 1, [100.0, 240.0, 1100.0, 400.0]),
        _table_asset("a2", 1, [100.0, 530.0, 1100.0, 690.0]),
    ]
    inv = build_table_inventory(blocks)
    matched = [t for t in inv["tables"] if t.get("has_asset")]
    assert len(matched) == 1
    # Global optimum picks the nearer asset; record must not be terminal ambiguous.
    assert matched[0]["asset_block_id"] == "a1"
    assert matched[0]["match_status"] != "ambiguous"
    assert not inv["unmatched_captions"]


def test_b2_bipartite_2x2_stacked() -> None:
    blocks = [
        _blk(
            "cap1",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 600.0, 130.0],
            text="Table 1. First",
        ),
        _table_asset("a1", 1, [100.0, 150.0, 1100.0, 350.0]),
        _blk(
            "cap2",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 500.0, 600.0, 530.0],
            text="Table 2. Second",
        ),
        _table_asset("a2", 1, [100.0, 550.0, 1100.0, 750.0]),
    ]
    inv = build_table_inventory(blocks)
    by_caption = {t["caption_block_id"]: t["asset_block_id"] for t in inv["tables"] if t.get("has_asset")}
    assert by_caption == {"cap1": "a1", "cap2": "a2"}


def test_c_symmetric_next_page_table() -> None:
    cap = _blk(
        "cap2",
        1,
        role="table_caption",
        raw_label="figure_title",
        bbox=[100.0, 1400.0, 600.0, 1430.0],
        text="Table 2. Metrics",
    )
    asset = _table_asset("a_next", 2, [100.0, 80.0, 1100.0, 400.0])
    sc = score_table_match(cap, asset)
    assert sc["score"] >= 0.7
    assert "next_page" in sc["evidence"]

    blocks = [cap, asset]
    inv = build_table_inventory(blocks)
    matched = [t for t in inv["tables"] if t.get("has_asset")]
    assert len(matched) == 1
    assert matched[0]["asset_block_id"] == "a_next"
    assert matched[0]["segments"][0]["page"] == 2


def test_d_multi_segment_same_page_table() -> None:
    blocks = [
        _blk(
            "cap3",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 600.0, 130.0],
            text="Table 3. Stacked",
        ),
        _table_asset("seg1", 1, [100.0, 150.0, 1100.0, 350.0]),
        _table_asset("seg2", 1, [100.0, 370.0, 1100.0, 570.0]),
    ]
    inv = build_table_inventory(blocks)
    matched = [t for t in inv["tables"] if t.get("has_asset")]
    assert len(matched) == 1
    assert [s["asset_block_id"] for s in matched[0]["segments"]] == ["seg1", "seg2"]
    owners = inv["ledger_snapshot"]["asset_owners"]
    assert "1:seg1" in owners and "1:seg2" in owners
    assert inv["ledger_snapshot"]["conflict_count"] == 0

    write_back_table_roles(inv, blocks)
    by_id = {b["block_id"]: b for b in blocks}
    for bid in ("seg1", "seg2"):
        assert by_id[bid]["role"] == "table_html"
        assert by_id[bid]["_object_owner_family"] == "table"
        assert by_id[bid]["_object_owner_id"] == matched[0]["table_id"]


def test_extended_data_table_caption_rescued() -> None:
    blocks = [
        _blk(
            "ed_cap",
            1,
            role="figure_caption_candidate",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 700.0, 130.0],
            text="Extended Data Table 1. Extra results",
        ),
        _table_asset("ed_asset", 1, [100.0, 150.0, 1100.0, 400.0]),
    ]
    inv = build_table_inventory(blocks)
    matched = [t for t in inv["tables"] if t.get("has_asset")]
    assert len(matched) == 1
    assert matched[0]["asset_block_id"] == "ed_asset"

class _StubIsTableArbiter:
    mode = "hybrid"

    def __init__(self, probs: dict[str, float]) -> None:
        self.probs = probs
        self.calls: list[int] = []

    def get_blueprint(self) -> None:
        return None

    def record_shadow_event(self, _event: dict[str, Any]) -> None:
        pass

    def score_same_figure_batch(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def score_caption_match_batch(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def score_assets_real_figure_batch(self, _page: int, assets: list[dict[str, Any]], *_args: Any) -> list[float]:
        return [1.0 for _ in assets]

    def score_assets_is_table_batch(
        self, page: int, assets: list[dict[str, Any]], _page_blocks: list[dict[str, Any]], vlayout: Any = None
    ) -> list[float]:
        self.calls.append(page)
        return [self.probs.get(str(a.get("block_id", "")), 0.0) for a in assets]


def test_e_hybrid_precision_guard_real_figure_not_stolen_as_table() -> None:
    arbiter = _StubIsTableArbiter({"fig_img": 0.05})
    blocks = [
        _blk(
            "tbl_cap",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 600.0, 130.0],
            text="Table 1. Results",
        ),
        _blk(
            "fig_img",
            1,
            role="media_asset",
            raw_label="image",
            bbox=[100.0, 200.0, 1100.0, 600.0],
        ),
    ]
    res = run_association_stage(blocks, arbiter=arbiter)
    assert arbiter.calls
    tables = [t for t in res.tables["tables"] if t.get("has_asset")]
    assert tables == []
    fig_blk = next(b for b in blocks if b["block_id"] == "fig_img")
    assert fig_blk.get("asset_is_table") == 0.05
    assert fig_blk.get("_asset_is_table_scored") is True
    assert fig_blk.get("asset_family_hint") != "table_like"


def test_f_hybrid_ml_image_table_rescue_with_existing_page_asset() -> None:
    arbiter = _StubIsTableArbiter({"fig_img": 0.04, "tbl_img": 0.88})
    blocks = [
        _blk(
            "fig_cap",
            1,
            role="figure_caption_candidate",
            raw_label="figure_title",
            bbox=[100.0, 100.0, 600.0, 130.0],
            text="Figure 1. Chart",
        ),
        _blk(
            "fig_img",
            1,
            role="media_asset",
            raw_label="image",
            bbox=[100.0, 150.0, 600.0, 400.0],
        ),
        _blk(
            "tbl_cap",
            1,
            role="table_caption",
            raw_label="figure_title",
            bbox=[100.0, 450.0, 600.0, 480.0],
            text="Table 1. Results",
        ),
        _blk(
            "tbl_img",
            1,
            role="media_asset",
            raw_label="image",
            bbox=[100.0, 500.0, 1100.0, 800.0],
        ),
    ]
    res = run_association_stage(blocks, arbiter=arbiter)
    assert arbiter.calls
    tables = [t for t in res.tables["tables"] if t.get("has_asset")]
    assert len(tables) == 1
    assert tables[0]["asset_block_id"] == "tbl_img"
    fig_owned = {
        str(a.get("block_id"))
        for fig in res.figures.get("matched_figures", [])
        for a in (fig.get("matched_assets") or [])
    }
    assert fig_owned == {"fig_img"}
