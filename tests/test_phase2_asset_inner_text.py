"""Phase 2B: per-asset inner_text attribution & zero-unowned-leak invariant."""

from __future__ import annotations

from typing import Any

from paperforge_ocr.association import apply_object_writebacks
from paperforge_ocr.association.figures.inventory import tag_figure_contained_text
from paperforge_ocr.quality.audit import audit_bundle_consistency


def _font_size(block: dict[str, Any]) -> float | None:
    sig = block.get("span_signature") or {}
    if isinstance(sig, dict) and sig.get("font_size_median") is not None:
        return float(sig["font_size_median"])
    return None


class _Blueprint:
    body_font_size = 10.0
    body_font_family = "Times"

    def matches_body_style(self, block: Any) -> bool:
        size = _font_size(block) if isinstance(block, dict) else None
        return size is not None and abs(size - self.body_font_size) <= 0.5


class _StubArbiter:
    mode = "hybrid"

    def __init__(self, scores: dict[str, float] | None = None) -> None:
        self._scores = scores or {}
        self.events: list[dict[str, Any]] = []
        self._bp = _Blueprint()

    def get_blueprint(self) -> _Blueprint:
        return self._bp

    def record_shadow_event(self, event: dict[str, Any]) -> None:
        self.events.append(event)

    def score_inner_text_batch(
        self,
        page: int,
        blocks: list[dict[str, Any]],
        figure: dict[str, Any],
        page_blocks: list[dict[str, Any]],
    ) -> list[float]:
        return [self._scores.get(str(b.get("block_id")), 0.9) for b in blocks]

    def score_inner_text_ownership(
        self,
        page: int,
        block: dict[str, Any],
        figure: dict[str, Any],
        page_blocks: list[dict[str, Any]],
    ) -> float:
        return self._scores.get(str(block.get("block_id")), 0.9)


def _sig(size: float) -> dict[str, Any]:
    return {"font_size_median": size, "font_family_norm": "Times"}


def test_unowned_inner_text_contained_no_surviving_visual_is_demoted() -> None:
    blocks: list[dict[str, Any]] = [
        {
            "block_id": "orphan_panel",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "figure_inner_text",
            "seed_role": "figure_inner_text",
            "_figure_contained": True,
            "bbox": [1050.0, 1300.0, 1085.0, 1330.0],
            "text": "(B)",
        },
        {
            "block_id": "orphan_prose",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "figure_inner_text",
            "seed_role": "body_paragraph",
            "_figure_contained": True,
            "bbox": [100.0, 1300.0, 500.0, 1340.0],
            "text": "A longer unowned inner text sentence here.",
            "span_signature": _sig(10.0),
        },
    ]
    fig_inv: dict[str, Any] = {"matched_figures": [], "unresolved_clusters": []}
    apply_object_writebacks(
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory={"tables": []},
    )
    by_id = {b["block_id"]: b for b in blocks}
    assert by_id["orphan_panel"]["role"] == "noise"
    assert by_id["orphan_panel"]["render_default"] is False
    assert by_id["orphan_panel"]["_figure_contained"] is False
    assert by_id["orphan_panel"]["_object_consumed"] is False
    assert by_id["orphan_prose"]["role"] == "body_paragraph"
    assert by_id["orphan_prose"]["render_default"] is True
    assert by_id["orphan_prose"]["index_default"] is True
    assert by_id["orphan_prose"]["_figure_contained"] is False
    assert not any(
        b.get("role") == "figure_inner_text" and not b.get("_object_owner_id") for b in blocks
    )
    report = audit_bundle_consistency(
        doc_id="T",
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory={"tables": []},
        render_map={"blocks": []},
        provenance=None,
    )
    assert report.passed is True, report.errors


def test_fallback_containment_is_not_tagged_as_owned_contained() -> None:
    blocks: list[dict[str, Any]] = [
        {
            "block_id": "fallback_asset",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "media_asset",
            "asset_family_hint": "figure_like",
            "bbox": [100.0, 100.0, 600.0, 500.0],
            "text": "",
        },
        {
            "block_id": "fallback_inner",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "figure_inner_text",
            "bbox": [200.0, 200.0, 300.0, 230.0],
            "text": "Intensity",
        },
    ]
    tag_figure_contained_text(blocks, [])
    assert blocks[1].get("_figure_contained") is not True
    assert blocks[1].get("_fallback_figure_proximity") is True
    assert not blocks[1].get("_object_owner_id")


def test_short_prose_in_union_gap_not_swallowed_with_low_p_inner() -> None:
    blocks: list[dict[str, Any]] = [
        {
            "block_id": "asset_a",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 100.0, 300.0, 300.0],
            "text": "",
        },
        {
            "block_id": "asset_b",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [400.0, 100.0, 600.0, 300.0],
            "text": "",
        },
        {
            "block_id": "gap_prose",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "body_paragraph",
            "seed_role": "body_paragraph",
            "bbox": [315.0, 150.0, 385.0, 180.0],
            "text": "The treatment effect was significant.",
            "span_signature": _sig(10.0),
        },
    ]
    assert 15 <= len(blocks[2]["text"]) < 60
    fig_inv: dict[str, Any] = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "matched_assets": [
                    {"block_id": "asset_a", "page": 1, "bbox": [100.0, 100.0, 300.0, 300.0]},
                    {"block_id": "asset_b", "page": 1, "bbox": [400.0, 100.0, 600.0, 300.0]},
                ],
                "asset_block_ids": ["asset_a", "asset_b"],
                "cluster_bbox": [100.0, 100.0, 600.0, 300.0],
                "crop_bbox": [100.0, 100.0, 600.0, 300.0],
            }
        ],
        "unresolved_clusters": [],
    }
    arbiter = _StubArbiter({"gap_prose": 0.15})
    apply_object_writebacks(
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory={"tables": []},
        arbiter=arbiter,
    )
    by_id = {b["block_id"]: b for b in blocks}
    assert by_id["gap_prose"]["role"] == "body_paragraph"
    assert by_id["gap_prose"]["role"] != "figure_inner_text"
    assert not by_id["gap_prose"].get("_object_owner_id")
    assert by_id["gap_prose"]["render_default"] is True
    assert "gap_prose" not in (fig_inv["matched_figures"][0].get("consumed_block_ids") or [])


def test_small_axis_label_tight_adjacent_to_asset_rescued() -> None:
    blocks: list[dict[str, Any]] = [
        {
            "block_id": "asset_a",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "image",
            "role": "figure_asset",
            "bbox": [100.0, 100.0, 300.0, 300.0],
            "text": "",
        },
        {
            "block_id": "axis_label",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "body_paragraph",
            "seed_role": "body_paragraph",
            "bbox": [150.0, 70.0, 260.0, 92.0],
            "text": "Control (n=8)",
            "span_signature": _sig(7.0),
        },
        {
            "block_id": "body_ref",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "body_paragraph",
            "bbox": [100.0, 800.0, 600.0, 900.0],
            "text": "Body reference paragraph text for the page median font size.",
            "span_signature": _sig(10.0),
        },
    ]
    fig_inv: dict[str, Any] = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "matched_assets": [
                    {"block_id": "asset_a", "page": 1, "bbox": [100.0, 100.0, 300.0, 300.0]}
                ],
                "asset_block_ids": ["asset_a"],
                "cluster_bbox": [100.0, 100.0, 300.0, 300.0],
                "crop_bbox": [100.0, 100.0, 300.0, 300.0],
            }
        ],
        "unresolved_clusters": [],
    }
    arbiter = _StubArbiter({"axis_label": 0.72})
    apply_object_writebacks(
        structured_blocks=blocks,
        figure_inventory=fig_inv,
        table_inventory={"tables": []},
        arbiter=arbiter,
    )
    by_id = {b["block_id"]: b for b in blocks}
    assert by_id["axis_label"]["role"] == "figure_inner_text"
    assert by_id["axis_label"]["_object_owner_id"] == "figure_001"
    assert by_id["axis_label"]["_object_owner_role"] == "inner_text"
    assert by_id["axis_label"]["_object_consumed"] is True
    assert by_id["axis_label"].get("_owning_asset_block_id") == "asset_a"
