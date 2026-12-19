"""Synthetic tests for native-gold remapping + include_missing accounting."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from gold.dual_check import evaluate_engine_against_gold  # noqa: E402
from gold.native_eval import evaluate_native_gold, remap_result_to_native  # noqa: E402


def _native_rec() -> dict[str, Any]:
    return {
        "key": "docA",
        "page": 1,
        "stratum": "general_page",
        "schema_version": "4.0-native",
        "evidence_tier": "native",
        "page_width": 612.0,
        "page_height": 792.0,
        "block_ids": ["r_title", "r_body", "r_fig", "r_cap", "r_missing"],
        "block_labels": {
            "r_title": {"status": "native", "role": "paper_title"},
            "r_body": {"status": "native", "role": "body_or_formula"},
            "r_fig": {"status": "native", "role": "figure_asset"},
            "r_cap": {"status": "native", "role": "figure_caption"},
            "r_missing": {"status": "native", "role": "heading"},
        },
        "figures_consensus": [
            {"figure_idx": 1, "asset_ids": ["r_fig"], "inner_text_ids": [], "caption_ids": ["r_cap"]}
        ],
        "tables_consensus": [],
        "regions": [
            {"region_id": "r_title", "role": "paper_title", "text": "A Study of Things",
             "bbox": [100, 100, 400, 140], "old_block_ids": ["0"]},
            {"region_id": "r_body", "role": "body_or_formula", "text": "Body text here",
             "bbox": [50, 200, 550, 300], "old_block_ids": ["1"]},
            {"region_id": "r_fig", "role": "figure_asset", "text": "",
             "bbox": [100, 350, 300, 500], "old_block_ids": ["2"]},
            {"region_id": "r_cap", "role": "figure_caption", "text": "Figure 1. A caption",
             "bbox": [100, 510, 500, 540], "old_block_ids": ["3"]},
            {"region_id": "r_missing", "role": "heading", "text": "Missing Heading",
             "bbox": [50, 600, 300, 630], "old_block_ids": ["4"]},
        ],
        "unassigned_native_units": [],
        "mapping_quality": {},
    }


def _engine_res() -> dict[str, Any]:
    # Engine coords are 1188x1584 (2x the 612x792 PDF page at 144 dpi approx via *2).
    return {
        "status": "ok",
        "blocks": [
            {"page": 1, "block_id": "0", "role": "paper_title", "text": "A Study of Things",
             "bbox": [200, 200, 800, 280], "page_width": 1224.0, "page_height": 1584.0},
            {"page": 1, "block_id": "1", "role": "body_paragraph", "text": "Body text here",
             "bbox": [100, 400, 1100, 600], "page_width": 1224.0, "page_height": 1584.0,
             "render_default": True},
            {"page": 1, "block_id": "2", "role": "figure_asset", "text": "",
             "bbox": [200, 700, 600, 1000], "page_width": 1224.0, "page_height": 1584.0},
            {"page": 1, "block_id": "3", "role": "figure_caption", "text": "Figure 1. A caption",
             "bbox": [200, 1020, 1000, 1080], "page_width": 1224.0, "page_height": 1584.0},
            {"page": 1, "block_id": "99", "role": "noise", "text": "extra junk",
             "bbox": [10, 10, 50, 30], "page_width": 1224.0, "page_height": 1584.0},
        ],
        "figures": {
            "matched_figures": [
                {"figure_id": "f1", "page": 1, "legend_page": 1, "legend_block_id": "3",
                 "caption_block_ids": ["3"], "matched_assets": [{"page": 1, "block_id": "2"}],
                 "consumed_block_ids": ["2", "3"]}
            ],
            "asset_owners": {"1:2": "f1"},
        },
        "tables": {"tables": [], "asset_owners": {}},
        "emitted_block_keys": [[1, "0"], [1, "1"], [1, "2"], [1, "3"], [1, "99"]],
    }


def test_remap_scales_matches_and_placeholders() -> None:
    mapped, stats = remap_result_to_native(_engine_res(), _native_rec())
    ids = {str(b["block_id"]) for b in mapped["blocks"]}
    assert {"r_title", "r_body", "r_fig", "r_cap", "r_missing"} <= ids
    assert stats["gold_regions"] == 5
    assert stats["blocks_matched"] == 4
    assert stats["missing_regions"] == 1
    assert stats["extra_blocks"] == 1
    assert stats["extra_by_role"] == {"noise": 1}
    ph = [b for b in mapped["blocks"] if b["block_id"] == "r_missing"][0]
    assert ph["role"] == "__missing__" and ph["render_default"] is False
    # Scaled bbox lands back in PDF points.
    title = [b for b in mapped["blocks"] if b["block_id"] == "r_title"][0]
    assert title["bbox"][0] == 100.0 and title["bbox"][2] == 400.0
    # Figure ids remapped.
    fig = mapped["figures"]["matched_figures"][0]
    assert fig["legend_block_id"] == "r_cap"
    assert fig["matched_assets"][0]["block_id"] == "r_fig"
    assert mapped["figures"]["asset_owners"] == {"1:r_fig": "f1"}
    assert [1, "r_title"] in mapped["emitted_block_keys"]


def test_evaluate_native_counts_missing_heading_as_fn() -> None:
    score = evaluate_native_gold([_native_rec()], {"docA": _engine_res()})
    assert score["native_mapping"]["gold_regions"] == 5
    assert score["native_mapping"]["missing_regions"] == 1
    # Missing heading: heading survival total=1, survived=0 (no FP from __missing__).
    hs = score["heading_survival"]
    assert hs["total"] == 1 and hs["survived"] == 0
    assert score["native_mapping"]["extra_by_role"] == {"noise": 1}


def test_many_to_one_asset_collapse_no_old_id_leakage() -> None:
    # Native gold merged two engine figure_asset blocks (2 and 20) that share
    # one native image into a single region. Object remapping must collapse
    # both engine IDs to that region (geom fallback), dedupe matched_assets,
    # drop unmappable list IDs, and never leak raw old IDs.
    rec = _native_rec()
    res = {
        "status": "ok",
        "blocks": [
            {"page": 1, "block_id": "2", "role": "figure_asset", "text": "",
             "bbox": [200, 700, 600, 1000], "page_width": 1224.0, "page_height": 1584.0,
             "_object_owner_id": "f1", "_object_owner_role": "asset"},
            {"page": 1, "block_id": "20", "role": "figure_asset", "text": "",
             "bbox": [210, 710, 590, 990], "page_width": 1224.0, "page_height": 1584.0,
             "_object_owner_id": "f1", "_object_owner_role": "inner_text"},
            {"page": 1, "block_id": "3", "role": "figure_caption", "text": "Figure 1. A caption",
             "bbox": [200, 1020, 1000, 1080], "page_width": 1224.0, "page_height": 1584.0},
        ],
        "figures": {
            "matched_figures": [
                {"figure_id": "f1", "page": 1, "legend_page": 1, "legend_block_id": "3",
                 "caption_block_ids": ["3", "777"],
                 "matched_assets": [{"page": 1, "block_id": "2"}, {"page": 1, "block_id": "20"}],
                 "consumed_block_ids": ["2", "20", "999", "3"]}
            ],
            "asset_owners": {"1:2": "f1", "1:20": "f1", "1:555": "ghost"},
        },
        "tables": {"tables": [], "asset_owners": {}},
        "emitted_block_keys": [[1, "2"], [1, "20"], [1, "3"], [1, "4242"]],
    }
    mapped, stats = remap_result_to_native(res, rec)
    fig = mapped["figures"]["matched_figures"][0]
    # Both assets collapse to the single merged region, deduped to one entry.
    assert [a["block_id"] for a in fig["matched_assets"]] == ["r_fig"]
    assert fig["caption_block_ids"] == ["r_cap"]  # junk 777 dropped, not leaked
    assert fig["consumed_block_ids"] == ["r_fig", "r_cap"]  # 999 dropped, deduped
    assert fig["legend_block_id"] == "r_cap"
    assert mapped["figures"]["asset_owners"] == {"1:r_fig": "f1"}
    # Emitted keys are gold-namespace only.
    assert mapped["emitted_block_keys"] == [[1, "r_fig"], [1, "r_cap"]]
    # Dropped IDs counted separately.
    assert stats["dropped_unmapped_figure_ids"] >= 3  # 777, 999, 555
    assert stats["dropped_unmapped_emitted_keys"] == 1  # 4242
    assert stats["geom_mapped_blocks"] >= 3
    # Extra sibling block must not leak its old ID via object-owner keys.
    extra20 = [b for b in mapped["blocks"] if str(b["block_id"]) == "20"]
    assert extra20 and "_object_owner_id" not in extra20[0]
    # No raw old engine IDs anywhere in mapped figure structures.
    blob = str(mapped["figures"]) + str(mapped["emitted_block_keys"])
    for old in ("'2'", "'20'", "'777'", "'999'", "'555'", "4242"):
        assert old not in blob


def test_include_missing_default_preserves_skip() -> None:
    rec = {
        "key": "docA", "page": 1,
        "block_labels": {"gone": {"status": "h2_adjudicated", "role": "heading"}},
        "figures_consensus": [], "tables_consensus": [],
    }
    res = {"status": "ok", "blocks": [], "figures": {"matched_figures": []},
           "tables": {"tables": []}, "emitted_block_keys": []}
    skipped = evaluate_engine_against_gold(gold_records=[rec], results_by_key={"docA": res})
    assert skipped["heading_survival"]["total"] == 0
    counted = evaluate_engine_against_gold(
        gold_records=[rec], results_by_key={"docA": res}, include_missing=True
    )
    assert counted["heading_survival"]["total"] == 1
    assert counted["heading_survival"]["survived"] == 0
