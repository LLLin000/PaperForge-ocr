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
from gold.native_eval import (  # noqa: E402
    compute_content_metrics,
    evaluate_native_gold,
    load_split_manifest,
    normalize_content_text,
    remap_result_to_native,
    split_gold_records,
)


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


def test_normalize_content_text_hyphenation_whitespace() -> None:
    assert normalize_content_text("exam-\nple  is\r\n\r\nhere") == "example is here"
    assert normalize_content_text("") == ""
    assert normalize_content_text("  A  B\nC ") == "A B C"
    assert normalize_content_text("co\u00adoperate") == "cooperate"


def test_content_metrics_cer_wer_missing_and_exact() -> None:
    cm = compute_content_metrics([_native_rec()], {"docA": _engine_res()})
    ov = cm["overall"]
    # Text-bearing regions: title, body, caption, missing heading (fig text empty).
    assert ov["regions_total"] == 4
    assert ov["regions_matched"] == 3
    assert ov["regions_missing"] == 1  # r_missing heading -> CER/WER 1.0, not skipped
    assert ov["cer_matched_micro"] == 0.0
    assert ov["wer_matched_micro"] == 0.0
    assert ov["cer_macro"] == 0.25  # (0+0+0+1)/4
    assert cm["content_checks"]["heading_total"] == 1
    assert cm["content_checks"]["heading_text_present"] == 0
    assert cm["content_checks"]["heading_missing"] == 1
    assert cm["content_checks"]["body_text_present"] == 1


def test_content_metrics_formula_proxy() -> None:
    rec = _native_rec()
    rec["regions"][1]["text"] = "E = mc^2 ± 5%"
    res = _engine_res()
    res["blocks"][1]["text"] = "E = mc^2 ± 5%"
    cm = compute_content_metrics([rec], {"docA": res})
    fp = cm["formula_math_proxy"]
    assert fp["gold_regions"] >= 1
    assert fp["symbol_recall"] == 1.0
    assert fp["symbol_precision"] == 1.0
    assert fp["symbol_cer_micro"] == 0.0


def test_reading_order_xy_cut_concordant_and_reversed() -> None:
    rec = _native_rec()
    # Two-column page: left column regions above right column in XY-cut order.
    rec["regions"] = [
        {"region_id": "L1", "role": "body_or_formula", "text": "left one",
         "bbox": [50, 100, 300, 200], "old_block_ids": []},
        {"region_id": "L2", "role": "body_or_formula", "text": "left two",
         "bbox": [50, 220, 300, 320], "old_block_ids": []},
        {"region_id": "R1", "role": "body_or_formula", "text": "right one",
         "bbox": [350, 100, 600, 200], "old_block_ids": []},
        {"region_id": "R2", "role": "body_or_formula", "text": "right two",
         "bbox": [350, 220, 600, 320], "old_block_ids": []},
    ]
    rec["block_ids"] = ["L1", "L2", "R1", "R2"]
    rec["block_labels"] = {
        rid: {"status": "native", "role": "body_or_formula"} for rid in rec["block_ids"]
    }
    blocks = [
        {"page": 1, "block_id": b, "role": "body_paragraph", "text": t,
         "bbox": bb, "page_width": 612.0, "page_height": 792.0}
        for b, t, bb in (
            ("0", "left one", [50, 100, 300, 200]),
            ("1", "left two", [50, 220, 300, 320]),
            ("2", "right one", [350, 100, 600, 200]),
            ("3", "right two", [350, 220, 600, 320]),
        )
    ]
    good = {"status": "ok", "blocks": blocks, "figures": {"matched_figures": [], "asset_owners": {}},
            "tables": {"tables": [], "asset_owners": {}},
            "emitted_block_keys": [[1, "0"], [1, "1"], [1, "2"], [1, "3"]]}
    cm = compute_content_metrics([rec], {"docA": good})
    assert cm["reading_order"]["pages_evaluated"] == 1
    assert cm["reading_order"]["mean_kendall_tau"] == 1.0
    assert cm["reading_order"]["concordant_rate"] == 1.0
    bad = dict(good, emitted_block_keys=[[1, "2"], [1, "3"], [1, "0"], [1, "1"]])
    cm2 = compute_content_metrics([rec], {"docA": bad})
    assert cm2["reading_order"]["mean_kendall_tau"] is not None
    assert cm2["reading_order"]["mean_kendall_tau"] < 0.0


def test_split_manifest_filtering_and_missing_key(tmp_path) -> None:
    manifest = tmp_path / "split.json"
    manifest.write_text(
        '[{"key": "docA", "journal": "J1", "split": "dev"},'
        ' {"key": "docB", "journal": "J2", "split": "sealed_holdout"}]',
        encoding="utf-8",
    )
    meta = load_split_manifest(manifest, ["docA", "docB"])
    assert meta["journal_overlap"] == []
    assert meta["papers_by_split"] == {"dev": 1, "sealed_holdout": 1}
    parts = split_gold_records([_native_rec()], meta["key_to_split"])
    assert set(parts) == {"dev"} and len(parts["dev"]) == 1
    # Missing gold key must fail loudly.
    try:
        load_split_manifest(manifest, ["docA", "docZZZ"])
    except ValueError as exc:
        assert "missing" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected ValueError for missing split key")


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
