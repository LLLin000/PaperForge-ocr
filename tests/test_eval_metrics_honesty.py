"""Honesty tests: masked-precision intervals, complete-figure, multi-segment
tables, strict vs broad body-swallow, and reading-order concordance."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from gold.dual_check import evaluate_engine_against_gold  # noqa: E402
from gold.reading_order_eval import (  # noqa: E402
    aggregate_reading_order_eval,
    evaluate_reading_order,
)
from run_visual_benchmark import render_visual_benchmark_markdown  # noqa: E402


def _rec(**kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "key": "docA",
        "page": 1,
        "block_labels": {},
        "figures_consensus": [],
        "figures_disagreements": [],
        "tables_consensus": [],
        "tables_disagreements": [],
    }
    base.update(kw)
    return base


def _res(blocks: list[dict[str, Any]], **kw: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "status": "ok",
        "blocks": blocks,
        "figures": {"matched_figures": []},
        "tables": {"tables": []},
        "emitted_block_keys": [[1, str(b["block_id"])] for b in blocks],
    }
    base.update(kw)
    return base


def test_masked_fp_worst_case_precision_interval_and_fraction() -> None:
    # Block "9" is a Dual-VLM disagreement; the pred figure grouping it with
    # asset "2" and captioning it "3" must be masked, not counted as FP,
    # but it widens the honest precision interval.
    rec = _rec(
        block_labels={
            "2": {"status": "v2_consensus", "role": "figure_asset", "vlm_a": "figure_asset", "vlm_b": "figure_asset"},
            "3": {"status": "v2_consensus", "role": "figure_caption", "vlm_a": "figure_caption", "vlm_b": "figure_caption"},
            "9": {"status": "disagreement", "role": "uncertain", "vlm_a": "figure_asset", "vlm_b": "body_or_formula"},
        },
        figures_consensus=[{"asset_ids": ["2"], "caption_ids": ["3"], "inner_text_ids": []}],
        figures_disagreements=[{"vlm_a": {"asset_ids": ["9"], "caption_ids": [], "inner_text_ids": []}, "vlm_b": None}],
    )
    res = _res(
        [
            {"page": 1, "block_id": "2", "role": "figure_asset"},
            {"page": 1, "block_id": "3", "role": "figure_caption"},
            {"page": 1, "block_id": "9", "role": "figure_asset"},
        ],
        figures={
            "matched_figures": [
                {
                    "figure_id": "figure_001",
                    "page": 1,
                    "legend_page": 1,
                    "legend_block_id": "3",
                    "matched_assets": [{"page": 1, "block_id": "2"}, {"page": 1, "block_id": "9"}],
                }
            ]
        },
    )
    score = evaluate_engine_against_gold(gold_records=[rec], results_by_key={"docA": res})
    cap = score["visual_objects"]["caption_match"]
    # tp=1, valid fp=0, masked=1 -> consensus P=1.0, worst P=1/(1+0+1)=0.5
    assert cap["tp"] == 1 and cap["fp"] == 0 and cap["masked_disagreement_preds"] == 1
    assert cap["precision"] == 1.0
    assert cap["precision_worst_case"] == 0.5
    assert cap["precision_interval"] == [0.5, 1.0]
    assert cap["masked_fraction"] == 0.5

    same = score["visual_objects"]["same_figure"]
    # pred pair (2,9) is fully masked: tp=0 fp=0 masked=1 -> interval [0, 1]
    assert same["masked_disagreement_preds"] == 1
    assert same["precision_interval"] == [0.0, same["precision"]]
    assert same["masked_fraction"] == 1.0

    comp = score["visual_objects"]["complete_figure"]
    assert comp["tp"] == 0 and comp["masked_disagreement_preds"] == 1
    assert comp["precision_worst_case"] == 0.0

    dis = score["disagreement_summary"]
    assert dis["total_disagreement_blocks"] == 1
    assert dis["top_pairs"][0] == {"vlm_a_role": "figure_asset", "vlm_b_role": "body_or_formula", "count": 1}


def test_complete_figure_partial_panel_miss_is_zero_tp() -> None:
    rec = _rec(
        block_labels={
            "2": {"status": "v2_consensus", "role": "figure_asset"},
            "8": {"status": "v2_consensus", "role": "figure_asset"},
            "3": {"status": "v2_consensus", "role": "figure_caption"},
        },
        figures_consensus=[{"asset_ids": ["2", "8"], "caption_ids": ["3"], "inner_text_ids": []}],
    )

    def _score_with_assets(asset_ids: list[str]) -> dict[str, Any]:
        blocks = [{"page": 1, "block_id": a, "role": "figure_asset"} for a in asset_ids]
        blocks.append({"page": 1, "block_id": "3", "role": "figure_caption"})
        res = _res(
            blocks,
            figures={
                "matched_figures": [
                    {
                        "figure_id": "figure_001",
                        "page": 1,
                        "legend_page": 1,
                        "legend_block_id": "3",
                        "matched_assets": [{"page": 1, "block_id": a} for a in asset_ids],
                    }
                ]
            },
        )
        return evaluate_engine_against_gold(gold_records=[rec], results_by_key={"docA": res})

    partial = _score_with_assets(["2"])["visual_objects"]
    # Pairwise caption matching still credits (3, 2), but the complete
    # (assets, captions) tuple is wrong, so complete_figure gets no TP.
    assert partial["caption_match"]["tp"] == 1
    assert partial["complete_figure"]["tp"] == 0
    assert partial["complete_figure"]["fp"] == 1
    assert partial["complete_figure"]["fn"] == 1
    assert partial["complete_figure"]["f1"] == 0.0

    exact = _score_with_assets(["2", "8"])["visual_objects"]["complete_figure"]
    assert exact["tp"] == 1 and exact["fp"] == 0 and exact["fn"] == 0
    assert exact["precision_interval"] == [1.0, 1.0]
    assert exact["masked_fraction"] == 0.0


def test_multi_segment_table_and_continuation_caption_extraction() -> None:
    rec = _rec(
        tables_consensus=[
            {"asset_ids": ["t1", "t2", "t3"], "caption_ids": ["tc", "tc2"]},
        ],
    )
    res = _res(
        [],
        tables={
            "tables": [
                {
                    "page": 1,
                    "asset_page": 1,
                    "asset_block_id": "t1",
                    "caption_block_id": "tc",
                    "continuation_ids": ["tc2"],
                    "segments": [
                        {"page": 1, "asset_block_id": "t1"},
                        {"page": 1, "asset_block_id": "t2"},
                        {"page": 1, "asset_block_id": "t3"},
                        {"page": 2, "asset_block_id": "tX"},
                    ],
                }
            ]
        },
    )
    score = evaluate_engine_against_gold(gold_records=[rec], results_by_key={"docA": res})
    tbl = score["visual_objects"]["table_pairing"]
    # 2 captions x 3 on-page segment assets; the page-2 segment is excluded.
    assert tbl["tp"] == 6
    assert tbl["fp"] == 0 and tbl["fn"] == 0
    assert tbl["precision"] == 1.0 and tbl["f1"] == 1.0


def test_strict_vs_broad_body_swallow_accounting() -> None:
    labels = {
        bid: {"status": "v2_consensus", "role": "body_or_formula", "vlm_a": "body_or_formula", "vlm_b": "body_or_formula"}
        for bid in ("b1", "b2", "b3", "b4", "b5", "b6")
    }
    rec = _rec(block_labels=labels)
    blocks = [
        {"page": 1, "block_id": "b1", "role": "body_paragraph", "_object_consumed": True},
        {"page": 1, "block_id": "b2", "role": "figure_inner_text"},
        {"page": 1, "block_id": "b3", "role": "figure_caption"},
        {"page": 1, "block_id": "b4", "role": "body_paragraph", "render_default": False},
        {"page": 1, "block_id": "b5", "role": "body_paragraph"},
        {"page": 1, "block_id": "b6", "role": "body_paragraph"},
    ]
    res = _res(blocks, emitted_block_keys=[[1, "b1"], [1, "b2"], [1, "b3"], [1, "b4"], [1, "b6"]])
    score = evaluate_engine_against_gold(gold_records=[rec], results_by_key={"docA": res})
    body = score["body_survival"]
    # Strict: consumed (b1) or figure_inner_text (b2) only.
    assert body["false_swallowed"] == 2
    assert body["false_swallow_rate"] == round(2 / 6, 4)
    # Broad: + non-body role (b3), render_default=False (b4), not emitted (b5).
    assert body["broad_swallowed"] == 5
    assert body["broad_swallow_rate"] == round(5 / 6, 4)
    assert body["total"] == 6


def _col_blocks(order: list[str]) -> list[dict[str, Any]]:
    boxes = {
        "T": [50, 50, 1150, 80],
        "L1": [50, 100, 550, 200],
        "L2": [50, 220, 550, 320],
        "R1": [650, 100, 1150, 200],
        "R2": [650, 220, 1150, 320],
    }
    return [{"block_id": bid, "bbox": boxes[bid]} for bid in order]


def _pdf_lines(order: list[str]) -> list[dict[str, Any]]:
    boxes = {
        "T": [60, 55, 400, 75],
        "L1": [60, 110, 400, 130],
        "L2": [60, 230, 400, 250],
        "R1": [660, 110, 1000, 130],
        "R2": [660, 230, 1000, 250],
    }
    return [{"bbox": boxes[bid], "text": bid} for bid in order]


def test_reading_order_two_column_and_dual_discordance() -> None:
    correct = ["T", "L1", "L2", "R1", "R2"]
    rep_ok = evaluate_reading_order(_col_blocks(correct), _pdf_lines(correct), page=1)
    assert rep_ok["geometric_order"] == correct
    assert rep_ok["kendall_tau_against_geom"] == 1.0
    assert rep_ok["kendall_tau_against_pdf"] == 1.0
    assert rep_ok["dual_discordant"] is False

    # Row-major emitted order interleaves the columns: discordant with both
    # the geometric column order and a column-ordered PDF stream.
    row_major = ["T", "L1", "R1", "L2", "R2"]
    rep_bad = evaluate_reading_order(_col_blocks(row_major), _pdf_lines(correct), page=2)
    assert rep_bad["geom_discordant_pairs"] == 1
    assert rep_bad["pdf_discordant_pairs"] == 1
    assert rep_bad["kendall_tau_against_geom"] == pytest.approx(0.8, abs=1e-9)
    assert rep_bad["dual_discordant"] is True

    # Same emitted order, but PDF stream agrees with it: not dual-discordant
    # (quirky stream order must not manufacture a false positive).
    rep_stream_ok = evaluate_reading_order(_col_blocks(row_major), _pdf_lines(row_major), page=3)
    assert rep_stream_ok["geom_discordant_pairs"] == 1
    assert rep_stream_ok["pdf_discordant_pairs"] == 0
    assert rep_stream_ok["dual_discordant"] is False

    # No PDF lines: tau_pdf is None and dual-discordance stays False.
    rep_no_pdf = evaluate_reading_order(_col_blocks(row_major), None, page=4)
    assert rep_no_pdf["kendall_tau_against_pdf"] is None
    assert rep_no_pdf["dual_discordant"] is False

    agg = aggregate_reading_order_eval([rep_ok, rep_bad])
    assert agg["pages"] == 2
    assert agg["dual_discordant_pages"] == 1
    assert agg["dual_discordant_rate"] == 0.5
    assert agg["tau_geom_p50"] == pytest.approx(0.9, abs=1e-9)
    assert agg["tau_geom_mean"] == pytest.approx(0.9, abs=1e-4)
    assert agg["tau_geom_p10"] == pytest.approx(0.82, abs=1e-9)
    assert agg["kendall_tau_against_pdf"]["mean"] == pytest.approx(0.9, abs=1e-4)


def test_visual_markdown_surfaces_honesty_fields() -> None:
    from gold.manifest import build_run_manifest

    fake = {
        "run_manifest": build_run_manifest(run_kind="vis_honesty_test"),
        "corpus_summary": {
            "papers_count": 1,
            "unique_journals_count": 1,
            "page_stratum_counts": {},
            "dual_vlm_annotators": ["gemini:test"],
            "dual_vlm_agreement": {
                "total_blocks": 10,
                "consensus_blocks": 9,
                "disagreement_blocks": 1,
                "agreement_rate": 0.9,
            },
        },
        "engineering_integrity": {
            "crash_free_count": 1,
            "consistency_pass_count": 1,
            "anti_swallow": {"all_pass_count": 1, "papers_evaluated": 1, "all_pass_rate": 1.0},
        },
        "dual_vlm_gold_eval": {
            "pages_evaluated": 1,
            "macro_f1": 0.9,
            "per_class": {"heading": {"precision": 1.0, "recall": 1.0, "f1": 1.0, "tp": 1, "fp": 0, "fn": 0}},
            "heading_survival": {"total": 1, "survived": 1, "recall": 1.0, "doc_bootstrap_95ci": None},
            "body_survival": {
                "total": 6,
                "survived": 4,
                "recall": 0.6667,
                "false_swallowed": 2,
                "false_swallow_rate": 0.3333,
                "broad_swallowed": 5,
                "broad_swallow_rate": 0.8333,
                "doc_bootstrap_95ci": None,
            },
            "independent_chrome_suppression": {"total_gt_chrome": 0, "suppressed": 0, "leaked": 0, "suppression_rate": 1.0},
            "visual_objects": {
                "same_figure": {"f1": 0.5, "precision": 1.0, "recall": 0.5, "precision_interval": [0.5, 1.0], "masked_fraction": 0.5},
                "inner_text": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "precision_interval": [0.0, 0.0], "masked_fraction": 0.0},
                "caption_match": {"f1": 1.0, "precision": 1.0, "recall": 1.0, "precision_interval": [0.5, 1.0], "masked_fraction": 0.5},
                "table_pairing": {"f1": 1.0, "precision": 1.0, "recall": 1.0, "precision_interval": [1.0, 1.0], "masked_fraction": 0.0},
                "complete_figure": {"f1": 0.0, "precision": 0.0, "recall": 0.0, "precision_interval": [0.0, 0.0], "masked_fraction": 1.0, "masked_disagreement_preds": 1},
            },
            "disagreement_summary": {
                "total_disagreement_blocks": 1,
                "top_pairs": [{"vlm_a_role": "figure_asset", "vlm_b_role": "body_or_formula", "count": 1}],
            },
        },
        "by_stratum": {},
    }
    md = render_visual_benchmark_markdown(fake)
    assert "Complete Figure Exact-Match F1" in md
    assert "Broad Body-Swallow Rate" in md
    assert "83.33%" in md
    assert "[0.5000, 1.0000]" in md
    assert "masked=`50.00%`" in md
