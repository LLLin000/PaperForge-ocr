"""Tests for Scientific OCR Gold evaluation, Run Manifest, Anti-Swallow Gate, and Dual-VLM Consensus."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from bench_diff import diff_benchmark_results, render_diff_markdown  # noqa: E402
from gold.anti_swallow import (  # noqa: E402
    aggregate_anti_swallow_reports,
    audit_structured_payload_anti_swallow,
)
from gold.corpus_builder import _profile_raw_pages  # noqa: E402
from gold.dual_check import evaluate_engine_against_gold, reconcile_dual_vlm  # noqa: E402
from gold.error_gallery import render_error_gallery_html  # noqa: E402
from gold.manifest import assert_manifest_hygiene, build_run_manifest  # noqa: E402
from gold.som_renderer import render_raw_som_pair  # noqa: E402
from gold.vlm_clients import VLMResponse, extract_json_object  # noqa: E402
from run_full_benchmark import render_benchmark_report  # noqa: E402
from run_visual_benchmark import render_visual_benchmark_markdown  # noqa: E402


def test_run_manifest_and_hygiene_sanitization(tmp_path: Path) -> None:
    sample_ds = tmp_path / "split.json"
    sample_ds.write_text('{"ok": true}\n', encoding="utf-8")

    manifest = build_run_manifest(
        run_kind="unit_test",
        seed=42,
        options_summary={"arbiter_mode": "hybrid", "pdf_backend": "pdfium"},
        dataset_files={"split": sample_ds},
        providers=[{"name": "gemini", "model": "gemini-3.5-flash-lite", "api_key": "SHOULD_BE_STRIPPED"}],
        execution_counts={"papers_evaluated": 5},
    )
    assert manifest["engine"]["package_version"]
    assert manifest["engine"]["engine_manifest_sha256"].startswith("sha256:")
    assert manifest["engine"]["arbiter_manifest_sha256"].startswith("sha256:")
    assert manifest["datasets"]["artifact_sha256s"]["split"].startswith("sha256:")
    assert "api_key" not in manifest["providers"][0]

    with pytest.raises(ValueError, match="Hygiene violation"):
        assert_manifest_hygiene({"bad": "AIzaSyDummyKeyValue123456789012345"}, label="secret")


def test_anti_swallow_gate_catches_heading_swallow_cross_page_and_collapse() -> None:
    blocks = [
        {
            "page": 1,
            "block_id": "13",
            "role": "section_heading",
            "seed_role": "section_heading",
            "text": "MATERIALS AND METHODS",
            "_object_consumed": True,
            "_object_owner_id": "figure_003",
        },
        {
            "page": 1,
            "block_id": "14",
            "role": "body_paragraph",
            "text": "A" * 400,
        },
        {
            "page": 3,
            "block_id": "10",
            "role": "figure_caption",
            "text": "Figure 1. Left panel experiment.",
        },
        {
            "page": 3,
            "block_id": "11",
            "role": "figure_caption",
            "text": "Figure 2. Right panel experiment.",
        },
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_003",
                "page": 3,
                "legend_page": 3,
                "legend_block_id": "10",
                "matched_assets": [{"page": 3, "block_id": "2"}],
            }
        ],
        "unmatched_legends": [],
    }
    tbl_inv: dict[str, Any] = {"tables": [], "unmatched_captions": []}
    # Omit page 1 heading (1, "13") and body (1, "14") from emitted_keys
    emitted = {(3, "10"), (3, "11")}

    rep = audit_structured_payload_anti_swallow(
        blocks=blocks,
        fig_inv=fig_inv,
        tbl_inv=tbl_inv,
        emitted_keys=emitted,
        paper_id="synthetic_bad",
    )
    assert rep["passed"] is False
    assert rep["assertions"]["zero_swallowed_headings"] is False
    assert rep["assertions"]["zero_cross_page_id_collision"] is False
    assert rep["assertions"]["figure_caption_cardinality_guard"] is False
    assert rep["assertions"]["zero_silent_object_drop"] is False
    assert rep["assertions"]["page_body_retention_guard"] is False

    # Clean case passes all 5 assertions
    clean_blocks = [
        {"page": 1, "block_id": "13", "role": "section_heading", "text": "MATERIALS AND METHODS"},
        {"page": 1, "block_id": "14", "role": "body_paragraph", "text": "A" * 400},
        {"page": 3, "block_id": "10", "role": "figure_caption", "text": "Figure 1. Left."},
        {"page": 3, "block_id": "11", "role": "figure_caption", "text": "Figure 2. Right."},
    ]
    clean_fig_inv = {
        "matched_figures": [
            {"figure_id": "figure_001", "page": 3, "legend_page": 3, "legend_block_id": "10", "matched_assets": [{"page": 3, "block_id": "2"}]},
            {"figure_id": "figure_002", "page": 3, "legend_page": 3, "legend_block_id": "11", "matched_assets": [{"page": 3, "block_id": "5"}]},
        ],
        "unmatched_legends": [],
    }
    clean_rep = audit_structured_payload_anti_swallow(
        blocks=clean_blocks,
        fig_inv=clean_fig_inv,
        tbl_inv=tbl_inv,
        emitted_keys={(1, "13"), (1, "14"), (3, "10"), (3, "11")},
        paper_id="synthetic_clean",
    )
    assert clean_rep["passed"] is True
    agg = aggregate_anti_swallow_reports([rep, clean_rep])
    assert agg["papers_evaluated"] == 2
    assert agg["all_pass_count"] == 1


def test_raw_som_renderer_and_json_extractor(tmp_path: Path) -> None:
    from PIL import Image

    pdf_path = tmp_path / "sample.pdf"
    Image.new("RGB", (600, 800), (255, 255, 255)).save(pdf_path, format="PDF")

    raw_blocks = [
        {"page": 1, "block_id": "1", "raw_label": "paragraph_title", "bbox": [50, 50, 400, 90], "page_width": 600, "page_height": 800, "text": "Introduction"},
        {"page": 1, "block_id": "2", "raw_label": "image", "bbox": [50, 120, 500, 420], "page_width": 600, "page_height": 800, "text": ""},
        {"page": 1, "block_id": "3", "raw_label": "header", "bbox": [50, 10, 550, 30], "page_width": 600, "page_height": 800, "text": "Journal Header 2026"},
        {"page": 1, "block_id": "4", "raw_label": "text", "bbox": [50, 450, 500, 600], "page_width": 600, "page_height": 800, "text": "Normal body text paragraph."},
        {"page": 1, "block_id": "5", "raw_label": "text", "bbox": [55, 455, 495, 595], "page_width": 600, "page_height": 800, "text": ""},
    ]
    rendered = render_raw_som_pair(pdf_path=pdf_path, page_num=1, raw_blocks=raw_blocks, dpi=72.0)
    assert rendered is not None
    # Empty box #5 duplicating #4 must be classified into ghost_map and excluded from VLM manifest
    assert "5" in rendered.ghost_map
    assert rendered.ghost_map["5"]["overlaps_block_id"] == "4"
    assert [m["id"] for m in rendered.manifest] == ["1", "2", "3", "4"]
    assert len(rendered.clean_jpeg_b64) > 100
    assert len(rendered.som_jpeg_b64) > 100

    parsed = extract_json_object('```json\n{"headings": [{"id": "1", "level": "H1"}]}\n```')
    assert parsed["headings"][0]["id"] == "1"


def test_dual_vlm_reconcile_and_gold_evaluation() -> None:
    valid_ids = ["0", "0a", "1", "2", "3", "4", "5", "6"]
    resp_a = VLMResponse(
        provider="gemini",
        model="gemini-3.5-flash-lite",
        status="ok",
        elapsed_ms=100.0,
        prompt_sha256="sha256:abc",
        parsed={
            "paper_title_ids": ["0"],
            "frontmatter_meta_ids": ["0a"],
            "headings": [{"id": "1", "level": "H1"}],
            "figures": [{"figure_idx": 1, "asset_ids": ["2"], "inner_text_ids": ["3"], "caption_ids": ["4"]}],
            "tables": [],
            "body_or_formula_ids": ["5"],
            "reference_ids": [],
            "chrome_noise_ids": ["6"],
            "other_ids": ["6a"],
            "uncertain_ids": [],
        },
    )
    resp_b = VLMResponse(
        provider="siliconflow",
        model="Qwen/Qwen3-VL-32B-Instruct",
        status="ok",
        elapsed_ms=120.0,
        prompt_sha256="sha256:abc",
        parsed={
            "paper_title_ids": ["0"],
            "frontmatter_meta_ids": ["0a"],
            "headings": [{"id": "1", "level": "H1"}],
            "figures": [{"figure_idx": 1, "asset_ids": ["2"], "inner_text_ids": [], "caption_ids": ["4"]}],
            "tables": [],
            "body_or_formula_ids": ["3", "5"],  # disagreement on block "3"
            "reference_ids": [],
            "chrome_noise_ids": ["6"],
            "other_ids": ["6a"],
            "uncertain_ids": [],
        },
    )

    rec = reconcile_dual_vlm(
        valid_ids=[*valid_ids, "6a"],
        resp_a=resp_a,
        resp_b=resp_b,
        ghost_map={"7": {"reason": "geometric_overlap_with_filled_text", "overlaps_block_id": "5"}},
    )
    assert rec["evidence_tier"] == "V2-Consensus"
    assert rec["agreement_stats"]["consensus_blocks"] == 8
    assert rec["agreement_stats"]["disagreement_blocks"] == 1
    assert rec["agreement_stats"]["ghost_blocks"] == 1
    assert rec["block_labels"]["0"]["role"] == "paper_title"
    assert rec["block_labels"]["0a"]["role"] == "frontmatter_meta"
    assert rec["block_labels"]["6a"]["role"] == "other"
    assert rec["block_labels"]["7"]["status"] == "deterministic_ghost"
    assert rec["block_labels"]["1"]["status"] == "v2_consensus"
    assert rec["block_labels"]["3"]["status"] == "disagreement"

    # Evaluate an engine output that swallowed heading "1", leaked chrome "6", and properly suppressed ghost "7"
    gold_record = {"key": "docA", "page": 1, **rec}
    engine_res = {
        "docA": {
            "status": "ok",
            "blocks": [
                {"page": 1, "block_id": "0", "role": "paper_title"},
                {"page": 1, "block_id": "0a", "role": "authors"},
                {"page": 1, "block_id": "1", "role": "section_heading", "_object_consumed": True, "_object_owner_id": "figure_001"},
                {"page": 1, "block_id": "2", "role": "figure_asset", "_object_consumed": True},
                {"page": 1, "block_id": "3", "role": "figure_inner_text", "_object_consumed": True, "_object_owner_id": "figure_001", "_object_owner_role": "inner_text"},
                {"page": 1, "block_id": "4", "role": "figure_caption"},
                {"page": 1, "block_id": "5", "role": "body_paragraph"},
                {"page": 1, "block_id": "6", "role": "page_header"},
                {"page": 1, "block_id": "7", "role": "ocr_raw_error"},
            ],
            "figures": {
                "matched_figures": [
                    {"figure_id": "figure_001", "page": 1, "legend_page": 1, "legend_block_id": "4", "matched_assets": [{"page": 1, "block_id": "2"}]}
                ]
            },
            "tables": {"tables": []},
            "emitted_block_keys": [[1, "4"], [1, "5"], [1, "6"]],
        }
    }
    score = evaluate_engine_against_gold(gold_records=[gold_record], results_by_key=engine_res)
    assert score["heading_survival"]["total"] == 1
    assert score["heading_survival"]["survived"] == 0
    assert score["body_survival"]["recall"] == 1.0
    assert score["independent_chrome_suppression"]["leaked"] == 1
    assert score["duplicate_ghost_suppression"]["suppressed"] == 1
    assert score["per_class"]["paper_title"]["f1"] == 1.0
    assert score["per_class"]["frontmatter_meta"]["f1"] == 1.0
    assert score["visual_objects"]["caption_match"]["f1"] == 1.0

    html_doc = render_error_gallery_html(
        [
            {
                "key": "docA",
                "page": 1,
                "severity": "P0",
                "tags": ["swallowed_heading"],
                "block_labels": rec["block_labels"],
                "highlight_ids": ["1"],
                "notes": score["heading_survival"]["swallowed_examples"],
            }
        ]
    )
    assert "swallowed_heading" in html_doc
    assert "#3" in html_doc


def test_bench_diff_and_report_renderer() -> None:
    before = json.loads((REPO_ROOT / "docs" / "benchmark_results.json").read_text(encoding="utf-8"))
    after = json.loads(json.dumps(before))
    after["run_manifest"] = build_run_manifest(run_kind="test_report")
    after["track_b"]["b6_anti_swallow_gate"] = {
        "evidence_tier": "I1",
        "papers_evaluated": 100,
        "all_pass_count": 100,
        "all_pass_rate": 1.0,
        "per_assertion": {
            "zero_swallowed_headings": {"passed": 100, "total": 100, "pass_rate": 1.0},
        },
    }
    after["track_b"]["b5_olmocr_deterministic_assertions"]["all_8_assertions_pass_rate"] = 1.0
    diff = diff_benchmark_results(before, after)
    assert diff["regression_count"] == 0
    md_diff = render_diff_markdown(diff)
    assert "improved" in md_diff

    after["diff_vs_baseline"] = diff
    report_md = render_benchmark_report(after)
    assert "V2-Consensus" in report_md
    assert "B6" in report_md
    assert "Frozen Regression & Stress Set" in report_md


def test_corpus_raw_profiler_and_visual_report_renderer() -> None:
    raw_rows = [
        {"page": 1, "raw_label": "doc_title", "bbox": [100, 50, 900, 120], "page_width": 1200, "page_height": 1600},
        {"page": 2, "raw_label": "image", "bbox": [100, 100, 500, 500], "page_width": 1200, "page_height": 1600},
        {"page": 2, "raw_label": "chart", "bbox": [600, 100, 1050, 500], "page_width": 1200, "page_height": 1600},
        {"page": 2, "raw_label": "table", "bbox": [100, 600, 1050, 950], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "text", "bbox": [50, 100, 550, 200], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "text", "bbox": [50, 220, 550, 320], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "text", "bbox": [50, 340, 550, 440], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "text", "bbox": [650, 100, 1150, 200], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "text", "bbox": [650, 220, 1150, 320], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "text", "bbox": [650, 340, 1150, 440], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "paragraph_title", "bbox": [650, 460, 1100, 500], "page_width": 1200, "page_height": 1600},
        {"page": 3, "raw_label": "paragraph_title", "bbox": [50, 460, 500, 500], "page_width": 1200, "page_height": 1600},
    ]
    profiles = _profile_raw_pages(raw_rows)
    assert "frontmatter_abstract" in profiles[1]["archetypes"]
    assert "multipanel_figures" in profiles[2]["archetypes"]
    assert "table_layouts" in profiles[2]["archetypes"]
    assert profiles[3]["is_two_col"] is True
    assert "two_column_headings" in profiles[3]["archetypes"]

    fake_vis = {
        "run_manifest": build_run_manifest(run_kind="vis_test"),
        "corpus_summary": {
            "papers_count": 36,
            "unique_journals_count": 30,
            "page_stratum_counts": {"multipanel_figures": 20},
            "dual_vlm_annotators": ["gemini:gemini-3.5-flash-lite", "siliconflow:Qwen/Qwen3-VL-8B-Instruct"],
            "dual_vlm_agreement": {"total_blocks": 100, "consensus_blocks": 92, "disagreement_blocks": 8, "agreement_rate": 0.92},
        },
        "engineering_integrity": {
            "crash_free_count": 36,
            "consistency_pass_count": 36,
            "anti_swallow": {"all_pass_count": 36, "papers_evaluated": 36, "all_pass_rate": 1.0},
        },
        "dual_vlm_gold_eval": {
            "pages_evaluated": 72,
            "macro_f1": 0.95,
            "per_class": {"heading": {"precision": 0.99, "recall": 0.98, "f1": 0.985, "tp": 98, "fp": 1, "fn": 2}},
            "heading_survival": {"total": 100, "survived": 98, "recall": 0.98, "doc_bootstrap_95ci": [0.95, 1.0]},
            "body_survival": {"total": 500, "survived": 490, "recall": 0.98, "false_swallowed": 5, "false_swallow_rate": 0.01, "doc_bootstrap_95ci": [0.96, 0.99]},
            "independent_chrome_suppression": {"total_gt_chrome": 80, "suppressed": 78, "leaked": 2, "suppression_rate": 0.975},
            "visual_objects": {
                "same_figure": {"precision": 0.9, "recall": 0.9, "f1": 0.9},
                "inner_text": {"precision": 0.85, "recall": 0.8, "f1": 0.824},
                "caption_match": {"precision": 0.92, "recall": 0.9, "f1": 0.91},
                "table_pairing": {"precision": 0.95, "recall": 0.9, "f1": 0.924},
            },
        },
        "by_stratum": {},
    }
    md = render_visual_benchmark_markdown(fake_vis)
    assert "V2-Consensus" in md
    assert "Heading Survival Recall" in md
