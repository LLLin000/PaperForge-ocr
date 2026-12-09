"""Compare two PaperForge-ocr benchmark_results.json or release_gate.json runs.

Replaces hardcoded baseline strings with automated Paired Delta reporting and
regression surfacing across Track A, Track B, latency, and anti-swallow checks.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def _get_nested(data: dict[str, Any], path: str) -> float | int | None:
    cur: Any = data
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    if isinstance(cur, bool):
        return int(cur)
    if isinstance(cur, (int, float)):
        return cur
    return None


COMPARE_SPECS: list[tuple[str, str, str]] = [
    ("E1 Role Macro-F1 (v2 vs S1 silver)", "track_a.a1_e1_role_classification.v2_live_vs_silver.macro_f1", "higher"),
    ("E1 Unknown Structural Rate (v2)", "track_a.a1_e1_role_classification.unknown_structural.v2_rate", "lower"),
    ("SoM same_figure F1 (v2 vs V1)", "track_a.a2_som_visual_objects.all_100_pages.v2.metrics.same_figure.f1", "higher"),
    ("SoM inner_text F1 (v2 vs V1)", "track_a.a2_som_visual_objects.all_100_pages.v2.metrics.inner_text.f1", "higher"),
    ("SoM caption_match F1 (v2 vs V1)", "track_a.a2_som_visual_objects.all_100_pages.v2.metrics.caption_match.f1", "higher"),
    ("SoM complete_figure F1 (v2 vs V1)", "track_a.a2_som_visual_objects.all_100_pages.v2.metrics.complete_figure.f1", "higher"),
    ("SoM table_pairing F1 (v2 vs V1)", "track_a.a2_som_visual_objects.all_100_pages.v2.metrics.table_pairing.f1", "higher"),
    ("SoM False Body-Swallow Rate (v2)", "track_a.a2_som_visual_objects.all_100_pages.v2.false_body_swallow.swallow_rate", "lower"),
    ("SoM Body Prose Block Recall (v2)", "track_b.b2_noise_and_inner_text_suppression.som_gt_body_prose_recall.block_recall", "higher"),
    ("Blind-100 Consistency Pass Count", "track_a.a3_blind_100_stability.v2_consistency_pass_count", "higher"),
    ("Blind-100 olmOCR All-8 Pass Rate", "track_b.b5_olmocr_deterministic_assertions.all_8_assertions_pass_rate", "higher"),
    ("Blind-100 R->L Backward Jumps / 100", "track_b.b4_reading_order_integrity.blind_100.paperforge_ocr_v2_order.rl_jumps_per_100_lr_transitions", "lower"),
    ("Seq v2_postprocess_only P50 (ms/pg)", "track_a.a3_blind_100_stability.latency_and_rss.uncontended_sequential_slice.v2_postprocess_only.p50_ms_per_page", "lower"),
    ("Seq v2_rebuild_cached P50 (ms/pg)", "track_a.a3_blind_100_stability.latency_and_rss.uncontended_sequential_slice.v2_rebuild_cached.p50_ms_per_page", "lower"),
    ("Seq v2_full_with_crop P50 (ms/pg)", "track_a.a3_blind_100_stability.latency_and_rss.uncontended_sequential_slice.v2_full_with_crop.p50_ms_per_page", "lower"),
    ("Anti-Swallow All-Pass Rate", "track_b.b6_anti_swallow_gate.all_pass_rate", "higher"),
]


def diff_benchmark_results(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    """Compute structured metric deltas & regressions between two benchmark result dicts."""
    rows: list[dict[str, Any]] = []
    regressions: list[dict[str, Any]] = []

    for label, path, better_dir in COMPARE_SPECS:
        v_before = _get_nested(before, path)
        v_after = _get_nested(after, path)
        if v_before is None and v_after is None:
            continue
        delta = (v_after - v_before) if (v_before is not None and v_after is not None) else None
        status = "unchanged"
        if delta is not None:
            if abs(delta) < 1e-6:
                status = "unchanged"
            elif (better_dir == "higher" and delta > 0) or (better_dir == "lower" and delta < 0):
                status = "improved"
            else:
                status = "regressed"
        row = {
            "metric": label,
            "path": path,
            "direction": better_dir,
            "before": v_before,
            "after": v_after,
            "delta": round(delta, 4) if isinstance(delta, float) else delta,
            "status": status,
        }
        rows.append(row)
        if status == "regressed":
            regressions.append(row)

    b_manifest = before.get("run_manifest") or {}
    a_manifest = after.get("run_manifest") or {}
    return {
        "before_commit": ((b_manifest.get("engine") or {}).get("git_short_commit")) or "unknown",
        "after_commit": ((a_manifest.get("engine") or {}).get("git_short_commit")) or "unknown",
        "before_run_id": b_manifest.get("run_id") or (before.get("environment") or {}).get("recorded_at_utc"),
        "after_run_id": a_manifest.get("run_id") or (after.get("environment") or {}).get("recorded_at_utc"),
        "rows": rows,
        "regression_count": len(regressions),
        "regressions": regressions,
    }


def render_diff_markdown(diff_result: dict[str, Any]) -> str:
    lines = [
        f"### Run-to-Run Diff (`{diff_result['before_commit']}` → `{diff_result['after_commit']}`)",
        "",
        "| Metric | Before | After | Delta | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for r in diff_result["rows"]:
        b_s = f"{r['before']:.4f}" if isinstance(r["before"], float) else str(r["before"])
        a_s = f"{r['after']:.4f}" if isinstance(r["after"], float) else str(r["after"])
        if isinstance(r["delta"], float):
            d_s = f"{r['delta']:+.4f}"
        elif r["delta"] is not None:
            d_s = f"{r['delta']:+d}"
        else:
            d_s = "—"
        lines.append(f"| {r['metric']} | `{b_s}` | `{a_s}` | `{d_s}` | `{r['status']}` |")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Compare two benchmark_results.json files.")
    parser.add_argument("before_json", type=Path)
    parser.add_argument("after_json", type=Path)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--fail-on-regression", action="store_true")
    args = parser.parse_args(argv)

    before = json.loads(args.before_json.read_text(encoding="utf-8"))
    after = json.loads(args.after_json.read_text(encoding="utf-8"))
    diff = diff_benchmark_results(before, after)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(diff, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(render_diff_markdown(diff))
    if args.fail_on_regression and diff["regression_count"] > 0:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
