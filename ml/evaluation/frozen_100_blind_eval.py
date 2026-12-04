"""Strictly Untouched, Frozen 100-Paper Blind Evaluation (read-only).

Excludes all previously touched papers (train/eval/spotlight + holdout audit),
draws N completely unseen papers with real PDFs (regular + stratified complex),
compares `mode='off'` vs `mode='hybrid'` (plus shadow zero-diff check), and
audits body retention, P50/P95 latency, zero-deletion safety, and new-match precision.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import statistics
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    load_excluded_keys,
    load_pipeline_runtime,
    load_seed_blocks,
    parse_spotlight_keys,
    require_dir,
    resolve_pdf_path,
)

RE_NUM_HEAD = re.compile(r"^\s*\d+(?:\.\d+){0,2}\.?\s+[A-Za-z\u4e00-\u9fff]")


def run_once(rt: dict[str, Any], raw_blocks: list[dict[str, Any]], pdf_path: Path | None, mode: str) -> dict[str, Any]:
    arb = rt["create_ocr_arbiter"](mode=mode, pdf_path=pdf_path) if mode != "off" else None
    t0 = time.perf_counter()
    try:
        rows, doc = rt["pre_match_normalize"]([dict(b) for b in raw_blocks])
        res = rt["run_association_stage"](rows, arbiter=arb)
        rows, doc = rt["post_match_normalize"](
            rows, res.figures, res.tables, document_structure=doc, arbiter=arb
        )
        rt["commit_object_roles"](rows, res.figures, res.tables, arbiter=arb)
        md_res = rt["render_fulltext_markdown"](
            structured_blocks=rows,
            resolved_metadata={},
            figure_inventory=res.figures,
            table_inventory=res.tables,
            document_structure=doc,
        )
        md_text = md_res[0] if isinstance(md_res, tuple) else str(md_res)
        ms = (time.perf_counter() - t0) * 1000.0
        events = arb.drain_shadow_events() if arb is not None else []
    finally:
        if arb is not None:
            arb.close()

    by_pk = {(int(b.get("page") or 0), str(b.get("block_id") or "")): b for b in rows}
    mfs = res.figures.get("matched_figures") or []
    fnum_counts = Counter(
        (str(m.get("figure_namespace") or "main"), m.get("figure_number"))
        for m in mfs
        if m.get("figure_number") is not None
    )
    dup_figs = sum(1 for c in fnum_counts.values() if c > 1)
    unk = sum(1 for b in rows if b.get("role") == "unknown_structural")
    body_chars = sum(
        len(str(b.get("text") or "").strip())
        for b in rows
        if b.get("role") in ("body_paragraph", "abstract_body", "backmatter_body") and b.get("render_default", True)
    )
    headings = [b for b in rows if b.get("role") in ("section_heading", "subsection_heading", "sub_subsection_heading")]
    missed_num_heads = sum(
        1
        for b in rows
        if b.get("role") == "body_paragraph"
        and 6 <= len(str(b.get("text") or "").strip()) <= 85
        and not str(b.get("text") or "").strip().endswith(".")
        and RE_NUM_HEAD.match(str(b.get("text") or "").strip())
    )
    cross_page_pollution = sum(
        1
        for b in rows
        if (b.get("_post_match_role_override") or {}).get("role")
        not in (None, "figure_caption_candidate", "table_caption_candidate", "media_asset")
    )

    return {
        "ms": ms,
        "rows": rows,
        "by_pk": by_pk,
        "events": events,
        "md_len": len(md_text),
        "unknown_structural": unk,
        "matched_figures": len(mfs),
        "matched_fig_summary": [
            {
                "id": m.get("figure_id"),
                "page": m.get("page"),
                "legend_page": m.get("legend_page"),
                "n_assets": len(m.get("asset_block_ids") or []),
                "settlement": m.get("settlement_type"),
                "evidence": (m.get("match_score") or {}).get("evidence", []),
            }
            for m in mfs
        ],
        "unmatched_assets": len(res.figures.get("unmatched_assets") or []),
        "unmatched_legends": len(res.figures.get("unmatched_legends") or []),
        "matched_tables": len(res.tables.get("tables") or []),
        "unmatched_table_caps": len(res.tables.get("unmatched_captions") or []),
        "dup_fig_nums": dup_figs,
        "body_chars": body_chars,
        "n_headings": len(headings),
        "missed_num_heads": missed_num_heads,
        "cross_page_pollution": cross_page_pollution,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run strictly untouched frozen 100-paper blind evaluation."
    )
    add_common_data_args(parser, include_pdf_root=True, include_db=True, include_host_repo=True)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output evaluation JSON path (default: <output-dir>/frozen_100_blind_eval.json).",
    )
    parser.add_argument(
        "--spotlight-keys",
        default=None,
        help="Comma-separated extra keys to exclude from blind pool (env: PFOCR_SPOTLIGHT_KEYS).",
    )
    parser.add_argument("--n-regular", type=int, default=50, help="Number of regular papers.")
    parser.add_argument("--n-complex", type=int, default=50, help="Number of complex papers.")
    parser.add_argument("--shadow-check", type=int, default=15, help="First N papers to check shadow parity.")
    parser.add_argument("--seed", type=int, default=20261202, help="Random seed for blind sampling.")
    parser.add_argument("--commit-label", default="head", help="Revision label recorded in output JSON.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    out_json = args.out_json or (args.output_dir / "frozen_100_blind_eval.json")
    rt = load_pipeline_runtime(args.host_repo)
    db_map = build_pdf_map(args.db_path)

    excl = load_excluded_keys(
        phase_e1_split=args.data_dir / "phase_e1_split.json",
        som_labels_jsonl=args.data_dir / "som_teacher_labels.jsonl",
        holdout_audit_json=args.output_dir / "independent_holdout_audit.json",
        extra_keys=parse_spotlight_keys(args.spotlight_keys),
    )

    pool_regular: list[tuple[str, Path, bool]] = []
    for pdir in sorted(ocr_root.iterdir()):
        key = pdir.name
        if key in excl:
            continue
        sb = pdir / "structure" / "blocks.structured.jsonl"
        if not sb.is_file():
            continue
        pdf = resolve_pdf_path(key, ocr_root, pdf_root=args.pdf_root, vault_dir=args.vault_dir, db_map=db_map)
        if pdf is None:
            continue
        finv_p = pdir / "structure" / "figure_inventory.json"
        is_complex = False
        if finv_p.is_file():
            try:
                fi = json.loads(finv_p.read_text(encoding="utf-8"))
                if (
                    len(fi.get("unmatched_assets") or []) >= 1
                    or len(fi.get("unmatched_legends") or []) >= 1
                    or len(fi.get("matched_figures") or []) >= 5
                ):
                    is_complex = True
            except Exception:
                pass
        pool_regular.append((key, pdf, is_complex))

    rng = random.Random(args.seed)
    complex_pool = [x for x in pool_regular if x[2]]
    regular_pool = [x for x in pool_regular if not x[2]]
    rng.shuffle(complex_pool)
    rng.shuffle(regular_pool)

    target_total = args.n_regular + args.n_complex
    chosen_complex = complex_pool[: args.n_complex]
    chosen_regular = regular_pool[: args.n_regular]
    chosen = [(k, p, "complex") for k, p, _ in chosen_complex] + [(k, p, "regular") for k, p, _ in chosen_regular]
    if len(chosen) < target_total:
        used_k = {k for k, _, _ in chosen}
        rem = [x for x in pool_regular if x[0] not in used_k]
        rng.shuffle(rem)
        for k, p, is_c in rem[: target_total - len(chosen)]:
            chosen.append((k, p, "complex" if is_c else "regular"))

    print(f"Excluded keys: {len(excl)} | Remaining pool: {len(pool_regular)} | Selected blind set: {len(chosen)}")

    _w = rt["create_ocr_arbiter"](mode="hybrid")
    _w.close()

    ms_off: list[float] = []
    ms_hyb: list[float] = []
    agg_off: Counter[str] = Counter()
    agg_hyb: Counter[str] = Counter()
    shadow_diffs = 0
    shadow_checked = 0
    body_dropped_blocks: list[dict[str, Any]] = []
    toc_rescues: list[dict[str, Any]] = []
    cross_page_new_matches: list[dict[str, Any]] = []
    action_counts: Counter[str] = Counter()
    body_retention_ratios: list[float] = []
    per_paper: list[dict[str, Any]] = []

    for idx, (key, pdf, stratum) in enumerate(chosen, 1):
        raw = load_seed_blocks(ocr_root, key)
        if not raw:
            continue
        r_off = run_once(rt, raw, pdf, "off")
        r_hyb = run_once(rt, raw, pdf, "hybrid")

        if idx <= args.shadow_check:
            r_shd = run_once(rt, raw, pdf, "shadow")
            shadow_checked += 1
            off_roles = [(int(b.get("page") or 0), str(b.get("block_id") or ""), b.get("role")) for b in r_off["rows"]]
            shd_roles = [(int(b.get("page") or 0), str(b.get("block_id") or ""), b.get("role")) for b in r_shd["rows"]]
            if off_roles != shd_roles:
                shadow_diffs += 1

        ms_off.append(r_off["ms"])
        ms_hyb.append(r_hyb["ms"])
        for m in (
            "unknown_structural",
            "matched_figures",
            "unmatched_assets",
            "unmatched_legends",
            "matched_tables",
            "unmatched_table_caps",
            "dup_fig_nums",
            "missed_num_heads",
            "cross_page_pollution",
        ):
            agg_off[m] += r_off[m]
            agg_hyb[m] += r_hyb[m]

        if r_off["body_chars"] > 0:
            body_retention_ratios.append(r_hyb["body_chars"] / r_off["body_chars"])

        for pk, bo in r_off["by_pk"].items():
            if bo.get("role") == "body_paragraph" and bo.get("render_default", True):
                bh = r_hyb["by_pk"].get(pk)
                if bh and not bh.get("render_default", True):
                    body_dropped_blocks.append(
                        {
                            "key": key,
                            "page": pk[0],
                            "block_id": pk[1],
                            "new_role": bh.get("role"),
                            "reason": bh.get("_object_association_reason") or bh.get("role_source"),
                            "text": str(bo.get("text") or "").strip()[:90],
                        }
                    )

        for ev in r_hyb["events"]:
            act = f"{ev.get('seam')}:{ev.get('reason') or ev.get('action')}"
            action_counts[act] += 1
            if ev.get("reason") == "pdf_toc_heading_rescue":
                blk = r_hyb["by_pk"].get((int(ev.get("page") or 0), str(ev.get("block_id") or "")))
                toc_rescues.append(
                    {
                        "key": key,
                        "page": ev.get("page"),
                        "from": ev.get("old_role"),
                        "to": ev.get("new_role"),
                        "text": str((blk or {}).get("text") or "").strip()[:80],
                    }
                )

        for mf in r_hyb["matched_fig_summary"]:
            evs = mf.get("evidence") or []
            if any(str(e).startswith("cross_page_") for e in evs):
                cross_page_new_matches.append({"key": key, **mf})

        per_paper.append(
            {
                "key": key,
                "stratum": stratum,
                "ms_off": round(r_off["ms"], 1),
                "ms_hyb": round(r_hyb["ms"], 1),
                "body_chars_off": r_off["body_chars"],
                "body_chars_hyb": r_hyb["body_chars"],
                "unk_off": r_off["unknown_structural"],
                "unk_hyb": r_hyb["unknown_structural"],
                "ua_off": r_off["unmatched_assets"],
                "ua_hyb": r_hyb["unmatched_assets"],
                "ul_off": r_off["unmatched_legends"],
                "ul_hyb": r_hyb["unmatched_legends"],
                "ut_off": r_off["unmatched_table_caps"],
                "ut_hyb": r_hyb["unmatched_table_caps"],
                "dup_off": r_off["dup_fig_nums"],
                "dup_hyb": r_hyb["dup_fig_nums"],
            }
        )
        if idx % 20 == 0 or idx == len(chosen):
            print(f"  progress: {idx}/{len(chosen)} blind papers evaluated...")

    def pct(vals: list[float], q: float) -> float:
        if not vals:
            return 0.0
        s = sorted(vals)
        return s[min(len(s) - 1, int(len(s) * q))]

    summary = {
        "commit": args.commit_label,
        "n_papers": len(per_paper),
        "shadow_checked": shadow_checked,
        "shadow_diffs": shadow_diffs,
        "latency_ms": {
            "off_p50": round(statistics.median(ms_off), 1) if ms_off else 0.0,
            "off_mean": round(statistics.mean(ms_off), 1) if ms_off else 0.0,
            "off_p95": round(pct(ms_off, 0.95), 1),
            "hyb_p50": round(statistics.median(ms_hyb), 1) if ms_hyb else 0.0,
            "hyb_mean": round(statistics.mean(ms_hyb), 1) if ms_hyb else 0.0,
            "hyb_p95": round(pct(ms_hyb, 0.95), 1),
            "hyb_max": round(max(ms_hyb), 1) if ms_hyb else 0.0,
        },
        "body_retention": {
            "median_ratio": round(statistics.median(body_retention_ratios), 5) if body_retention_ratios else 1.0,
            "min_ratio": round(min(body_retention_ratios), 5) if body_retention_ratios else 1.0,
            "papers_lt_99pct": sum(1 for r in body_retention_ratios if r < 0.99),
            "total_body_blocks_hidden": len(body_dropped_blocks),
        },
        "agg_off": dict(agg_off),
        "agg_hyb": dict(agg_hyb),
        "top_actions": dict(action_counts.most_common(25)),
        "body_dropped_blocks": body_dropped_blocks,
        "toc_rescues": toc_rescues,
        "cross_page_new_matches": cross_page_new_matches,
        "per_paper": per_paper,
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
