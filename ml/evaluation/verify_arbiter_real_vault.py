"""Read-only end-to-end verification of the wired Two-Layer OCR Arbiter on vault papers.

Compares `mode='off'` vs `mode='shadow'` (zero-mutation invariant) vs `mode='hybrid'`.
"""

from __future__ import annotations

import argparse
import copy
import json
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
    load_pipeline_runtime,
    load_seed_blocks,
    parse_spotlight_keys,
    require_dir,
    resolve_pdf_path,
)


def replay_paper(
    rt: dict[str, Any],
    rows_in: list[dict[str, Any]],
    pdf_path: Path | None,
    mode: str,
) -> tuple[list[dict[str, Any]], dict[str, Any], list[dict[str, Any]], float]:
    t0 = time.perf_counter()
    rows = copy.deepcopy(rows_in)
    rows, doc_struct = rt["pre_match_normalize"](rows, document_structure=rt["DocumentStructure"]())
    arbiter = rt["create_ocr_arbiter"](mode=mode, pdf_path=pdf_path)
    try:
        stage = rt["run_association_stage"](rows, arbiter=arbiter)
        rows, doc_struct = rt["post_match_normalize"](
            rows,
            stage.figures,
            stage.tables,
            document_structure=doc_struct,
            arbiter=arbiter,
        )
        rt["commit_object_roles"](rows, stage.figures, stage.tables, arbiter=arbiter)
        events = arbiter.drain_shadow_events()
    finally:
        arbiter.close()
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return rows, stage.figures, events, dt_ms


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Verify OCR Arbiter (off/shadow/hybrid) end-to-end on real vault papers."
    )
    add_common_data_args(parser, include_pdf_root=True, include_db=True, include_host_repo=True)
    parser.add_argument(
        "--labels-jsonl",
        type=Path,
        default=None,
        help="Optional SoM labels JSONL to draw eval keys from (default: <data-dir>/som_teacher_labels.jsonl).",
    )
    parser.add_argument(
        "--spotlight-keys",
        default=None,
        help="Comma-separated spotlight paper keys (env: PFOCR_SPOTLIGHT_KEYS).",
    )
    parser.add_argument("--max-eval", type=int, default=25, help="Max unseen eval papers to replay.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    som_path = args.labels_jsonl or (args.data_dir / "som_teacher_labels.jsonl")
    rt = load_pipeline_runtime(args.host_repo)
    pdf_map = build_pdf_map(args.db_path)

    spotlight = parse_spotlight_keys(args.spotlight_keys)
    eval_keys: list[str] = []
    seen = set(spotlight)
    if som_path.exists():
        for line in som_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec.get("split") == "eval" and rec["key"] not in seen:
                if (ocr_root / rec["key"] / "structure" / "blocks.structured.jsonl").exists():
                    eval_keys.append(rec["key"])
                    seen.add(rec["key"])
                    if len(eval_keys) >= args.max_eval:
                        break

    keys = [k for k in spotlight if (ocr_root / k / "structure" / "blocks.structured.jsonl").exists()] + eval_keys
    if not keys:
        keys = [
            d.name
            for d in sorted(ocr_root.iterdir())
            if d.is_dir() and (d / "structure" / "blocks.structured.jsonl").is_file()
        ][: args.max_eval]
    print(f"Replaying {len(keys)} papers (spotlight={len(spotlight)}, eval={len(eval_keys)})...")

    _w = rt["create_ocr_arbiter"](mode="hybrid")
    print(f"Arbiter ready: mode={_w.mode}, has_vision={_w.has_vision}")
    _w.close()

    off_ms_list, hyb_ms_list = [], []
    shadow_mismatches = 0
    action_counts: Counter[str] = Counter()
    body_rescued_chars = 0
    inner_rescued_cnt = 0
    role_rescued_cnt = 0

    for key in keys:
        rows_seed = load_seed_blocks(ocr_root, key)
        pdf_p = resolve_pdf_path(key, ocr_root, pdf_root=args.pdf_root, vault_dir=args.vault_dir, db_map=pdf_map)
        r_off, f_off, _, ms_off = replay_paper(rt, rows_seed, pdf_p, "off")
        r_shd, _f_shd, _ev_shd, _ = replay_paper(rt, rows_seed, pdf_p, "shadow")
        r_hyb, f_hyb, ev_hyb, ms_hyb = replay_paper(rt, rows_seed, pdf_p, "hybrid")

        off_roles = [(b.get("page"), b.get("block_id"), b.get("role"), b.get("_object_owner_id")) for b in r_off]
        shd_roles = [(b.get("page"), b.get("block_id"), b.get("role"), b.get("_object_owner_id")) for b in r_shd]
        if off_roles != shd_roles:
            shadow_mismatches += 1
            print(f"  [ERROR] Shadow mutation on {key}!")

        off_ms_list.append(ms_off)
        hyb_ms_list.append(ms_hyb)

        for ev in ev_hyb:
            act = ev.get("action") or ev.get("reason") or "other"
            action_counts[f"{ev.get('seam')}:{act}"] += 1

        off_map = {(b.get("page"), str(b.get("block_id"))): b for b in r_off}
        for b in r_hyb:
            bo = off_map.get((b.get("page"), str(b.get("block_id"))))
            if not bo:
                continue
            if bo.get("role") == "figure_inner_text" and b.get("role") != "figure_inner_text":
                body_rescued_chars += len(str(b.get("text") or ""))
            if bo.get("role") != "figure_inner_text" and b.get("role") == "figure_inner_text":
                inner_rescued_cnt += 1
            if bo.get("role") == "unknown_structural" and b.get("role") != "unknown_structural":
                role_rescued_cnt += 1

        if key in spotlight:
            print(
                f"  [Spotlight {key}] pdf={'YES' if pdf_p else 'NO'} | "
                f"off={ms_off:.1f}ms -> hyb={ms_hyb:.1f}ms (+{ms_hyb-ms_off:.1f}ms) | "
                f"figs: {len(f_off['matched_figures'])}->{len(f_hyb['matched_figures'])} | events={len(ev_hyb)}"
            )

    if off_ms_list:
        off_ms_list.sort()
        hyb_ms_list.sort()
        mid = len(off_ms_list) // 2
        overhead = sorted(h - o for h, o in zip(hyb_ms_list, off_ms_list))
        print("\n=== REAL-VAULT END-TO-END SUMMARY ===")
        print(f"Papers replayed      : {len(keys)}")
        print(f"Shadow zero-mutation : {'PASS (0 diffs)' if shadow_mismatches == 0 else f'FAIL ({shadow_mismatches})'}")
        print(f"Median latency (off) : {off_ms_list[mid]:.1f} ms/paper")
        print(f"Median latency (hyb) : {hyb_ms_list[mid]:.1f} ms/paper (overhead: +{overhead[mid]:.1f} ms/paper)")
        print(f"Body chars rescued   : +{body_rescued_chars} chars")
        print(f"Inner-text rescued   : {inner_rescued_cnt} blocks")
        print(f"Unknown roles rescued: {role_rescued_cnt} blocks")


if __name__ == "__main__":
    main()
