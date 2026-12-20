#!/usr/bin/env python3
"""Run MinerU cloud API (Tasks v1 / standard tier) on the native-PDF gold benchmark.

Reuses PaperForge-ocr's existing MinerUApiProvider + parse_document pipeline and
native_eval.py scoring; no second MinerU implementation.
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT / "src", ROOT / "benchmarks"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_migration_vs_legacy import build_db_pdf_map, resolve_pdf_for_key  # noqa: E402

from gold.native_eval import (  # noqa: E402
    compute_content_metrics,
    evaluate_native_gold,
    load_split_manifest,
    split_gold_records,
)


def _rows_from_doc(doc: Any, key: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for page in doc.pages:
        for idx, blk in enumerate(page.blocks):
            b = blk.bbox
            pw, ph = float(page.width), float(page.height)
            x0, y0, x1, y1 = b.x0 * pw, b.y0 * ph, b.x1 * pw, b.y1 * ph
            rows.append({
                "paper_id": key,
                "page": int(page.page),
                "block_id": idx,
                "raw_label": blk.raw_label,
                "raw_order": int(blk.raw_order),
                "bbox": [round(x0, 3), round(y0, 3), round(x1, 3), round(y1, 3)],
                "text": blk.text,
                "page_width": pw,
                "page_height": ph,
                "source": "mineru_api",
            })
    return rows


def _structured_result(rows: list[dict[str, Any]], pdf_path: Path, key: str) -> dict[str, Any]:
    from paperforge_ocr.runtime import EngineOptions, parse_document

    opts = EngineOptions(
        arbiter_mode="hybrid",
        pdf_backend="pdfium",
        materialize_assets=False,
        export_markdown=True,
    )
    with tempfile.TemporaryDirectory(prefix=f"pfocr_mineru_{key}_") as tmp:
        bdir = Path(tmp) / key
        res = parse_document(
            rows, bdir, doc_id=key, pdf_path=pdf_path,
            provider="preparsed", options=opts,
        )
        sblocks = [
            json.loads(line)
            for line in (bdir / "derived" / "blocks.structured.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        fig_inv = json.loads((bdir / "derived" / "figure_inventory.json").read_text(encoding="utf-8"))
        tbl_inv = json.loads((bdir / "derived" / "table_inventory.json").read_text(encoding="utf-8"))
        rmap = json.loads((bdir / "exports" / "render-map.json").read_text(encoding="utf-8"))
        emitted = [
            [int(eb.get("page") or 0), str(eb.get("block_id") or "")]
            for eb in (rmap.get("emitted_blocks") or ())
            if isinstance(eb, dict) and eb.get("block_id") is not None
        ]
        consistency = bool(getattr(getattr(res, "consistency", None), "passed", True))
        return {
            "status": "ok",
            "blocks": sblocks,
            "figures": fig_inv,
            "tables": tbl_inv,
            "emitted_block_keys": emitted,
            "consistent": consistency,
        }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gold", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/native_gold_v4/native_gold_v4.jsonl"))
    ap.add_argument("--split-json", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/native_gold_v4/split_manifest_v5.json"))
    ap.add_argument("--out", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/mineru_bench"))
    ap.add_argument("--zotero-storage", type=Path, default=Path("D:/L/Med/Research/99_System/Zotero/storage"))
    ap.add_argument("--db-path", type=Path, default=Path("D:/L/OB/Literature-hub/.paperforge/indexes/paperforge.db"))
    ap.add_argument("--vault", type=Path, default=Path("D:/L/OB/Literature-hub/.paperforge/ocr"))
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    ap.add_argument("--fetch-only", action="store_true")
    ap.add_argument("--tier", default="standard")
    ap.add_argument("--protocol", default="v1")
    ap.add_argument("--refresh", action="store_true")
    args = ap.parse_args()

    gold = [json.loads(line) for line in args.gold.read_text(encoding="utf-8").splitlines() if line.strip()]
    pages_by_key: dict[str, list[int]] = defaultdict(list)
    for rec in gold:
        pages_by_key[str(rec["key"])].append(int(rec["page"]))
    keys = sorted(pages_by_key)
    if args.limit:
        keys = keys[: args.limit]
    if args.shard_count > 1:
        if not 0 <= args.shard_index < args.shard_count:
            raise SystemExit("--shard-index must be in [0, --shard-count)")
        keys = [k for i, k in enumerate(keys) if i % args.shard_count == args.shard_index]
    args.out.mkdir(parents=True, exist_ok=True)
    raw_dir = args.out / "raw"
    res_dir = args.out / "results"
    raw_dir.mkdir(exist_ok=True)
    res_dir.mkdir(exist_ok=True)
    db_map = build_db_pdf_map(args.db_path)

    from paperforge_ocr.providers.mineru_api import MinerUApiProvider

    # Exchange OpenXLab AK/SK (or use MINERU_API_KEY) once, then reuse the token in workers.
    bootstrap = MinerUApiProvider(
        api_protocol=args.protocol, tier=args.tier, model_version="vlm",
        job_timeout_s=600, poll_interval_s=2,
    )
    token = bootstrap._ensure_token()
    print(f"[mineru-bench] papers={len(keys)} pages={sum(len(pages_by_key[k]) for k in keys)} tier={args.tier} protocol={args.protocol}", flush=True)

    t0 = time.time()

    def fetch(key: str) -> tuple[str, str, str]:
        raw_path = raw_dir / f"{key}.jsonl"
        res_path = res_dir / f"{key}.json"
        pdf = resolve_pdf_for_key(key, args.vault, args.zotero_storage, db_map)
        if pdf is None:
            return key, "error", "missing pdf"
        if raw_path.is_file() and not args.refresh:
            rows = [json.loads(x) for x in raw_path.read_text(encoding="utf-8").splitlines() if x.strip()]
        else:
            page_range = ",".join(str(p) for p in sorted(set(pages_by_key[key])))
            provider = MinerUApiProvider(
                token=token, api_protocol=args.protocol, tier=args.tier,
                model_version="vlm", job_timeout_s=600, poll_interval_s=2,
                max_retries=4, retry_backoff_s=2.0,
            )
            doc = provider.parse_document(pdf, doc_id=key, page_range=page_range)
            rows = _rows_from_doc(doc, key)
            raw_path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
            print(f"[mineru-bench] fetched {key} pages={len(doc.pages)} rows={len(rows)}", flush=True)
        if res_path.is_file() and not args.refresh:
            return key, "cached", str(res_path)
        res = _structured_result(rows, pdf, key)
        res_path.write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
        return key, "ok", str(res_path)

    results_by_key: dict[str, Any] = {}
    errors: dict[str, str] = {}
    with cf.ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        futs = [pool.submit(fetch, k) for k in keys]
        for fut in cf.as_completed(futs):
            try:
                key, status, info = fut.result()
                if status == "error":
                    errors[key] = info
                else:
                    res_path = res_dir / f"{key}.json"
                    results_by_key[key] = json.loads(res_path.read_text(encoding="utf-8"))
                print(f"[mineru-bench] {key} {status}", flush=True)
            except Exception as exc:  # noqa: BLE001
                errors[str(exc)] = str(exc)
                print(f"[mineru-bench] ERROR {type(exc).__name__}: {exc}", flush=True)
    runtime = round(time.time() - t0, 1)
    print(f"[mineru-bench] done ok={len(results_by_key)} errors={len(errors)} runtime={runtime}s", flush=True)
    if args.fetch_only:
        return 0 if not errors else 1

    split = load_split_manifest(args.split_json, [r["key"] for r in gold])
    overall = evaluate_native_gold(gold, results_by_key)
    content = compute_content_metrics(gold, results_by_key)
    split_recs = split_gold_records(gold, split["key_to_split"])
    by_split = {}
    for sp in ("dev", "sealed_holdout"):
        recs = split_recs.get(sp) or []
        if recs:
            by_split[sp] = {
                "papers": len({str(r["key"]) for r in recs}),
                "pages": len(recs),
                "evaluation": evaluate_native_gold(recs, results_by_key),
                "content_metrics": compute_content_metrics(recs, results_by_key),
            }
    payload = {
        "variant": {"label": "MinerU API (standard / vlm) + PaperForge-ocr", "tier": args.tier, "protocol": args.protocol},
        "gold_records": len(gold), "gold_papers": len(keys),
        "papers_ok": sum(1 for v in results_by_key.values() if v.get("status") == "ok"),
        "errors": errors,
        "runtime_s": runtime,
        "overall": overall,
        "content_metrics": content,
        "by_split": by_split,
    }
    (args.out / "mineru_eval_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    # concise markdown report
    o = overall
    cm = content
    lines = [
        "# MinerU API Evaluation on Native-PDF Manual Gold",
        "",
        f"- Variant: MinerU API `{args.tier}` / `{args.protocol}` + PaperForge-ocr (raw={len(results_by_key)} papers ok, errors={len(errors)})",
        f"- Gold: `{len(gold)}` pages / `{len(keys)}` papers; runtime: `{runtime}s`",
        f"- Role Macro-F1: `{o.get('macro_f1')}`",
        f"- Heading survival: `{(o.get('heading_survival') or {}).get('recall')}`; body survival: `{(o.get('body_survival') or {}).get('recall')}`",
        f"- False / broad swallow: `{(o.get('body_survival') or {}).get('false_swallow_rate')}` / `{(o.get('body_survival') or {}).get('broad_swallow_rate')}`",
        f"- Chrome suppression: `{(o.get('independent_chrome_suppression') or {}).get('suppression_rate')}`",
        f"- Mapping: `{o.get('native_mapping', {}).get('match_rate')}` matched `{o.get('native_mapping', {}).get('blocks_matched')}` / `{o.get('native_mapping', {}).get('gold_regions')}`",
        "",
        "| Role | P | R | F1 | TP | FP | FN |",
        "|---|---|---|---|---|---|---|",
    ]
    for role, vals in sorted((o.get("per_class") or {}).items()):
        lines.append(f"| {role} | {vals.get('precision')} | {vals.get('recall')} | {vals.get('f1')} | {vals.get('tp')} | {vals.get('fp')} | {vals.get('fn')} |")
    lines += ["", "| Object | P | R | F1 |", "|---|---|---|---|"]
    for name, vals in sorted((o.get("visual_objects") or {}).items()):
        lines.append(f"| {name} | {vals.get('precision')} | {vals.get('recall')} | {vals.get('f1')} |")
    co = cm.get("overall") or {}
    lines += [
        "",
        "## Content",
        f"- Coverage: `{co.get('text_coverage')}`; CER micro/macro: `{co.get('cer_micro')}`/`{co.get('cer_macro')}`; WER micro/macro: `{co.get('wer_micro')}`/`{co.get('wer_macro')}`",
        f"- Formula proxy F1: `{(cm.get('formula_math_proxy') or {}).get('symbol_f1')}`; table proxy CER: `{(cm.get('table_text_proxy') or {}).get('cer_micro')}`",
        f"- Reading order: mean tau `{(cm.get('reading_order') or {}).get('mean_kendall_tau')}`, concordant `{(cm.get('reading_order') or {}).get('concordant_rate')}`",
        "",
        "## Splits",
    ]
    for sp, sv in sorted(by_split.items()):
        ev = sv["evaluation"]
        lines.append(f"- `{sp}`: Macro-F1 `{ev.get('macro_f1')}`, heading `{(ev.get('heading_survival') or {}).get('recall')}`, body `{(ev.get('body_survival') or {}).get('recall')}`, pages `{sv['pages']}`")
    (args.out / "mineru_eval_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"macro_f1": o.get("macro_f1"), "body_survival": (o.get("body_survival") or {}).get("recall"), "objects": {k: v.get("f1") for k, v in (o.get("visual_objects") or {}).items()}, "content": co}, ensure_ascii=False), flush=True)
    return 0 if not errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
