"""Pre-Release Structural Qualification & Anti-Swallow Gate for PaperForge-ocr.

One-command verification before tagging a release:
  1. Layer 1 Zero-API Anti-Swallow & Consistency checks across real bundles/vault samples,
  2. Optional Dual-VLM / H2 Gold structural evaluation (`--gold-jsonl`),
  3. Optional `arbiter_mode` ablation (`--ablate-arbiter`: off / geom_only / hybrid),
  4. Emits sanitized JSON report + static HTML Error Gallery, exiting non-zero on P0 regressions.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
SRC_ROOT = REPO_ROOT / "src"
for p in (BENCH_DIR, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from gold.anti_swallow import (  # noqa: E402
    aggregate_anti_swallow_reports,
    audit_bundle_anti_swallow,
    run_arbiter_mode_ablation,
)
from gold.dual_check import evaluate_engine_against_gold  # noqa: E402
from gold.error_gallery import write_error_gallery  # noqa: E402
from gold.manifest import build_run_manifest  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _collect_items_from_vault(
    *,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    db_path: Path | None,
    limit: int,
) -> list[dict[str, Any]]:
    from eval_migration_vs_legacy import build_db_pdf_map, resolve_pdf_for_key  # noqa: E402

    db_map = build_db_pdf_map(db_path)
    items: list[dict[str, Any]] = []
    for pdir in sorted(vault_ocr_dir.iterdir()):
        if not pdir.is_dir():
            continue
        raw_p = pdir / "canonical" / "blocks.raw.jsonl"
        if not raw_p.is_file():
            continue
        pdf_p = resolve_pdf_for_key(pdir.name, vault_ocr_dir, zotero_storage_dir, db_map)
        items.append(
            {
                "key": pdir.name,
                "paper_id": pdir.name,
                "raw_jsonl": str(raw_p),
                "pdf_path": str(pdf_p) if pdf_p else "",
            }
        )
        if len(items) >= limit:
            break
    return items


def run_release_gate(
    *,
    items: list[dict[str, Any]],
    gold_jsonl: Path | None = None,
    ablate_arbiter: bool = False,
    min_heading_recall: float = 0.98,
    min_anti_swallow_rate: float = 1.0,
) -> dict[str, Any]:
    """Run live engine parse + Layer 1 anti-swallow gate + optional Gold/ablation checks."""
    from paperforge_ocr.runtime import EngineOptions, parse_document  # noqa: E402

    opts = EngineOptions(
        arbiter_mode="hybrid",
        pdf_backend="pdfium",
        materialize_assets=False,
        export_markdown=True,
    )
    reports: list[dict[str, Any]] = []
    results_by_key: dict[str, dict[str, Any]] = {}
    consistency_pass = 0
    gallery_entries: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="pfocr_gate_") as tmp_str:
        tmp_root = Path(tmp_str)
        for idx, it in enumerate(items):
            key = str(it["key"])
            raw_rows = _read_jsonl(Path(it["raw_jsonl"]))
            pdf_p = Path(it["pdf_path"]) if it.get("pdf_path") else None
            has_pdf = bool(pdf_p and pdf_p.is_file())
            bdir = tmp_root / f"g_{idx:04d}"
            try:
                res = parse_document(
                    raw_rows,
                    bdir,
                    doc_id=f"gate_{idx:04d}",
                    pdf_path=pdf_p if has_pdf else None,
                    options=opts,
                )
                rep = audit_bundle_anti_swallow(bdir, paper_id=f"gate_{idx:04d}")
                reports.append(rep)
                if res.consistency.passed:
                    consistency_pass += 1

                sblocks = _read_jsonl(bdir / "derived" / "blocks.structured.jsonl")
                fig_inv = json.loads((bdir / "derived" / "figure_inventory.json").read_text(encoding="utf-8"))
                tbl_inv = json.loads((bdir / "derived" / "table_inventory.json").read_text(encoding="utf-8"))
                rmap = json.loads((bdir / "exports" / "render-map.json").read_text(encoding="utf-8"))
                emitted_keys = [
                    [int(eb.get("page") or 0), str(eb.get("block_id") or "")]
                    for eb in (rmap.get("emitted_blocks") or ())
                    if isinstance(eb, dict) and eb.get("block_id") is not None
                ]
                results_by_key[key] = {
                    "status": "ok",
                    "blocks": sblocks,
                    "figures": fig_inv,
                    "tables": tbl_inv,
                    "emitted_block_keys": emitted_keys,
                }
                if not rep["passed"]:
                    for ftype, flist in (rep.get("failures") or {}).items():
                        for fail in flist[:3]:
                            gallery_entries.append(
                                {
                                    "key": f"gate_{idx:04d}",
                                    "page": int(fail.get("page") or 0),
                                    "severity": "P0",
                                    "tags": [ftype],
                                    "notes": [fail],
                                }
                            )
            except Exception as exc:
                results_by_key[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                gallery_entries.append(
                    {
                        "key": f"gate_{idx:04d}",
                        "page": 0,
                        "severity": "P0",
                        "tags": ["engine_crash"],
                        "notes": [{"error": f"{type(exc).__name__}: {exc}"}],
                    }
                )

    anti_swallow_summary = aggregate_anti_swallow_reports(reports)
    gold_summary = None
    if gold_jsonl is not None and gold_jsonl.is_file():
        gold_records = _read_jsonl(gold_jsonl)
        gold_summary = evaluate_engine_against_gold(gold_records=gold_records, results_by_key=results_by_key)

    ablation_summary = run_arbiter_mode_ablation(items[: min(10, len(items))]) if ablate_arbiter and items else None

    gate_passed = (
        len(items) > 0
        and anti_swallow_summary["all_pass_rate"] >= min_anti_swallow_rate
        and consistency_pass == len(items)
    )
    if gold_summary is not None:
        if gold_summary["heading_survival"]["recall"] < min_heading_recall:
            gate_passed = False

    manifest = build_run_manifest(
        run_kind="release_gate",
        options_summary={"arbiter_mode": "hybrid", "pdf_backend": "pdfium"},
        dataset_files={"gold_jsonl": gold_jsonl},
        execution_counts={
            "papers_evaluated": len(items),
            "consistency_pass": consistency_pass,
            "anti_swallow_pass": anti_swallow_summary["all_pass_count"],
        },
    )
    return {
        "schema_version": "1.0",
        "gate_passed": gate_passed,
        "run_manifest": manifest,
        "consistency_pass_count": consistency_pass,
        "papers_evaluated": len(items),
        "anti_swallow": anti_swallow_summary,
        "gold_eval": gold_summary,
        "arbiter_ablation": ablation_summary,
        "gallery_entries": gallery_entries,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="PaperForge-ocr Pre-Release Anti-Swallow & Gold Gate.")
    parser.add_argument("--vault-ocr-dir", type=Path, default=Path(os.environ["PFOCR_VAULT_OCR_DIR"]) if os.environ.get("PFOCR_VAULT_OCR_DIR") else None)
    parser.add_argument("--zotero-storage-dir", type=Path, default=Path(os.environ["PFOCR_ZOTERO_STORAGE"]) if os.environ.get("PFOCR_ZOTERO_STORAGE") else None)
    parser.add_argument("--db-path", type=Path, default=Path(os.environ["PFOCR_DB_PATH"]) if os.environ.get("PFOCR_DB_PATH") else None)
    parser.add_argument("--gold-jsonl", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--ablate-arbiter", action="store_true")
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "docs" / "benchmark" / "release_gate_report.json")
    parser.add_argument("--gallery-html", type=Path, default=REPO_ROOT / "docs" / "benchmark" / "error_gallery.html")
    args = parser.parse_args(argv)

    if args.vault_ocr_dir is None or not args.vault_ocr_dir.is_dir():
        print("Skipped: --vault-ocr-dir (or PFOCR_VAULT_OCR_DIR) is required.", file=sys.stderr)
        return 0

    items = _collect_items_from_vault(
        vault_ocr_dir=args.vault_ocr_dir,
        zotero_storage_dir=args.zotero_storage_dir,
        db_path=args.db_path,
        limit=args.limit,
    )
    report = run_release_gate(items=items, gold_jsonl=args.gold_jsonl, ablate_arbiter=args.ablate_arbiter)
    gallery_entries = report.pop("gallery_entries", [])

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_error_gallery(
        args.gallery_html,
        gallery_entries,
        summary={"gate_passed": report["gate_passed"], "anti_swallow": report["anti_swallow"]},
    )
    print(
        f"Release Gate: passed={report['gate_passed']} | "
        f"anti_swallow={report['anti_swallow']['all_pass_count']}/{report['papers_evaluated']} | "
        f"consistency={report['consistency_pass_count']}/{report['papers_evaluated']}"
    )
    return 0 if report["gate_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
