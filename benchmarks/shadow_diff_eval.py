"""20-paper real-world shadow diff benchmark against legacy vault OCR bundles.

Usage (environment-configurable, zero hardcoded personal paths):
    python benchmarks/shadow_diff_eval.py \\
        --vault-ocr-dir /path/to/vault/.paperforge/ocr \\
        --zotero-storage-dir /path/to/Zotero/storage \\
        --limit 20 \\
        --output benchmarks/shadow_diff_report.json
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _resolve_pdf_path(paper_dir: Path, zotero_storage_dir: Path | None) -> Path | None:
    if zotero_storage_dir is None or not zotero_storage_dir.is_dir():
        return None
    src_meta = paper_dir / "raw" / "source_metadata.json"
    if not src_meta.is_file():
        return None
    meta = json.loads(src_meta.read_text(encoding="utf-8"))
    source_pdf = str(meta.get("source_pdf") or "")
    if source_pdf.startswith("storage:"):
        rel = source_pdf.removeprefix("storage:")
        candidate = zotero_storage_dir / rel
        if candidate.is_file():
            return candidate
        att_key = rel.split("/", 1)[0]
        att_dir = zotero_storage_dir / att_key
        if att_dir.is_dir():
            pdfs = sorted(att_dir.glob("*.pdf"))
            if pdfs:
                return pdfs[0]
    return None


def _select_papers(vault_ocr_dir: Path, zotero_storage_dir: Path | None, limit: int) -> list[Path]:
    """Select up to ``limit`` papers, prioritizing papers with legacy author_bio blocks + PDFs."""
    candidates: list[tuple[int, int, Path]] = []
    for sub in sorted(vault_ocr_dir.iterdir()):
        if not sub.is_dir():
            continue
        raw_jsonl = sub / "canonical" / "blocks.raw.jsonl"
        if not raw_jsonl.is_file():
            continue
        struct_jsonl = sub / "structure" / "blocks.structured.jsonl"
        has_bio = 0
        if struct_jsonl.is_file():
            txt = struct_jsonl.read_text(encoding="utf-8", errors="ignore")
            if '"author_bio"' in txt or '"author_bio_heading"' in txt:
                has_bio = 1
        has_pdf = 1 if _resolve_pdf_path(sub, zotero_storage_dir) is not None else 0
        # Prefer papers with PDFs first, and include author_bio edge-case papers
        if has_pdf:
            candidates.append((has_bio, has_pdf, sub))
        if len(candidates) >= limit * 4 and sum(1 for c in candidates if c[0]) >= min(5, limit):
            break

    candidates.sort(key=lambda item: (-item[0], -item[1], item[2].name))
    return [c[2] for c in candidates[:limit]]


def run_benchmark(
    *,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    limit: int = 20,
    output_path: Path | None = None,
) -> dict[str, Any]:
    # Guarantee PdfiumBackend-only execution (ADR-04)
    sys.modules["fitz"] = None  # type: ignore[assignment]
    sys.modules["pymupdf"] = None  # type: ignore[assignment]

    from paperforge_ocr.runtime import EngineOptions, parse_document

    selected = _select_papers(vault_ocr_dir, zotero_storage_dir, limit)
    opts = EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium", materialize_assets=True)

    per_page_ms: list[float] = []
    paper_rows: list[dict[str, Any]] = []
    crash_count = 0
    consistency_pass_count = 0
    total_ledger_conflicts = 0
    legacy_bio_blocks_total = 0
    v2_rescued_bio_to_body = 0
    v2_retained_non_body = 0

    with tempfile.TemporaryDirectory(prefix="pfocr_shadow_") as tmp_root:
        tmp_dir = Path(tmp_root)
        for idx, pdir in enumerate(selected):
            raw_jsonl = pdir / "canonical" / "blocks.raw.jsonl"
            raw_rows = _read_jsonl(raw_jsonl)
            pdf_path = _resolve_pdf_path(pdir, zotero_storage_dir)

            legacy_struct = _read_jsonl(pdir / "structure" / "blocks.structured.jsonl")
            legacy_fig_inv = (
                json.loads((pdir / "structure" / "figure_inventory.json").read_text(encoding="utf-8"))
                if (pdir / "structure" / "figure_inventory.json").is_file()
                else {}
            )
            legacy_tbl_inv = (
                json.loads((pdir / "structure" / "table_inventory.json").read_text(encoding="utf-8"))
                if (pdir / "structure" / "table_inventory.json").is_file()
                else {}
            )
            legacy_figs = len(legacy_fig_inv.get("matched_figures") or ())
            legacy_tbls = len(legacy_tbl_inv.get("tables") or ())
            legacy_bio_ids = {
                (int(b.get("page") or 0), str(b.get("block_id") or ""))
                for b in legacy_struct
                if b.get("_object_owner_family") == "author_bio"
                or str(b.get("role") or "") in {"author_bio", "author_bio_heading", "author_bio_asset"}
            }
            legacy_bio_blocks_total += len(legacy_bio_ids)

            out_bundle = tmp_dir / f"paper_{idx:03d}"
            t0 = time.perf_counter()
            try:
                res = parse_document(
                    raw_rows,
                    out_bundle,
                    doc_id=f"paper_{idx:03d}",
                    pdf_path=pdf_path,
                    options=opts,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                pages = max(1, len(res.raw_document.pages))
                ms_per_page = elapsed_ms / pages
                per_page_ms.append(ms_per_page)
                print(
                    f"[{idx + 1}/{len(selected)}] pages={pages} ms={elapsed_ms:.0f} "
                    f"consistency={res.consistency.passed} errs={res.consistency.error_count}",
                    file=sys.stderr,
                    flush=True,
                )

                if res.consistency.passed:
                    consistency_pass_count += 1
                total_ledger_conflicts += int(res.resolved_document.ledger.conflict_count)

                v2_struct = _read_jsonl(out_bundle / "derived" / "blocks.structured.jsonl")
                v2_role_by_key = {
                    (int(b.get("page") or 0), str(b.get("block_id") or "")): str(b.get("role") or "")
                    for b in v2_struct
                }
                rescued_here = 0
                for key in legacy_bio_ids:
                    v2_role = v2_role_by_key.get(key, "")
                    if v2_role in {
                        "body_paragraph",
                        "section_heading",
                        "subsection_heading",
                        "sub_subsection_heading",
                        "reference_item",
                        "abstract_body",
                    }:
                        v2_rescued_bio_to_body += 1
                        rescued_here += 1
                    else:
                        v2_retained_non_body += 1

                paper_rows.append(
                    {
                        "sample_index": idx,
                        "status": "ok",
                        "has_pdf": pdf_path is not None,
                        "pages": pages,
                        "elapsed_ms": round(elapsed_ms, 2),
                        "ms_per_page": round(ms_per_page, 2),
                        "consistency_passed": res.consistency.passed,
                        "consistency_errors": list(res.consistency.errors),
                        "ledger_conflicts": res.resolved_document.ledger.conflict_count,
                        "legacy_figures": legacy_figs,
                        "v2_figures": len(res.resolved_document.figures),
                        "legacy_tables": legacy_tbls,
                        "v2_tables": len(res.resolved_document.tables),
                        "legacy_author_bio_blocks": len(legacy_bio_ids),
                        "v2_rescued_bio_blocks": rescued_here,
                    }
                )
            except Exception as exc:
                crash_count += 1
                paper_rows.append(
                    {
                        "sample_index": idx,
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )

    sorted_ms = sorted(per_page_ms)
    p50 = statistics.median(sorted_ms) if sorted_ms else 0.0
    p95 = sorted_ms[min(len(sorted_ms) - 1, int(0.95 * (len(sorted_ms) - 1)))] if sorted_ms else 0.0

    summary = {
        "schema_version": "1.0",
        "pdf_backend": "pdfium_only_fitz_blocked",
        "sampled_papers": len(selected),
        "crash_free_count": len(selected) - crash_count,
        "crash_count": crash_count,
        "consistency_pass_count": consistency_pass_count,
        "total_ledger_conflicts": total_ledger_conflicts,
        "wall_clock_ms_per_page_p50": round(p50, 2),
        "wall_clock_ms_per_page_p95": round(p95, 2),
        "total_legacy_figures": sum(r.get("legacy_figures", 0) for r in paper_rows),
        "total_v2_figures": sum(r.get("v2_figures", 0) for r in paper_rows),
        "total_legacy_tables": sum(r.get("legacy_tables", 0) for r in paper_rows),
        "total_v2_tables": sum(r.get("v2_tables", 0) for r in paper_rows),
        "legacy_author_bio_blocks": legacy_bio_blocks_total,
        "v2_rescued_bio_to_body": v2_rescued_bio_to_body,
        "v2_retained_non_body": v2_retained_non_body,
        "papers": paper_rows,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="20-paper PaperForge-ocr vs legacy vault shadow diff benchmark")
    parser.add_argument(
        "--vault-ocr-dir",
        default=os.environ.get("PFOCR_VAULT_OCR_DIR", ""),
        help="Path to legacy vault .paperforge/ocr directory (or set PFOCR_VAULT_OCR_DIR).",
    )
    parser.add_argument(
        "--zotero-storage-dir",
        default=os.environ.get("PFOCR_ZOTERO_STORAGE", ""),
        help="Optional path to Zotero storage directory (or set PFOCR_ZOTERO_STORAGE).",
    )
    parser.add_argument("--limit", type=int, default=20, help="Number of papers to sample (default: 20).")
    parser.add_argument("--output", default="", help="Optional JSON report output path.")
    args = parser.parse_args()

    if not args.vault_ocr_dir:
        print("Skipped: provide --vault-ocr-dir or set PFOCR_VAULT_OCR_DIR.", file=sys.stderr)
        return 0

    vault_dir = Path(args.vault_ocr_dir)
    if not vault_dir.is_dir():
        print(f"Vault OCR dir not found: {vault_dir}", file=sys.stderr)
        return 1

    zot_dir = Path(args.zotero_storage_dir) if args.zotero_storage_dir else None
    out_path = Path(args.output) if args.output else None
    report = run_benchmark(
        vault_ocr_dir=vault_dir,
        zotero_storage_dir=zot_dir,
        limit=args.limit,
        output_path=out_path,
    )
    print(json.dumps({k: v for k, v in report.items() if k != "papers"}, indent=2, sort_keys=True))
    return 0 if report["crash_count"] == 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
