"""Track A Benchmark: Legacy PaperForge (v1) vs Standalone PaperForge-ocr (v2).

Evaluates strictly unseen/held-out corpora (ZERO training papers):
  A1. 30 unseen-journal papers (E1 eval split, 11,197 non-unknown blocks):
      6-class Macro-F1, Weighted-F1, Per-Class F1, unknown_structural rate,
      and direct v1<->v2 role agreement + categorized flip audit.
  A2. 100 unseen-journal complex multi-figure pages (SoM eval split):
      Multi-panel grouping F1, inner_text containment F1, figure-caption
      pairing F1, complete figure exact-match F1, table pairing F1, and
      false body-swallow rate (with 6-stratum breakdown).
  A3. 100 untouched blind papers (50 regular + 50 complex, PdfiumBackend-only
      with fitz/pymupdf blocked in v2):
      Crash-free rate, audit_bundle_consistency pass rate, OwnershipLedger
      conflict rate, rebuild byte-determinism, author_bio false-positive
      rescues, uncontended single-process latency (P50/Mean/P95 ms/page) &
      peak RSS MB, plus honest improved/tied/regressed delta breakdown.

All paths are parameterized via CLI flags or PFOCR_* environment variables.
Committed outputs contain zero personal paths, Zotero keys, paper titles, or text.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"

CLASSES = ["body", "heading", "figure_caption", "table_caption", "reference", "other"]
CLASS_TO_ID = {c: i for i, c in enumerate(CLASSES)}

ROLE_TO_CLASS = {
    "body_paragraph": "body",
    "abstract_body": "body",
    "section_heading": "heading",
    "subsection_heading": "heading",
    "sub_subsection_heading": "heading",
    "abstract_heading": "heading",
    "reference_heading": "heading",
    "backmatter_heading": "heading",
    "figure_caption": "figure_caption",
    "figure_caption_candidate": "figure_caption",
    "table_caption": "table_caption",
    "table_caption_candidate": "table_caption",
    "reference_item": "reference",
}

DEFAULT_SPOTLIGHT_KEYS: tuple[str, ...] = ()
RESCUED_PROSE_ROLES = frozenset(
    {
        "body_paragraph",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "reference_item",
        "abstract_body",
        "backmatter_body",
    }
)
NON_BODY_SWALLOW_ROLES = frozenset(
    {
        "figure_inner_text",
        "figure_caption",
        "table_caption",
        "media_asset",
        "figure_asset",
        "table_asset",
    }
)
RE_ROMAN_TABLE = re.compile(r"^\s*(?:supplementary\s+)?(?:table|tbl\.?)\s+[IVXLCDM]{1,6}\b", re.IGNORECASE)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def _peak_rss_mb() -> float:
    try:
        import psutil

        mi = psutil.Process().memory_info()
        val = getattr(mi, "peak_wset", None) or getattr(mi, "rss", 0)
        return round(float(val) / (1024.0 * 1024.0), 2)
    except Exception:
        return 0.0


def resolve_pdf_for_key(
    key: str,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    db_map: dict[str, str] | None = None,
) -> Path | None:
    """Resolve source PDF for a vault OCR key in read-only mode."""
    candidates: list[str] = []
    if db_map and key in db_map:
        candidates.append(db_map[key])
    src_meta_path = vault_ocr_dir / key / "raw" / "source_metadata.json"
    if src_meta_path.is_file():
        try:
            meta = json.loads(src_meta_path.read_text(encoding="utf-8"))
            for fld in ("source_pdf", "pdf_path", "resolved_pdf_path"):
                if meta.get(fld):
                    candidates.append(str(meta[fld]))
        except Exception:
            pass

    for raw_loc in candidates:
        s = raw_loc.strip().strip("[]")
        if not s:
            continue
        p = Path(s)
        if p.is_absolute() and p.is_file():
            return p
        if zotero_storage_dir is not None and zotero_storage_dir.is_dir():
            norm = s.replace("\\", "/")
            low = norm.lower()
            if low.startswith("storage:"):
                rel = norm[len("storage:") :]
                cand = zotero_storage_dir / rel
                if cand.is_file():
                    return cand
                att_key = rel.split("/", 1)[0]
                att_dir = zotero_storage_dir / att_key
                if att_dir.is_dir():
                    pdfs = sorted(att_dir.glob("*.pdf"))
                    if pdfs:
                        return pdfs[0]
            if "storage/" in low:
                rel = norm[low.index("storage/") + len("storage/") :]
                cand = zotero_storage_dir / rel
                if cand.is_file():
                    return cand

    if zotero_storage_dir is not None and zotero_storage_dir.is_dir():
        key_dir = zotero_storage_dir / key
        if key_dir.is_dir():
            pdfs = sorted(key_dir.glob("*.pdf"))
            if pdfs:
                return pdfs[0]
    return None


def build_db_pdf_map(db_path: Path | None) -> dict[str, str]:
    if db_path is None or not db_path.is_file():
        return {}
    import sqlite3

    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        return {
            str(r[0]): str(r[1] or "")
            for r in conn.execute("SELECT zotero_key, pdf_path FROM papers").fetchall()
        }
    finally:
        conn.close()


def collect_excluded_keys(
    *,
    e1_split_json: Path | None,
    som_labels_jsonl: Path | None,
    holdout_audit_json: Path | None,
    spotlight_keys: list[str] | None,
) -> set[str]:
    excluded: set[str] = set(spotlight_keys or DEFAULT_SPOTLIGHT_KEYS)
    if e1_split_json and e1_split_json.is_file():
        d = json.loads(e1_split_json.read_text(encoding="utf-8"))
        for k in ("train", "eval", "val", "test", "train_keys", "eval_keys", "papers"):
            v = d.get(k)
            if isinstance(v, list):
                for item in v:
                    excluded.add(str(item["key"] if isinstance(item, dict) else item))
    if som_labels_jsonl and som_labels_jsonl.is_file():
        for rec in _read_jsonl(som_labels_jsonl):
            if rec.get("key"):
                excluded.add(str(rec["key"]))
    if holdout_audit_json and holdout_audit_json.is_file():
        d3 = json.loads(holdout_audit_json.read_text(encoding="utf-8"))
        for rec in d3.get("records") or []:
            if isinstance(rec, dict) and rec.get("key"):
                excluded.add(str(rec["key"]))
    return excluded


def select_blind_papers(
    *,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    db_map: dict[str, str],
    excluded_keys: set[str],
    n_regular: int = 50,
    n_complex: int = 50,
    seed: int = 20261202,
) -> list[tuple[str, Path, str]]:
    """Mirror `frozen_100_blind_eval.py` stratified blind sampling."""
    pool: list[tuple[str, Path, bool]] = []
    for pdir in sorted(vault_ocr_dir.iterdir()):
        if not pdir.is_dir():
            continue
        key = pdir.name
        if key in excluded_keys:
            continue
        if not (pdir / "canonical" / "blocks.raw.jsonl").is_file():
            continue
        if not (pdir / "structure" / "blocks.structured.jsonl").is_file():
            continue
        pdf = resolve_pdf_for_key(key, vault_ocr_dir, zotero_storage_dir, db_map)
        if pdf is None:
            continue
        is_complex = False
        finv_p = pdir / "structure" / "figure_inventory.json"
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
        pool.append((key, pdf, is_complex))

    rng = random.Random(seed)
    complex_pool = [x for x in pool if x[2]]
    regular_pool = [x for x in pool if not x[2]]
    rng.shuffle(complex_pool)
    rng.shuffle(regular_pool)

    chosen = [(k, p, "complex") for k, p, _ in complex_pool[:n_complex]] + [
        (k, p, "regular") for k, p, _ in regular_pool[:n_regular]
    ]
    target_total = n_regular + n_complex
    if len(chosen) < target_total:
        used = {k for k, _, _ in chosen}
        rem = [x for x in pool if x[0] not in used]
        rng.shuffle(rem)
        for k, p, is_c in rem[: target_total - len(chosen)]:
            chosen.append((k, p, "complex" if is_c else "regular"))
    return chosen


def _compact_block_record(row: dict[str, Any]) -> dict[str, Any]:
    bb = row.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    text = str(row.get("text") or "")
    return {
        "page": int(row.get("page") or 0),
        "block_id": str(row.get("block_id") or ""),
        "raw_label": str(row.get("raw_label") or ""),
        "raw_order": row.get("raw_order"),
        "role": str(row.get("role") or ""),
        "seed_role": str(row.get("seed_role") or ""),
        "zone": str(row.get("zone") or ""),
        "bbox": [round(float(x), 3) for x in bb[:4]] if len(bb) >= 4 else [0.0, 0.0, 0.0, 0.0],
        "page_width": float(row.get("page_width") or 1200.0),
        "page_height": float(row.get("page_height") or 1600.0),
        "render_default": bool(row.get("render_default", True)),
        "text_len": len(text.strip()),
        "is_roman_table_text": bool(RE_ROMAN_TABLE.match(text)),
        "_object_owner_id": str(row["_object_owner_id"]) if row.get("_object_owner_id") else None,
        "_object_owner_role": str(row["_object_owner_role"]) if row.get("_object_owner_role") else None,
        "_object_owner_family": str(row["_object_owner_family"]) if row.get("_object_owner_family") else None,
        "_object_consumed": bool(row.get("_object_consumed", False)),
    }


def _compact_figure_inventory(fig_inv: dict[str, Any]) -> dict[str, Any]:
    matched_compact: list[dict[str, Any]] = []
    for fig in fig_inv.get("matched_figures") or ():
        if not isinstance(fig, dict):
            continue
        if fig.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        if fig.get("settlement_type") == "cross_page_reservation" and not fig.get("matched_assets"):
            continue
        matched_assets = [
            {
                "page": int(ma.get("page") or fig.get("page") or 0),
                "block_id": str(ma.get("block_id") or ""),
            }
            for ma in (fig.get("matched_assets") or ())
            if isinstance(ma, dict) and ma.get("block_id") is not None
        ]
        matched_compact.append(
            {
                "figure_id": str(fig.get("figure_id") or ""),
                "figure_namespace": str(fig.get("figure_namespace") or "main"),
                "figure_number": fig.get("figure_number"),
                "page": int(fig.get("page") or 0),
                "legend_page": int(fig.get("legend_page") or fig.get("page") or 0),
                "legend_block_id": str(fig["legend_block_id"]) if fig.get("legend_block_id") is not None else None,
                "legend_block_ids": [str(x) for x in (fig.get("legend_block_ids") or ()) if x is not None],
                "asset_block_ids": [str(x) for x in (fig.get("asset_block_ids") or ()) if x is not None],
                "matched_assets": matched_assets,
                "associated_text_block_ids": [
                    str(x) for x in (fig.get("associated_text_block_ids") or ()) if x is not None
                ],
                "settlement_type": str(fig.get("settlement_type") or ""),
            }
        )
    ledger = fig_inv.get("ledger_snapshot") or {}
    return {
        "matched_figures": matched_compact,
        "unmatched_assets_count": len(fig_inv.get("unmatched_assets") or ()),
        "unmatched_legends_count": len(fig_inv.get("unmatched_legends") or ()),
        "unresolved_clusters_count": len(fig_inv.get("unresolved_clusters") or ()),
        "ownership_conflicts_count": len(fig_inv.get("ownership_conflicts") or ()),
        "ledger_conflict_count": int(ledger.get("conflict_count") or 0) if isinstance(ledger, dict) else 0,
    }


def _compact_table_inventory(tbl_inv: dict[str, Any]) -> dict[str, Any]:
    tables_compact: list[dict[str, Any]] = []
    for tbl in tbl_inv.get("tables") or ():
        if not isinstance(tbl, dict):
            continue
        segs = [
            {
                "page": int(s.get("page") or tbl.get("page") or 0),
                "asset_block_id": str(s.get("asset_block_id") or ""),
            }
            for s in (tbl.get("segments") or ())
            if isinstance(s, dict) and s.get("asset_block_id") is not None
        ]
        tables_compact.append(
            {
                "table_id": str(tbl.get("table_id") or ""),
                "page": int(tbl.get("page") or 0),
                "asset_page": int(tbl.get("asset_page") or tbl.get("page") or 0),
                "caption_block_id": str(tbl["caption_block_id"]) if tbl.get("caption_block_id") is not None else None,
                "asset_block_id": str(tbl["asset_block_id"]) if tbl.get("asset_block_id") is not None else None,
                "segments": segs,
            }
        )
    ledger = tbl_inv.get("ledger_snapshot") or {}
    return {
        "tables": tables_compact,
        "unmatched_captions_count": len(tbl_inv.get("unmatched_captions") or ()),
        "ownership_conflicts_count": len(tbl_inv.get("ownership_conflicts") or ()),
        "ledger_conflict_count": int(ledger.get("conflict_count") or 0) if isinstance(ledger, dict) else 0,
    }


def _run_worker_v1(manifest_path: Path, legacy_repo_dir: Path, out_dir: Path) -> int:
    sys.path.insert(0, str(legacy_repo_dir))
    from paperforge.worker.ocr_arbiter import create_ocr_arbiter
    from paperforge.worker.ocr_blocks import build_structured_blocks
    from paperforge.worker.ocr_metadata import (
        extract_frontmatter_candidates_from_blocks,
        resolve_metadata,
    )
    from paperforge.worker.ocr_object_stage import commit_object_roles, run_association_stage
    from paperforge.worker.ocr_pdf_spans import (
        backfill_missing_text_from_pdf,
        backfill_span_metadata_from_pdf,
        extract_pdf_lines_normalized,
    )
    from paperforge.worker.ocr_post_match_normalize import post_match_normalize
    from paperforge.worker.ocr_pre_match_normalize import pre_match_normalize
    from paperforge.worker.ocr_render import render_fulltext_markdown

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    for idx, item in enumerate(manifest):
        key = str(item["key"])
        out_file = out_dir / f"{key}.json"
        if out_file.is_file():
            continue
        raw_rows = _read_jsonl(Path(item["raw_jsonl"]))
        smeta_path = Path(item["source_metadata_json"])
        smeta = json.loads(smeta_path.read_text(encoding="utf-8")) if smeta_path.is_file() else {}
        pdf_path = Path(item["pdf_path"]) if item.get("pdf_path") else None
        has_pdf = bool(pdf_path is not None and pdf_path.is_file())
        pages = max({int(b.get("page") or 1) for b in raw_rows} or {1})

        t0 = time.perf_counter()
        try:
            page_pdf_lines: dict[int, list[dict[str, Any]]] = {}
            if has_pdf and pdf_path is not None:
                with contextlib.suppress(Exception):
                    backfill_span_metadata_from_pdf(raw_rows, pdf_path)
                with contextlib.suppress(Exception):
                    backfill_missing_text_from_pdf(raw_rows, pdf_path)
                with contextlib.suppress(Exception):
                    page_pdf_lines = extract_pdf_lines_normalized(pdf_path)

            structured, doc_struct = build_structured_blocks(
                raw_rows,
                source_metadata=smeta,
                structure_output_dir=None,
                normalize_mode="seed_only",
            )
            structured, doc_struct = pre_match_normalize(
                structured,
                source_frontmatter_anchors=getattr(doc_struct, "source_frontmatter_anchors", None),
                document_structure=doc_struct,
            )
            arb = create_ocr_arbiter(pdf_path=pdf_path if has_pdf else None)
            try:
                stage = run_association_stage(
                    structured,
                    page_pdf_lines_by_page=page_pdf_lines or None,
                    arbiter=arb,
                )
                structured, doc_struct = post_match_normalize(
                    structured,
                    stage.figures,
                    stage.tables,
                    document_structure=doc_struct,
                    source_frontmatter_anchors=getattr(doc_struct, "source_frontmatter_anchors", None),
                    arbiter=arb,
                )
                commit_object_roles(structured, stage.figures, stage.tables, arbiter=arb)
            finally:
                arb.close()

            fc = extract_frontmatter_candidates_from_blocks(structured)
            resolved = resolve_metadata(
                smeta,
                fc,
                page_blocks=raw_rows,
                structured_blocks=structured,
            )
            rendered = render_fulltext_markdown(
                structured_blocks=structured,
                resolved_metadata=resolved,
                figure_inventory=stage.figures,
                table_inventory=stage.tables,
                page_count=pages,
                document_structure=doc_struct,
                reader_payload=stage.reader_payload,
                return_events=True,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            emitted_keys = [
                [int(ev.get("page") or 0), str(ev.get("block_id") or "")]
                for ev in (getattr(rendered, "emitted_block_events", None) or ())
                if ev.get("block_id") is not None
            ]
            md_text = getattr(rendered, "markdown", str(rendered))
            payload = {
                "engine": "v1",
                "key": key,
                "status": "ok",
                "pages": pages,
                "elapsed_ms": round(elapsed_ms, 2),
                "ms_per_page": round(elapsed_ms / max(1, pages), 2),
                "process_peak_rss_mb": _peak_rss_mb(),
                "blocks": [_compact_block_record(b) for b in structured],
                "figures": _compact_figure_inventory(stage.figures),
                "tables": _compact_table_inventory(stage.tables),
                "emitted_block_keys": emitted_keys,
                "markdown_len": len(md_text),
            }
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            payload = {
                "engine": "v1",
                "key": key,
                "status": "error",
                "pages": pages,
                "elapsed_ms": round(elapsed_ms, 2),
                "error": f"{type(exc).__name__}: {exc}",
            }
        out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        print(f"[v1 {idx + 1}/{len(manifest)}] status={payload['status']} pages={pages} ms={payload['elapsed_ms']}", file=sys.stderr, flush=True)
    return 0


def _check_markdown_embed_integrity(md_text: str, bundle_dir: Path) -> tuple[bool, int, int]:
    links = re.findall(r"!\[[^\]]*\]\((assets/[^)]+)\)", md_text)
    if not links:
        return True, 0, 0
    broken = 0
    for rel in links:
        target = bundle_dir / rel
        if not target.is_file() or target.stat().st_size == 0:
            broken += 1
    return broken == 0, len(links), broken


def _run_worker_v2(manifest_path: Path, out_dir: Path) -> int:
    # Enforce PdfiumBackend-only execution (ADR-04)
    sys.modules["fitz"] = None  # type: ignore[assignment]
    sys.modules["pymupdf"] = None  # type: ignore[assignment]
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))

    from paperforge_ocr.runtime import EngineOptions, derive_document, parse_document

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="pfocr_bench_v2_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        for idx, item in enumerate(manifest):
            key = str(item["key"])
            out_file = out_dir / f"{key}.json"
            if out_file.is_file():
                continue
            raw_rows = _read_jsonl(Path(item["raw_jsonl"]))
            pdf_path = Path(item["pdf_path"]) if item.get("pdf_path") else None
            has_pdf = bool(pdf_path is not None and pdf_path.is_file())
            pages = max({int(b.get("page") or 1) for b in raw_rows} or {1})
            materialize = bool(item.get("materialize", True))
            check_det = bool(item.get("check_determinism", False))
            opts = EngineOptions(
                arbiter_mode="hybrid",
                pdf_backend="pdfium",
                materialize_assets=materialize,
                export_markdown=True,
            )

            bundle_dir = tmp_root / f"b_{idx:04d}"
            t0 = time.perf_counter()
            try:
                res = parse_document(
                    raw_rows,
                    bundle_dir,
                    doc_id=f"bench_{idx:04d}",
                    pdf_path=pdf_path if has_pdf else None,
                    options=opts,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                cold_peak_rss_mb = _peak_rss_mb()

                rebuild_elapsed_ms: float | None = None
                rebuild_peak_rss_mb: float | None = None
                rebuild_match: bool | None = None
                if bool(item.get("measure_rebuild", False)):
                    t_reb = time.perf_counter()
                    res_reb = derive_document(
                        bundle_dir,
                        pdf_path=pdf_path if has_pdf else None,
                        options=opts,
                    )
                    rebuild_elapsed_ms = (time.perf_counter() - t_reb) * 1000.0
                    rebuild_peak_rss_mb = _peak_rss_mb()
                    md1_reb = res.markdown_export.markdown if res.markdown_export else ""
                    md2_reb = res_reb.markdown_export.markdown if res_reb.markdown_export else ""
                    rebuild_match = (
                        res.result_hash == res_reb.result_hash
                        and hashlib.sha256(md1_reb.encode("utf-8")).hexdigest()
                        == hashlib.sha256(md2_reb.encode("utf-8")).hexdigest()
                    )

                raw_file = bundle_dir / "raw" / "raw_document.json"
                raw_sha_before = hashlib.sha256(raw_file.read_bytes()).hexdigest() if raw_file.is_file() else ""
                raw_hash_before = res.raw_document.raw_hash
                manifest_raw_hash = str((res.manifest.get("fingerprints") or {}).get("raw_hash") or "")

                det_match: bool | None = None
                if check_det:
                    res2 = derive_document(
                        bundle_dir,
                        pdf_path=pdf_path if has_pdf else None,
                        options=opts,
                    )
                    md1 = res.markdown_export.markdown if res.markdown_export else ""
                    md2 = res2.markdown_export.markdown if res2.markdown_export else ""
                    det_match = (
                        res.result_hash == res2.result_hash
                        and hashlib.sha256(md1.encode("utf-8")).hexdigest()
                        == hashlib.sha256(md2.encode("utf-8")).hexdigest()
                    )

                raw_sha_after = hashlib.sha256(raw_file.read_bytes()).hexdigest() if raw_file.is_file() else ""
                raw_doc_json = json.loads(raw_file.read_text(encoding="utf-8")) if raw_file.is_file() else {}
                raw_immutability_ok = (
                    bool(raw_sha_before)
                    and raw_sha_before == raw_sha_after
                    and bool(raw_hash_before)
                    and raw_hash_before == manifest_raw_hash
                    and raw_doc_json.get("raw_hash") == raw_hash_before
                )

                v2_struct = _read_jsonl(bundle_dir / "derived" / "blocks.structured.jsonl")
                fig_inv = json.loads((bundle_dir / "derived" / "figure_inventory.json").read_text(encoding="utf-8"))
                tbl_inv = json.loads((bundle_dir / "derived" / "table_inventory.json").read_text(encoding="utf-8"))
                rmap = json.loads((bundle_dir / "exports" / "render-map.json").read_text(encoding="utf-8"))
                md_text = (bundle_dir / "exports" / "fulltext.md").read_text(encoding="utf-8")

                embed_ok, embed_total, embed_broken = _check_markdown_embed_integrity(md_text, bundle_dir)
                emitted_keys = [
                    [int(eb.get("page") or 0), str(eb.get("block_id") or "")]
                    for eb in (rmap.get("emitted_blocks") or ())
                    if isinstance(eb, dict) and eb.get("block_id") is not None
                ]
                payload = {
                    "engine": "v2",
                    "key": key,
                    "status": "ok",
                    "has_pdf": has_pdf,
                    "pages": len(res.raw_document.pages),
                    "elapsed_ms": round(elapsed_ms, 2),
                    "ms_per_page": round(elapsed_ms / max(1, len(res.raw_document.pages)), 2),
                    "process_peak_rss_mb": cold_peak_rss_mb,
                    "rebuild_elapsed_ms": round(rebuild_elapsed_ms, 2) if rebuild_elapsed_ms is not None else None,
                    "rebuild_ms_per_page": (
                        round(rebuild_elapsed_ms / max(1, len(res.raw_document.pages)), 2)
                        if rebuild_elapsed_ms is not None
                        else None
                    ),
                    "rebuild_peak_rss_mb": rebuild_peak_rss_mb,
                    "rebuild_determinism_match": rebuild_match,
                    "consistency_passed": bool(res.consistency.passed),
                    "consistency_errors": list(res.consistency.errors),
                    "consistency_warnings_count": int(res.consistency.warning_count),
                    "ledger_conflicts": int(res.resolved_document.ledger.conflict_count),
                    "determinism_match": det_match,
                    "raw_immutability_ok": raw_immutability_ok,
                    "embed_ok": embed_ok,
                    "embed_total": embed_total,
                    "embed_broken": embed_broken,
                    "blocks": [_compact_block_record(b) for b in v2_struct],
                    "figures": _compact_figure_inventory(fig_inv),
                    "tables": _compact_table_inventory(tbl_inv),
                    "emitted_block_keys": emitted_keys,
                    "markdown_len": len(md_text),
                }
            except Exception as exc:
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                payload = {
                    "engine": "v2",
                    "key": key,
                    "status": "error",
                    "pages": pages,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            finally:
                with contextlib.suppress(OSError):
                    shutil.rmtree(bundle_dir)
            out_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            print(
                f"[v2 {idx + 1}/{len(manifest)}] status={payload['status']} pages={payload['pages']} ms={payload['elapsed_ms']}",
                file=sys.stderr,
                flush=True,
            )
    return 0


def run_engine_batch(
    *,
    engine: str,
    items: list[dict[str, Any]],
    out_dir: Path,
    legacy_repo_dir: Path | None,
    workers: int,
    tmp_manifest_dir: Path,
) -> dict[str, dict[str, Any]]:
    """Run v1 or v2 over `items` using isolated worker subprocesses and return `{key: result}`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    missing = [it for it in items if not (out_dir / f"{it['key']}.json").is_file()]
    if missing:
        n_workers = max(1, min(workers, len(missing)))
        shards: list[list[dict[str, Any]]] = [[] for _ in range(n_workers)]
        for idx, it in enumerate(missing):
            shards[idx % n_workers].append(it)

        procs: list[subprocess.Popen[str]] = []
        script_path = Path(__file__).resolve()
        for s_idx, shard in enumerate(shards):
            if not shard:
                continue
            mpath = tmp_manifest_dir / f"manifest_{engine}_{out_dir.name}_{s_idx}_{len(shard)}.json"
            mpath.write_text(json.dumps(shard, ensure_ascii=False), encoding="utf-8")
            cmd = [sys.executable, str(script_path)]
            if engine == "v1":
                assert legacy_repo_dir is not None
                cmd.extend(["--worker-v1", "--manifest", str(mpath), "--legacy-repo-dir", str(legacy_repo_dir), "--worker-out-dir", str(out_dir)])
            else:
                cmd.extend(["--worker-v2", "--manifest", str(mpath), "--worker-out-dir", str(out_dir)])
            procs.append(subprocess.Popen(cmd))

        for proc in procs:
            rc = proc.wait()
            if rc != 0:
                raise RuntimeError(f"Worker {engine} exited with code {rc}")

    results: dict[str, dict[str, Any]] = {}
    for it in items:
        p = out_dir / f"{it['key']}.json"
        if p.is_file():
            results[it["key"]] = json.loads(p.read_text(encoding="utf-8"))
    return results


def _score_role_classification(
    y_true: list[int],
    y_pred: list[int],
) -> dict[str, Any]:
    from sklearn.metrics import accuracy_score, f1_score

    labels = list(range(len(CLASSES)))
    per_cls = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    return {
        "macro_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class_f1": {cls: round(float(val), 4) for cls, val in zip(CLASSES, per_cls, strict=True)},
    }


def _block_lookup(blocks: list[dict[str, Any]]) -> dict[tuple[int, str], dict[str, Any]]:
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for b in blocks:
        key = (int(b.get("page") or 0), str(b.get("block_id") or ""))
        out.setdefault(key, b)
    return out


def evaluate_e1_migration(
    *,
    e1_papers: list[dict[str, Any]],
    vault_ocr_dir: Path,
    v1_results: dict[str, dict[str, Any]],
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """A1: Role Classification F1 (vs E1 silver) + Direct v1<->v2 Role Agreement & Flip Audit."""
    y_true: list[int] = []
    y_v1: list[int] = []
    y_v2: list[int] = []

    total_blocks_all = 0
    v1_unk = 0
    v2_unk = 0
    exact_role_agree = 0
    class_agree = 0
    flip_categories: Counter[str] = Counter()

    for p in e1_papers:
        key = str(p["key"])
        r1 = v1_results.get(key, {})
        r2 = v2_results.get(key, {})
        if r1.get("status") != "ok" or r2.get("status") != "ok":
            continue

        b1_map = _block_lookup(r1["blocks"])
        b2_map = _block_lookup(r2["blocks"])
        silver_rows = _read_jsonl(vault_ocr_dir / key / "structure" / "blocks.structured.jsonl")

        for bkey, b1 in b1_map.items():
            b2 = b2_map.get(bkey)
            if b2 is None:
                continue
            total_blocks_all += 1
            role1 = str(b1.get("role") or "")
            role2 = str(b2.get("role") or "")
            if role1 == "unknown_structural":
                v1_unk += 1
            if role2 == "unknown_structural":
                v2_unk += 1
            if role1 == role2:
                exact_role_agree += 1
            c1 = ROLE_TO_CLASS.get(role1, "other")
            c2 = ROLE_TO_CLASS.get(role2, "other")
            if c1 == c2:
                class_agree += 1
            if role1 != role2:
                if role1 in ("author_bio", "author_bio_heading", "author_bio_asset") and role2 in RESCUED_PROSE_ROLES:
                    flip_categories["author_bio_rescued_to_prose"] += 1
                elif b2.get("is_roman_table_text") and "table_caption" in role2 and "table_caption" not in role1:
                    flip_categories["roman_table_caption_rescued"] += 1
                elif role1 == "unknown_structural" and role2 != "unknown_structural":
                    flip_categories["unknown_resolved_in_v2"] += 1
                elif role2 == "unknown_structural" and role1 != "unknown_structural":
                    flip_categories["new_unknown_in_v2"] += 1
                elif c1 != "heading" and c2 == "heading":
                    flip_categories["heading_rescued_in_v2"] += 1
                elif c1 == "heading" and c2 != "heading":
                    flip_categories["heading_demoted_in_v2"] += 1
                elif c1 == "body" and c2 == "other":
                    flip_categories["body_to_other_shift"] += 1
                elif c1 == "other" and c2 == "body":
                    flip_categories["other_to_body_rescue"] += 1
                else:
                    flip_categories["other_role_refinement"] += 1

        for sb in silver_rows:
            if sb.get("role") == "unknown_structural":
                continue
            skey = (int(sb.get("page") or 0), str(sb.get("block_id") or ""))
            b1 = b1_map.get(skey)
            b2 = b2_map.get(skey)
            if b1 is None or b2 is None:
                continue
            cls_true = ROLE_TO_CLASS.get(str(sb.get("role") or ""), "other")
            cls_1 = ROLE_TO_CLASS.get(str(b1.get("role") or ""), "other")
            cls_2 = ROLE_TO_CLASS.get(str(b2.get("role") or ""), "other")
            y_true.append(CLASS_TO_ID[cls_true])
            y_v1.append(CLASS_TO_ID[cls_1])
            y_v2.append(CLASS_TO_ID[cls_2])

    return {
        "papers_evaluated": len(e1_papers),
        "silver_non_unknown_blocks": len(y_true),
        "all_matched_blocks": total_blocks_all,
        "silver_note": "E1 silver labels originate from v1-era pipeline; inspect both silver F1 and direct v1<->v2 delta.",
        "v1_live_vs_silver": _score_role_classification(y_true, y_v1),
        "v2_live_vs_silver": _score_role_classification(y_true, y_v2),
        "unknown_structural": {
            "v1_count": v1_unk,
            "v1_rate": round(v1_unk / max(1, total_blocks_all), 5),
            "v2_count": v2_unk,
            "v2_rate": round(v2_unk / max(1, total_blocks_all), 5),
        },
        "v1_v2_agreement": {
            "exact_role_agreement": round(exact_role_agree / max(1, total_blocks_all), 5),
            "class_agreement": round(class_agree / max(1, total_blocks_all), 5),
            "total_role_flips": total_blocks_all - exact_role_agree,
            "flip_breakdown": dict(sorted(flip_categories.items())),
        },
    }


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def extract_page_pred_sets(engine_res: dict[str, Any], page_num: int) -> dict[str, Any]:
    """Extract normalized str(block_id) object sets for a single page from v1/v2 output."""
    pblocks = [b for b in (engine_res.get("blocks") or []) if int(b.get("page") or 0) == page_num]
    page_ids = {str(b["block_id"]) for b in pblocks}
    by_id = {str(b["block_id"]): b for b in pblocks}

    fig_assets: dict[str, set[str]] = defaultdict(set)
    fig_caps: dict[str, set[str]] = defaultdict(set)
    fig_inners: dict[str, set[str]] = defaultdict(set)

    for fig in (engine_res.get("figures") or {}).get("matched_figures") or []:
        fid = str(fig.get("figure_id") or "")
        if not fid:
            continue
        fig_pg = int(fig.get("page") or 0)
        for ma in fig.get("matched_assets") or []:
            if int(ma.get("page") or fig_pg) == page_num and ma.get("block_id") is not None:
                fig_assets[fid].add(str(ma["block_id"]))
        if fig_pg == page_num:
            for aid in fig.get("asset_block_ids") or []:
                if str(aid) in page_ids:
                    fig_assets[fid].add(str(aid))
            for tid in fig.get("associated_text_block_ids") or []:
                if str(tid) in page_ids:
                    fig_inners[fid].add(str(tid))
        if int(fig.get("legend_page") or fig_pg) == page_num or fig_pg == page_num:
            lbid = fig.get("legend_block_id")
            if lbid is not None and str(lbid) in page_ids:
                fig_caps[fid].add(str(lbid))
            for lid in fig.get("legend_block_ids") or []:
                if str(lid) in page_ids:
                    fig_caps[fid].add(str(lid))

    for b in pblocks:
        bid = str(b["block_id"])
        own = b.get("_object_owner_id")
        role = str(b.get("role") or "")
        rl = str(b.get("raw_label") or "").lower()
        if own:
            fid = str(own)
            if role in ("figure_asset", "media_asset") or rl in ("image", "figure", "chart"):
                if fid.startswith("figure_") or fid in fig_assets:
                    fig_assets[fid].add(bid)
            elif role == "figure_caption":
                fig_caps[fid].add(bid)
            elif role == "figure_inner_text":
                fig_inners[fid].add(bid)

    same_figure_pairs: set[tuple[str, str]] = set()
    inner_text_pairs: set[tuple[str, str]] = set()
    caption_pairs: set[tuple[str, str]] = set()
    complete_figures: list[tuple[frozenset[str], frozenset[str]]] = []

    for fid, assets in fig_assets.items():
        if not assets:
            continue
        sorted_a = sorted(assets)
        for i in range(len(sorted_a)):
            for j in range(i + 1, len(sorted_a)):
                same_figure_pairs.add((sorted_a[i], sorted_a[j]))
        for tid in fig_inners.get(fid, ()):
            for aid in assets:
                inner_text_pairs.add((tid, aid))
        for cid in fig_caps.get(fid, ()):
            for aid in assets:
                caption_pairs.add((cid, aid))
        complete_figures.append((frozenset(assets), frozenset(fig_caps.get(fid, ()))))

    table_pairs: set[tuple[str, str]] = set()
    for tbl in (engine_res.get("tables") or {}).get("tables") or []:
        cap = tbl.get("caption_block_id")
        if cap is None or str(cap) not in page_ids:
            continue
        cap_s = str(cap)
        abid = tbl.get("asset_block_id")
        apg = int(tbl.get("asset_page") or tbl.get("page") or 0)
        if abid is not None and apg == page_num and str(abid) in page_ids:
            table_pairs.add((cap_s, str(abid)))
        for seg in tbl.get("segments") or []:
            if int(seg.get("page") or tbl.get("page") or 0) == page_num and seg.get("asset_block_id") is not None:
                s_aid = str(seg["asset_block_id"])
                if s_aid in page_ids:
                    table_pairs.add((cap_s, s_aid))

    return {
        "by_id": by_id,
        "same_figure": same_figure_pairs,
        "inner_text": inner_text_pairs,
        "caption_match": caption_pairs,
        "complete_figures": complete_figures,
        "table_pairs": table_pairs,
    }


def score_som_eval(
    *,
    som_records: list[dict[str, Any]],
    results_by_key: dict[str, dict[str, Any]],
    exclude_keys: set[str] | None = None,
) -> dict[str, Any]:
    """Score pairwise + complete-object + false-body-swallow metrics on SoM teacher labels."""
    counts: dict[str, list[int]] = {
        "same_figure": [0, 0, 0],
        "inner_text": [0, 0, 0],
        "caption_match": [0, 0, 0],
        "complete_figure": [0, 0, 0],
        "table_pairing": [0, 0, 0],
    }
    stratum_counts: dict[str, dict[str, list[int]]] = defaultdict(
        lambda: {k: [0, 0, 0] for k in counts}
    )
    body_total = 0
    body_swallowed = 0
    swallow_reasons: Counter[str] = Counter()
    pages_scored = 0

    for rec in som_records:
        key = str(rec["key"])
        if exclude_keys and key in exclude_keys:
            continue
        res = results_by_key.get(key)
        if not res or res.get("status") != "ok":
            continue
        pages_scored += 1
        pg = int(rec["page"])
        stratum = str(rec.get("stratum") or "unknown")
        pred = extract_page_pred_sets(res, pg)

        teacher = rec.get("teacher") or {}
        gt_same: set[tuple[str, str]] = set()
        gt_inner: set[tuple[str, str]] = set()
        gt_cap: set[tuple[str, str]] = set()
        gt_complete: list[tuple[frozenset[str], frozenset[str]]] = []
        for fig in teacher.get("figures") or []:
            assets = sorted(str(a) for a in (fig.get("asset_ids") or []))
            inners = [str(t) for t in (fig.get("inner_text_ids") or [])]
            caps = [str(c) for c in (fig.get("caption_ids") or [])]
            for i in range(len(assets)):
                for j in range(i + 1, len(assets)):
                    gt_same.add((assets[i], assets[j]))
            for t in inners:
                for a in assets:
                    gt_inner.add((t, a))
            for c in caps:
                for a in assets:
                    gt_cap.add((c, a))
            if assets:
                gt_complete.append((frozenset(assets), frozenset(caps)))

        gt_tbl: set[tuple[str, str]] = set()
        for tbl in teacher.get("tables") or []:
            for c in tbl.get("caption_ids") or []:
                for a in tbl.get("asset_ids") or []:
                    gt_tbl.add((str(c), str(a)))

        for name, pred_set, gt_set in (
            ("same_figure", pred["same_figure"], gt_same),
            ("inner_text", pred["inner_text"], gt_inner),
            ("caption_match", pred["caption_match"], gt_cap),
            ("table_pairing", pred["table_pairs"], gt_tbl),
        ):
            tp = len(pred_set & gt_set)
            fp = len(pred_set - gt_set)
            fn = len(gt_set - pred_set)
            counts[name][0] += tp
            counts[name][1] += fp
            counts[name][2] += fn
            stratum_counts[stratum][name][0] += tp
            stratum_counts[stratum][name][1] += fp
            stratum_counts[stratum][name][2] += fn

        # Strict 1-to-1 complete figure object matching
        pred_figs = list(pred["complete_figures"])
        matched_gt: set[int] = set()
        comp_tp = 0
        for p_item in pred_figs:
            for g_idx, g_item in enumerate(gt_complete):
                if g_idx not in matched_gt and p_item == g_item:
                    matched_gt.add(g_idx)
                    comp_tp += 1
                    break
        comp_fp = len(pred_figs) - comp_tp
        comp_fn = len(gt_complete) - comp_tp
        counts["complete_figure"][0] += comp_tp
        counts["complete_figure"][1] += comp_fp
        counts["complete_figure"][2] += comp_fn
        stratum_counts[stratum]["complete_figure"][0] += comp_tp
        stratum_counts[stratum]["complete_figure"][1] += comp_fp
        stratum_counts[stratum]["complete_figure"][2] += comp_fn

        # False body-swallow check
        by_id = pred["by_id"]
        for bid in teacher.get("body_or_formula_ids") or []:
            body_total += 1
            b = by_id.get(str(bid))
            if b is None:
                continue
            role = str(b.get("role") or "")
            if role in NON_BODY_SWALLOW_ROLES or not b.get("render_default", True) or b.get("_object_consumed"):
                body_swallowed += 1
                if role == "figure_inner_text":
                    swallow_reasons["swallowed_as_inner_text"] += 1
                elif role in ("figure_caption", "table_caption"):
                    swallow_reasons["swallowed_as_caption"] += 1
                elif role in ("media_asset", "figure_asset", "table_asset"):
                    swallow_reasons["swallowed_as_asset"] += 1
                else:
                    swallow_reasons[f"non_render:{role}"] += 1

    return {
        "pages_scored": pages_scored,
        "metrics": {k: _prf(v[0], v[1], v[2]) for k, v in counts.items()},
        "false_body_swallow": {
            "gt_body_or_formula_blocks": body_total,
            "swallowed_blocks": body_swallowed,
            "swallow_rate": round(body_swallowed / max(1, body_total), 5),
            "reasons": dict(sorted(swallow_reasons.items())),
        },
        "by_stratum": {
            st: {k: _prf(v[0], v[1], v[2]) for k, v in m.items()}
            for st, m in sorted(stratum_counts.items())
        },
    }


def _paper_summary_stats(res: dict[str, Any]) -> dict[str, Any]:
    blocks = res.get("blocks") or []
    figs = res.get("figures") or {}
    tbls = res.get("tables") or {}
    mfs = figs.get("matched_figures") or []
    fnum_counts = Counter(
        (str(m.get("figure_namespace") or "main"), m.get("figure_number"))
        for m in mfs
        if m.get("figure_number") is not None
    )
    body_chars = sum(
        int(b.get("text_len") or 0)
        for b in blocks
        if b.get("role") in ("body_paragraph", "abstract_body", "backmatter_body")
        and b.get("render_default", True)
    )
    return {
        "unknown_structural": sum(1 for b in blocks if b.get("role") == "unknown_structural"),
        "matched_figures": len(mfs),
        "unmatched_assets": int(figs.get("unmatched_assets_count") or 0),
        "unmatched_legends": int(figs.get("unmatched_legends_count") or 0),
        "matched_tables": len(tbls.get("tables") or []),
        "unmatched_table_caps": int(tbls.get("unmatched_captions_count") or 0),
        "dup_fig_nums": sum(1 for c in fnum_counts.values() if c > 1),
        "body_chars": body_chars,
    }


def evaluate_blind_migration(
    *,
    blind_items: list[dict[str, Any]],
    timing_keys: set[str],
    v1_results: dict[str, dict[str, Any]],
    v2_results: dict[str, dict[str, Any]],
    v2_nomat_results: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """A3: Stability, consistency, determinism, author_bio rescues, latency/RSS, and honest delta audit."""
    v1_ok = sum(1 for it in blind_items if v1_results.get(it["key"], {}).get("status") == "ok")
    v2_ok = sum(1 for it in blind_items if v2_results.get(it["key"], {}).get("status") == "ok")
    v2_consistency_pass = sum(
        1 for it in blind_items if v2_results.get(it["key"], {}).get("consistency_passed")
    )
    v2_ledger_conflicts = sum(
        int(v2_results.get(it["key"], {}).get("ledger_conflicts") or 0) for it in blind_items
    )
    v2_ownership_conflicts = sum(
        int((v2_results.get(it["key"], {}).get("figures") or {}).get("ownership_conflicts_count") or 0)
        + int((v2_results.get(it["key"], {}).get("tables") or {}).get("ownership_conflicts_count") or 0)
        for it in blind_items
    )

    det_checked = [
        v2_results[it["key"]]
        for it in blind_items
        if v2_results.get(it["key"], {}).get("determinism_match") is not None
    ]
    det_passed = sum(1 for r in det_checked if r.get("determinism_match") is True)

    bio_total = 0
    bio_rescued = 0
    bio_retained_non_body = 0

    delta_metrics = (
        "unknown_structural",
        "unmatched_assets",
        "unmatched_legends",
        "unmatched_table_caps",
        "dup_fig_nums",
    )
    delta_breakdown: dict[str, dict[str, int]] = {
        m: {"improved": 0, "tied": 0, "regressed": 0, "v1_total": 0, "v2_total": 0}
        for m in delta_metrics
    }
    body_ratios: list[float] = []
    v1_fig_total = v2_fig_total = v1_tbl_total = v2_tbl_total = 0

    v1_timing_ms: list[float] = []
    v2_timing_ms: list[float] = []
    v2_nomat_timing_ms: list[float] = []
    v2_rebuild_timing_ms: list[float] = []
    v1_all_ms: list[float] = []
    v2_all_ms: list[float] = []
    v1_timing_peak_rss = 0.0
    v2_timing_peak_rss = 0.0
    v2_nomat_timing_peak_rss = 0.0
    v2_rebuild_timing_peak_rss = 0.0
    v1_all_peak_rss = 0.0
    v2_all_peak_rss = 0.0

    consistency_failures: list[dict[str, Any]] = []
    regressions_sample: list[dict[str, Any]] = []

    for it in blind_items:
        key = it["key"]
        pid = it["paper_id"]
        r1 = v1_results.get(key, {})
        r2 = v2_results.get(key, {})

        if r1.get("status") == "ok":
            v1_all_ms.append(float(r1["ms_per_page"]))
            v1_all_peak_rss = max(v1_all_peak_rss, float(r1.get("process_peak_rss_mb") or 0.0))
            if key in timing_keys:
                v1_timing_ms.append(float(r1["ms_per_page"]))
                v1_timing_peak_rss = max(v1_timing_peak_rss, float(r1.get("process_peak_rss_mb") or 0.0))

        if r2.get("status") == "ok":
            v2_all_ms.append(float(r2["ms_per_page"]))
            v2_all_peak_rss = max(v2_all_peak_rss, float(r2.get("process_peak_rss_mb") or 0.0))
            if key in timing_keys:
                v2_timing_ms.append(float(r2["ms_per_page"]))
                v2_timing_peak_rss = max(v2_timing_peak_rss, float(r2.get("process_peak_rss_mb") or 0.0))
            if not r2.get("consistency_passed"):
                consistency_failures.append(
                    {
                        "paper_id": pid,
                        "stratum": it["stratum"],
                        "errors": r2.get("consistency_errors", [])[:5],
                    }
                )

        if v2_nomat_results is not None and key in timing_keys:
            r2_nm = v2_nomat_results.get(key, {})
            if r2_nm.get("status") == "ok":
                v2_nomat_timing_ms.append(float(r2_nm["ms_per_page"]))
                v2_nomat_timing_peak_rss = max(
                    v2_nomat_timing_peak_rss,
                    float(r2_nm.get("process_peak_rss_mb") or 0.0),
                )
                if r2_nm.get("rebuild_ms_per_page") is not None:
                    v2_rebuild_timing_ms.append(float(r2_nm["rebuild_ms_per_page"]))
                    v2_rebuild_timing_peak_rss = max(
                        v2_rebuild_timing_peak_rss,
                        float(r2_nm.get("rebuild_peak_rss_mb") or 0.0),
                    )

        if r1.get("status") != "ok" or r2.get("status") != "ok":
            continue

        b2_by_pk = _block_lookup(r2["blocks"])
        for b1 in r1["blocks"]:
            is_bio = (
                b1.get("_object_owner_family") == "author_bio"
                or str(b1.get("role") or "") in {"author_bio", "author_bio_heading", "author_bio_asset"}
            )
            if is_bio:
                bio_total += 1
                b2 = b2_by_pk.get((int(b1.get("page") or 0), str(b1.get("block_id") or "")))
                if b2 and str(b2.get("role") or "") in RESCUED_PROSE_ROLES:
                    bio_rescued += 1
                else:
                    bio_retained_non_body += 1

        s1 = _paper_summary_stats(r1)
        s2 = _paper_summary_stats(r2)
        v1_fig_total += s1["matched_figures"]
        v2_fig_total += s2["matched_figures"]
        v1_tbl_total += s1["matched_tables"]
        v2_tbl_total += s2["matched_tables"]

        paper_regs: dict[str, Any] = {}
        for m in delta_metrics:
            delta_breakdown[m]["v1_total"] += s1[m]
            delta_breakdown[m]["v2_total"] += s2[m]
            if s2[m] < s1[m]:
                delta_breakdown[m]["improved"] += 1
            elif s2[m] == s1[m]:
                delta_breakdown[m]["tied"] += 1
            else:
                delta_breakdown[m]["regressed"] += 1
                paper_regs[m] = {"v1": s1[m], "v2": s2[m]}

        if s1["body_chars"] > 0:
            ratio = s2["body_chars"] / s1["body_chars"]
            body_ratios.append(ratio)
            if ratio < 0.98:
                paper_regs["body_ratio"] = round(ratio, 4)

        if paper_regs and len(regressions_sample) < 15:
            regressions_sample.append(
                {"paper_id": pid, "stratum": it["stratum"], "pages": r2["pages"], "deltas": paper_regs}
            )

    def _latency_stats(vals: list[float]) -> dict[str, float]:
        if not vals:
            return {"count": 0, "p50_ms_per_page": 0.0, "mean_ms_per_page": 0.0, "p95_ms_per_page": 0.0}
        sv = sorted(vals)
        p95 = sv[min(len(sv) - 1, int(0.95 * (len(sv) - 1)))]
        return {
            "count": len(sv),
            "p50_ms_per_page": round(statistics.median(sv), 2),
            "mean_ms_per_page": round(statistics.mean(sv), 2),
            "p95_ms_per_page": round(p95, 2),
        }

    sorted_ratios = sorted(body_ratios)
    return {
        "sampled_papers": len(blind_items),
        "v1_crash_free_count": v1_ok,
        "v2_crash_free_count": v2_ok,
        "v2_consistency_pass_count": v2_consistency_pass,
        "v2_consistency_failures": consistency_failures[:10],
        "v2_total_ledger_conflicts": v2_ledger_conflicts,
        "v2_total_ownership_conflicts": v2_ownership_conflicts,
        "v2_determinism": {
            "checked_papers": len(det_checked),
            "byte_identical_count": det_passed,
            "pass_rate": round(det_passed / max(1, len(det_checked)), 4),
        },
        "author_bio_rescues": {
            "v1_author_bio_blocks": bio_total,
            "v2_rescued_to_prose": bio_rescued,
            "v2_retained_non_body": bio_retained_non_body,
        },
        "object_totals": {
            "v1_matched_figures": v1_fig_total,
            "v2_matched_figures": v2_fig_total,
            "v1_matched_tables": v1_tbl_total,
            "v2_matched_tables": v2_tbl_total,
        },
        "delta_breakdown": delta_breakdown,
        "body_chars_retention_v2_over_v1": {
            "papers_compared": len(sorted_ratios),
            "median": round(statistics.median(sorted_ratios), 4) if sorted_ratios else 0.0,
            "p10": round(sorted_ratios[max(0, int(0.10 * (len(sorted_ratios) - 1)))], 4) if sorted_ratios else 0.0,
            "min": round(sorted_ratios[0], 4) if sorted_ratios else 0.0,
            "papers_lt_0_99": sum(1 for r in sorted_ratios if r < 0.99),
            "papers_gt_1_01": sum(1 for r in sorted_ratios if r > 1.01),
        },
        "latency_and_rss": {
            "uncontended_sequential_slice": {
                "v1": {**_latency_stats(v1_timing_ms), "peak_rss_mb": v1_timing_peak_rss},
                "v2_postprocess_only": {**_latency_stats(v2_nomat_timing_ms), "peak_rss_mb": v2_nomat_timing_peak_rss},
                "v2_rebuild_cached": {**_latency_stats(v2_rebuild_timing_ms), "peak_rss_mb": v2_rebuild_timing_peak_rss},
                "v2_full_with_crop": {**_latency_stats(v2_timing_ms), "peak_rss_mb": v2_timing_peak_rss},
                "v2_pdfium": {**_latency_stats(v2_timing_ms), "peak_rss_mb": v2_timing_peak_rss},
            },
            "full_blind_pool": {
                "v1": {**_latency_stats(v1_all_ms), "peak_rss_mb": v1_all_peak_rss},
                "v2_pdfium": {**_latency_stats(v2_all_ms), "peak_rss_mb": v2_all_peak_rss},
            },
        },
        "regression_examples": regressions_sample,
    }


def _evaluate_fixtures_secondary(fixtures_dir: Path | None) -> dict[str, Any] | None:
    if fixtures_dir is None or not fixtures_dir.is_dir():
        return None
    sys.modules["fitz"] = None  # type: ignore[assignment]
    sys.modules["pymupdf"] = None  # type: ignore[assignment]
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    if str(Path(__file__).resolve().parent) not in sys.path:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
    from ab_phase2_eval import run_benchmark

    raw = run_benchmark(fixtures_dir)
    exps = raw.get("expectations") or []
    return {
        "note": "Secondary regression check on 4 fixture papers (includes 1 E1 train and 1 E1 eval paper; separated from unseen generalization metrics).",
        "fixtures_count": len(exps),
        "v1_passed": sum(int(e.get("v1_passed") or 0) for e in exps),
        "v1_total": sum(int(e.get("v1_total") or 0) for e in exps),
        "v2_passed": sum(int(e.get("v2_passed") or 0) for e in exps),
        "v2_total": sum(int(e.get("v2_total") or 0) for e in exps),
        "per_fixture": [
            {
                "fixture_id": f"fixture_{i + 1:02d}",
                "pages": e.get("pages"),
                "v1_passed": e.get("v1_passed"),
                "v1_total": e.get("v1_total"),
                "v2_passed": e.get("v2_passed"),
                "v2_total": e.get("v2_total"),
            }
            for i, e in enumerate(exps)
        ],
    }


def run_track_a(
    *,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    db_path: Path | None,
    e1_split_json: Path,
    som_labels_jsonl: Path,
    legacy_repo_dir: Path,
    holdout_audit_json: Path | None = None,
    spotlight_keys: list[str] | None = None,
    fixtures_dir: Path | None = None,
    cache_dir: Path | None = None,
    blind_limit: int = 100,
    timing_limit: int = 20,
    determinism_limit: int = 20,
    workers: int = 6,
    seed: int = 20261202,
) -> dict[str, Any]:
    db_map = build_db_pdf_map(db_path)
    e1_split = json.loads(e1_split_json.read_text(encoding="utf-8"))
    e1_eval_papers = list(e1_split["eval"])
    e1_train_keys = {str(p["key"]) for p in e1_split["train"]}

    som_all = _read_jsonl(som_labels_jsonl)
    som_eval = [r for r in som_all if r.get("split") == "eval"]
    som_unique_keys = sorted({str(r["key"]) for r in som_eval})
    som_overlap_train = sorted(set(som_unique_keys) & e1_train_keys)

    excl = collect_excluded_keys(
        e1_split_json=e1_split_json,
        som_labels_jsonl=som_labels_jsonl,
        holdout_audit_json=holdout_audit_json,
        spotlight_keys=spotlight_keys,
    )
    n_half = blind_limit // 2
    blind_chosen = select_blind_papers(
        vault_ocr_dir=vault_ocr_dir,
        zotero_storage_dir=zotero_storage_dir,
        db_map=db_map,
        excluded_keys=excl,
        n_regular=blind_limit - n_half,
        n_complex=n_half,
        seed=seed,
    )

    # Interleave regular + complex in timing slice
    blind_reg = [x for x in blind_chosen if x[2] == "regular"]
    blind_cpx = [x for x in blind_chosen if x[2] == "complex"]
    timing_half = timing_limit // 2
    timing_keys = {k for k, _, _ in blind_reg[:timing_half]} | {
        k for k, _, _ in blind_cpx[: timing_limit - timing_half]
    }
    det_keys = set(timing_keys) if determinism_limit == timing_limit else {
        k for k, _, _ in blind_chosen[:determinism_limit]
    }

    def _make_item(key: str, paper_id: str, materialize: bool, check_det: bool, stratum: str = "") -> dict[str, Any]:
        pdf = resolve_pdf_for_key(key, vault_ocr_dir, zotero_storage_dir, db_map)
        return {
            "key": key,
            "paper_id": paper_id,
            "stratum": stratum,
            "raw_jsonl": str(vault_ocr_dir / key / "canonical" / "blocks.raw.jsonl"),
            "source_metadata_json": str(vault_ocr_dir / key / "raw" / "source_metadata.json"),
            "pdf_path": str(pdf) if pdf else "",
            "materialize": materialize,
            "check_determinism": check_det,
        }

    e1_items = [_make_item(str(p["key"]), f"e1_{i + 1:03d}", False, False, str(p.get("stratum") or "")) for i, p in enumerate(e1_eval_papers)]
    som_items = [_make_item(k, f"som_{i + 1:03d}", False, False) for i, k in enumerate(som_unique_keys)]
    blind_items = [
        _make_item(k, f"blind_{i + 1:03d}", True, k in det_keys, stratum)
        for i, (k, _p, stratum) in enumerate(blind_chosen)
    ]

    timing_items = [it for it in blind_items if it["key"] in timing_keys]
    timing_items_nomat = [
        {**it, "materialize": False, "check_determinism": False, "measure_rebuild": True}
        for it in timing_items
    ]
    non_timing_blind = [it for it in blind_items if it["key"] not in timing_keys]
    bulk_items_by_key: dict[str, dict[str, Any]] = {}
    for it in e1_items + som_items + non_timing_blind:
        # Prefer materialize=True if a key ever appeared twice
        prev = bulk_items_by_key.get(it["key"])
        if prev is None or (it["materialize"] and not prev["materialize"]):
            bulk_items_by_key[it["key"]] = it
    bulk_items = list(bulk_items_by_key.values())

    with tempfile.TemporaryDirectory(prefix="pfocr_track_a_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        c_root = cache_dir if cache_dir is not None else tmp_dir
        v1_cache = c_root / "v1"
        v2_cache = c_root / "v2"
        v2_nomat_cache = c_root / "v2_timing_nomat"

        # 1. Uncontended sequential timing/RSS slice (workers=1)
        v1_res: dict[str, dict[str, Any]] = {}
        v2_res: dict[str, dict[str, Any]] = {}
        v2_nomat_res: dict[str, dict[str, Any]] = {}
        if timing_items:
            v1_res.update(
                run_engine_batch(
                    engine="v1",
                    items=timing_items,
                    out_dir=v1_cache,
                    legacy_repo_dir=legacy_repo_dir,
                    workers=1,
                    tmp_manifest_dir=tmp_dir,
                )
            )
            v2_nomat_res.update(
                run_engine_batch(
                    engine="v2",
                    items=timing_items_nomat,
                    out_dir=v2_nomat_cache,
                    legacy_repo_dir=None,
                    workers=1,
                    tmp_manifest_dir=tmp_dir,
                )
            )
            v2_res.update(
                run_engine_batch(
                    engine="v2",
                    items=timing_items,
                    out_dir=v2_cache,
                    legacy_repo_dir=None,
                    workers=1,
                    tmp_manifest_dir=tmp_dir,
                )
            )

        # 2. Bulk parallel evaluation across E1 + SoM + remaining Blind
        if bulk_items:
            v1_res.update(
                run_engine_batch(
                    engine="v1",
                    items=bulk_items,
                    out_dir=v1_cache,
                    legacy_repo_dir=legacy_repo_dir,
                    workers=workers,
                    tmp_manifest_dir=tmp_dir,
                )
            )
            v2_res.update(
                run_engine_batch(
                    engine="v2",
                    items=bulk_items,
                    out_dir=v2_cache,
                    legacy_repo_dir=None,
                    workers=workers,
                    tmp_manifest_dir=tmp_dir,
                )
            )

    a1 = evaluate_e1_migration(
        e1_papers=e1_eval_papers,
        vault_ocr_dir=vault_ocr_dir,
        v1_results=v1_res,
        v2_results=v2_res,
    )
    a2_v1_all = score_som_eval(som_records=som_eval, results_by_key=v1_res)
    a2_v2_all = score_som_eval(som_records=som_eval, results_by_key=v2_res)
    a2_v1_disjoint = score_som_eval(som_records=som_eval, results_by_key=v1_res, exclude_keys=e1_train_keys)
    a2_v2_disjoint = score_som_eval(som_records=som_eval, results_by_key=v2_res, exclude_keys=e1_train_keys)

    a3 = evaluate_blind_migration(
        blind_items=blind_items,
        timing_keys=timing_keys,
        v1_results=v1_res,
        v2_results=v2_res,
        v2_nomat_results=v2_nomat_res,
    )
    fixtures_sec = _evaluate_fixtures_secondary(fixtures_dir)

    return {
        "schema_version": "1.0",
        "track": "A_migration_v1_vs_v2",
        "corpus_isolation": {
            "e1_eval_papers": len(e1_eval_papers),
            "e1_journal_overlap": int(e1_split.get("journal_overlap", 0)),
            "som_eval_pages": len(som_eval),
            "som_eval_papers": len(som_unique_keys),
            "som_e1_train_overlap_papers": len(som_overlap_train),
            "blind_excluded_keys": len(excl),
            "blind_sampled_papers": len(blind_items),
            "blind_regular_count": sum(1 for x in blind_chosen if x[2] == "regular"),
            "blind_complex_count": sum(1 for x in blind_chosen if x[2] == "complex"),
        },
        "a1_e1_role_classification": a1,
        "a2_som_visual_objects": {
            "all_100_pages": {"v1": a2_v1_all, "v2": a2_v2_all},
            "strictly_e1_disjoint": {"v1": a2_v1_disjoint, "v2": a2_v2_disjoint},
        },
        "a3_blind_100_stability": a3,
        "secondary_fixtures_regression": fixtures_sec,
    }


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track A Benchmark: Legacy v1 vs Standalone PaperForge-ocr v2")
    parser.add_argument("--vault-ocr-dir", type=Path, default=_env_path("PFOCR_VAULT_OCR_DIR"))
    parser.add_argument("--zotero-storage-dir", type=Path, default=_env_path("PFOCR_ZOTERO_STORAGE"))
    parser.add_argument("--db-path", type=Path, default=_env_path("PFOCR_DB_PATH"))
    parser.add_argument("--e1-split-json", type=Path, default=_env_path("PFOCR_E1_SPLIT_JSON"))
    parser.add_argument("--som-labels-jsonl", type=Path, default=_env_path("PFOCR_SOM_LABELS_JSONL"))
    parser.add_argument("--legacy-repo-dir", type=Path, default=_env_path("PFOCR_LEGACY_REPO_DIR"))
    parser.add_argument("--holdout-audit-json", type=Path, default=_env_path("PFOCR_HOLDOUT_AUDIT_JSON"))
    parser.add_argument("--spotlight-keys", default=os.environ.get("PFOCR_SPOTLIGHT_KEYS", ""))
    parser.add_argument("--fixtures-dir", type=Path, default=_env_path("PFOCR_FIXTURES_DIR"))
    parser.add_argument("--cache-dir", type=Path, default=_env_path("PFOCR_BENCH_CACHE_DIR"))
    parser.add_argument("--output-json", type=Path, default=_env_path("PFOCR_TRACK_A_OUT"))
    parser.add_argument("--blind-limit", type=int, default=100)
    parser.add_argument("--timing-limit", type=int, default=20)
    parser.add_argument("--determinism-limit", type=int, default=20)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261202)
    parser.add_argument("--worker-v1", action="store_true")
    parser.add_argument("--worker-v2", action="store_true")
    parser.add_argument("--manifest", type=Path, default=None)
    parser.add_argument("--worker-out-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.worker_v1:
        assert args.manifest and args.legacy_repo_dir and args.worker_out_dir
        return _run_worker_v1(args.manifest, args.legacy_repo_dir, args.worker_out_dir)
    if args.worker_v2:
        assert args.manifest and args.worker_out_dir
        return _run_worker_v2(args.manifest, args.worker_out_dir)

    required = {
        "--vault-ocr-dir": args.vault_ocr_dir,
        "--e1-split-json": args.e1_split_json,
        "--som-labels-jsonl": args.som_labels_jsonl,
        "--legacy-repo-dir": args.legacy_repo_dir,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        print(f"Skipped: missing required arguments/env vars: {', '.join(missing)}", file=sys.stderr)
        return 0

    spot = [k.strip() for k in args.spotlight_keys.split(",") if k.strip()] or None
    result = run_track_a(
        vault_ocr_dir=args.vault_ocr_dir,
        zotero_storage_dir=args.zotero_storage_dir,
        db_path=args.db_path,
        e1_split_json=args.e1_split_json,
        som_labels_jsonl=args.som_labels_jsonl,
        legacy_repo_dir=args.legacy_repo_dir,
        holdout_audit_json=args.holdout_audit_json,
        spotlight_keys=spot,
        fixtures_dir=args.fixtures_dir,
        cache_dir=args.cache_dir,
        blind_limit=args.blind_limit,
        timing_limit=args.timing_limit,
        determinism_limit=args.determinism_limit,
        workers=args.workers,
        seed=args.seed,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
