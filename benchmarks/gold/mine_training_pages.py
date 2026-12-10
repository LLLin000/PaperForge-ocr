"""Zero-cost Active Mining Discovery over locally cached OCR bundles.

Scans ``*/canonical/blocks.raw.jsonl`` in a read-only vault OCR directory,
enforces strict journal/DOI/key isolation against ``sealed_holdout``,
verifies local PDF availability, and ranks diverse underrepresented pages
(Callouts/Highlights, Box panels, Complex Frontmatter, Figure/Table/Footnote
boundary cases) for targeted Phase 2B Dual-VLM annotation.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_migration_vs_legacy import build_db_pdf_map, resolve_pdf_for_key  # noqa: E402

from gold.split_firewall import (  # noqa: E402
    UNKNOWN_JOURNAL,
    audit_split_isolation,
    canonicalize_doi,
    canonicalize_journal,
)

_RE_UNBOXED_CALLOUT = re.compile(
    r"(?im)^(?:#+\s*)?(?:highlights?|key\s+points?|research\s+in\s+context|"
    r"what\s+is\s+(?:already\s+)?known|what\s+this\s+(?:study|paper)\s+adds|"
    r"added\s+value\s+of\s+this\s+study|clinical\s+perspective|in\s+brief|"
    r"editor'?s\s+note|key\s+insights?|article\s+highlights?|核心提示|文章亮点|要点总结)\b"
)
_RE_BOXED_CALLOUT = re.compile(
    r"(?im)^(?:box\s+\d+\b|summary\s+box\b|clinical\s+box\b|take-home\s+messages?\b|"
    r"practice\s+points?\b|boxed\s+summary\b)"
)
_RE_BULLET = re.compile(r"^\s*(?:[•▪■►●]|[-*]\s+)")
_RE_ARTICLE_INFO = re.compile(r"(?i)^(?:article\s+info|article\s+information|article\s+history)\b")
_RE_BILINGUAL_CN = re.compile(r"[\u4e00-\u9fff]")


def _normalize_journal(name: str | None) -> str:
    return canonicalize_journal(name)


def _load_db_metadata(db_path: Path | None) -> dict[str, dict[str, str]]:
    if db_path is None or not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute("SELECT zotero_key, journal, year, doi FROM papers").fetchall()
        return {
            str(r[0]): {
                "journal": _normalize_journal(r[1]),
                "journal_raw": str(r[1] or ""),
                "year": str(r[2] or ""),
                "doi": canonicalize_doi(r[3]),
            }
            for r in rows
        }
    finally:
        conn.close()


def _read_raw_by_page(raw_path: Path) -> dict[int, list[dict[str, Any]]]:
    by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for ln in raw_path.read_text(encoding="utf-8", errors="replace").splitlines():
        ln = ln.strip()
        if not ln:
            continue
        obj = json.loads(ln)
        pg = int(obj.get("page") or 0)
        if pg > 0:
            by_pg[pg].append(obj)
    return by_pg


def _norm_txt(row: dict[str, Any]) -> str:
    return str(row.get("text") or row.get("block_content") or "").strip()


def _score_page(pg: int, rows: list[dict[str, Any]]) -> dict[str, tuple[float, list[str]]]:
    """Return candidate bucket -> (score, reasons) using zero-API raw-only signals."""
    out: dict[str, tuple[float, list[str]]] = {}
    if len(rows) < 4:
        return out

    texts = [_norm_txt(r) for r in rows]
    labels = [str(r.get("raw_label") or r.get("block_label") or "").lower() for r in rows]

    # 1. Unboxed Callouts / Highlights / Key Points (Page 1-2 pre-Body focus)
    if pg <= 2:
        reasons_uc: list[str] = []
        score_uc = 0.0
        n_anchor = sum(1 for t in texts if _RE_UNBOXED_CALLOUT.search(t))
        n_q = sum(1 for t in texts if len(t) <= 140 and t.endswith(("?", "？")))
        n_bullets = sum(1 for t in texts if _RE_BULLET.match(t) and len(t) >= 20)
        if n_anchor > 0:
            score_uc += 5.0 * n_anchor
            reasons_uc.append(f"callout_anchor={n_anchor}")
        if n_q >= 2:
            score_uc += 2.5 + n_q
            reasons_uc.append(f"qa_questions={n_q}")
        if n_bullets >= 2 and (n_anchor > 0 or any(lb == "abstract" for lb in labels)):
            score_uc += 2.0 + 0.5 * n_bullets
            reasons_uc.append(f"bullets={n_bullets}")
        if score_uc >= 5.0:
            out["unboxed_callout_highlights"] = (score_uc, reasons_uc)

    # 2. Boxed Callout / Clinical Box Panels (any page)
    n_box = sum(1 for t in texts if _RE_BOXED_CALLOUT.search(t))
    if n_box > 0:
        out["boxed_callout_panel"] = (5.0 + n_box * 2.0, [f"box_heading={n_box}"])

    # 3. Complex Frontmatter (multi doc_title, ARTICLE INFO, QR + correspondence, Page-2 title, Chinese bilingual)
    if pg <= 2:
        reasons_fm: list[str] = []
        score_fm = 0.0
        n_dt = sum(1 for lb in labels if lb == "doc_title")
        n_artinfo = sum(1 for t in texts if _RE_ARTICLE_INFO.search(t))
        has_qr = any("quick response" in t.lower() or "qr" == t.lower() for t in texts)
        has_cjk = sum(1 for t in texts if _RE_BILINGUAL_CN.search(t)) >= 2
        has_latin = sum(1 for t in texts if re.search(r"[A-Za-z]{4,}", t)) >= 2
        if n_dt >= 2:
            score_fm += 4.5
            reasons_fm.append(f"multi_doc_title={n_dt}")
        if n_artinfo > 0:
            score_fm += 4.0
            reasons_fm.append("article_info_panel")
        if has_qr:
            score_fm += 3.0
            reasons_fm.append("qr_badge")
        if pg == 2 and n_dt >= 1:
            score_fm += 4.0
            reasons_fm.append("cover_p1_title_on_p2")
        if has_cjk and has_latin:
            score_fm += 2.5
            reasons_fm.append("cjk_bilingual")
        if score_fm >= 4.0:
            out["complex_frontmatter"] = (score_fm, reasons_fm)

    # 4. Tricky Figure / Table / Footnote boundaries
    n_vfn = sum(1 for lb in labels if lb in ("vision_footnote", "footnote"))
    n_fig = sum(1 for lb in labels if lb in ("image", "figure", "chart"))
    n_tbl = sum(1 for lb in labels if lb == "table")
    n_short_fig_title = sum(
        1
        for lb, t in zip(labels, texts, strict=True)
        if lb == "figure_title" and 0 < len(t) <= 36 and not re.match(r"^(?:fig(?:ure)?|table)\b", t, re.I)
    )
    if (n_vfn >= 1 and (n_tbl >= 1 or n_fig >= 2)) or (n_short_fig_title >= 1 and (n_fig >= 1 or n_tbl >= 1)):
        score_ft = 2.0 * n_vfn + 2.5 * n_short_fig_title + (1.5 if n_fig >= 2 else 0.0) + (1.5 if n_tbl >= 1 else 0.0)
        if score_ft >= 4.0:
            reasons_ft = []
            if n_vfn:
                reasons_ft.append(f"vision_footnote={n_vfn}")
            if n_short_fig_title:
                reasons_ft.append(f"short_unprefixed_fig_title={n_short_fig_title}")
            if n_fig >= 2:
                reasons_ft.append(f"multi_media={n_fig}")
            if n_tbl >= 1:
                reasons_ft.append(f"tables={n_tbl}")
            out["tricky_figure_table_footnotes"] = (score_ft, reasons_ft)

    return out


def mine_candidates(
    *,
    vault_ocr_dir: Path,
    db_path: Path | None,
    zotero_storage_dir: Path | None,
    corpus_path: Path,
    quotas: dict[str, int] | None = None,
    max_per_journal: int = 2,
) -> dict[str, Any]:
    """Scan local OCR cache and return strictly isolated, journal-diverse candidates."""
    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    meta_by_key = _load_db_metadata(db_path)
    db_map = build_db_pdf_map(db_path) if db_path else {}

    corpus_keys = {str(p["key"]) for p in (corpus.get("papers") or ())}
    sealed_papers = [p for p in (corpus.get("papers") or ()) if p.get("split") == "sealed_holdout"]
    sealed_journals = {canonicalize_journal(p.get("journal")) for p in sealed_papers}
    sealed_dois = {
        d
        for d in (
            canonicalize_doi(p.get("doi")) or canonicalize_doi(meta_by_key.get(str(p.get("key")), {}).get("doi"))
            for p in sealed_papers
        )
        if d
    }
    sealed_records: list[dict[str, Any]] = []
    for p in sealed_papers:
        rec: dict[str, Any] = {"key": str(p.get("key") or ""), "journal": p.get("journal")}
        doi_v = canonicalize_doi(p.get("doi")) or canonicalize_doi(meta_by_key.get(str(p.get("key")), {}).get("doi"))
        if doi_v:
            rec["doi"] = doi_v
        if p.get("pdf_sha256"):
            rec["pdf_sha256"] = p.get("pdf_sha256")
        sealed_records.append(rec)

    if quotas is None:
        quotas = {
            "unboxed_callout_highlights": 20,
            "boxed_callout_panel": 10,
            "complex_frontmatter": 10,
            "tricky_figure_table_footnotes": 10,
        }

    scanned_bundles = 0
    with_pdf = 0
    excluded_corpus = 0
    excluded_sealed_journal = 0
    excluded_sealed_doi = 0
    bucket_pool: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for entry in sorted(vault_ocr_dir.iterdir(), key=lambda p: p.name):
        if not entry.is_dir():
            continue
        raw_path = entry / "canonical" / "blocks.raw.jsonl"
        if not raw_path.is_file():
            continue
        scanned_bundles += 1
        key = entry.name
        if key in corpus_keys:
            excluded_corpus += 1
            continue
        m = meta_by_key.get(key, {})
        journal = canonicalize_journal(m.get("journal"))
        doi = canonicalize_doi(m.get("doi"))
        if journal in sealed_journals:
            excluded_sealed_journal += 1
            continue
        if doi and doi in sealed_dois:
            excluded_sealed_doi += 1
            continue

        pdf_p = resolve_pdf_for_key(key, vault_ocr_dir, zotero_storage_dir, db_map)
        if pdf_p is None or not pdf_p.is_file():
            continue
        with_pdf += 1

        try:
            by_pg = _read_raw_by_page(raw_path)
        except Exception:
            continue

        for pg, prows in sorted(by_pg.items()):
            b_scores = _score_page(pg, prows)
            for bname, (sc, reasons) in b_scores.items():
                bucket_pool[bname].append(
                    {
                        "key": key,
                        "page": pg,
                        "stratum": bname,
                        "reason": ",".join(reasons),
                        "score": round(sc, 3),
                        "journal": journal,
                        "year": m.get("year") or "",
                        "doi": doi,
                        "raw_blocks": len(prows),
                    }
                )

    selected: list[dict[str, Any]] = []
    seen_pages: set[tuple[str, int]] = set()
    journal_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()

    for bname, limit in quotas.items():
        ranked = sorted(
            bucket_pool.get(bname, []),
            key=lambda x: (-float(x["score"]), x["key"], int(x["page"])),
        )
        for cand in ranked:
            if bucket_counts[bname] >= limit:
                break
            pk = (cand["key"], int(cand["page"]))
            if pk in seen_pages:
                continue
            j = canonicalize_journal(cand["journal"])
            if journal_counts[j] >= max_per_journal:
                continue
            seen_pages.add(pk)
            journal_counts[j] += 1
            bucket_counts[bname] += 1
            selected.append(cand)

    # Strict post-selection isolation proof via the shared firewall (no unknown exemption).
    sel_keys = {c["key"] for c in selected}
    sel_journals = {canonicalize_journal(c["journal"]) for c in selected} - {UNKNOWN_JOURNAL}
    _audit = audit_split_isolation(selected, sealed_records)
    isolation_audit = {
        "corpus_key_overlap": len(sel_keys & corpus_keys),
        "sealed_key_overlap": _audit["key_overlap_count"],
        "sealed_journal_overlap": _audit["canonical_journal_overlap_count"],
        "sealed_doi_overlap": _audit["doi_overlap_count"],
        "pdf_sha256_overlap": _audit["pdf_sha256_overlap_count"],
        "unknown_journal_conflict": _audit["unknown_journal_conflict"],
        "is_clean": _audit["is_clean"],
        "firewall": _audit,
    }

    return {
        "schema_version": "1.0",
        "scan_summary": {
            "scanned_raw_bundles": scanned_bundles,
            "excluded_in_existing_corpus": excluded_corpus,
            "excluded_sealed_journal": excluded_sealed_journal,
            "excluded_sealed_doi": excluded_sealed_doi,
            "eligible_bundles_with_pdf": with_pdf,
            "raw_pool_sizes": {k: len(v) for k, v in sorted(bucket_pool.items())},
        },
        "isolation_audit": isolation_audit,
        "selected_count": len(selected),
        "selected_journals_count": len(sel_journals),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "candidates": selected,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Active-mine training pages from cached OCR bundles.")
    parser.add_argument(
        "--vault-ocr-dir",
        type=Path,
        default=Path(os.environ["PFOCR_VAULT_OCR_DIR"]) if os.environ.get("PFOCR_VAULT_OCR_DIR") else None,
    )
    parser.add_argument(
        "--zotero-storage-dir",
        type=Path,
        default=Path(os.environ["PFOCR_ZOTERO_STORAGE"]) if os.environ.get("PFOCR_ZOTERO_STORAGE") else None,
    )
    parser.add_argument(
        "--db-path",
        type=Path,
        default=Path(os.environ["PFOCR_DB_PATH"]) if os.environ.get("PFOCR_DB_PATH") else None,
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "visual_benchmark_corpus_v2.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "mined_candidates_v1.json",
    )
    parser.add_argument("--max-per-journal", type=int, default=2)
    args = parser.parse_args(argv)

    if args.vault_ocr_dir is None or not args.vault_ocr_dir.is_dir():
        print("Skipped: --vault-ocr-dir (or PFOCR_VAULT_OCR_DIR) is required.", file=sys.stderr)
        return 0

    result = mine_candidates(
        vault_ocr_dir=args.vault_ocr_dir,
        db_path=args.db_path,
        zotero_storage_dir=args.zotero_storage_dir,
        corpus_path=args.corpus,
        max_per_journal=args.max_per_journal,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Scan summary: {result['scan_summary']}")
    print(f"Isolation audit: {result['isolation_audit']}")
    print(f"Selected {result['selected_count']} candidates across {result['selected_journals_count']} known journals: {result['bucket_counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
