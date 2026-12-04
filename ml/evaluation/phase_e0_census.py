"""Read-only OCR & Deep Search Error-Propagation Census across an OCR vault.

Scans `blocks.structured.jsonl`, `figure_inventory.json`, `table_inventory.json`,
and optional SQLite `body_units`/`object_units` tables to report role indexing
breakdown and suspect structural defects.
"""

from __future__ import annotations

import argparse
import json
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import add_common_data_args, require_dir  # noqa: E402

HEADING_ROLES = frozenset({"section_heading", "subsection_heading", "sub_subsection_heading"})
BODY_ROLES = frozenset({"body_paragraph", "abstract_body"})
CAPTION_ROLES = frozenset({"figure_caption", "table_caption"})

RE_CAPTION_PREFIX = re.compile(
    r"^\s*(?:supplementary\s+|extended\s+data\s+)?(?:fig(?:ure|\.)?|table|tbl\.?)\s*[sS]?\d+(?:[a-zA-Z])?\s*[\.\:\-\u2013\u2014\)]",
    re.IGNORECASE,
)
RE_NUMBERED_HEADING = re.compile(
    r"^\s*(?:\d+(?:\.\d+){0,3}|[IVX]{1,4})\.?\s+[A-Z][A-Za-z0-9\-\s/,():]{2,80}$"
)
RE_STD_HEADING = re.compile(
    r"^\s*(?:abstract|introduction|background|methods?|materials?\s+and\s+methods?|patients?\s+and\s+methods?|experimental|results?|discussion|conclusions?|acknowledg(?:e)?ments?|references|funding|ethics|limitations|statistical\s+analysis)\s*\.?\s*$",
    re.IGNORECASE,
)
RE_BIB_PATTERN = re.compile(
    r"(?:\bet\s+al\.|\bdoi\s*:|\b(?:19|20)\d{2}\s*[;:,]\s*\d+\s*(?:\(\d+\))?\s*[:\-]\s*\d+|\[\d+\]\s+[A-Z][a-z]+)",
    re.IGNORECASE,
)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a read-only structural and error-propagation census over an OCR vault."
    )
    add_common_data_args(parser, include_db=True)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output census JSON path (default: <output-dir>/phase_e0_census_v2.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    out_json = args.out_json or (args.output_dir / "phase_e0_census_v2.json")

    t0 = time.perf_counter()

    db_papers: dict[str, dict[str, Any]] = {}
    body_unit_stats: dict[str, tuple[int, int]] = {}
    obj_unit_stats: dict[str, int] = {}
    if args.db_path is not None and args.db_path.is_file():
        conn = sqlite3.connect(f"file:{args.db_path.as_posix()}?mode=ro", uri=True)
        try:
            for row in conn.execute(
                "SELECT zotero_key, title, year, journal, domain, ocr_status, lifecycle, has_pdf FROM papers"
            ):
                db_papers[row[0]] = {
                    "title": row[1] or "",
                    "year": row[2],
                    "journal": (row[3] or "").strip(),
                    "domain": (row[4] or "").strip(),
                    "ocr_status": row[5] or "",
                    "lifecycle": row[6] or "",
                    "has_pdf": bool(row[7]),
                }
            for row in conn.execute(
                "SELECT paper_id, COUNT(*), COALESCE(SUM(LENGTH(unit_text)), 0) FROM body_units GROUP BY paper_id"
            ):
                body_unit_stats[row[0]] = (int(row[1]), int(row[2]))
            for row in conn.execute("SELECT paper_id, COUNT(*) FROM object_units GROUP BY paper_id"):
                obj_unit_stats[row[0]] = int(row[1])
        finally:
            conn.close()

    role_indexed_stats: dict[str, Counter[str]] = defaultdict(Counter)
    health_counts: Counter[str] = Counter()
    fig_stats: Counter[str] = Counter()
    defect_counts: Counter[str] = Counter()
    defect_papers: dict[str, set[str]] = defaultdict(set)
    defect_by_health: dict[str, Counter[str]] = defaultdict(Counter)
    defect_samples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    dropped_prose_chars_total = 0
    indexed_body_chars_total = 0
    paper_summaries: list[dict[str, Any]] = []
    total_papers = 0
    total_blocks = 0

    for paper_dir in sorted(ocr_root.iterdir()):
        if not paper_dir.is_dir():
            continue
        key = paper_dir.name
        blocks_path = paper_dir / "structure" / "blocks.structured.jsonl"
        meta_path = paper_dir / "meta.json"
        if not blocks_path.is_file() or not meta_path.is_file():
            continue

        total_papers += 1
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        health = str(meta.get("ocr_health_overall") or "unknown").lower()
        health_counts[health] += 1
        page_count = int(meta.get("page_count") or 0)

        fig_inv_p = paper_dir / "structure" / "figure_inventory.json"
        if fig_inv_p.is_file():
            try:
                fi = json.loads(fig_inv_p.read_text(encoding="utf-8"))
                if isinstance(fi, dict):
                    for k in (
                        "matched_figures",
                        "ambiguous_figures",
                        "unmatched_legends",
                        "unmatched_assets",
                        "unresolved_clusters",
                        "held_figures",
                        "rejected_legends",
                        "ownership_conflicts",
                    ):
                        n = len(fi.get(k) or [])
                        if n > 0:
                            fig_stats[k] += n
                            fig_stats[f"papers_with_{k}"] += 1
            except Exception:
                pass

        tbl_inv_p = paper_dir / "structure" / "table_inventory.json"
        if tbl_inv_p.is_file():
            try:
                ti = json.loads(tbl_inv_p.read_text(encoding="utf-8"))
                if isinstance(ti, dict):
                    for k in ("tables", "matched_tables", "unmatched_captions", "unmatched_tables", "held_tables"):
                        n = len(ti.get(k) or [])
                        if n > 0:
                            fig_stats[f"tbl_{k}"] += n
            except Exception:
                pass

        blocks: list[dict[str, Any]] = []
        max_page = page_count
        with open(blocks_path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                b = json.loads(line)
                blocks.append(b)
                pg = int(b.get("page") or 0)
                if pg > max_page:
                    max_page = pg

        total_blocks += len(blocks)
        first_ref_page = max_page + 1
        for b in blocks:
            if b.get("role") in ("reference_item", "reference_heading"):
                pg = int(b.get("page") or 0)
                if 0 < pg < first_ref_page:
                    first_ref_page = pg

        paper_body_chars = 0
        paper_dropped_prose_chars = 0
        paper_defects: Counter[str] = Counter()

        for b in blocks:
            role = str(b.get("role") or "unknown")
            seed = str(b.get("seed_role") or "unknown")
            rsrc = str(b.get("role_source") or "unknown")
            idx_def = bool(b.get("index_default"))
            conf = b.get("role_confidence")
            text = str(b.get("text") or "").strip()
            pg = int(b.get("page") or 0)

            role_indexed_stats[role]["indexed" if idx_def else "dropped"] += 1
            if idx_def and role in BODY_ROLES:
                paper_body_chars += len(text)
                indexed_body_chars_total += len(text)

            def _flag(
                dtype: str,
                *,
                _key: str = key,
                _health: str = health,
                _paper_defects: Counter[str] = paper_defects,
                _pg: int = pg,
                _max_page: int = max_page,
                _b: dict[str, Any] = b,
                _seed: str = seed,
                _role: str = role,
                _rsrc: str = rsrc,
                _idx_def: bool = idx_def,
                _conf: Any = conf,
                _text: str = text,
            ) -> None:
                defect_counts[dtype] += 1
                defect_papers[dtype].add(_key)
                defect_by_health[_health][dtype] += 1
                _paper_defects[dtype] += 1
                if len(defect_samples[dtype]) < 8:
                    defect_samples[dtype].append(
                        {
                            "key": _key,
                            "page": _pg,
                            "max_page": _max_page,
                            "block_id": _b.get("block_id"),
                            "seed_role": _seed,
                            "role": _role,
                            "role_source": _rsrc,
                            "index_default": _idx_def,
                            "conf": _conf,
                            "health": _health,
                            "text": _text[:160],
                        }
                    )

            if role in BODY_ROLES and text:
                if RE_CAPTION_PREFIX.match(text):
                    _flag("caption_as_body")
                elif len(text) <= 90 and not text.endswith((".", "?", ";", ",")) and (
                    RE_NUMBERED_HEADING.match(text) or RE_STD_HEADING.match(text)
                ):
                    _flag("heading_as_body")
                elif (
                    pg >= max(first_ref_page, max_page - 2)
                    and first_ref_page <= max_page
                    and len(RE_BIB_PATTERN.findall(text)) >= 2
                ):
                    _flag("reference_as_body")

            elif role in HEADING_ROLES and text:
                if len(text) > 150 or (len(text) > 95 and ". " in text):
                    _flag("body_as_heading")
                elif RE_CAPTION_PREFIX.match(text):
                    _flag("caption_as_heading")

            elif role == "reference_item" and text:
                if max_page >= 5 and 1 <= pg <= int(max_page * 0.55) and len(text) >= 100 and not RE_BIB_PATTERN.search(text):
                    _flag("body_dropped_as_early_reference")
                    paper_dropped_prose_chars += len(text)
                    dropped_prose_chars_total += len(text)

            elif role == "unknown_structural" and text:
                if len(text) >= 120 and not RE_BIB_PATTERN.search(text):
                    _flag("prose_stuck_in_unknown_structural")
                    if not idx_def:
                        paper_dropped_prose_chars += len(text)
                        dropped_prose_chars_total += len(text)
                elif len(text) <= 90 and (RE_NUMBERED_HEADING.match(text) or RE_STD_HEADING.match(text)):
                    _flag("heading_stuck_in_unknown_structural")

            elif role == "figure_caption_candidate" and text:
                if RE_CAPTION_PREFIX.match(text):
                    _flag("unmatched_figure_caption_candidate")
                elif len(text) >= 150:
                    _flag("body_stuck_in_fig_caption_candidate")

            elif role in CAPTION_ROLES and text:
                if len(text) > 600 and not RE_CAPTION_PREFIX.match(text):
                    _flag("body_as_caption")

            elif role in ("noise", "frontmatter_noise", "backmatter_body") and text:
                if not idx_def and max_page >= 4 and 2 <= pg <= max_page - 1 and len(text) >= 220 and not RE_BIB_PATTERN.search(text):
                    _flag("long_midpage_prose_dropped_as_noise_or_backmatter")
                    paper_dropped_prose_chars += len(text)
                    dropped_prose_chars_total += len(text)

        bu_cnt, bu_chars = body_unit_stats.get(key, (0, 0))
        ou_cnt = obj_unit_stats.get(key, 0)
        cov = (bu_chars / paper_body_chars) if paper_body_chars > 500 else 1.0
        if db_papers:
            if paper_body_chars > 2000 and bu_cnt == 0:
                defect_counts["zero_body_units_with_body_text"] += 1
                defect_papers["zero_body_units_with_body_text"].add(key)
                paper_defects["zero_body_units_with_body_text"] += 1
            elif paper_body_chars > 3000 and cov < 0.60:
                defect_counts["low_body_unit_coverage_lt60pct"] += 1
                defect_papers["low_body_unit_coverage_lt60pct"].add(key)
                paper_defects["low_body_unit_coverage_lt60pct"] += 1

        meta_db = db_papers.get(key, {})
        paper_summaries.append(
            {
                "key": key,
                "journal": meta_db.get("journal", ""),
                "year": meta_db.get("year"),
                "health": health,
                "pages": max_page,
                "blocks": len(blocks),
                "body_units": bu_cnt,
                "object_units": ou_cnt,
                "coverage": round(cov, 3),
                "dropped_prose_chars": paper_dropped_prose_chars,
                "defects_total": sum(paper_defects.values()),
                "defects": dict(paper_defects),
            }
        )

    elapsed = round(time.perf_counter() - t0, 2)
    papers_any_defect = sum(1 for p in paper_summaries if p["defects_total"] > 0)
    green_with_defect = sum(1 for p in paper_summaries if p["health"] == "green" and p["defects_total"] > 0)

    report = {
        "elapsed_s": elapsed,
        "papers_scanned": total_papers,
        "total_blocks": total_blocks,
        "health_distribution": dict(health_counts),
        "role_index_default_breakdown": {
            r: dict(c)
            for r, c in sorted(role_indexed_stats.items(), key=lambda kv: -(kv[1]["indexed"] + kv[1]["dropped"]))
        },
        "figure_table_inventory": dict(fig_stats),
        "indexed_body_chars_total": indexed_body_chars_total,
        "suspect_dropped_prose_chars_total": dropped_prose_chars_total,
        "suspect_dropped_prose_pct": round(100.0 * dropped_prose_chars_total / max(1, indexed_body_chars_total), 2),
        "papers_with_any_suspect_defect": papers_any_defect,
        "green_papers_with_suspect_defect": green_with_defect,
        "suspect_defects": {
            k: {
                "blocks": int(v),
                "papers": len(defect_papers[k]),
                "paper_pct": round(100.0 * len(defect_papers[k]) / max(1, total_papers), 1),
            }
            for k, v in defect_counts.most_common()
        },
        "defect_by_health": {h: dict(c) for h, c in defect_by_health.items()},
        "defect_samples": {k: v[:4] for k, v in defect_samples.items()},
        "top_defect_papers": sorted(paper_summaries, key=lambda x: x["defects_total"], reverse=True)[:15],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"=== Phase E0 Census Done in {elapsed}s ({total_papers} papers / {total_blocks:,} blocks) ===")
    print(f"Indexed body chars: {indexed_body_chars_total:,} | Suspect dropped: {dropped_prose_chars_total:,}")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
