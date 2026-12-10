"""Structural-Archetype Standard Benchmark Corpus Builder.

Selects a journal-diverse, train-disjoint corpus of academic papers and
structurally representative pages directly from ``canonical/blocks.raw.jsonl``
and ``paperforge.db`` metadata — avoiding confirmation bias from heuristic
anomaly detectors so previously unknown visual/structural failures surface.

Strata (per-paper & per-page structural archetypes):
  - ``frontmatter_abstract`` : Page 1 title / author / abstract -> Introduction transition
  - ``two_column_headings``  : Multi-column prose with section/subsection headings
  - ``multipanel_figures``   : Multi-panel or side-by-side raw figure/chart pages
  - ``table_layouts``        : Formal table / multi-table pages
  - ``formula_methods``      : Formula / methods / dense technical layout pages
  - ``reference_tail``       : Reference / backmatter transition pages
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sqlite3
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BENCH_DIR.parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_migration_vs_legacy import (  # noqa: E402
    build_db_pdf_map,
    collect_excluded_keys,
    resolve_pdf_for_key,
)

from gold.manifest import file_sha256  # noqa: E402
from gold.split_firewall import (  # noqa: E402
    UNKNOWN_JOURNAL,
    assign_split_by_journal_hash,
    audit_split_isolation,
    canonicalize_doi,
    canonicalize_journal,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for ln in path.read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            obj = json.loads(ln)
            if isinstance(obj, dict):
                out.append(obj)
    return out


def _normalize_journal(name: str | None) -> str:
    return canonicalize_journal(name)


def _load_journal_map(db_path: Path | None) -> dict[str, dict[str, Any]]:
    if db_path is None or not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        rows = conn.execute(
            "SELECT zotero_key, journal, year, doi FROM papers"
        ).fetchall()
        return {
            str(r[0]): {
                "journal": _normalize_journal(r[1]),
                "year": r[2],
                "doi": canonicalize_doi(r[3]),
                "has_doi": bool(r[3]),
            }
            for r in rows
        }
    finally:
        conn.close()


def _profile_raw_pages(raw_rows: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Compute raw-only structural features per page (zero structured-role bias)."""
    by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in raw_rows:
        pg = int(r.get("page") or 0)
        if pg > 0:
            by_pg[pg].append(r)

    profiles: dict[int, dict[str, Any]] = {}
    max_pg = max(by_pg.keys(), default=0)
    for pg, rows in sorted(by_pg.items()):
        labels = [str(r.get("raw_label") or "").lower() for r in rows]
        n_fig = sum(1 for lb in labels if lb in {"image", "figure", "chart"})
        n_tbl = sum(1 for lb in labels if lb == "table")
        n_heading = sum(1 for lb in labels if lb in {"paragraph_title", "doc_title"})
        n_formula = sum(1 for lb in labels if "formula" in lb)
        n_ref = sum(1 for lb in labels if "reference" in lb)
        n_text = sum(1 for lb in labels if lb in {"text", "abstract", "content"})

        # Check two-column geometry from normalized X coordinates
        left_cnt = right_cnt = 0
        for r in rows:
            bb = r.get("bbox") or [0, 0, 0, 0]
            pw = float(r.get("page_width") or 1200.0)
            if len(bb) >= 4 and pw > 0:
                x0, x1 = float(bb[0]) / pw, float(bb[2]) / pw
                if x1 <= 0.53:
                    left_cnt += 1
                elif x0 >= 0.47:
                    right_cnt += 1
        is_two_col = left_cnt >= 3 and right_cnt >= 3
        raw_blob = "\n".join(str(r.get("text") or r.get("block_content") or "")[:300] for r in rows)
        has_callout = bool(
            re.search(
                r"(?im)^(?:key\s+points|highlights?|research\s+in\s+context|clinical\s+perspective|"
                r"added\s+value\s+of\s+this\s+study|what\s+this\s+paper\s+adds|box\s+\d+\b|key\s+insights?)",
                raw_blob,
            )
        )
        has_non_p1_fm = pg >= 2 and any(
            lb == "doc_title" or lb == "abstract"
            for lb in labels
        ) or (
            pg >= 2
            and pg <= 3
            and bool(re.search(r"(?i)(?:correspond(?:ence|ing)|@|orcid|department\s+of|university)", raw_blob))
            and n_heading <= 2
            and n_ref == 0
        )
        has_backmatter_meta = pg >= max(3, max_pg - 1) and bool(
            re.search(
                r"(?im)^(?:funding|conflicts?\s+of\s+interest|competing\s+interests?|"
                r"author\s+contributions?|acknowledg?ments?|ethics|data\s+availability)\b",
                raw_blob,
            )
        )

        archetypes: list[str] = []
        if pg == 1 or has_non_p1_fm:
            archetypes.append("frontmatter_abstract")
        if has_callout:
            archetypes.append("callout_box")
        if n_fig >= 2:
            archetypes.append("multipanel_figures")
        if n_tbl >= 1:
            archetypes.append("table_layouts")
        if n_formula >= 1 or (is_two_col and n_heading >= 2):
            archetypes.append("formula_methods" if n_formula >= 1 else "two_column_headings")
        elif is_two_col and n_text >= 6:
            archetypes.append("two_column_headings")
        if n_ref >= 3 or has_backmatter_meta or (pg == max_pg and max_pg >= 3):
            archetypes.append("reference_tail")
        if not archetypes:
            archetypes.append("general_page")

        profiles[pg] = {
            "page": pg,
            "raw_blocks": len(rows),
            "n_fig": n_fig,
            "n_tbl": n_tbl,
            "n_heading": n_heading,
            "n_formula": n_formula,
            "n_ref": n_ref,
            "is_two_col": is_two_col,
            "has_callout": has_callout,
            "has_non_p1_fm": has_non_p1_fm,
            "has_backmatter_meta": has_backmatter_meta,
            "archetypes": archetypes,
        }
    return profiles


def build_standard_visual_corpus(
    *,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    db_path: Path | None,
    e1_split_json: Path | None = None,
    som_labels_jsonl: Path | None = None,
    base_corpus_json: Path | None = None,
    target_papers: int = 36,
    pages_per_paper: int = 2,
    seed: int = 20261209,
) -> dict[str, Any]:
    """Build a journal-diverse, train-disjoint visual benchmark corpus across structural strata."""
    # Exclude E1-train and SoM-train papers (by key and DOI) so there is zero training leakage.
    excl_train: set[str] = set()
    excl_records: list[dict[str, Any]] = []
    excl_dois: set[str] = set()
    exclusion_warnings: list[str] = []
    e1_provided = bool(e1_split_json and e1_split_json.is_file())
    som_provided = bool(som_labels_jsonl and som_labels_jsonl.is_file())
    if not e1_provided:
        exclusion_warnings.append("e1_split_json omitted or missing: E1-train exclusions not applied")
    if not som_provided:
        exclusion_warnings.append("som_labels_jsonl omitted or missing: SoM-train exclusions not applied")

    def _add_excluded(raw: Any) -> None:
        rec: dict[str, Any] = {}
        if isinstance(raw, dict):
            k = str(raw.get("key") or raw.get("paper_key") or "")
            if "journal" in raw:
                rec["journal"] = raw.get("journal")
            if raw.get("doi"):
                rec["doi"] = raw.get("doi")
            if raw.get("pdf_sha256"):
                rec["pdf_sha256"] = raw.get("pdf_sha256")
        else:
            k = str(raw)
        if not k:
            return
        rec["key"] = k
        excl_train.add(k)
        excl_records.append(rec)
        doi = canonicalize_doi(rec.get("doi"))
        if doi:
            excl_dois.add(doi)

    if e1_provided:
        assert e1_split_json is not None
        e1 = json.loads(e1_split_json.read_text(encoding="utf-8"))
        for item in e1.get("train") or ():
            _add_excluded(item)
    if som_provided:
        assert som_labels_jsonl is not None
        for rec in _read_jsonl(som_labels_jsonl):
            if rec.get("split") == "train" and rec.get("key"):
                _add_excluded(rec)
    # Also allow excluding holdout audit if desired via collect_excluded_keys helper
    _ = collect_excluded_keys

    base_papers: list[dict[str, Any]] = []
    base_keys: set[str] = set()
    base_journals: set[str] = set()
    base_dois: set[str] = set()
    if base_corpus_json and base_corpus_json.is_file():
        base_obj = json.loads(base_corpus_json.read_text(encoding="utf-8"))
        for bp in base_obj.get("papers") or ():
            bp_copy = dict(bp)
            bp_copy.setdefault("split", "dev")
            bp_copy["journal"] = canonicalize_journal(bp_copy.get("journal"))
            if bp_copy["journal"] == UNKNOWN_JOURNAL:
                bp_copy["split"] = "sealed_holdout"
            if bp_copy.get("doi"):
                bp_copy["doi"] = canonicalize_doi(bp_copy["doi"])
                base_dois.add(str(bp_copy["doi"]))
            base_papers.append(bp_copy)
            base_keys.add(str(bp_copy["key"]))
            base_journals.add(str(bp_copy["journal"]))

    db_pdf_map = build_db_pdf_map(db_path)
    jmap = _load_journal_map(db_path)

    candidates: list[dict[str, Any]] = []
    for pdir in sorted(vault_ocr_dir.iterdir()):
        if not pdir.is_dir():
            continue
        key = pdir.name
        if key in excl_train:
            continue
        raw_p = pdir / "canonical" / "blocks.raw.jsonl"
        if not raw_p.is_file():
            continue
        pdf_p = resolve_pdf_for_key(key, vault_ocr_dir, zotero_storage_dir, db_pdf_map)
        if pdf_p is None or not pdf_p.is_file():
            continue
        raw_rows = _read_jsonl(raw_p)
        if len(raw_rows) < 10:
            continue

        page_profiles = _profile_raw_pages(raw_rows)
        if len(page_profiles) < 2:
            continue

        jinfo = jmap.get(key, {})
        journal = canonicalize_journal(jinfo.get("journal"))
        candidate_doi = canonicalize_doi(jinfo.get("doi"))
        if candidate_doi and candidate_doi in excl_dois:
            continue
        has_figs = any(p["n_fig"] >= 2 for p in page_profiles.values())
        has_tbls = any(p["n_tbl"] >= 1 for p in page_profiles.values())
        has_two_col = any(p["is_two_col"] for p in page_profiles.values())
        has_formula = any(p["n_formula"] >= 1 for p in page_profiles.values())

        if has_tbls and has_figs:
            primary_stratum = "multipanel_figures"
        elif has_tbls:
            primary_stratum = "table_layouts"
        elif has_figs:
            primary_stratum = "multipanel_figures"
        elif has_formula:
            primary_stratum = "formula_methods"
        elif has_two_col:
            primary_stratum = "two_column_headings"
        else:
            primary_stratum = "frontmatter_abstract"

        candidates.append(
            {
                "key": key,
                "journal": journal,
                "doi": candidate_doi,
                "year": jinfo.get("year"),
                "raw_jsonl": str(raw_p),
                "pdf_path": str(pdf_p),
                "num_pages": len(page_profiles),
                "primary_stratum": primary_stratum,
                "page_profiles": page_profiles,
            }
        )

    rng = random.Random(seed)
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_stratum[c["primary_stratum"]].append(c)
    for lst in by_stratum.values():
        rng.shuffle(lst)

    quotas = [
        ("multipanel_figures", max(1, round(target_papers * 0.30))),
        ("table_layouts", max(1, round(target_papers * 0.22))),
        ("two_column_headings", max(1, round(target_papers * 0.22))),
        ("formula_methods", max(1, round(target_papers * 0.14))),
        ("frontmatter_abstract", max(1, target_papers)),
    ]

    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set(base_keys)
    used_journals: set[str] = set(base_journals)
    used_dois: set[str] = set(base_dois)
    new_needed = max(0, target_papers - len(base_papers))

    # Boost priority for papers containing non-page-1 frontmatter, callout boxes, or backmatter declarations
    for lst in by_stratum.values():
        lst.sort(
            key=lambda c: (
                1
                if any(
                    p.get("has_callout") or p.get("has_non_p1_fm") or p.get("has_backmatter_meta")
                    for p in c["page_profiles"].values()
                )
                else 0,
                rng.random(),
            ),
            reverse=True,
        )

    # Pass 1: enforce journal diversity (1 paper per distinct journal first, strictly disjoint from base_journals;
    # UNKNOWN_JOURNAL is never exempt).
    for stratum, quota in quotas:
        count = 0
        scaled_quota = max(1, round(quota * (new_needed / max(1, target_papers))))
        for c in by_stratum.get(stratum, ()):
            if len(selected) >= new_needed or count >= scaled_quota:
                break
            if c["key"] in used_keys:
                continue
            if c["journal"] in used_journals:
                continue
            if c.get("doi") and c["doi"] in used_dois:
                continue
            selected.append(c)
            used_keys.add(c["key"])
            used_journals.add(c["journal"])
            if c.get("doi"):
                used_dois.add(c["doi"])
            count += 1

    # Pass 2: fill remaining slots preferring unseen journals first. Journals already in the
    # base corpus are never reused (their split is fixed); duplicate new journals share one
    # journal-hash split, so they cannot straddle dev/sealed.
    if len(selected) < new_needed:
        rem = [c for c in candidates if c["key"] not in used_keys and c["journal"] not in base_journals]
        rem.sort(key=lambda c: (1 if c["journal"] not in used_journals else 0, rng.random()), reverse=True)
        for c in rem:
            if len(selected) >= new_needed:
                break
            if c.get("doi") and c["doi"] in used_dois:
                continue
            selected.append(c)
            used_keys.add(c["key"])
            used_journals.add(c["journal"])
            if c.get("doi"):
                used_dois.add(c["doi"])

    # Pick structurally diverse target pages per selected paper (covering all archetypes!)
    archetype_priority = [
        "callout_box",
        "frontmatter_abstract",
        "multipanel_figures",
        "table_layouts",
        "two_column_headings",
        "formula_methods",
        "reference_tail",
        "general_page",
    ]
    global_arch_counts: dict[str, int] = defaultdict(int)
    corpus_papers: list[dict[str, Any]] = list(base_papers)
    target_pages_flat: list[dict[str, Any]] = []
    for bp in base_papers:
        for tp in bp.get("target_pages") or ():
            global_arch_counts[str(tp.get("stratum") or "general_page")] += 1
            target_pages_flat.append(
                {
                    "doc_id": bp["doc_id"],
                    "key": bp["key"],
                    "page": int(tp["page"]),
                    "stratum": tp["stratum"],
                    "split": bp.get("split", "dev"),
                    "raw_blocks": int(tp.get("raw_blocks") or 0),
                }
            )

    start_idx = len(base_papers) + 1
    for offset, c in enumerate(selected):
        idx = start_idx + offset
        doc_id = f"vis_{idx:03d}"
        profiles = list(c["page_profiles"].values())
        chosen_pages: list[dict[str, Any]] = []
        used_pgs: set[int] = set()

        # Sort archetypes globally by least-represented first to balance page coverage
        ordered_archs = sorted(archetype_priority, key=lambda a: (global_arch_counts[a], archetype_priority.index(a)))
        for arch in ordered_archs:
            if len(chosen_pages) >= pages_per_paper:
                break
            matching = [p for p in profiles if arch in p["archetypes"] and p["page"] not in used_pgs and p["raw_blocks"] >= 4]
            if matching:
                if arch == "frontmatter_abstract":
                    matching.sort(key=lambda p: (1 if p.get("has_non_p1_fm") else 0, p["raw_blocks"]), reverse=True)
                else:
                    matching.sort(key=lambda p: (p["n_fig"] + p["n_tbl"], p["raw_blocks"]), reverse=True)
                pick = matching[0]
                used_pgs.add(pick["page"])
                global_arch_counts[arch] += 1
                chosen_pages.append({"page": pick["page"], "stratum": arch, "raw_blocks": pick["raw_blocks"]})

        if len(chosen_pages) < pages_per_paper:
            rem_pgs = [p for p in profiles if p["page"] not in used_pgs and p["raw_blocks"] >= 4]
            rem_pgs.sort(key=lambda p: p["raw_blocks"], reverse=True)
            for pick in rem_pgs[: pages_per_paper - len(chosen_pages)]:
                arch = pick["archetypes"][0]
                used_pgs.add(pick["page"])
                global_arch_counts[arch] += 1
                chosen_pages.append({"page": pick["page"], "stratum": arch, "raw_blocks": pick["raw_blocks"]})

        pdf_sha = file_sha256(Path(c["pdf_path"]))
        raw_sha = file_sha256(Path(c["raw_jsonl"]))
        anon_id = "sha256:" + hashlib.sha256(f"{c['key']}:{pdf_sha}".encode()).hexdigest()[:16]
        split_name = assign_split_by_journal_hash(c["journal"])

        corpus_papers.append(
            {
                "doc_id": doc_id,
                "anon_id": anon_id,
                "key": c["key"],
                "journal": c["journal"],
                "canonical_journal": c["journal"],
                "doi": c.get("doi") or "",
                "year": c["year"],
                "split": split_name,
                "primary_stratum": c["primary_stratum"],
                "pdf_sha256": pdf_sha,
                "raw_sha256": raw_sha,
                "num_pages": c["num_pages"],
                "target_pages": chosen_pages,
            }
        )
        for tp in chosen_pages:
            target_pages_flat.append(
                {
                    "doc_id": doc_id,
                    "key": c["key"],
                    "page": tp["page"],
                    "stratum": tp["stratum"],
                    "split": split_name,
                    "raw_blocks": tp["raw_blocks"],
                }
            )

    _dev_records = [p for p in corpus_papers if p.get("split", "dev") == "dev"]
    _sealed_records = [p for p in corpus_papers if p.get("split") == "sealed_holdout"]
    _internal_audit = audit_split_isolation(_dev_records, _sealed_records)
    _excluded_audit = audit_split_isolation(excl_records, corpus_papers)
    leakage_audit = {
        "dev_vs_sealed": _internal_audit,
        "excluded_train_vs_corpus": _excluded_audit,
        "exclusion_inputs": {
            "e1_split_json_provided": e1_provided,
            "som_labels_jsonl_provided": som_provided,
            "warnings": exclusion_warnings,
        },
        "passed": bool(_internal_audit["is_clean"] and _excluded_audit["is_clean"]),
    }

    return {
        "schema_version": "1.1",
        "corpus_name": f"visual_conversion_standard_v{'2' if len(corpus_papers) > 36 else '1'}",
        "seed": seed,
        "excluded_train_keys_count": len(excl_train),
        "papers_count": len(corpus_papers),
        "unique_journals_count": len({p["journal"] for p in corpus_papers}),
        "target_pages_count": len(target_pages_flat),
        "page_stratum_counts": dict(global_arch_counts),
        "split_counts": {
            "dev": sum(1 for p in corpus_papers if p.get("split", "dev") == "dev"),
            "sealed_holdout": sum(1 for p in corpus_papers if p.get("split") == "sealed_holdout"),
        },
        "leakage_audit": leakage_audit,
        "papers": corpus_papers,
        "targets": target_pages_flat,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build Structural-Archetype Standard Visual Benchmark Corpus.")
    parser.add_argument("--vault-ocr-dir", type=Path, default=Path(os.environ["PFOCR_VAULT_OCR_DIR"]) if os.environ.get("PFOCR_VAULT_OCR_DIR") else None)
    parser.add_argument("--zotero-storage-dir", type=Path, default=Path(os.environ["PFOCR_ZOTERO_STORAGE"]) if os.environ.get("PFOCR_ZOTERO_STORAGE") else None)
    parser.add_argument("--db-path", type=Path, default=Path(os.environ["PFOCR_DB_PATH"]) if os.environ.get("PFOCR_DB_PATH") else None)
    parser.add_argument("--e1-split-json", type=Path, default=None)
    parser.add_argument("--som-labels-jsonl", type=Path, default=None)
    parser.add_argument("--base-corpus-json", type=Path, default=None)
    parser.add_argument("--target-papers", type=int, default=36)
    parser.add_argument("--pages-per-paper", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261209)
    parser.add_argument("--output-json", type=Path, required=True)
    args = parser.parse_args(argv)

    if args.vault_ocr_dir is None or not args.vault_ocr_dir.is_dir():
        print("Skipped: --vault-ocr-dir is required.", file=sys.stderr)
        return 0

    corpus = build_standard_visual_corpus(
        vault_ocr_dir=args.vault_ocr_dir,
        zotero_storage_dir=args.zotero_storage_dir,
        db_path=args.db_path,
        e1_split_json=args.e1_split_json,
        som_labels_jsonl=args.som_labels_jsonl,
        base_corpus_json=args.base_corpus_json,
        target_papers=args.target_papers,
        pages_per_paper=args.pages_per_paper,
        seed=args.seed,
    )
    for _warn in corpus.get("leakage_audit", {}).get("exclusion_inputs", {}).get("warnings", []):
        print(f"Warning: {_warn}", file=sys.stderr)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(corpus, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(
        f"Built corpus: papers={corpus['papers_count']} journals={corpus['unique_journals_count']} "
        f"target_pages={corpus['target_pages_count']} strata={corpus['page_stratum_counts']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
