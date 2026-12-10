"""Train, cross-validate (group-disjoint by paper), and export `seam1_meta_callout`.

Combines:
  1. `phase_e1_split.json["train"]` (50 papers, disjoint from visual benchmark)
  2. `visual_conversion_gold_v3.jsonl` restricted strictly to `split == "dev"` in
     `visual_benchmark_corpus_v2.json` (zero `sealed_holdout` leakage!)

Targets (`META_CALLOUT_CLASSES`):
  - `body_prose`: body/abstract/backmatter prose & formulas
  - `meta_structured`: authors, affiliations, correspondence/email, DOI/ORCID, keywords
  - `meta_noise`: article dates/history, copyright/open-access banners, publisher boilerplate
  - `callout_box`: Key Points, Highlights, Research in Context, standalone boxed panels
  - `heading`: section/subsection/abstract headings (negative guard)
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ML_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = ML_DIR.parent
for p in (str(ML_DIR), str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from benchmarks.gold.split_firewall import (  # noqa: E402
    UNKNOWN_JOURNAL,
    assert_zero_leakage,
    canonicalize_doi,
    canonicalize_journal,
)
from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    resolve_default_paths,
    resolve_pdf_path,
)
from export_arbiter_bundle import (  # noqa: E402
    numpy_mlp_predict_proba,
    pack_mlp_arrays,
    sha256_file,
)

from paperforge_ocr.arbiter.hybrid import (  # noqa: E402
    META_CALLOUT_CLASSES,
    extract_meta_callout_features,
)
from paperforge_ocr.evidence.blueprint import build_document_blueprint  # noqa: E402
from paperforge_ocr.layout import merge_box_content  # noqa: E402
from paperforge_ocr.pdf import PdfiumBackend  # noqa: E402
from paperforge_ocr.semantics import assign_seed_roles  # noqa: E402

_CLS_TO_ID = {c: i for i, c in enumerate(META_CALLOUT_CLASSES)}

_RE_NOISE_FM = re.compile(
    r"(?:©|\(c\)\s*\d{4}|\bcopyright\b|\ball\s+rights\s+reserved\b|\bcreative\s+commons\b|"
    r"\bopen\s+access\b|\bdistributed\s+under\b|\barticle\s+history\b|"
    r"\bcontents\s+lists\s+available\b|\bjournal\s+homepage\b|\bpre-?proof\b|"
    r"\b(?:received|revised|accepted|published|available\s+online)\b.{0,80}\b(?:19|20)\d{2}\b|"
    r"^\s*(?:review(?:\s+article)?|research\s+article|original\s+article|case\s+report|brief\s+communication)\s*$)",
    re.I | re.S,
)
_RE_QR_OR_IMAGE = re.compile(r"^(?:qr|logo|seal|icon|graphic)$", re.I)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def _normalize_journal(name: str | None) -> str:
    return canonicalize_journal(name)


def _journal_group(key: str, journal: str | None) -> str:
    """CV group: canonical journal, or per-paper fallback when journal is unknown."""
    canonical = canonicalize_journal(journal)
    return canonical if canonical != UNKNOWN_JOURNAL else f"__unknown_paper__:{key}"


def _e1_key_journal(item: Any, db_journals: dict[str, str]) -> tuple[str, str]:
    if isinstance(item, dict):
        key = str(item.get("key") or "")
        raw = item.get("journal") if "journal" in item else None
    else:
        key, raw = str(item), None
    journal = canonicalize_journal(raw) if raw is not None else db_journals.get(key, UNKNOWN_JOURNAL)
    return key, journal


_RE_NON_CALLOUT_OTHER = re.compile(
    r"(?:ready\s+to\s+submit|biomedicalcentral\.com|invited\s+commentary|"
    r"supplemental\s+content|author\s+affiliations\s+and\s+article\s+information|"
    r"^\s*keywords?\s*[:：]?$)",
    re.I,
)


def _map_gold_consensus_label(
    gt_role: str,
    blk: dict[str, Any],
    *,
    zone: str = "BODY",
    schema_version: str = "2.0",
) -> str | None:
    txt = str(blk.get("text") or "").strip()
    if not txt:
        return None
    rl = str(blk.get("raw_label") or "").lower()
    if gt_role == "body_or_formula":
        return "body_prose"
    if gt_role == "heading":
        return "heading"
    if gt_role == "callout_box":
        if _RE_NON_CALLOUT_OTHER.search(txt):
            return None
        return "callout_box"
    if gt_role == "frontmatter_meta":
        if zone == "BACKMATTER" and not (_RE_NOISE_FM.search(txt) or "10." in txt or "http" in txt.lower()):
            return "heading" if rl == "paragraph_title" else "body_prose"
        if _RE_NOISE_FM.search(txt):
            return "meta_noise"
        return "meta_structured"
    if gt_role == "other":
        if schema_version >= "2.1":
            return None
        if rl in ("image", "figure", "chart", "table", "seal") or _RE_QR_OR_IMAGE.match(txt):
            return None
        if _RE_NON_CALLOUT_OTHER.search(txt):
            return None
        return "callout_box"
    return None


def _map_e1_role(role: str) -> str | None:
    if role in ("body_paragraph", "abstract_body", "backmatter_body", "display_formula"):
        return "body_prose"
    if role in ("authors", "affiliation", "email", "correspondence", "doi", "keywords"):
        return "meta_structured"
    if role == "frontmatter_noise":
        return "meta_noise"
    if role in ("structured_insert", "non_body_insert"):
        return "callout_box"
    if role in ("section_heading", "subsection_heading", "sub_subsection_heading", "abstract_heading", "backmatter_heading"):
        return "heading"
    return None


def collect_training_examples(
    *,
    ocr_root: Path,
    db_path: Path | None,
    zotero_storage_dir: Path | None,
    corpus_json: Path,
    gold_jsonl: Path,
    e1_split_json: Path,
    extra_gold_jsonl: Path | None = None,
    extra_adjudications_json: Path | None = None,
    seed: int = 42,
) -> tuple[Any, list[str], Any, list[str], dict[str, int]]:
    import sqlite3

    import numpy as np

    rng = random.Random(seed)
    corpus = json.loads(corpus_json.read_text(encoding="utf-8"))
    paper_split = {str(p["key"]): str(p.get("split") or "dev") for p in corpus.get("papers") or ()}
    gold_keys_all = set(paper_split.keys())
    dev_keys = {k for k, sp in paper_split.items() if sp == "dev"}
    sealed_keys = {k for k, sp in paper_split.items() if sp == "sealed_holdout"}
    sealed_papers = [p for p in (corpus.get("papers") or ()) if p.get("split") == "sealed_holdout"]
    sealed_journals = {canonicalize_journal(p.get("journal")) for p in sealed_papers}
    sealed_records: list[dict[str, Any]] = []
    for p in sealed_papers:
        rec: dict[str, Any] = {"key": str(p.get("key") or ""), "journal": p.get("journal")}
        if p.get("doi"):
            rec["doi"] = canonicalize_doi(p.get("doi"))
        if p.get("pdf_sha256"):
            rec["pdf_sha256"] = p.get("pdf_sha256")
        sealed_records.append(rec)
    corpus_journals: dict[str, str] = {
        str(p["key"]): canonicalize_journal(p.get("journal")) for p in (corpus.get("papers") or ())
    }

    db_journals: dict[str, str] = {}
    db_dois: dict[str, str] = {}
    if db_path and db_path.is_file():
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            for r in conn.execute("SELECT zotero_key, journal, doi FROM papers").fetchall():
                db_journals[str(r[0])] = _normalize_journal(r[1])
                db_dois[str(r[0])] = canonicalize_doi(r[2])
        finally:
            conn.close()
    for rec in sealed_records:
        doi_v = db_dois.get(str(rec["key"]))
        if doi_v and "doi" not in rec:
            rec["doi"] = doi_v

    gold_by_kp: dict[tuple[str, int], tuple[str, dict[str, Any]]] = {}
    for rec in _read_jsonl(gold_jsonl):
        k, pg = str(rec.get("key") or ""), int(rec.get("page") or 0)
        if k in dev_keys and pg > 0:
            gold_by_kp[(k, pg)] = ("gold_dev", rec)

    if extra_gold_jsonl is not None and extra_gold_jsonl.is_file():
        extra_recs = _read_jsonl(extra_gold_jsonl)
        if extra_adjudications_json is not None and extra_adjudications_json.is_file():
            from benchmarks.gold.dual_check import apply_gold_adjudications

            extra_recs = apply_gold_adjudications(extra_recs, extra_adjudications_json)
        for rec in extra_recs:
            k, pg = str(rec.get("key") or ""), int(rec.get("page") or 0)
            if not k or pg <= 0:
                continue
            assert k not in sealed_keys, f"Isolation violation: extra key {k} in sealed_holdout"
            j = db_journals.get(k, corpus_journals.get(k, UNKNOWN_JOURNAL))
            assert j not in sealed_journals, (
                f"Isolation violation: extra key {k} journal {j!r} overlaps sealed_holdout"
            )
            gold_by_kp[(k, pg)] = ("mined_gold", rec)

    pdf_map = build_pdf_map(db_path) if db_path and db_path.is_file() else {}
    backend = PdfiumBackend()

    X_list: list[Any] = []
    texts: list[str] = []
    ys: list[int] = []
    groups: list[str] = []
    used_paper_journals: dict[str, str] = {}
    src_counts: Counter[str] = Counter()

    # 1. Dual-VLM Consensus pages from DEV + journal-disjoint Mined Gold (fresh runtime spans + Blueprint)
    gold_by_key: dict[str, dict[int, tuple[str, dict[str, Any]]]] = defaultdict(dict)
    for (k, pg), pair in gold_by_kp.items():
        gold_by_key[k][pg] = pair

    for key, pg_recs in sorted(gold_by_key.items()):
        raw_p = ocr_root / key / "canonical" / "blocks.raw.jsonl"
        if not raw_p.is_file():
            continue
        raw_rows = _read_jsonl(raw_p)
        if not raw_rows:
            continue
        pdf_p = resolve_pdf_path(key, ocr_root, vault_dir=None, db_map=pdf_map)
        if pdf_p is None and zotero_storage_dir is not None:
            from benchmarks.eval_migration_vs_legacy import resolve_pdf_for_key

            pdf_p = resolve_pdf_for_key(key, ocr_root, zotero_storage_dir, pdf_map)
        if pdf_p and pdf_p.is_file():
            from paperforge_ocr.evidence.pdf_spans import backfill_span_metadata_from_pdf

            raw_rows = backfill_span_metadata_from_pdf(raw_rows, pdf_p, backend=backend)

        seeded = assign_seed_roles(raw_rows)
        merge_box_content(seeded)
        bp = build_document_blueprint(seeded)

        keep_idx: list[int] = []
        keep_y: list[int] = []
        keep_src: list[str] = []
        for idx, blk in enumerate(seeded):
            pg = int(blk.get("page") or 0)
            entry = pg_recs.get(pg)
            if not entry:
                continue
            src_tag, rec = entry
            bid = str(blk.get("block_id") or "")
            info = (rec.get("block_labels") or {}).get(bid)
            if not isinstance(info, dict) or info.get("status") not in {
                "v2_consensus",
                "h2_adjudicated",
                "h1_adjudicated",
            }:
                continue
            gt_role = str(info.get("role") or "")
            mapped = _map_gold_consensus_label(
                gt_role,
                blk,
                zone=bp.macro_zone_for(blk),
                schema_version=str(rec.get("schema_version") or "2.0"),
            )
            if mapped is None:
                continue
            keep_idx.append(idx)
            keep_y.append(_CLS_TO_ID[mapped])
            keep_src.append(src_tag)

        if not keep_idx:
            continue
        X_doc, txts_doc, _ = extract_meta_callout_features(seeded, bp, keep_idx)
        _journal = db_journals.get(key, corpus_journals.get(key, UNKNOWN_JOURNAL))
        used_paper_journals[key] = _journal
        for rk, y_val in enumerate(keep_y):
            X_list.append(X_doc[rk])
            texts.append(txts_doc[rk])
            ys.append(y_val)
            groups.append(_journal_group(key, _journal))
            src_counts[f"{keep_src[rk]}:{META_CALLOUT_CLASSES[y_val]}"] += 1

    # 2. E1 Train Split ONLY (disjoint from all 72 visual benchmark papers)
    if e1_split_json.is_file():
        e1 = json.loads(e1_split_json.read_text(encoding="utf-8"))
        for p in e1.get("train") or ():
            key, e1_journal = _e1_key_journal(p, db_journals)
            if key in gold_keys_all:
                continue
            if e1_journal in sealed_journals:
                continue
            _e1_doi = canonicalize_doi(p.get("doi")) if isinstance(p, dict) and p.get("doi") else db_dois.get(key, "")
            if _e1_doi and any(r.get("doi") == _e1_doi for r in sealed_records):
                continue
            bp_file = ocr_root / key / "structure" / "blocks.structured.jsonl"
            if not bp_file.is_file():
                continue
            rows = _read_jsonl(bp_file)
            if not rows:
                continue
            doc_bp = build_document_blueprint(rows)
            keep_idx = []
            keep_y = []
            body_idx = []
            head_idx = []
            for idx, blk in enumerate(rows):
                txt = str(blk.get("text") or "").strip()
                if not txt:
                    continue
                mapped = _map_e1_role(str(blk.get("role") or ""))
                if mapped is None:
                    continue
                if mapped == "body_prose":
                    # Only take unambiguous deep-BODY prose from E1 silver labels (never frontmatter/abstract).
                    if doc_bp.is_before_first_body_section(blk) or doc_bp.macro_zone_for(blk) in ("FRONTMATTER", "ABSTRACT") or int(blk.get("page") or 1) <= 2:
                        continue
                    body_idx.append(idx)
                elif mapped == "heading":
                    head_idx.append(idx)
                elif mapped == "meta_noise":
                    # Only include E1 frontmatter_noise when text matches genuine publisher boilerplate (avoid dirty author silver labels).
                    if _RE_NOISE_FM.search(txt):
                        keep_idx.append(idx)
                        keep_y.append(_CLS_TO_ID["meta_noise"])
                elif mapped == "callout_box":
                    continue
                elif mapped == "meta_structured":
                    keep_idx.append(idx)
                    keep_y.append(_CLS_TO_ID["meta_structured"])
            if body_idx:
                for idx in rng.sample(body_idx, min(len(body_idx), 8)):
                    keep_idx.append(idx)
                    keep_y.append(_CLS_TO_ID["body_prose"])
            if head_idx:
                for idx in rng.sample(head_idx, min(len(head_idx), 8)):
                    keep_idx.append(idx)
                    keep_y.append(_CLS_TO_ID["heading"])
            if not keep_idx:
                continue
            X_doc, txts_doc, _ = extract_meta_callout_features(rows, doc_bp, keep_idx)
            used_paper_journals[key] = e1_journal
            for rk, y_val in enumerate(keep_y):
                X_list.append(X_doc[rk])
                texts.append(txts_doc[rk])
                ys.append(y_val)
                groups.append(_journal_group(key, e1_journal))
                src_counts[f"e1_train:{META_CALLOUT_CLASSES[y_val]}"] += 1

    _train_records: list[dict[str, Any]] = []
    for _k, _j in used_paper_journals.items():
        _rec: dict[str, Any] = {"key": _k, "journal": _j}
        if db_dois.get(_k):
            _rec["doi"] = db_dois[_k]
        _train_records.append(_rec)
    assert_zero_leakage(_train_records, sealed_records)

    return (
        np.asarray(X_list, dtype=np.float32),
        texts,
        np.asarray(ys, dtype=np.int64),
        groups,
        dict(src_counts),
    )


def _oversample_balanced_indices(y: Any, seed: int = 42) -> list[int]:
    rng = random.Random(seed)
    by_cls: dict[int, list[int]] = defaultdict(list)
    for i, val in enumerate(y.tolist()):
        by_cls[int(val)].append(i)
    # Cap oversampling factor at 3x while guaranteeing strong rare-class coverage
    target_map = {
        _CLS_TO_ID["body_prose"]: 1,
        _CLS_TO_ID["heading"]: 1,
        _CLS_TO_ID["meta_structured"]: 3,
        _CLS_TO_ID["meta_noise"]: 3,
        _CLS_TO_ID["callout_box"]: 3,
    }
    out: list[int] = []
    for cls_id, idxs in by_cls.items():
        mult = target_map.get(cls_id, 1)
        for _ in range(mult):
            out.extend(idxs)
    rng.shuffle(out)
    return out


def main(argv: list[str] | None = None) -> int:
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import classification_report
    from sklearn.model_selection import GroupKFold
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    defaults = resolve_default_paths()
    parser = argparse.ArgumentParser(description="Train & export seam1_meta_callout ML head.")
    add_common_data_args(parser, include_db=True, include_models=True)
    parser.add_argument("--zotero-storage-dir", type=Path, default=None)
    parser.add_argument("--corpus-json", type=Path, default=defaults["data_dir"] / "visual_benchmark_corpus_v2.json")
    parser.add_argument("--gold-jsonl", type=Path, default=defaults["data_dir"] / "visual_conversion_gold_v3.jsonl")
    parser.add_argument("--extra-gold-jsonl", type=Path, default=defaults["data_dir"] / "mined_gold_v1.jsonl")
    parser.add_argument("--extra-adjudications-json", type=Path, default=defaults["data_dir"] / "mined_gold_v1_adjudications.json")
    parser.add_argument("--e1-split-json", type=Path, default=defaults["data_dir"] / "phase_e1_split.json")
    parser.add_argument("--write-bundle", action="store_true", help="Pack trained seam1_meta_callout into models_dir npz+manifest.")
    parser.add_argument("--out-json", type=Path, default=defaults["output_dir"] / "seam1_meta_callout_cv.json")
    args = parser.parse_args(argv)

    X_struct, texts, y, groups, src_counts = collect_training_examples(
        ocr_root=args.vault_ocr_dir,
        db_path=args.db_path,
        zotero_storage_dir=args.zotero_storage_dir,
        corpus_json=args.corpus_json,
        gold_jsonl=args.gold_jsonl,
        e1_split_json=args.e1_split_json,
        extra_gold_jsonl=args.extra_gold_jsonl,
        extra_adjudications_json=args.extra_adjudications_json,
    )
    _corpus = json.loads(args.corpus_json.read_text(encoding="utf-8"))
    _sealed_records_main = [
        {"key": str(p.get("key") or ""), "journal": p.get("journal")}
        for p in (_corpus.get("papers") or ())
        if p.get("split") == "sealed_holdout"
    ]
    _train_journal_records = [
        {"canonical_journal": g} for g in sorted(set(groups)) if not g.startswith("__unknown_paper__:")
    ]
    assert_zero_leakage(_train_journal_records, _sealed_records_main)
    print("Collected training samples:", src_counts)
    print("Total shape:", X_struct.shape, "unique journal groups:", len(set(groups)))

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y), dtype=np.int64)
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_struct, y, groups), 1):
        tr_bal = _oversample_balanced_indices(y[tr_idx], seed=42 + fold)
        tr_rows = [int(tr_idx[k]) for k in tr_bal]
        tfidf = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=24, random_state=42)
        L_tr = svd.fit_transform(tfidf.fit_transform([texts[i] for i in tr_rows])).astype(np.float32)
        L_va = svd.transform(tfidf.transform([texts[i] for i in va_idx])).astype(np.float32)

        X_tr = np.hstack([X_struct[tr_rows], L_tr])
        X_va = np.hstack([X_struct[va_idx], L_va])
        sc = StandardScaler().fit(X_tr)
        mlp = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.08, max_iter=200, early_stopping=True, random_state=42)
        mlp.fit(sc.transform(X_tr), y[tr_rows])
        oof_preds[va_idx] = mlp.predict(sc.transform(X_va))

    present = sorted(set(y.tolist()))
    report = classification_report(
        y,
        oof_preds,
        labels=present,
        target_names=[META_CALLOUT_CLASSES[i] for i in present],
        output_dict=True,
        zero_division=0,
    )
    print("5-Fold GroupKFold OOF Report:")
    print(
        classification_report(
            y,
            oof_preds,
            labels=present,
            target_names=[META_CALLOUT_CLASSES[i] for i in present],
            digits=4,
            zero_division=0,
        )
    )

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(
        json.dumps({"sources": src_counts, "oof_report": report}, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    if args.write_bundle:
        bal = _oversample_balanced_indices(y, seed=42)
        tfidf_f = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd_f = TruncatedSVD(n_components=24, random_state=42)
        L_tr = svd_f.fit_transform(tfidf_f.fit_transform([texts[i] for i in bal])).astype(np.float32)
        X_tr = np.hstack([X_struct[bal], L_tr])
        sc_f = StandardScaler().fit(X_tr)
        mlp_f = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.08, max_iter=200, early_stopping=True, random_state=42)
        mlp_f.fit(sc_f.transform(X_tr), y[bal])

        models_dir = args.models_dir
        npz_path = models_dir / "ocr_arbiter_heads.npz"
        manifest_path = models_dir / "manifest.json"
        with np.load(str(npz_path), allow_pickle=False) as arc:
            store = {k: arc[k] for k in arc.files}

        pack_mlp_arrays("seam1_meta_callout", sc_f, mlp_f, store)
        vocab_items = sorted(tfidf_f.vocabulary_.items(), key=lambda kv: kv[1])
        store["seam1_mc_vocab_terms"] = np.array([k for k, _ in vocab_items], dtype=str)
        store["seam1_mc_idf"] = tfidf_f.idf_.astype(np.float32)
        store["seam1_mc_svd_components"] = svd_f.components_.astype(np.float32)
        store["seam1_mc_struct_dim"] = np.array([X_struct.shape[1]], dtype=np.int32)

        p_np = numpy_mlp_predict_proba("seam1_meta_callout", store, X_tr[: min(256, len(X_tr))])
        p_sk = mlp_f.predict_proba(sc_f.transform(X_tr[: min(256, len(X_tr))]))
        max_diff = float(np.max(np.abs(p_np - p_sk)))
        assert max_diff < 1e-4, f"seam1_meta_callout numpy parity drift: {max_diff}"

        np.savez_compressed(str(npz_path), **store)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["bundle_version"] = "2026.12.09-v5-meta-callout-seq"
        manifest["files"]["ocr_arbiter_heads.npz"] = {
            "size_bytes": npz_path.stat().st_size,
            "sha256": sha256_file(npz_path),
        }
        manifest.setdefault("feature_dims", {})["seam1_meta_callout_struct"] = int(X_struct.shape[1])
        manifest["feature_dims"]["seam1_meta_callout_svd"] = int(svd_f.components_.shape[0])
        manifest.setdefault("unseen_journal_metrics", {})["seam1_meta_callout_oof"] = {
            "macro_f1": round(float(report["macro avg"]["f1-score"]), 4),
            "per_class": {
                k: {m: round(float(v[m]), 4) for m in ("precision", "recall", "f1-score")}
                for k, v in report.items()
                if k in META_CALLOUT_CLASSES
            },
            "numpy_parity_max_diff": round(max_diff, 6),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Updated arbiter bundle ({npz_path.name}, parity={max_diff:.2e}) -> {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
