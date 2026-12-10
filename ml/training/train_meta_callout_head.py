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
    apply_mc_neighborhood_stacker_numpy,
    extract_callout_vector_visual_features,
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

_RE_ZH_FM_STRUCTURED = re.compile(
    r"(?:中图分类号|文献标志码|文章编号|作者简介|通信作者|基金项目|"
    r"【\s*(?:关键词|关键字|key\s*words?|keywords?)\s*】|"
    r"(?:关键词|关键字|key\s*words?|keywords?)\s*[:：])",
    re.I,
)
_RE_ZH_FM_NOISE = re.compile(r"(?:收稿日期|修回日期|接受日期|出版日期|版权所有|开放获取|论文出版信息)")


def _chinese_frontmatter_label(text: str, page: int = 1, zone: str = "FRONTMATTER") -> str | None:
    """Map Chinese/bilingual p1 frontmatter cues to meta labels (never ``callout_box``)."""
    if int(page or 0) != 1 or str(zone or "").upper() != "FRONTMATTER":
        return None
    txt = str(text or "").strip()
    if not txt:
        return None
    if _RE_ZH_FM_NOISE.search(txt):
        return "meta_noise"
    if _RE_ZH_FM_STRUCTURED.search(txt):
        return "meta_structured"
    # Bilingual ``Title // Author`` frontmatter blocks.
    if "//" in txt and len(txt) >= 8:
        return "meta_structured"
    return None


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
    fm_label = _chinese_frontmatter_label(txt, page=int(blk.get("page") or 1), zone=zone)
    if fm_label is not None and gt_role in ("callout_box", "frontmatter_meta", "other"):
        return fm_label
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


def _map_e1_role(role: str, text: str = "", *, page: int = 1, zone: str = "FRONTMATTER") -> str | None:
    fm_label = _chinese_frontmatter_label(text, page=page, zone=zone) if text else None
    if fm_label is not None and role not in ("body_paragraph", "abstract_body", "backmatter_body", "display_formula"):
        return fm_label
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
    include_vector_features: bool = False,
    include_sequence_ids: bool = False,
) -> tuple[Any, ...]:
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
            j = db_journals.get(k, corpus_journals.get(k, UNKNOWN_JOURNAL))
            if j in sealed_journals:
                continue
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
            if j in sealed_journals:
                continue
            gold_by_kp[(k, pg)] = ("mined_gold", rec)

    pdf_map = build_pdf_map(db_path) if db_path and db_path.is_file() else {}
    backend = PdfiumBackend()

    X_list: list[Any] = []
    texts: list[str] = []
    ys: list[int] = []
    groups: list[str] = []
    used_paper_journals: dict[str, str] = {}
    seq_ids: list[str] = []
    container_ids: list[str] = []
    src_counts: Counter[str] = Counter()

    def _seq_container(key_s: str, blk_s: dict[str, Any]) -> tuple[str, str]:
        pg_s = int(blk_s.get("page") or 1)
        seq_s = f"{key_s}:{pg_s}"
        cbb_s = blk_s.get("_container_bbox")
        cont_s = f"{seq_s}:{tuple(round(float(v), 1) for v in cbb_s[:4])}" if isinstance(cbb_s, (list, tuple)) and len(cbb_s) >= 4 else seq_s
        return seq_s, cont_s

    def _layouts_for(pdf_path_s: Path | None, pages_s: list[int]) -> dict[int, Any]:
        if not include_vector_features or pdf_path_s is None or not pdf_path_s.is_file():
            return {}
        out_s: dict[int, Any] = {}
        handle_s = None
        try:
            handle_s = backend.open(pdf_path_s)
            for pg_s in sorted(set(pages_s)):
                if pg_s >= 1:
                    out_s[pg_s] = handle_s.extract_page_vectors(pg_s - 1)
        except Exception:
            return {}
        finally:
            if handle_s is not None:
                try:
                    handle_s.close()
                except Exception:
                    pass
        return out_s

    def _maybe_append_vector(X_rows: Any, doc_blocks: list[dict[str, Any]], doc_bp: Any, idxs: list[int], pdf_path_s: Path | None) -> Any:
        if not include_vector_features:
            return X_rows
        layouts_s = _layouts_for(pdf_path_s, [int(doc_blocks[i].get("page") or 1) for i in idxs])
        vec_s = extract_callout_vector_visual_features(doc_blocks, doc_bp, idxs, vlayouts_by_page=layouts_s)
        import numpy as _np_rows

        return _np_rows.hstack([X_rows, vec_s])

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
        if include_sequence_ids:
            _order = sorted(range(len(keep_idx)), key=lambda k_: keep_idx[k_])
            keep_idx = [keep_idx[k_] for k_ in _order]
            keep_y = [keep_y[k_] for k_ in _order]
            keep_src = [keep_src[k_] for k_ in _order]
        X_doc, txts_doc, _ = extract_meta_callout_features(seeded, bp, keep_idx)
        X_doc = _maybe_append_vector(X_doc, seeded, bp, keep_idx, pdf_p)
        _journal = db_journals.get(key, corpus_journals.get(key, UNKNOWN_JOURNAL))
        used_paper_journals[key] = _journal
        for rk, y_val in enumerate(keep_y):
            X_list.append(X_doc[rk])
            texts.append(txts_doc[rk])
            ys.append(y_val)
            groups.append(_journal_group(key, _journal))
            _seq_s, _cont_s = _seq_container(key, seeded[keep_idx[rk]])
            seq_ids.append(_seq_s)
            container_ids.append(_cont_s)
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
                mapped = _map_e1_role(str(blk.get("role") or ""), txt, page=int(blk.get("page") or 1), zone=doc_bp.macro_zone_for(blk))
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
                    if _RE_NOISE_FM.search(txt) or _RE_ZH_FM_NOISE.search(txt):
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
            if include_sequence_ids:
                _order_e1 = sorted(range(len(keep_idx)), key=lambda k_: keep_idx[k_])
                keep_idx = [keep_idx[k_] for k_ in _order_e1]
                keep_y = [keep_y[k_] for k_ in _order_e1]
            X_doc, txts_doc, _ = extract_meta_callout_features(rows, doc_bp, keep_idx)
            _e1_pdf = resolve_pdf_path(key, ocr_root, vault_dir=None, db_map=pdf_map) if include_vector_features else None
            X_doc = _maybe_append_vector(X_doc, rows, doc_bp, keep_idx, _e1_pdf)
            used_paper_journals[key] = e1_journal
            for rk, y_val in enumerate(keep_y):
                X_list.append(X_doc[rk])
                texts.append(txts_doc[rk])
                ys.append(y_val)
                groups.append(_journal_group(key, e1_journal))
                _seq_e1, _cont_e1 = _seq_container(key, rows[keep_idx[rk]])
                seq_ids.append(_seq_e1)
                container_ids.append(_cont_e1)
                src_counts[f"e1_train:{META_CALLOUT_CLASSES[y_val]}"] += 1

    _train_records: list[dict[str, Any]] = []
    for _k, _j in used_paper_journals.items():
        _rec: dict[str, Any] = {"key": _k, "journal": _j}
        if db_dois.get(_k):
            _rec["doi"] = db_dois[_k]
        _train_records.append(_rec)
    assert_zero_leakage(_train_records, sealed_records)

    base_result: tuple[Any, ...] = (
        np.asarray(X_list, dtype=np.float32),
        texts,
        np.asarray(ys, dtype=np.int64),
        groups,
        dict(src_counts),
    )
    if include_sequence_ids:
        return (*base_result, seq_ids, container_ids)
    return base_result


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

def _aligned_predict_proba(clf: Any, X_part: Any, n_classes: int) -> Any:
    import numpy as np

    proba = np.asarray(clf.predict_proba(X_part), dtype=np.float64)
    out = np.zeros((len(X_part), n_classes), dtype=np.float64)
    for j, cls in enumerate(getattr(clf, "classes_", range(proba.shape[1]))):
        out[:, int(cls)] = proba[:, j]
    return out


def build_neighborhood_stack_features(
    probs: Any,
    seq_ids: Any,
    container_ids: Any = None,
) -> Any:
    """Build ``[own, prev, next, container_mean]`` probs per row.

    Rows must be in reading order within each ``seq_ids`` group. Prev/next
    fall back to the row's own probs at sequence edges. Container mean is
    the mean probs of rows sharing a ``container_ids`` group (default: the
    sequence group itself).
    """
    import numpy as np

    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(-1, 1)
    n_rows, n_cls = p.shape
    seq_list = [str(s) for s in list(seq_ids)]
    cont_list = [str(c) for c in list(container_ids)] if container_ids is not None else list(seq_list)
    cont_sum: dict[str, Any] = {}
    cont_cnt: dict[str, int] = {}
    for i_c in range(n_rows):
        key_c = cont_list[i_c]
        cont_sum[key_c] = p[i_c].copy() if key_c not in cont_sum else cont_sum[key_c] + p[i_c]
        cont_cnt[key_c] = cont_cnt.get(key_c, 0) + 1
    feats = np.zeros((n_rows, 4 * n_cls), dtype=np.float32)
    for i_r in range(n_rows):
        prev_i = i_r - 1 if i_r > 0 and seq_list[i_r - 1] == seq_list[i_r] else i_r
        next_i = i_r + 1 if i_r + 1 < n_rows and seq_list[i_r + 1] == seq_list[i_r] else i_r
        cont_mean = cont_sum[cont_list[i_r]] / max(1, cont_cnt[cont_list[i_r]])
        feats[i_r] = np.concatenate([p[i_r], p[prev_i], p[next_i], cont_mean]).astype(np.float32)
    return feats


def train_neighborhood_stacker(
    probs_train: Any,
    y_train: Any,
    seq_ids_train: Any,
    container_ids_train: Any = None,
) -> Any:
    """Train a deterministic logistic stacker; ``None`` when <2 classes present."""
    import numpy as np
    from sklearn.linear_model import LogisticRegression

    y_arr = np.asarray(y_train)
    if len(set(y_arr.tolist())) < 2:
        return None
    feats = build_neighborhood_stack_features(probs_train, seq_ids_train, container_ids_train)
    clf = LogisticRegression(max_iter=1000, C=1.0, solver="lbfgs", random_state=42)
    clf.fit(feats, y_arr)
    return clf


def apply_neighborhood_stacker(
    clf: Any,
    probs: Any,
    seq_ids: Any,
    container_ids: Any = None,
    *,
    n_classes: int | None = None,
) -> Any:
    import numpy as np

    p = np.asarray(probs, dtype=np.float64)
    if p.ndim == 1:
        p = p.reshape(-1, 1)
    n_cls = int(n_classes) if n_classes is not None else int(p.shape[1])
    if clf is None:
        return p
    feats = build_neighborhood_stack_features(p, seq_ids, container_ids)
    return _aligned_predict_proba(clf, feats, n_cls)


def run_infold_neighborhood_stacking_cv(
    probs: Any,
    y: Any,
    groups: Any,
    seq_ids: Any,
    container_ids: Any = None,
    *,
    n_splits: int = 5,
) -> Any:
    """Fold-honest OOF: per GroupKFold fold, train the stacker on train rows only.

    Returns OOF predicted class ids. A group's own labels can never influence
    its own OOF prediction because that group is excluded from its fold's
    stacker training set.
    """
    import numpy as np
    from sklearn.model_selection import GroupKFold

    p = np.asarray(probs, dtype=np.float64)
    y_arr = np.asarray(y)
    group_list = list(groups)
    seq_list = list(seq_ids)
    cont_list = list(container_ids) if container_ids is not None else None
    n_splits_eff = min(int(n_splits), len(set(group_list)))
    if n_splits_eff < 2:
        raise ValueError("run_infold_neighborhood_stacking_cv needs >=2 distinct groups")
    n_cls = int(p.shape[1]) if p.ndim == 2 else 1
    oof_probs = np.zeros_like(p)
    gkf = GroupKFold(n_splits=n_splits_eff)
    for tr_idx, va_idx in gkf.split(p, y_arr, group_list):
        clf = train_neighborhood_stacker(
            p[tr_idx],
            y_arr[tr_idx],
            [seq_list[i] for i in tr_idx],
            [cont_list[i] for i in tr_idx] if cont_list is not None else None,
        )
        oof_probs[va_idx] = apply_neighborhood_stacker(
            clf,
            p[va_idx],
            [seq_list[i] for i in va_idx],
            [cont_list[i] for i in va_idx] if cont_list is not None else None,
            n_classes=n_cls,
        )
    return np.argmax(oof_probs, axis=1)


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
    parser.add_argument(
        "--include-vector-features",
        action="store_true",
        help="Append 28-dim L2 vector-enclosure/visual callout features (93-dim v6 struct when exported).",
    )
    parser.add_argument(
        "--use-neighborhood-stacking",
        action="store_true",
        help="Train a 2nd-stage [own,prev,next,container] stacker strictly inside each GroupKFold fold (inner-CV OOF probs) for fold-honest OOF.",
    )
    args = parser.parse_args(argv)

    _collected = collect_training_examples(
        ocr_root=args.vault_ocr_dir,
        db_path=args.db_path,
        zotero_storage_dir=args.zotero_storage_dir,
        corpus_json=args.corpus_json,
        gold_jsonl=args.gold_jsonl,
        e1_split_json=args.e1_split_json,
        extra_gold_jsonl=args.extra_gold_jsonl,
        extra_adjudications_json=args.extra_adjudications_json,
        include_vector_features=args.include_vector_features,
        include_sequence_ids=args.use_neighborhood_stacking,
    )
    if args.use_neighborhood_stacking:
        X_struct, texts, y, groups, src_counts, seq_ids_all, container_ids_all = _collected
    else:
        X_struct, texts, y, groups, src_counts = _collected
        seq_ids_all = None
        container_ids_all = None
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

    n_classes_mc = len(META_CALLOUT_CLASSES)

    def _base_proba(tr_global: Any, pred_global: Any, fold_seed: int) -> Any:
        tr_bal_b = _oversample_balanced_indices(y[tr_global], seed=fold_seed)
        tr_rows_b = [int(tr_global[k]) for k in tr_bal_b]
        tfidf_b = TfidfVectorizer(max_features=1200, ngram_range=(1, 2), sublinear_tf=True, min_df=2)
        svd_b = TruncatedSVD(n_components=24, random_state=42)
        L_tr_b = svd_b.fit_transform(tfidf_b.fit_transform([texts[i] for i in tr_rows_b])).astype(np.float32)
        L_pr_b = svd_b.transform(tfidf_b.transform([texts[i] for i in pred_global])).astype(np.float32)
        X_tr_b = np.hstack([X_struct[tr_rows_b], L_tr_b])
        X_pr_b = np.hstack([X_struct[pred_global], L_pr_b])
        sc_b = StandardScaler().fit(X_tr_b)
        mlp_b = MLPClassifier(hidden_layer_sizes=(64, 32), alpha=0.08, max_iter=200, early_stopping=True, random_state=42)
        mlp_b.fit(sc_b.transform(X_tr_b), y[tr_rows_b])
        return _aligned_predict_proba(mlp_b, sc_b.transform(X_pr_b), n_classes_mc)

    gkf = GroupKFold(n_splits=5)
    oof_preds = np.zeros(len(y), dtype=np.int64)
    oof_base_probs = (
        np.full((len(y), n_classes_mc), np.nan, dtype=np.float64) if args.use_neighborhood_stacking else None
    )
    for fold, (tr_idx, va_idx) in enumerate(gkf.split(X_struct, y, groups), 1):
        if args.use_neighborhood_stacking and seq_ids_all is not None:
            va_probs_stack = _base_proba(tr_idx, va_idx, 42 + fold)
            if oof_base_probs is not None:
                oof_base_probs[va_idx] = va_probs_stack
            tr_groups_stack = [groups[int(i)] for i in tr_idx]
            inner_probs_stack = np.full((len(tr_idx), n_classes_mc), np.nan, dtype=np.float64)
            if len(set(tr_groups_stack)) >= 3:
                inner_gkf = GroupKFold(n_splits=3)
                for itr_pos, iva_pos in inner_gkf.split(tr_idx, y[tr_idx], tr_groups_stack):
                    inner_probs_stack[iva_pos] = _base_proba(tr_idx[itr_pos], tr_idx[iva_pos], 42 + fold)
            if not np.isfinite(inner_probs_stack).all():
                inner_probs_stack = _base_proba(tr_idx, tr_idx, 42 + fold)
            stacker_fold = train_neighborhood_stacker(
                inner_probs_stack,
                y[tr_idx],
                [seq_ids_all[int(i)] for i in tr_idx],
                [container_ids_all[int(i)] for i in tr_idx] if container_ids_all is not None else None,
            )
            va_stack_probs = apply_neighborhood_stacker(
                stacker_fold,
                va_probs_stack,
                [seq_ids_all[int(i)] for i in va_idx],
                [container_ids_all[int(i)] for i in va_idx] if container_ids_all is not None else None,
                n_classes=n_classes_mc,
            )
            oof_preds[va_idx] = np.argmax(va_stack_probs, axis=1)
        else:
            oof_preds[va_idx] = np.argmax(_base_proba(tr_idx, va_idx, 42 + fold), axis=1)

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
        for _stale_key in (
            "seam1_mc_stack_coef",
            "seam1_mc_stack_intercept",
            "seam1_mc_stack_mean",
            "seam1_mc_stack_scale",
        ):
            store.pop(_stale_key, None)

        pack_mlp_arrays("seam1_meta_callout", sc_f, mlp_f, store)
        vocab_items = sorted(tfidf_f.vocabulary_.items(), key=lambda kv: kv[1])
        store["seam1_mc_vocab_terms"] = np.array([k for k, _ in vocab_items], dtype=str)
        store["seam1_mc_idf"] = tfidf_f.idf_.astype(np.float32)
        store["seam1_mc_svd_components"] = svd_f.components_.astype(np.float32)
        store["seam1_mc_struct_dim"] = np.array([X_struct.shape[1]], dtype=np.int32)
        # Final stacker: trained on honest outer GroupKFold OOF base probs.
        # Trained unscaled (matching in-fold CV), so no scaler arrays are packed;
        # hybrid.py applies a scaler only when mean/scale keys are present.
        use_stacker = False
        stack_parity_diff = 0.0
        if (
            args.use_neighborhood_stacking
            and oof_base_probs is not None
            and seq_ids_all is not None
            and bool(np.isfinite(oof_base_probs).all())
        ):
            final_stacker = train_neighborhood_stacker(oof_base_probs, y, seq_ids_all, container_ids_all)
            if final_stacker is not None:
                coef_src = np.asarray(final_stacker.coef_, dtype=np.float64)
                if coef_src.ndim == 1:
                    coef_src = coef_src.reshape(1, -1)
                intercept_src = np.asarray(final_stacker.intercept_, dtype=np.float64).ravel()
                classes_src = [int(c) for c in getattr(final_stacker, "classes_", range(coef_src.shape[0]))]
                coef_full = np.zeros((n_classes_mc, 4 * n_classes_mc), dtype=np.float64)
                intercept_full = np.full((n_classes_mc,), -30.0, dtype=np.float64)
                if coef_src.shape[0] == 1 and len(classes_src) == 2:
                    coef_full[classes_src[1]] = coef_src[0]
                    intercept_full[classes_src[1]] = intercept_src[0]
                    coef_full[classes_src[0]] = -coef_src[0]
                    intercept_full[classes_src[0]] = -intercept_src[0]
                else:
                    for _j, _cls in enumerate(classes_src):
                        coef_full[_cls] = coef_src[_j]
                        intercept_full[_cls] = intercept_src[_j]
                store["seam1_mc_stack_coef"] = coef_full.astype(np.float32)
                store["seam1_mc_stack_intercept"] = intercept_full.astype(np.float32)
                _sk_stack_probs = apply_neighborhood_stacker(
                    final_stacker, oof_base_probs, seq_ids_all, container_ids_all, n_classes=n_classes_mc
                )
                _np_stack_probs = apply_mc_neighborhood_stacker_numpy(
                    oof_base_probs,
                    seq_ids_all,
                    container_ids_all,
                    coef=store["seam1_mc_stack_coef"],
                    intercept=store["seam1_mc_stack_intercept"],
                )
                stack_parity_diff = float(np.max(np.abs(_sk_stack_probs - _np_stack_probs))) if len(y) else 0.0
                assert 1e-4 > stack_parity_diff, f"seam1_mc stacker numpy parity drift: {stack_parity_diff}"
                use_stacker = True

        p_np = numpy_mlp_predict_proba("seam1_meta_callout", store, X_tr[: min(256, len(X_tr))])
        p_sk = mlp_f.predict_proba(sc_f.transform(X_tr[: min(256, len(X_tr))]))
        max_diff = float(np.max(np.abs(p_np - p_sk)))
        assert max_diff < 1e-4, f"seam1_meta_callout numpy parity drift: {max_diff}"

        np.savez_compressed(str(npz_path), **store)
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["bundle_version"] = (
            "2026.12.10-v6-vec-stack"
            if (args.include_vector_features or args.use_neighborhood_stacking)
            else "2026.12.09-v5-meta-callout-seq"
        )
        manifest["seam1_meta_callout_stacker"] = bool(use_stacker)
        manifest["files"]["ocr_arbiter_heads.npz"] = {
            "size_bytes": npz_path.stat().st_size,
            "sha256": sha256_file(npz_path),
        }
        manifest["total_size_kb"] = round(
            sum(int(v.get("size_bytes") or 0) for v in manifest["files"].values()) / 1024.0, 1
        )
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
            "stacker_numpy_parity_max_diff": round(stack_parity_diff, 6),
        }
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"Updated arbiter bundle ({npz_path.name}, parity={max_diff:.2e}) -> {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
