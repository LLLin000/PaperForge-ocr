"""Phase E1 + E2 Read-Only Offline Benchmark:
Stratified 80-Paper Journal-Disjoint Split + Lightweight Structure Judge Comparison
(Raw Provider Floor vs Logistic vs LightGBM vs Small MLP vs LightGBM+LexicalSVD)
+ Shadow Disagreement Audit + Low-Coverage StructureTree Root-Cause Breakdown.
"""

from __future__ import annotations

import argparse
import json
import math
import pickle
import random
import re
import sqlite3
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import add_common_data_args, require_dir  # noqa: E402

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

RAW_LABEL_VOCAB = [
    "text", "paragraph_title", "doc_title", "figure_title", "table_title",
    "image", "chart", "figure", "table", "header", "footer", "number",
    "footnote", "reference", "reference_content", "abstract", "aside_text",
    "formula", "formula_number", "algorithm", "seal", "vision_footnote",
    "content", "caption", "other",
]
RAW_LABEL_TO_ID = {k: i for i, k in enumerate(RAW_LABEL_VOCAB)}

RE_FIG_CAP = re.compile(r"^\s*(?:supplementary\s+|extended\s+data\s+)?fig(?:ure|\.)?\s*[sS]?\d+", re.IGNORECASE)
RE_TBL_CAP = re.compile(r"^\s*(?:supplementary\s+)?(?:table|tbl\.?)\s*[sS]?\d+", re.IGNORECASE)
RE_NUM_HEAD = re.compile(r"^\s*\d+(?:\.\d+){0,3}\.?\s+[A-Za-z\u4e00-\u9fff]")
RE_ROMAN_HEAD = re.compile(r"^\s*[IVX]{1,4}\.\s+[A-Z]")
RE_STD_HEAD = re.compile(
    r"^\s*(?:abstract|introduction|background|methods?|materials?\s+and\s+methods?|patients?\s+and\s+methods?|experimental|results?|discussion|conclusions?|acknowledg(?:e)?ments?|references|funding|ethics|limitations|statistical\s+analysis|引言|前言|摘要|摘\s*要|材料与方法|结果|讨论|结论|参考文献)\s*\.?\s*$",
    re.IGNORECASE,
)
RE_BIB = re.compile(
    r"(?:\bet\s+al\.|\bdoi\s*:|\b(?:19|20)\d{2}\s*[;:,]\s*\d+|\[\d+\]\s+[A-Z]|\d{4};\s*\d+\(\d+\))",
    re.IGNORECASE,
)
RE_BIO = re.compile(
    r"(?:obtained\s+(?:his|her)\s+(?:bachelor|master|ph\.?d)|received\s+(?:his|her|the)\s+(?:b\.?s|m\.?s|ph\.?d)|is\s+currently\s+a\s+(?:professor|postdoc|ph\.?d))",
    re.IGNORECASE,
)
RE_CJK = re.compile(r"[\u4e00-\u9fff]")


def raw_label_to_class_baseline(raw_label: str) -> int:
    rl = (raw_label or "").lower()
    if rl in ("text", "abstract", "content"):
        return CLASS_TO_ID["body"]
    if rl in ("paragraph_title",):
        return CLASS_TO_ID["heading"]
    if rl in ("figure_title", "caption"):
        return CLASS_TO_ID["figure_caption"]
    if rl in ("table_title",):
        return CLASS_TO_ID["table_caption"]
    if rl in ("reference", "reference_content"):
        return CLASS_TO_ID["reference"]
    return CLASS_TO_ID["other"]


def build_phase_e1_split(
    ocr_root: Path,
    db_path: Path | None,
    out_split_path: Path,
    *,
    seed: int = 20261201,
) -> dict[str, Any]:
    """Build deterministic 80-paper stratified, strictly journal-disjoint train/eval split."""
    db_meta: dict[str, dict[str, Any]] = {}
    bu_map: dict[str, tuple[int, int]] = {}
    if db_path is not None and db_path.is_file():
        conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
        try:
            for row in conn.execute("SELECT zotero_key, journal, year, title FROM papers"):
                db_meta[row[0]] = {
                    "journal": (row[1] or "").strip().lower(),
                    "year": row[2],
                    "title": row[3] or "",
                }
            bu_map = {
                r[0]: (int(r[1]), int(r[2]))
                for r in conn.execute(
                    "SELECT paper_id, COUNT(*), COALESCE(SUM(LENGTH(unit_text)), 0) FROM body_units GROUP BY paper_id"
                )
            }
        finally:
            conn.close()

    papers: list[dict[str, Any]] = []
    for pdir in sorted(ocr_root.iterdir()):
        bp = pdir / "structure" / "blocks.structured.jsonl"
        mp = pdir / "meta.json"
        if not bp.is_file() or not mp.is_file():
            continue
        key = pdir.name
        meta = json.loads(mp.read_text(encoding="utf-8"))
        health = str(meta.get("ocr_health_overall") or "unknown").lower()
        pages = int(meta.get("page_count") or 0)
        body_chars = unk_cnt = cap_cand = fig_as_body = 0
        has_cjk = False
        with open(bp, encoding="utf-8") as fh:
            for ln in fh:
                b = json.loads(ln)
                r = b.get("role")
                t = str(b.get("text") or "").strip()
                if r in ("body_paragraph", "abstract_body"):
                    body_chars += len(t)
                    if RE_FIG_CAP.match(t) or RE_TBL_CAP.match(t):
                        fig_as_body += 1
                    if not has_cjk and RE_CJK.search(t):
                        has_cjk = True
                elif r == "unknown_structural":
                    unk_cnt += 1
                elif r == "figure_caption_candidate":
                    cap_cand += 1

        fi_p = pdir / "structure" / "figure_inventory.json"
        unmatched_fig = 0
        if fi_p.is_file():
            try:
                fi = json.loads(fi_p.read_text(encoding="utf-8"))
                unmatched_fig = len(fi.get("unmatched_legends") or []) + len(fi.get("rejected_legends") or [])
            except Exception:
                pass
        bu_cnt, bu_chars = bu_map.get(key, (0, 0))
        cov = (bu_chars / body_chars) if body_chars > 500 else 1.0
        j = db_meta.get(key, {}).get("journal", "")
        papers.append(
            {
                "key": key,
                "journal_group": j if j else f"__anon_{key}",
                "journal": j,
                "health": health,
                "pages": pages,
                "body_units": bu_cnt,
                "body_chars": body_chars,
                "bu_chars": bu_chars,
                "coverage": round(cov, 3),
                "unk_cnt": unk_cnt,
                "cap_cand": cap_cand,
                "fig_as_body": fig_as_body,
                "unmatched_fig": unmatched_fig,
                "has_cjk": has_cjk,
            }
        )

    rng = random.Random(seed)
    chosen: dict[str, dict[str, Any]] = {}

    def _pick(pool: list[dict[str, Any]], stratum: str, n: int) -> None:
        avail = [p for p in pool if p["key"] not in chosen]
        rng.shuffle(avail)
        for p in avail[:n]:
            p2 = dict(p)
            p2["stratum"] = stratum
            chosen[p["key"]] = p2

    low_cov_pool = sorted(
        [p for p in papers if p["body_chars"] > 3000 and p["coverage"] < 0.65],
        key=lambda x: x["coverage"],
    )
    for p in low_cov_pool[:8]:
        p2 = dict(p)
        p2["stratum"] = "heading_unknown_trap"
        chosen[p["key"]] = p2
    _pick(
        [p for p in papers if p["unk_cnt"] >= 15],
        "heading_unknown_trap",
        15 - sum(1 for v in chosen.values() if v["stratum"] == "heading_unknown_trap"),
    )

    _pick([p for p in papers if p["fig_as_body"] >= 1], "caption_body_ambiguity", 8)
    _pick(
        [p for p in papers if p["cap_cand"] >= 3],
        "caption_body_ambiguity",
        15 - sum(1 for v in chosen.values() if v["stratum"] == "caption_body_ambiguity"),
    )

    _pick(
        sorted([p for p in papers if p["unmatched_fig"] >= 3], key=lambda x: -x["unmatched_fig"])[:40],
        "figure_table_residuals",
        15,
    )

    _pick([p for p in papers if p["health"] in ("yellow", "red")], "nonstandard_degraded", 8)
    _pick(
        [p for p in papers if p["has_cjk"] or p["pages"] >= 22],
        "nonstandard_degraded",
        15 - sum(1 for v in chosen.values() if v["stratum"] == "nonstandard_degraded"),
    )

    _pick(
        [
            p
            for p in papers
            if p["health"] == "green"
            and p["coverage"] >= 0.95
            and p["unk_cnt"] <= 2
            and p["fig_as_body"] == 0
            and p["cap_cand"] == 0
            and p["body_units"] >= 6
        ],
        "clean_control",
        20,
    )

    by_journal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for p in chosen.values():
        by_journal[p["journal_group"]].append(p)

    groups = sorted(by_journal.items(), key=lambda kv: (-len(kv[1]), kv[0]))
    train_keys: list[dict[str, Any]] = []
    eval_keys: list[dict[str, Any]] = []
    train_strata: Counter[str] = Counter()
    eval_strata: Counter[str] = Counter()

    for _jg, grp in groups:
        eval_need = sum(1 for p in grp if eval_strata[p["stratum"]] < 6)
        if len(eval_keys) + len(grp) <= 30 and (
            len(eval_keys) < 30 * (len(train_keys) + len(eval_keys) + 1) / 80 or eval_need > 0
        ):
            eval_keys.extend(grp)
            for p in grp:
                eval_strata[p["stratum"]] += 1
        else:
            train_keys.extend(grp)
            for p in grp:
                train_strata[p["stratum"]] += 1

    tr_k = {p["key"] for p in train_keys}
    ev_k = {p["key"] for p in eval_keys}
    tr_j = {p["journal_group"] for p in train_keys}
    ev_j = {p["journal_group"] for p in eval_keys}
    assert tr_k.isdisjoint(ev_k), "Paper leakage detected!"
    assert tr_j.isdisjoint(ev_j), "Journal leakage detected!"

    split = {
        "total_papers": len(chosen),
        "train_count": len(train_keys),
        "eval_count": len(eval_keys),
        "train_journals": len(tr_j),
        "eval_journals": len(ev_j),
        "journal_overlap": 0,
        "paper_overlap": 0,
        "train_strata": dict(train_strata),
        "eval_strata": dict(eval_strata),
        "train": train_keys,
        "eval": eval_keys,
        "all_low_coverage_papers": [p for p in papers if p["body_chars"] > 3000 and p["coverage"] < 0.60],
    }
    out_split_path.parent.mkdir(parents=True, exist_ok=True)
    out_split_path.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    return split


def extract_paper_features(key: str, ocr_root: Path) -> tuple["np.ndarray", list[str], list[dict[str, Any]]]:
    """Extract 46 geometric, typographic, and lexical features per block (zero post-rule leakage)."""
    import numpy as np

    bp = ocr_root / key / "structure" / "blocks.structured.jsonl"
    blocks: list[dict[str, Any]] = []
    with open(bp, encoding="utf-8") as fh:
        for ln in fh:
            ln = ln.strip()
            if ln:
                blocks.append(json.loads(ln))
    if not blocks:
        return np.zeros((0, 46), dtype=np.float32), [], []

    max_page = max(int(b.get("page") or 1) for b in blocks)
    by_page: dict[int, list[int]] = defaultdict(list)
    for idx, b in enumerate(blocks):
        by_page[int(b.get("page") or 1)].append(idx)

    page_med_h: dict[int, float] = {}
    page_med_w: dict[int, float] = {}
    for pg, idxs in by_page.items():
        hs, ws = [], []
        for i in idxs:
            bb = blocks[i].get("bbox")
            pw = float(blocks[i].get("page_width") or 1.0)
            ph = float(blocks[i].get("page_height") or 1.0)
            if isinstance(bb, list) and len(bb) == 4 and pw > 0 and ph > 0:
                ws.append(max(0.0, (bb[2] - bb[0]) / pw))
                hs.append(max(0.0, (bb[3] - bb[1]) / ph))
        page_med_h[pg] = float(np.median(hs)) if hs else 0.03
        page_med_w[pg] = float(np.median(ws)) if ws else 0.40

    feats = np.zeros((len(blocks), 37), dtype=np.float32)
    texts: list[str] = []
    meta_rows: list[dict[str, Any]] = []

    for i, b in enumerate(blocks):
        pg = int(b.get("page") or 1)
        pw = float(b.get("page_width") or 1.0)
        ph = float(b.get("page_height") or 1.0)
        bb = b.get("bbox") if isinstance(b.get("bbox"), list) and len(b.get("bbox")) == 4 else [0, 0, 0, 0]
        x0 = max(0.0, min(1.0, float(bb[0]) / max(1.0, pw)))
        y0 = max(0.0, min(1.0, float(bb[1]) / max(1.0, ph)))
        x1 = max(0.0, min(1.0, float(bb[2]) / max(1.0, pw)))
        y1 = max(0.0, min(1.0, float(bb[3]) / max(1.0, ph)))
        w = max(0.0, x1 - x0)
        h = max(0.0, y1 - y0)

        gap_above = 1.0
        gap_below = 1.0
        prev_rl = RAW_LABEL_TO_ID["other"]
        next_rl = RAW_LABEL_TO_ID["other"]
        prev_len = 0.0
        next_len = 0.0
        if i > 0 and int(blocks[i - 1].get("page") or 0) == pg:
            pbb = blocks[i - 1].get("bbox")
            if isinstance(pbb, list) and len(pbb) == 4:
                gap_above = max(-0.2, min(1.0, y0 - float(pbb[3]) / max(1.0, ph)))
            prev_rl = RAW_LABEL_TO_ID.get(str(blocks[i - 1].get("raw_label") or "").lower(), RAW_LABEL_TO_ID["other"])
            prev_len = math.log1p(len(str(blocks[i - 1].get("text") or "")))
        if i + 1 < len(blocks) and int(blocks[i + 1].get("page") or 0) == pg:
            nbb = blocks[i + 1].get("bbox")
            if isinstance(nbb, list) and len(nbb) == 4:
                gap_below = max(-0.2, min(1.0, float(nbb[1]) / max(1.0, ph) - y1))
            next_rl = RAW_LABEL_TO_ID.get(str(blocks[i + 1].get("raw_label") or "").lower(), RAW_LABEL_TO_ID["other"])
            next_len = math.log1p(len(str(blocks[i + 1].get("text") or "")))

        text = str(b.get("text") or "").strip()
        texts.append(text)
        n_chars = len(text)
        words = text.split()
        n_words = len(words)
        alpha = sum(1 for c in text if c.isalpha())
        upper = sum(1 for c in text if c.isupper())
        digits = sum(1 for c in text if c.isdigit())

        rl_str = str(b.get("raw_label") or "").lower()
        rl_id = RAW_LABEL_TO_ID.get(rl_str, RAW_LABEL_TO_ID["other"])
        sp = b.get("span_metadata") if isinstance(b.get("span_metadata"), dict) else {}
        fs_ratio = float(sp.get("relative_font_size") or sp.get("font_size_ratio") or 1.0)
        is_bold = 1.0 if sp.get("is_bold") or sp.get("bold") else 0.0
        is_italic = 1.0 if sp.get("is_italic") or sp.get("italic") else 0.0

        p_idxs = by_page[pg]
        pos_in_page = p_idxs.index(i) / max(1, len(p_idxs) - 1) if len(p_idxs) > 1 else 0.5

        feats[i] = [
            float(rl_id),
            1.0 if rl_str == "text" else 0.0,
            1.0 if rl_str == "paragraph_title" else 0.0,
            1.0 if rl_str in ("figure_title", "caption") else 0.0,
            1.0 if rl_str == "table_title" else 0.0,
            1.0 if rl_str in ("reference", "reference_content") else 0.0,
            1.0 if rl_str in ("image", "chart", "figure", "table") else 0.0,
            1.0 if rl_str in ("header", "footer", "number", "footnote", "aside_text") else 0.0,
            x0, y0, x1, y1, w, h, w * h, w / max(0.001, h),
            h / max(0.001, page_med_h[pg]),
            w / max(0.001, page_med_w[pg]),
            abs((x0 + x1) * 0.5 - 0.5),
            pg / max(1.0, float(max_page)),
            1.0 if pg == 1 else 0.0,
            1.0 if pg >= max(2, max_page - 1) else 0.0,
            pos_in_page,
            1.0 if b.get("_in_visual_container") else 0.0,
            gap_above, gap_below, float(prev_rl), float(next_rl), prev_len, next_len,
            fs_ratio, is_bold, is_italic,
            math.log1p(n_chars),
            math.log1p(n_words),
            1.0 if text.endswith((".", "!", "?")) else 0.0,
            (upper / max(1, alpha)) if alpha > 0 else 0.0,
        ]
        meta_rows.append(
            {
                "key": key,
                "page": pg,
                "max_page": max_page,
                "block_id": b.get("block_id"),
                "raw_label": rl_str,
                "seed_role": str(b.get("seed_role") or ""),
                "v3_role": str(b.get("role") or ""),
                "v3_source": str(b.get("role_source") or ""),
                "v3_conf": b.get("role_confidence"),
                "text": text,
                "lex": [
                    digits / max(1, n_chars),
                    1.0 if RE_FIG_CAP.match(text) else 0.0,
                    1.0 if RE_TBL_CAP.match(text) else 0.0,
                    1.0 if RE_NUM_HEAD.match(text) else 0.0,
                    1.0 if RE_ROMAN_HEAD.match(text) else 0.0,
                    1.0 if RE_STD_HEAD.match(text) else 0.0,
                    float(min(4, len(RE_BIB.findall(text)))),
                    1.0 if RE_BIO.search(text) else 0.0,
                    1.0 if RE_CJK.search(text) else 0.0,
                ],
            }
        )

    lex_mat = np.array([m["lex"] for m in meta_rows], dtype=np.float32)
    return np.hstack([feats, lex_mat]), texts, meta_rows


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build Phase E1 journal-disjoint split and run E2 offline benchmark."
    )
    add_common_data_args(parser, include_db=True)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Path to write/read `phase_e1_split.json` (default: <data-dir>/phase_e1_split.json).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output benchmark JSON path (default: <output-dir>/phase_e2_benchmark.json).",
    )
    parser.add_argument("--seed", type=int, default=20261201, help="Random seed for split.")
    parser.add_argument(
        "--reuse-split",
        action="store_true",
        help="Load existing `--split-file` instead of rebuilding it.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    split_path = args.split_file or (args.data_dir / "phase_e1_split.json")
    out_json = args.out_json or (args.output_dir / "phase_e2_benchmark.json")

    import lightgbm as lgb
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import f1_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    t0 = time.perf_counter()
    if args.reuse_split and split_path.is_file():
        split = json.loads(split_path.read_text(encoding="utf-8"))
    else:
        split = build_phase_e1_split(ocr_root, args.db_path, split_path, seed=args.seed)

    print(
        f"=== Phase E1 Split ({split['total_papers']} papers: train={split['train_count']} / "
        f"{split['train_journals']} journals, eval={split['eval_count']} / {split['eval_journals']} journals, "
        f"journal_overlap={split['journal_overlap']}) ==="
    )
    print("  train strata:", split["train_strata"])
    print("  eval  strata:", split["eval_strata"])

    def _load_split(papers_list: list[dict[str, Any]]):
        Xs, texts_all, metas_all, ys = [], [], [], []
        unk_X, unk_texts, unk_metas = [], [], []
        for p in papers_list:
            X, txts, ms = extract_paper_features(p["key"], ocr_root)
            for idx, m in enumerate(ms):
                m["stratum"] = p["stratum"]
                m["health"] = p["health"]
                if m["v3_role"] == "unknown_structural":
                    unk_X.append(X[idx])
                    unk_texts.append(txts[idx])
                    unk_metas.append(m)
                    continue
                cls = ROLE_TO_CLASS.get(m["v3_role"], "other")
                Xs.append(X[idx])
                texts_all.append(txts[idx])
                metas_all.append(m)
                ys.append(CLASS_TO_ID[cls])
        return (
            np.asarray(Xs, dtype=np.float32),
            texts_all,
            metas_all,
            np.asarray(ys, dtype=np.int64),
            np.asarray(unk_X, dtype=np.float32) if unk_X else np.zeros((0, 46), dtype=np.float32),
            unk_texts,
            unk_metas,
        )

    X_tr, txt_tr, _meta_tr, y_tr, _, _, _ = _load_split(split["train"])
    X_ev, txt_ev, meta_ev, y_ev, X_unk_ev, txt_unk_ev, meta_unk_ev = _load_split(split["eval"])
    print(
        f"\nLoaded blocks: train={len(y_tr):,} | eval={len(y_ev):,} (unseen journals) "
        f"| eval unknown_structural={len(meta_unk_ev):,}"
    )

    results: dict[str, Any] = {}

    y_raw = np.array([raw_label_to_class_baseline(m["raw_label"]) for m in meta_ev])
    results["raw_provider_baseline"] = {
        "macro_f1": round(float(f1_score(y_ev, y_raw, average="macro")), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1_score(y_ev, y_raw, average=None))},
        "weight_kb": 0.0,
        "ms_per_paper": 0.0,
    }

    scaler = StandardScaler()
    X_tr_s = scaler.fit_transform(X_tr)
    X_ev_s = scaler.transform(X_ev)
    lr = LogisticRegression(max_iter=400, class_weight="balanced")
    lr.fit(X_tr_s, y_tr)
    t_i = time.perf_counter()
    p_lr = lr.predict(X_ev_s)
    ms_lr = (time.perf_counter() - t_i) * 1000.0 / max(1, split["eval_count"])
    results["logistic_structured"] = {
        "macro_f1": round(float(f1_score(y_ev, p_lr, average="macro")), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1_score(y_ev, p_lr, average=None))},
        "weight_kb": round(len(pickle.dumps((scaler, lr))) / 1024.0, 1),
        "ms_per_paper": round(ms_lr, 2),
    }

    gbm = lgb.LGBMClassifier(
        n_estimators=160,
        max_depth=7,
        num_leaves=31,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.85,
        class_weight="balanced",
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    gbm.fit(X_tr, y_tr)
    t_i = time.perf_counter()
    prob_gbm = gbm.predict_proba(X_ev)
    p_gbm = prob_gbm.argmax(axis=1)
    ms_gbm = (time.perf_counter() - t_i) * 1000.0 / max(1, split["eval_count"])
    results["lightgbm_structured"] = {
        "macro_f1": round(float(f1_score(y_ev, p_gbm, average="macro")), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1_score(y_ev, p_gbm, average=None))},
        "weight_kb": round(len(pickle.dumps(gbm)) / 1024.0, 1),
        "ms_per_paper": round(ms_gbm, 2),
    }

    mlp = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=60, early_stopping=True, random_state=42)
    mlp.fit(X_tr_s, y_tr)
    t_i = time.perf_counter()
    p_mlp = mlp.predict(X_ev_s)
    ms_mlp = (time.perf_counter() - t_i) * 1000.0 / max(1, split["eval_count"])
    results["mlp_structured"] = {
        "macro_f1": round(float(f1_score(y_ev, p_mlp, average="macro")), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1_score(y_ev, p_mlp, average=None))},
        "weight_kb": round(len(pickle.dumps((scaler, mlp))) / 1024.0, 1),
        "ms_per_paper": round(ms_mlp, 2),
    }

    tfidf = TfidfVectorizer(max_features=4000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    svd = TruncatedSVD(n_components=32, random_state=42)
    T_tr = svd.fit_transform(tfidf.fit_transform(txt_tr)).astype(np.float32)
    T_ev = svd.transform(tfidf.transform(txt_ev)).astype(np.float32)
    X_tr_lex = np.hstack([X_tr, T_tr])
    gbm_lex = lgb.LGBMClassifier(
        n_estimators=180,
        max_depth=7,
        num_leaves=31,
        learning_rate=0.07,
        subsample=0.85,
        colsample_bytree=0.8,
        class_weight="balanced",
        random_state=42,
        n_jobs=4,
        verbose=-1,
    )
    gbm_lex.fit(X_tr_lex, y_tr)
    t_i = time.perf_counter()
    T_ev_bench = svd.transform(tfidf.transform(txt_ev)).astype(np.float32)
    prob_lex = gbm_lex.predict_proba(np.hstack([X_ev, T_ev_bench]))
    p_lex = prob_lex.argmax(axis=1)
    ms_lex = (time.perf_counter() - t_i) * 1000.0 / max(1, split["eval_count"])
    results["lightgbm_plus_lexical_svd32"] = {
        "macro_f1": round(float(f1_score(y_ev, p_lex, average="macro")), 4),
        "per_class_f1": {c: round(float(v), 4) for c, v in zip(CLASSES, f1_score(y_ev, p_lex, average=None))},
        "weight_kb": round(len(pickle.dumps((tfidf, svd, gbm_lex))) / 1024.0, 1),
        "ms_per_paper": round(ms_lex, 2),
    }

    high_conf_flips: list[dict[str, Any]] = []
    control_total = 0
    control_high_conf_flips = 0
    for i, m in enumerate(meta_ev):
        pred_id = int(p_lex[i])
        conf = float(prob_lex[i, pred_id])
        true_id = int(y_ev[i])
        if m["stratum"] == "clean_control":
            control_total += 1
            if pred_id != true_id and conf >= 0.85:
                control_high_conf_flips += 1
        if (
            pred_id != true_id
            and conf >= 0.85
            and CLASSES[pred_id] in ("body", "heading", "figure_caption", "table_caption")
        ):
            high_conf_flips.append(
                {
                    "key": m["key"],
                    "stratum": m["stratum"],
                    "page": m["page"],
                    "max_page": m["max_page"],
                    "raw_label": m["raw_label"],
                    "v3_role": m["v3_role"],
                    "model_pred": CLASSES[pred_id],
                    "model_conf": round(conf, 3),
                    "text": m["text"][:130],
                }
            )
    high_conf_flips.sort(key=lambda x: -x["model_conf"])

    unk_rescues: Counter[str] = Counter()
    unk_samples: list[dict[str, Any]] = []
    if len(X_unk_ev) > 0:
        T_unk = svd.transform(tfidf.transform(txt_unk_ev)).astype(np.float32)
        prob_unk = gbm_lex.predict_proba(np.hstack([X_unk_ev, T_unk]))
        for i, m in enumerate(meta_unk_ev):
            pid = int(prob_unk[i].argmax())
            conf = float(prob_unk[i, pid])
            if conf >= 0.75:
                unk_rescues[CLASSES[pid]] += 1
                if CLASSES[pid] in ("heading", "body", "figure_caption") and len(unk_samples) < 12:
                    unk_samples.append(
                        {
                            "key": m["key"],
                            "page": m["page"],
                            "seed_role": m["seed_role"],
                            "raw_label": m["raw_label"],
                            "pred": CLASSES[pid],
                            "conf": round(conf, 3),
                            "text": m["text"][:120],
                        }
                    )

    summary = {
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "split": {
            k: split[k]
            for k in (
                "total_papers",
                "train_count",
                "eval_count",
                "train_journals",
                "eval_journals",
                "journal_overlap",
                "train_strata",
                "eval_strata",
            )
        },
        "models": results,
        "control_high_conf_flip_rate_pct": round(100.0 * control_high_conf_flips / max(1, control_total), 2),
        "control_high_conf_flips": control_high_conf_flips,
        "control_total_blocks": control_total,
        "eval_unknown_structural_total": len(meta_unk_ev),
        "eval_unknown_structural_rescues_ge75": dict(unk_rescues),
        "unk_rescue_samples": unk_samples,
        "top_high_conf_disagreements": high_conf_flips[:18],
    }
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n=== Phase E2 Offline Benchmark Results (Unseen-Journal Eval Papers) ===")
    print(
        f"{'Model':30s} | {'Macro-F1':>8s} | {'Body':>6s} | {'Head':>6s} | {'FigC':>6s} | "
        f"{'TblC':>6s} | {'Ref':>6s} | {'Size':>8s} | {'ms/paper':>8s}"
    )
    print("-" * 108)
    for name, r in results.items():
        pc = r["per_class_f1"]
        print(
            f"{name:30s} | {r['macro_f1']:8.4f} | {pc['body']:6.4f} | {pc['heading']:6.4f} | "
            f"{pc['figure_caption']:6.4f} | {pc['table_caption']:6.4f} | {pc['reference']:6.4f} | "
            f"{r['weight_kb']:6.1f}KB | {r['ms_per_paper']:7.2f}ms"
        )


if __name__ == "__main__":
    main()
