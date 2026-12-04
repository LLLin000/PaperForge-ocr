"""Offline Seam 1 (`seam1_role`) de-polluted feature ablation and retrain benchmark.

Compares on the stratified journal-disjoint split (`phase_e1_split.json`):
1. Raw provider label floor (`raw_label_to_class_baseline`).
2. Shipped `2026.12.01-v1` `seam1_role` NumPy MLP on clean `paperforge_ocr`
   `DocumentBlueprint` + 52-dim `extract_seam1_block_features` (baseline vs
   column-44 `_RE_BIO` zeroed at inference).
3. Freshly retrained `seam1_role` MLP (`TfidfVectorizer` + `TruncatedSVD(32)` +
   `StandardScaler` + `MLPClassifier(64, 32)`) using:
   - Baseline 52-dim structural features (with `_RE_BIO` at col 44)
   - De-polluted 52-dim shape-compatible features (`_RE_BIO` zeroed)
   - De-polluted 51-dim features (`_RE_BIO` column dropped)

Writes ONLY aggregate metrics and sanitized metadata (never private paper IDs,
titles, journal names, or personal paths) to `--out-json`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))
_TRAINING_DIR = Path(__file__).resolve().parent
if str(_TRAINING_DIR) not in sys.path:
    sys.path.insert(0, str(_TRAINING_DIR))

from common import (  # noqa: E402
    DEFAULT_MODELS_DIR,
    DEFAULT_OUTPUT_DIR,
    add_common_data_args,
    require_dir,
)

# 0-based index of the frozen `_RE_BIO` bit inside `extract_seam1_block_features`.
RE_BIO_FEATURE_INDEX = 44


def _load_split_features(
    papers: list[dict[str, Any]],
    ocr_root: Path,
    role_to_class: dict[str, str],
    class_to_id: dict[str, int],
    *,
    build_document_blueprint: Any,
    extract_seam1_block_features: Any,
) -> tuple[Any, Any, list[str], list[str], int]:
    import numpy as np

    xs: list[Any] = []
    ys: list[int] = []
    texts: list[str] = []
    raw_labels: list[str] = []
    papers_loaded = 0

    for paper in papers:
        bp_file = ocr_root / str(paper["key"]) / "structure" / "blocks.structured.jsonl"
        if not bp_file.is_file():
            continue
        rows = [
            json.loads(line)
            for line in bp_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        keep_idx = [idx for idx, blk in enumerate(rows) if blk.get("role") != "unknown_structural"]
        if not keep_idx:
            continue
        papers_loaded += 1
        doc_bp = build_document_blueprint(rows)
        x_paper, txts_paper, _ = extract_seam1_block_features(rows, doc_bp, keep_idx)
        for local_k, orig_idx in enumerate(keep_idx):
            blk = rows[orig_idx]
            xs.append(x_paper[local_k])
            texts.append(txts_paper[local_k])
            raw_labels.append(str(blk.get("raw_label") or ""))
            cls_name = role_to_class.get(str(blk.get("role") or ""), "other")
            ys.append(class_to_id[cls_name])

    if not xs:
        raise RuntimeError(f"No blocks loaded from {ocr_root}")
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), texts, raw_labels, papers_loaded


def _score_predictions(
    y_true: Any,
    y_pred: Any,
    classes: list[str],
    *,
    baseline_pred: Any | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    import numpy as np
    from sklearn.metrics import accuracy_score, f1_score

    per_class_vals = f1_score(y_true, y_pred, labels=list(range(len(classes))), average=None, zero_division=0)
    out: dict[str, Any] = {
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "weighted_f1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "per_class_f1": {
            cls: round(float(val), 4) for cls, val in zip(classes, per_class_vals, strict=True)
        },
    }
    if baseline_pred is not None:
        flips = int(np.sum(y_pred != baseline_pred))
        out["flips_vs_shipped"] = flips
        out["agreement_vs_shipped"] = round(float(1.0 - flips / max(1, len(y_true))), 6)
    if extra:
        out.update(extra)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate shipped vs freshly retrained de-polluted Seam 1 block role MLP.",
    )
    add_common_data_args(parser, include_models=True)
    parser.add_argument(
        "--split-json",
        type=Path,
        default=None,
        help="Path to phase_e1_split.json (defaults to <data-dir>/phase_e1_split.json).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output aggregate JSON path (defaults to <output-dir>/ml_retrain_eval.json).",
    )
    args = parser.parse_args()

    import numpy as np
    import phase_e1_e2_benchmark as e1
    from export_arbiter_bundle import numpy_mlp_predict_proba, pack_mlp_arrays
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    from paperforge_ocr.arbiter.hybrid import (
        _RE_BIO,
        _numpy_mlp_predict_proba,
        _tfidf_svd_transform,
        extract_seam1_block_features,
    )
    from paperforge_ocr.evidence.blueprint import ROLE_CLASSES, build_document_blueprint

    ocr_root = require_dir(args.vault_ocr_dir, "vault OCR directory")
    split_path = args.split_json or (args.data_dir / "phase_e1_split.json")
    if not split_path.is_file():
        raise FileNotFoundError(f"Split JSON not found: {split_path}")
    models_dir = args.models_dir or DEFAULT_MODELS_DIR
    npz_path = models_dir / "ocr_arbiter_heads.npz"
    manifest_path = models_dir / "manifest.json"
    if not npz_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError(f"Shipped model bundle not found under {models_dir}")
    out_json = args.out_json or (args.output_dir or DEFAULT_OUTPUT_DIR) / "ml_retrain_eval.json"

    assert list(ROLE_CLASSES) == list(e1.CLASSES), f"Class mismatch: {ROLE_CLASSES} vs {e1.CLASSES}"
    classes = list(e1.CLASSES)

    split = json.loads(split_path.read_text(encoding="utf-8"))
    tr_papers = list(split["train"])
    ev_papers = list(split["eval"])
    tr_journals = {str(p.get("journal_group") or p.get("journal") or "") for p in tr_papers}
    ev_journals = {str(p.get("journal_group") or p.get("journal") or "") for p in ev_papers}

    t_feat0 = time.perf_counter()
    X_tr, y_tr, txt_tr, _raw_tr, n_tr_papers = _load_split_features(
        tr_papers,
        ocr_root,
        e1.ROLE_TO_CLASS,
        e1.CLASS_TO_ID,
        build_document_blueprint=build_document_blueprint,
        extract_seam1_block_features=extract_seam1_block_features,
    )
    X_ev, y_ev, txt_ev, raw_ev, n_ev_papers = _load_split_features(
        ev_papers,
        ocr_root,
        e1.ROLE_TO_CLASS,
        e1.CLASS_TO_ID,
        build_document_blueprint=build_document_blueprint,
        extract_seam1_block_features=extract_seam1_block_features,
    )
    feat_extract_s = time.perf_counter() - t_feat0

    assert X_tr.shape[1] == 52 and X_ev.shape[1] == 52, f"Expected 52-dim features, got {X_tr.shape[1]}"
    bio_check_ev = np.array([1.0 if _RE_BIO.search(t) else 0.0 for t in txt_ev], dtype=np.float32)
    assert np.allclose(X_ev[:, RE_BIO_FEATURE_INDEX], bio_check_ev), (
        f"Feature column {RE_BIO_FEATURE_INDEX} does not match _RE_BIO!"
    )

    bio_pos_tr = int(np.sum(X_tr[:, RE_BIO_FEATURE_INDEX] > 0.5))
    bio_pos_ev = int(np.sum(X_ev[:, RE_BIO_FEATURE_INDEX] > 0.5))

    # 1. Raw provider floor
    y_raw = np.array([e1.raw_label_to_class_baseline(rl) for rl in raw_ev], dtype=np.int64)

    # 2. Shipped 2026.12.01-v1 Seam 1 Role MLP
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as npz_data:
        shipped_store = {k: npz_data[k] for k in npz_data.files}
    vocab_terms = [str(t) for t in shipped_store["seam1_vocab_terms"].tolist()]
    vocab_index = {term: idx for idx, term in enumerate(vocab_terms)}

    t_s0 = time.perf_counter()
    X_lex_shipped = _tfidf_svd_transform(
        txt_ev,
        vocab_index,
        shipped_store["seam1_idf"],
        shipped_store["seam1_svd_components"],
    )
    probs_shipped_base = _numpy_mlp_predict_proba(
        "seam1_role", shipped_store, np.hstack([X_ev, X_lex_shipped])
    )
    shipped_eval_ms = (time.perf_counter() - t_s0) * 1000.0
    pred_shipped_base = np.argmax(probs_shipped_base, axis=1)

    X_ev_zero = X_ev.copy()
    X_ev_zero[:, RE_BIO_FEATURE_INDEX] = 0.0
    probs_shipped_zero = _numpy_mlp_predict_proba(
        "seam1_role", shipped_store, np.hstack([X_ev_zero, X_lex_shipped])
    )
    pred_shipped_zero = np.argmax(probs_shipped_zero, axis=1)
    shipped_zero_max_prob_diff = float(np.max(np.abs(probs_shipped_base - probs_shipped_zero)))

    # 3. Retrain TF-IDF + SVD(32) on train split (matching export_arbiter_bundle.py recipe)
    t_lex0 = time.perf_counter()
    tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    svd = TruncatedSVD(n_components=32, random_state=42)
    L_tr = svd.fit_transform(tfidf.fit_transform(txt_tr)).astype(np.float32)
    L_ev = svd.transform(tfidf.transform(txt_ev)).astype(np.float32)
    lex_fit_s = time.perf_counter() - t_lex0

    def _fit_and_eval(tag: str, X_tr_struct: Any, X_ev_struct: Any) -> dict[str, Any]:
        X_tr_full = np.hstack([X_tr_struct, L_tr]).astype(np.float32)
        X_ev_full = np.hstack([X_ev_struct, L_ev]).astype(np.float32)
        t_tr0 = time.perf_counter()
        scaler = StandardScaler().fit(X_tr_full)
        mlp = MLPClassifier(
            hidden_layer_sizes=(64, 32),
            alpha=0.05,
            max_iter=120,
            early_stopping=True,
            random_state=42,
        )
        mlp.fit(scaler.transform(X_tr_full), y_tr)
        train_s = time.perf_counter() - t_tr0

        retrained_store: dict[str, np.ndarray] = {}
        pack_mlp_arrays(tag, scaler, mlp, retrained_store)

        t_ev0 = time.perf_counter()
        probs_np = numpy_mlp_predict_proba(tag, retrained_store, X_ev_full)
        eval_ms = (time.perf_counter() - t_ev0) * 1000.0
        probs_sk = mlp.predict_proba(scaler.transform(X_ev_full))
        parity_diff = float(np.max(np.abs(probs_np - probs_sk)))
        preds = np.argmax(probs_np, axis=1)
        param_bytes = sum(arr.nbytes for arr in retrained_store.values())
        return _score_predictions(
            y_ev,
            preds,
            classes,
            baseline_pred=pred_shipped_base,
            extra={
                "struct_dim": int(X_tr_struct.shape[1]),
                "total_dim": int(X_tr_full.shape[1]),
                "n_iter": int(mlp.n_iter_),
                "train_seconds": round(train_s, 3),
                "eval_ms_total": round(eval_ms, 2),
                "eval_ms_per_paper": round(eval_ms / max(1, n_ev_papers), 2),
                "numpy_parity_max_diff": round(parity_diff, 7),
                "mlp_weights_kb": round(param_bytes / 1024.0, 2),
            },
        )

    X_tr_zero = X_tr.copy()
    X_tr_zero[:, RE_BIO_FEATURE_INDEX] = 0.0
    X_tr_drop = np.delete(X_tr, RE_BIO_FEATURE_INDEX, axis=1)
    X_ev_drop = np.delete(X_ev, RE_BIO_FEATURE_INDEX, axis=1)

    ev_support = Counter(int(v) for v in y_ev.tolist())
    tr_support = Counter(int(v) for v in y_tr.tolist())

    report: dict[str, Any] = {
        "schema_version": "1.0",
        "experiment": "phase5c_seam1_role_depollution_eval",
        "shipped_bundle_version": str(manifest.get("bundle_version") or "unknown"),
        "shipped_npz_sha256": hashlib.sha256(npz_path.read_bytes()).hexdigest(),
        "re_bio_feature_index": RE_BIO_FEATURE_INDEX,
        "corpus_summary": {
            "train_papers": n_tr_papers,
            "eval_papers": n_ev_papers,
            "train_journals": len(tr_journals),
            "eval_journals": len(ev_journals),
            "journal_overlap": len(tr_journals & ev_journals),
            "train_blocks": int(len(y_tr)),
            "eval_blocks": int(len(y_ev)),
            "re_bio_positive_train_blocks": bio_pos_tr,
            "re_bio_positive_eval_blocks": bio_pos_ev,
            "train_class_support": {cls: int(tr_support.get(i, 0)) for i, cls in enumerate(classes)},
            "eval_class_support": {cls: int(ev_support.get(i, 0)) for i, cls in enumerate(classes)},
            "feature_extraction_seconds": round(feat_extract_s, 3),
            "tfidf_svd_fit_seconds": round(lex_fit_s, 3),
            "tfidf_vocab_size": len(tfidf.vocabulary_),
        },
        "models": {
            "raw_provider_baseline": _score_predictions(
                y_ev,
                y_raw,
                classes,
                baseline_pred=pred_shipped_base,
            ),
            "shipped_2026_12_01_v1_baseline": _score_predictions(
                y_ev,
                pred_shipped_base,
                classes,
                baseline_pred=pred_shipped_base,
                extra={
                    "struct_dim": 52,
                    "total_dim": 84,
                    "eval_ms_total": round(shipped_eval_ms, 2),
                    "eval_ms_per_paper": round(shipped_eval_ms / max(1, n_ev_papers), 2),
                },
            ),
            "shipped_2026_12_01_v1_zeroed_re_bio": _score_predictions(
                y_ev,
                pred_shipped_zero,
                classes,
                baseline_pred=pred_shipped_base,
                extra={
                    "struct_dim": 52,
                    "total_dim": 84,
                    "max_prob_diff_vs_baseline": round(shipped_zero_max_prob_diff, 6),
                },
            ),
            "retrained_baseline_52dim": _fit_and_eval("retrained_baseline", X_tr, X_ev),
            "retrained_depolluted_zeroed_52dim": _fit_and_eval("retrained_zeroed", X_tr_zero, X_ev_zero),
            "retrained_depolluted_dropped_51dim": _fit_and_eval("retrained_dropped", X_tr_drop, X_ev_drop),
        },
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved Seam 1 retrain/ablation report -> {out_json}")
    for name, res in report["models"].items():
        print(
            f"  {name:38s} | Macro-F1={res['macro_f1']:.4f} | Acc={res['accuracy']:.4f} "
            f"| Flips vs shipped={res.get('flips_vs_shipped', 0)}"
        )


if __name__ == "__main__":
    main()
