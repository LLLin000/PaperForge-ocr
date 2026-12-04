"""Phase E2 Pareto + Neural Encoder Benchmark (Read-Only, Strictly Journal-Disjoint).

Compares lightweight tabular/MLP tiers against a dense sentence-transformer hybrid
on the same 80-paper journal-disjoint split (`phase_e1_split.json`).
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
_TRAIN_DIR = Path(__file__).resolve().parent
for _p in (str(_ML_DIR), str(_TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import phase_e1_e2_benchmark as base  # noqa: E402
from common import add_common_data_args, require_dir  # noqa: E402

CLASSES = base.CLASSES


def get_rss_mb() -> float:
    try:
        import psutil

        return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)
    except Exception:
        return -1.0


def load_split(papers_list: list[dict[str, Any]], ocr_root: Path):
    import numpy as np

    Xs, texts_all, metas_all, ys = [], [], [], []
    for p in papers_list:
        X, txts, ms = base.extract_paper_features(p["key"], ocr_root)
        for idx, m in enumerate(ms):
            m["stratum"] = p["stratum"]
            m["health"] = p["health"]
            if m["v3_role"] == "unknown_structural":
                continue
            cls = base.ROLE_TO_CLASS.get(m["v3_role"], "other")
            Xs.append(X[idx])
            texts_all.append(txts[idx])
            metas_all.append(m)
            ys.append(base.CLASS_TO_ID[cls])
    return (
        np.asarray(Xs, dtype=np.float32),
        np.asarray(ys, dtype=np.int64),
        texts_all,
        metas_all,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run Phase E2 Pareto & neural hybrid benchmark on `phase_e1_split.json`."
    )
    add_common_data_args(parser)
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Input Phase E1 split JSON (default: <data-dir>/phase_e1_split.json).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output Pareto benchmark JSON (default: <output-dir>/phase_e2_pareto_neural.json).",
    )
    parser.add_argument(
        "--bge-model",
        default="BAAI/bge-small-en-v1.5",
        help="SentenceTransformer model name or local path for Group D benchmark.",
    )
    parser.add_argument(
        "--skip-bge",
        action="store_true",
        help="Skip Group D neural SentenceTransformer benchmark.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    split_json = args.split_file or (args.data_dir / "phase_e1_split.json")
    out_json = args.out_json or (args.output_dir / "phase_e2_pareto_neural.json")
    if not split_json.is_file():
        raise FileNotFoundError(f"Split file not found: {split_json}")

    import lightgbm as lgb
    import numpy as np
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import f1_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    def eval_predictions(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
        macro = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
        per_cls = f1_score(y_true, y_pred, labels=list(range(len(CLASSES))), average=None, zero_division=0)
        return {
            "macro_f1": round(macro, 4),
            "per_class_f1": {CLASSES[i]: round(float(per_cls[i]), 4) for i in range(len(CLASSES))},
        }

    split = json.loads(split_json.read_text(encoding="utf-8"))
    eval_strata = {p["key"]: p["stratum"] for p in split["eval"]}

    X_tr_l, y_tr_l, txt_tr_l, _meta_tr_l = load_split(split["train"], ocr_root)
    X_ev_l, y_ev_l, txt_ev_l, meta_ev_l = load_split(split["eval"], ocr_root)

    control_indices = [i for i, m in enumerate(meta_ev_l) if eval_strata.get(m["key"]) == "clean_control"]
    n_eval_papers = max(1, len(split["eval"]))

    scaler = StandardScaler().fit(X_tr_l)
    X_tr_s = scaler.transform(X_tr_l)
    X_ev_s = scaler.transform(X_ev_l)

    results: dict[str, dict[str, Any]] = {}

    def control_flip_stats(probs: np.ndarray) -> dict[str, Any]:
        preds = np.argmax(probs, axis=1)
        confs = np.max(probs, axis=1)
        flips = sum(1 for i in control_indices if preds[i] != y_ev_l[i] and confs[i] >= 0.85)
        return {
            "control_flips_ge85": flips,
            "control_total": len(control_indices),
            "control_flip_pct": round(100.0 * flips / max(1, len(control_indices)), 2),
        }

    tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    svd = TruncatedSVD(n_components=32, random_state=42)
    L_tr = svd.fit_transform(tfidf.fit_transform(txt_tr_l))
    t_lex_ev0 = time.perf_counter()
    L_ev = svd.transform(tfidf.transform(txt_ev_l))
    lex_ev_ms_per_paper = (time.perf_counter() - t_lex_ev0) * 1000 / n_eval_papers

    lex_scaler = StandardScaler().fit(L_tr)
    X_tr_lex_s = np.hstack([X_tr_s, lex_scaler.transform(L_tr)])
    X_ev_lex_s = np.hstack([X_ev_s, lex_scaler.transform(L_ev)])
    X_tr_lex = np.hstack([X_tr_l, L_tr])
    X_ev_lex = np.hstack([X_ev_l, L_ev])

    lex_kb = len(
        pickle.dumps((tfidf.vocabulary_, tfidf.idf_.astype(np.float32), svd.components_.astype(np.float32)))
    ) / 1024.0

    mlp_lex = MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=60, early_stopping=True, random_state=42)
    mlp_lex.fit(X_tr_lex_s, y_tr_l)
    t0 = time.perf_counter()
    probs_mlp_lex = mlp_lex.predict_proba(X_ev_lex_s)
    ms_mlp_lex = (time.perf_counter() - t0) * 1000 / n_eval_papers + lex_ev_ms_per_paper
    mlp_weights_kb = sum(w.astype(np.float32).nbytes for w in mlp_lex.coefs_ + mlp_lex.intercepts_) / 1024.0
    results["mlp_plus_lexical_svd32"] = {
        **eval_predictions(y_ev_l, np.argmax(probs_mlp_lex, axis=1)),
        **control_flip_stats(probs_mlp_lex),
        "weight_kb": round(mlp_weights_kb + lex_kb, 1),
        "model_only_kb": round(mlp_weights_kb, 1),
        "lexical_kb": round(lex_kb, 1),
        "ms_per_paper": round(ms_mlp_lex, 2),
        "rss_delta_mb": 0.0,
    }
    print(f"mlp_plus_lexical_svd32: F1={results['mlp_plus_lexical_svd32']['macro_f1']}")

    lgb_compact = lgb.LGBMClassifier(
        n_estimators=60,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.1,
        subsample_for_bin=50000,
        random_state=42,
        verbosity=-1,
        n_jobs=1,
    )
    lgb_compact.fit(X_tr_lex, y_tr_l)
    t0 = time.perf_counter()
    probs_lgb_c = lgb_compact.predict_proba(X_ev_lex)
    ms_lgb_c = (time.perf_counter() - t0) * 1000 / n_eval_papers + lex_ev_ms_per_paper
    lgb_c_kb = len(lgb_compact.booster_.model_to_string().encode("utf-8")) / 1024.0
    results["lgbm_compact_lexical_svd32"] = {
        **eval_predictions(y_ev_l, np.argmax(probs_lgb_c, axis=1)),
        **control_flip_stats(probs_lgb_c),
        "weight_kb": round(lgb_c_kb + lex_kb, 1),
        "model_only_kb": round(lgb_c_kb, 1),
        "lexical_kb": round(lex_kb, 1),
        "ms_per_paper": round(ms_lgb_c, 2),
        "rss_delta_mb": 0.0,
    }
    print(f"lgbm_compact_lexical_svd32: F1={results['lgbm_compact_lexical_svd32']['macro_f1']}")

    lgb_c_str = lgb.LGBMClassifier(
        n_estimators=60,
        max_depth=5,
        num_leaves=15,
        learning_rate=0.1,
        random_state=42,
        verbosity=-1,
        n_jobs=1,
    )
    lgb_c_str.fit(X_tr_l, y_tr_l)
    t0 = time.perf_counter()
    probs_lgb_cs = lgb_c_str.predict_proba(X_ev_l)
    ms_lgb_cs = (time.perf_counter() - t0) * 1000 / n_eval_papers
    lgb_cs_kb = len(lgb_c_str.booster_.model_to_string().encode("utf-8")) / 1024.0
    results["lgbm_compact_structured"] = {
        **eval_predictions(y_ev_l, np.argmax(probs_lgb_cs, axis=1)),
        **control_flip_stats(probs_lgb_cs),
        "weight_kb": round(lgb_cs_kb, 1),
        "ms_per_paper": round(ms_lgb_cs, 2),
        "rss_delta_mb": 0.0,
    }
    print(f"lgbm_compact_structured: F1={results['lgbm_compact_structured']['macro_f1']}")

    if not args.skip_bge:
        import torch
        from sentence_transformers import SentenceTransformer

        rss_before = get_rss_mb()
        t_load0 = time.perf_counter()
        st_cpu = SentenceTransformer(args.bge_model, device="cpu", local_files_only=True)
        load_s = time.perf_counter() - t_load0
        rss_after = get_rss_mb()
        rss_delta = round(rss_after - rss_before, 1) if rss_before > 0 else -1.0

        hf_slug = "models--" + args.bge_model.replace("/", "--")
        hf_dir = Path.home() / ".cache" / "huggingface" / "hub" / hf_slug
        model_disk_kb = (
            sum(
                p.stat().st_size
                for p in hf_dir.rglob("*")
                if p.is_file() and p.suffix in (".safetensors", ".bin", ".onnx")
            )
            / 1024.0
            if hf_dir.is_dir()
            else 0.0
        )

        tr_snips = [t[:160] for t in txt_tr_l]
        ev_snips = [t[:160] for t in txt_ev_l]

        sample_3_keys = {p["key"] for p in split["eval"][:3]}
        cpu_sample_snips = [t for t, m in zip(ev_snips, meta_ev_l, strict=True) if m["key"] in sample_3_keys]
        t_cpu0 = time.perf_counter()
        _ = st_cpu.encode(cpu_sample_snips, batch_size=64, normalize_embeddings=True, show_progress_bar=False)
        cpu_ms_per_paper = (time.perf_counter() - t_cpu0) * 1000.0 / max(1, len(sample_3_keys))

        enc_device = "cuda" if torch.cuda.is_available() else "cpu"
        st_model = st_cpu.to(enc_device) if enc_device == "cuda" else st_cpu
        E_tr = st_model.encode(tr_snips, batch_size=256, normalize_embeddings=True, show_progress_bar=False)
        E_ev = st_model.encode(ev_snips, batch_size=256, normalize_embeddings=True, show_progress_bar=False)

        mlp_bge = MLPClassifier(hidden_layer_sizes=(128, 64), max_iter=50, early_stopping=True, random_state=42)
        mlp_bge.fit(np.hstack([X_tr_s, E_tr]), y_tr_l)
        t_h0 = time.perf_counter()
        probs_bge_mlp = mlp_bge.predict_proba(np.hstack([X_ev_s, E_ev]))
        head_ms = (time.perf_counter() - t_h0) * 1000 / n_eval_papers

        results["bge_small_33m_hybrid_mlp_cpu"] = {
            **eval_predictions(y_ev_l, np.argmax(probs_bge_mlp, axis=1)),
            **control_flip_stats(probs_bge_mlp),
            "weight_kb": round(model_disk_kb, 1),
            "weight_int8_est_mb": round(model_disk_kb / 1024.0 / 4.0, 1),
            "ms_per_paper": round(cpu_ms_per_paper + head_ms, 2),
            "cold_load_s": round(load_s, 2),
            "rss_delta_mb": rss_delta,
        }

        bge_svd = TruncatedSVD(n_components=32, random_state=42).fit(E_tr)
        lgb_bge = lgb.LGBMClassifier(
            n_estimators=100,
            max_depth=6,
            num_leaves=23,
            learning_rate=0.08,
            random_state=42,
            verbosity=-1,
            n_jobs=1,
        )
        lgb_bge.fit(np.hstack([X_tr_l, bge_svd.transform(E_tr)]), y_tr_l)
        t_h1 = time.perf_counter()
        probs_bge_lgb = lgb_bge.predict_proba(np.hstack([X_ev_l, bge_svd.transform(E_ev)]))
        head_ms_lgb = (time.perf_counter() - t_h1) * 1000 / n_eval_papers
        results["bge_small_33m_hybrid_lgbm_cpu"] = {
            **eval_predictions(y_ev_l, np.argmax(probs_bge_lgb, axis=1)),
            **control_flip_stats(probs_bge_lgb),
            "weight_kb": round(model_disk_kb, 1),
            "ms_per_paper": round(cpu_ms_per_paper + head_ms_lgb, 2),
            "cold_load_s": round(load_s, 2),
            "rss_delta_mb": rss_delta,
        }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {out_json}")


if __name__ == "__main__":
    main()
