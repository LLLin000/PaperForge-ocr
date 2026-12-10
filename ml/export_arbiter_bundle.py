"""Train, validate (strictly unseen-journal), and export the PaperForge OCR Arbiter bundle.

Exports into `--models-dir` (default: `src/paperforge_ocr/arbiter/models/`):
  1. `mobilenetv3_small_s16.onnx`  (fp32 ONNX stride-16 visual backbone)
  2. `ocr_arbiter_heads.npz`       (compressed float32 pure-NumPy heads + PCA/SVD projections)
  3. `manifest.json`               (SHA-256 digests, schema version, unseen-journal metrics)

Zero train/serve skew: visual features during training are extracted via the exact same
ONNX Runtime + pure-NumPy bilinear RoIAlign(2x2) pipeline executed at production inference time.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import lightgbm as lgb
    import numpy as np
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

_ML_DIR = Path(__file__).resolve().parent
_TRAIN_DIR = _ML_DIR / "training"
for _p in (str(_ML_DIR), str(_TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    ensure_repo_on_syspath,
    extract_page_vector_layout_pdfium,
    render_page_rgb,
    require_dir,
    resolve_pdf_path,
)


def numpy_roi_align_mean(
    feat_chw: np.ndarray,
    boxes_norm: list[tuple[float, float, float, float]],
) -> np.ndarray:
    """Pure-NumPy bilinear RoIAlign (2x2 spatial grid averaged -> (N, C)) matching torchvision aligned=True."""
    import numpy as np

    c, fh, fw = feat_chw.shape
    n = len(boxes_norm)
    if n == 0:
        return np.zeros((0, c), dtype=np.float32)

    out = np.zeros((n, c), dtype=np.float32)
    rel = (0.25, 0.75)
    for idx, (x0n, y0n, x1n, y1n) in enumerate(boxes_norm):
        x0 = x0n * fw
        y0 = y0n * fh
        x1 = max(x0 + 0.5, x1n * fw)
        y1 = max(y0 + 0.5, y1n * fh)
        acc = np.zeros(c, dtype=np.float32)
        for ry in rel:
            sy = y0 + ry * (y1 - y0) - 0.5
            sy = max(0.0, min(fh - 1.0001, sy))
            iy0 = int(sy)
            iy1 = min(fh - 1, iy0 + 1)
            wy1 = sy - iy0
            wy0 = 1.0 - wy1
            for rx in rel:
                sx = x0 + rx * (x1 - x0) - 0.5
                sx = max(0.0, min(fw - 1.0001, sx))
                ix0 = int(sx)
                ix1 = min(fw - 1, ix0 + 1)
                wx1 = sx - ix0
                wx0 = 1.0 - wx1
                val = (
                    feat_chw[:, iy0, ix0] * (wy0 * wx0)
                    + feat_chw[:, iy0, ix1] * (wy0 * wx1)
                    + feat_chw[:, iy1, ix0] * (wy1 * wx0)
                    + feat_chw[:, iy1, ix1] * (wy1 * wx1)
                )
                acc += val
        out[idx] = acc * 0.25
    return out


def pack_mlp_arrays(
    prefix: str,
    scaler: StandardScaler,
    mlp: MLPClassifier,
    store: dict[str, np.ndarray],
) -> None:
    import numpy as np

    store[f"{prefix}__mean"] = scaler.mean_.astype(np.float32)
    store[f"{prefix}__scale"] = scaler.scale_.astype(np.float32)
    for i, (w, b) in enumerate(zip(mlp.coefs_, mlp.intercepts_, strict=True)):
        store[f"{prefix}__w{i}"] = w.astype(np.float32)
        store[f"{prefix}__b{i}"] = b.astype(np.float32)
    store[f"{prefix}__n_layers"] = np.array([len(mlp.coefs_)], dtype=np.int32)


def numpy_mlp_predict_proba(prefix: str, store: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy inference for exported StandardScaler + ReLU MLPClassifier."""
    import numpy as np

    scale = np.where(store[f"{prefix}__scale"] == 0, 1.0, store[f"{prefix}__scale"])
    h = (X.astype(np.float32) - store[f"{prefix}__mean"]) / scale
    n_layers = int(store[f"{prefix}__n_layers"][0])
    for i in range(n_layers):
        h = h @ store[f"{prefix}__w{i}"] + store[f"{prefix}__b{i}"]
        if i < n_layers - 1:
            h = np.maximum(0.0, h)
    if h.shape[1] == 1:
        p1 = 1.0 / (1.0 + np.exp(-np.clip(h[:, 0], -30.0, 30.0)))
        return np.stack([1.0 - p1, p1], axis=1)
    h = h - np.max(h, axis=1, keepdims=True)
    ex = np.exp(np.clip(h, -30.0, 30.0))
    return ex / np.sum(ex, axis=1, keepdims=True)


def pack_lgbm_arrays(prefix: str, clf: lgb.LGBMClassifier, store: dict[str, np.ndarray]) -> None:
    """Serialize a binary LightGBM ensemble into compact flat NumPy arrays."""
    import numpy as np

    dump = clf.booster_.dump_model()
    trees = dump["tree_info"]
    n_trees = len(trees)
    feat_list: list[int] = []
    thr_list: list[float] = []
    left_list: list[int] = []
    right_list: list[int] = []
    val_list: list[float] = []
    roots = np.zeros(n_trees, dtype=np.int32)

    def _emit(node: dict[str, Any]) -> int:
        idx = len(feat_list)
        if "leaf_value" in node:
            feat_list.append(-1)
            thr_list.append(0.0)
            left_list.append(-1)
            right_list.append(-1)
            val_list.append(float(node["leaf_value"]))
            return idx
        feat_list.append(int(node["split_feature"]))
        thr_list.append(float(node["threshold"]))
        left_list.append(-1)
        right_list.append(-1)
        val_list.append(0.0)
        lc = _emit(node["left_child"])
        rc = _emit(node["right_child"])
        left_list[idx] = lc
        right_list[idx] = rc
        return idx

    for t_idx, t in enumerate(trees):
        roots[t_idx] = _emit(t["tree_structure"])

    store[f"{prefix}__roots"] = roots
    store[f"{prefix}__feat"] = np.array(feat_list, dtype=np.int16)
    store[f"{prefix}__thr"] = np.array(thr_list, dtype=np.float64)
    store[f"{prefix}__left"] = np.array(left_list, dtype=np.int32)
    store[f"{prefix}__right"] = np.array(right_list, dtype=np.int32)
    store[f"{prefix}__val"] = np.array(val_list, dtype=np.float64)


def numpy_lgbm_predict_proba(prefix: str, store: dict[str, np.ndarray], X: np.ndarray) -> np.ndarray:
    """Vectorized pure-NumPy binary GBDT inference (zero lightgbm runtime dependency)."""
    import numpy as np

    roots = store[f"{prefix}__roots"]
    feat = store[f"{prefix}__feat"]
    thr = store[f"{prefix}__thr"]
    left = store[f"{prefix}__left"]
    right = store[f"{prefix}__right"]
    val = store[f"{prefix}__val"]

    n = X.shape[0]
    if n == 0:
        return np.zeros((0,), dtype=np.float32)
    X64 = np.asarray(X, dtype=np.float64)
    raw = np.zeros(n, dtype=np.float64)
    row_idx = np.arange(n)
    for root in roots:
        cur = np.full(n, int(root), dtype=np.int32)
        while True:
            f = feat[cur]
            active = f >= 0
            if not np.any(active):
                break
            a_rows = row_idx[active]
            a_nodes = cur[active]
            go_left = X64[a_rows, f[active]] <= thr[a_nodes]
            cur[active] = np.where(go_left, left[a_nodes], right[a_nodes])
        raw += val[cur]
    return (1.0 / (1.0 + np.exp(-np.clip(raw, -30.0, 30.0)))).astype(np.float32)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_feature_extractors():
    """Import Seam 1-4 feature extractors directly from `paperforge_ocr`."""
    ensure_repo_on_syspath()
    from paperforge_ocr.arbiter.hybrid import (
        extract_asset_geom_features,
        extract_pair_geom_features,
        extract_same_figure_context_features,
        extract_seam1_block_features,
        extract_table_asset_geom_features,
    )
    from paperforge_ocr.evidence.blueprint import (
        _infer_page_dims as infer_page_dims,
    )
    from paperforge_ocr.evidence.blueprint import (
        build_document_blueprint,
    )
    from paperforge_ocr.evidence.blueprint import (
        norm_box as bp_norm_box,
    )

    return (
        extract_asset_geom_features,
        extract_pair_geom_features,
        extract_same_figure_context_features,
        extract_seam1_block_features,
        extract_table_asset_geom_features,
        build_document_blueprint,
        infer_page_dims,
        bp_norm_box,
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train, validate (unseen-journal), and export the PaperForge OCR Arbiter bundle."
    )
    add_common_data_args(
        parser,
        include_pdf_root=True,
        include_db=True,
        include_models=True,
    )
    parser.add_argument(
        "--split-file",
        type=Path,
        default=None,
        help="Input Phase E1 split JSON (default: <data-dir>/phase_e1_split.json).",
    )
    parser.add_argument(
        "--labels-jsonl",
        type=Path,
        default=None,
        help="Input SoM teacher labels JSONL (default: <data-dir>/som_teacher_labels.jsonl).",
    )
    parser.add_argument(
        "--bundle-version",
        default="2026.12.05-v2-depolluted",
        help="Bundle version string written into `manifest.json`.",
    )
    parser.add_argument(
        "--keep-onnx",
        action="store_true",
        help="Reuse existing `mobilenetv3_small_s16.onnx` in `--models-dir` without re-exporting.",
    )
    parser.add_argument(
        "--preserve-npz",
        type=Path,
        default=None,
        help="Optional baseline `ocr_arbiter_heads.npz` from which `--preserve-heads` arrays are kept verbatim.",
    )
    parser.add_argument(
        "--preserve-heads",
        default="",
        help="Comma-separated pair heads to preserve from `--preserve-npz` (e.g. `inner_text`).",
    )
    parser.add_argument(
        "--with-table-caption-match",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Train optional table_caption_match head when >=10 train positives exist (journal-disjoint).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    models_dir = args.models_dir
    split_path = args.split_file or (args.data_dir / "phase_e1_split.json")
    labels_jsonl = args.labels_jsonl or (args.data_dir / "som_teacher_labels.jsonl")
    if not split_path.is_file():
        raise FileNotFoundError(f"Split file not found: {split_path}")
    if not labels_jsonl.is_file():
        raise FileNotFoundError(f"Teacher labels file not found: {labels_jsonl}")

    import lightgbm as lgb
    import numpy as np
    import onnxruntime as ort
    import phase_e1_e2_benchmark as e1
    import torch
    import torchvision.models as tv_models
    import train_eval_hybrid_neuro_symbolic as hy
    import train_eval_student_ab as te
    from sklearn.decomposition import PCA, TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics import f1_score, precision_score, recall_score
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler

    (
        extract_asset_geom_features,
        extract_pair_geom_features,
        extract_same_figure_context_features,
        extract_seam1_block_features,
        extract_table_asset_geom_features,
        build_document_blueprint,
        infer_page_dims,
        bp_norm_box,
    ) = _load_feature_extractors()

    models_dir.mkdir(parents=True, exist_ok=True)
    store: dict[str, np.ndarray] = {}
    metrics: dict[str, Any] = {}

    onnx_path = models_dir / "mobilenetv3_small_s16.onnx"
    if args.keep_onnx and onnx_path.is_file():
        onnx_kb = onnx_path.stat().st_size / 1024.0
        print(f"[1/3] Reusing existing ONNX backbone -> {onnx_path.name} ({onnx_kb:.1f} KB)")
    else:
        trunc = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT).features[:10].eval()
        dummy = torch.randn(1, 3, 512, 384)
        torch.onnx.export(
            trunc,
            dummy,
            str(onnx_path),
            opset_version=17,
            input_names=["image"],
            output_names=["feat"],
            dynamo=False,
        )
        onnx_kb = onnx_path.stat().st_size / 1024.0
        print(f"[1/3] Exported ONNX backbone -> {onnx_path.name} ({onnx_kb:.1f} KB)")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    mean_rgb = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
    std_rgb = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

    def run_onnx_page(img_rgb: np.ndarray) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        x = img_rgb.transpose(2, 0, 1)[None, :, :, :].astype(np.float32) / 255.0
        x = (x - mean_rgb) / std_rgb
        feat = sess.run(None, {"image": x})[0][0]
        return feat, (time.perf_counter() - t0) * 1000.0

    split_e1 = json.loads(split_path.read_text(encoding="utf-8"))

    def load_role_split(papers_list: list[dict[str, Any]]):
        Xs, txts_all, ys = [], [], []
        for p in papers_list:
            bp_file = ocr_root / p["key"] / "structure" / "blocks.structured.jsonl"
            if not bp_file.is_file():
                continue
            rows = [json.loads(ln) for ln in bp_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
            doc_bp = build_document_blueprint(rows)
            keep_idx = [idx for idx, b in enumerate(rows) if b.get("role") != "unknown_structural"]
            if not keep_idx:
                continue
            X_p, txts_p, _ = extract_seam1_block_features(rows, doc_bp, keep_idx)
            for local_k, orig_i in enumerate(keep_idx):
                Xs.append(X_p[local_k])
                txts_all.append(txts_p[local_k])
                ys.append(e1.CLASS_TO_ID[e1.ROLE_TO_CLASS.get(str(rows[orig_i].get("role") or ""), "other")])
        return np.asarray(Xs, dtype=np.float32), np.asarray(ys, dtype=np.int64), txts_all

    X_r_tr, y_r_tr, txt_r_tr = load_role_split(split_e1["train"])
    X_r_ev, y_r_ev, txt_r_ev = load_role_split(split_e1["eval"])

    tfidf = TfidfVectorizer(max_features=2000, ngram_range=(1, 2), sublinear_tf=True, min_df=3)
    svd = TruncatedSVD(n_components=32, random_state=42)
    L_r_tr = svd.fit_transform(tfidf.fit_transform(txt_r_tr)).astype(np.float32)
    L_r_ev = svd.transform(tfidf.transform(txt_r_ev)).astype(np.float32)

    X_role_tr = np.hstack([X_r_tr, L_r_tr])
    X_role_ev = np.hstack([X_r_ev, L_r_ev])
    sc_role = StandardScaler().fit(X_role_tr)
    mlp_role = MLPClassifier(
        hidden_layer_sizes=(64, 32), alpha=0.05, max_iter=120, early_stopping=True, random_state=42
    )
    mlp_role.fit(sc_role.transform(X_role_tr), y_r_tr)
    pack_mlp_arrays("seam1_role", sc_role, mlp_role, store)

    store["seam1_struct_dim"] = np.array([X_r_tr.shape[1]], dtype=np.int32)
    vocab_items = sorted(tfidf.vocabulary_.items(), key=lambda kv: kv[1])
    store["seam1_vocab_terms"] = np.array([k for k, _ in vocab_items], dtype=str)
    store["seam1_idf"] = tfidf.idf_.astype(np.float32)
    store["seam1_svd_components"] = svd.components_.astype(np.float32)

    p_role_np = numpy_mlp_predict_proba("seam1_role", store, X_role_ev)
    p_role_sk = mlp_role.predict_proba(sc_role.transform(X_role_ev))
    max_diff_r = float(np.max(np.abs(p_role_np - p_role_sk)))
    assert max_diff_r < 1e-4, f"Role MLP numpy parity drift: {max_diff_r}"
    role_f1 = float(f1_score(y_r_ev, np.argmax(p_role_np, axis=1), average="macro"))
    metrics["seam1_block_role"] = {
        "struct_dim": int(X_r_tr.shape[1]),
        "svd_dim": int(L_r_tr.shape[1]),
        "total_dim": int(X_role_tr.shape[1]),
        "eval_macro_f1": round(role_f1, 4),
        "numpy_parity_max_diff": round(max_diff_r, 6),
        "classes": list(e1.CLASSES),
    }
    print(
        f"[2/3] Seam 1 Block Role Arbiter ({X_r_tr.shape[1]}+{L_r_tr.shape[1]}={X_role_tr.shape[1]} dims) "
        f"-> Macro-F1={role_f1:.4f} (parity diff={max_diff_r:.2e})"
    )

    records = [json.loads(line) for line in labels_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    pdf_map = build_pdf_map(args.db_path)

    tasks = ("same_figure", "inner_text", "caption_match")
    data: dict[str, dict[str, list[Any]]] = {
        t: {k: [] for k in ("split", "Xg", "Xc", "y", "v3", "meta")} for t in tasks
    }
    _splits_seen = {str(r.get("split")) for r in records}
    assert _splits_seen <= {"train", "eval"}, f"Unexpected (non train/eval) splits in teacher labels: {_splits_seen}"
    _tr_j = {str(r.get("journal")) for r in records if r.get("split") == "train"}
    _ev_j = {str(r.get("journal")) for r in records if r.get("split") == "eval"}
    assert not (_tr_j & _ev_j), f"Journal leakage train/eval overlap: {_tr_j & _ev_j}"
    assert int(split_e1.get("journal_overlap", -1)) == 0, "phase_e1_split journal_overlap != 0"
    table_data: dict[str, list[Any]] = {k: [] for k in ("split", "Xg", "Xc", "y", "v3", "meta")}
    asset_cls_data: dict[str, list[Any]] = {"split": [], "Xg": [], "Xv": [], "y": []}
    paper_pages_cache: dict[str, int] = {}
    paper_bp_cache: dict[str, Any] = {}
    ort_times: list[float] = []

    for rec in records:
        key, pg, split_name = rec["key"], int(rec["page"]), rec["split"]
        pdf_p = resolve_pdf_path(key, ocr_root, pdf_root=args.pdf_root, vault_dir=args.vault_dir, db_map=pdf_map)
        if not pdf_p:
            continue
        blocks = [
            json.loads(line)
            for line in (ocr_root / key / "structure" / "blocks.structured.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if key not in paper_bp_cache:
            paper_bp_cache[key] = build_document_blueprint(blocks)
        doc_bp = paper_bp_cache[key]
        pblocks = [
            b
            for b in blocks
            if int(b.get("page") or 0) == pg
            and b.get("role") not in ("noise", "frontmatter_noise", "reference_item")
            and b.get("block_id") is not None
        ]
        if len(pblocks) < 2:
            continue

        asset_owner, inner_owner, cap_owner, _ = hy.get_v3_exact_maps(ocr_root, key, pg, pblocks)
        t_figs = (rec.get("teacher") or {}).get("figures") or []
        t_asset_fig, t_inner_fig, t_cap_fig = {}, {}, {}
        for f_idx, f in enumerate(t_figs):
            for aid in f.get("asset_ids") or []:
                t_asset_fig[str(aid)] = f_idx
            for iid in f.get("inner_text_ids") or []:
                t_inner_fig[str(iid)] = f_idx
            for cid in f.get("caption_ids") or []:
                t_cap_fig[str(cid)] = f_idx
        t_tables = (rec.get("teacher") or {}).get("tables") or []
        t_asset_table, t_cap_table = {}, {}
        for t_idx, tt in enumerate(t_tables):
            for aid in tt.get("asset_ids") or []:
                t_asset_table[str(aid)] = t_idx
            for cid in tt.get("caption_ids") or []:
                t_cap_table[str(cid)] = t_idx

        img_rgb = render_page_rgb(pdf_p, pg, target_w=384, target_h=512)
        feat_chw, ms_ort = run_onnx_page(img_rgb)
        if split_name == "eval":
            ort_times.append(ms_ort)

        boxes_n = [te.norm_box(b) for b in pblocks]
        cnn_vecs = numpy_roi_align_mean(feat_chw, boxes_n)
        asset_indices = [idx for idx, b in enumerate(pblocks) if te.is_raw_asset(b)]
        table_asset_indices = [
            idx
            for idx, b in enumerate(pblocks)
            if str(b.get("role") or "") == "table_html" or str(b.get("raw_label") or "").lower() == "table"
        ]
        if not asset_indices and not table_asset_indices:
            continue

        if key not in paper_pages_cache:
            mp_f = ocr_root / key / "meta.json"
            paper_pages_cache[key] = (
                int(json.loads(mp_f.read_text(encoding="utf-8")).get("page_count") or pg)
                if mp_f.is_file()
                else pg
            )
        tot_pgs = max(pg, paper_pages_cache[key])
        for a_idx in asset_indices:
            ab = pblocks[a_idx]
            aid = str(ab.get("block_id"))
            asset_cls_data["split"].append(split_name)
            asset_cls_data["Xg"].append(extract_asset_geom_features(ab, pblocks, tot_pgs))
            asset_cls_data["Xv"].append(cnn_vecs[a_idx])
            asset_cls_data["y"].append(1 if aid in t_asset_fig else 0)

        pair_specs = []
        for i, bi in enumerate(pblocks):
            si = str(bi.get("block_id"))
            for j in asset_indices:
                sj = str(pblocks[j].get("block_id"))
                if te.is_raw_asset(bi):
                    if i < j:
                        pair_specs.append(
                            (
                                "same_figure",
                                i,
                                j,
                                1 if (si in t_asset_fig and sj in t_asset_fig and t_asset_fig[si] == t_asset_fig[sj]) else 0,
                                1 if (si in asset_owner and sj in asset_owner and asset_owner[si] == asset_owner[sj]) else 0,
                            )
                        )
                else:
                    pair_specs.append(
                        (
                            "inner_text",
                            i,
                            j,
                            1 if (si in t_inner_fig and sj in t_asset_fig and t_inner_fig[si] == t_asset_fig[sj]) else 0,
                            1 if (si in inner_owner and sj in asset_owner and inner_owner[si] == asset_owner[sj]) else 0,
                        )
                    )
                    pair_specs.append(
                        (
                            "caption_match",
                            i,
                            j,
                            1 if (si in t_cap_fig and sj in t_asset_fig and t_cap_fig[si] == t_asset_fig[sj]) else 0,
                            1 if (si in cap_owner and sj in asset_owner and cap_owner[si] == asset_owner[sj]) else 0,
                        )
                    )
                    if si in t_cap_table:
                        pair_specs.append(
                            (
                                "table_caption_match",
                                i,
                                j,
                                1 if (sj in t_asset_table and t_cap_table[si] == t_asset_table[sj]) else 0,
                                0,
                            )
                        )
                    elif si in t_cap_fig and sj in t_asset_table:
                        pair_specs.append(("table_caption_match", i, j, 0, 0))
            # table_html/table assets are not raw figure assets, so they
            # never enter asset_indices above; emit each table-head pair
            # once per (block, table_asset) here, outside the figure loop.
            for tj in table_asset_indices:
                if te.is_raw_asset(bi) or tj == i or tj in asset_indices:
                    continue
                sj = str(pblocks[tj].get("block_id"))
                pair_specs.append(
                    (
                        "table_caption_match",
                        i,
                        tj,
                        1
                        if (
                            si in t_cap_table
                            and sj in t_asset_table
                            and t_cap_table[si] == t_asset_table[sj]
                        )
                        else 0,
                        0,
                    )
                )

        _pair_keys = [(tname, key, pg, i, j) for tname, i, j, _, _ in pair_specs]
        assert len(_pair_keys) == len(set(_pair_keys)), "duplicate pair_specs entries"

        uniq_pairs = sorted({(i, j) for _, i, j, _, _ in pair_specs})
        if not uniq_pairs:
            continue
        union_boxes = [
            (
                min(boxes_n[i][0], boxes_n[j][0]),
                min(boxes_n[i][1], boxes_n[j][1]),
                max(boxes_n[i][2], boxes_n[j][2]),
                max(boxes_n[i][3], boxes_n[j][3]),
            )
            for i, j in uniq_pairs
        ]
        union_vecs = numpy_roi_align_mean(feat_chw, union_boxes)
        union_map = {p: union_vecs[idx] for idx, p in enumerate(uniq_pairs)}
        asset_blocks_list = [pblocks[k] for k in asset_indices]
        geom_cache = {
            (i, j): extract_pair_geom_features(pblocks[i], pblocks[j], pblocks, asset_blocks_list, blueprint=doc_bp)
            for i, j in uniq_pairs
        }
        ctx_cache = {
            (i, j): extract_same_figure_context_features(pblocks[i], pblocks[j], pblocks, asset_blocks_list)
            for tname, i, j, _, _ in pair_specs
            if tname == "same_figure"
        }

        for tname, i, j, y_val, v3_val in pair_specs:
            vi, vj, vu = cnn_vecs[i], cnn_vecs[j], union_map[(i, j)]
            cos_ij = float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-6))
            l2_ij = float(np.linalg.norm(vi - vj))
            d = table_data if tname == "table_caption_match" else data[tname]
            d["split"].append(split_name)
            xg_vec = geom_cache[(i, j)]
            if tname == "same_figure":
                xg_vec = np.concatenate([xg_vec, ctx_cache[(i, j)]]).astype(np.float32)
            d["Xg"].append(xg_vec)
            d["Xc"].append(np.concatenate([[cos_ij, l2_ij], vi, vu]).astype(np.float32))
            d["y"].append(y_val)
            d["v3"].append(v3_val)
            d["meta"].append({"key": key, "page": pg, "n_figs": len(t_figs)})

    metrics["onnx_cpu_median_ms_per_page"] = round(float(np.median(ort_times)), 1) if ort_times else 0.0
    metrics["onnx_cpu_p95_ms_per_page"] = round(float(np.percentile(ort_times, 95)), 1) if ort_times else 0.0
    print(
        f"[3/3] ONNX + Pure-NumPy RoIAlign: median={metrics['onnx_cpu_median_ms_per_page']}ms/page "
        f"(p95={metrics['onnx_cpu_p95_ms_per_page']}ms)"
    )

    # Optional table head: reuse journal-disjoint train/eval splits above; only when train positives suffice.
    if getattr(args, "with_table_caption_match", True) and table_data["y"]:
        _ts = np.array(table_data["split"])
        _ty = np.array(table_data["y"], dtype=np.int64)
        _tr_pos = int(_ty[_ts == "train"].sum()) if (_ts == "train").any() else 0
        _tr_neg = int((_ty[_ts == "train"] == 0).sum()) if (_ts == "train").any() else 0
        _ev_m = _ts == "eval"
        if _tr_pos >= 10 and _tr_neg >= 10 and int(_ev_m.sum()) >= 2 and int(_ty[_ev_m].sum()) >= 1:
            tasks = (*tasks, "table_caption_match")
            data["table_caption_match"] = table_data

    preserve_heads = {h.strip() for h in str(args.preserve_heads or "").split(",") if h.strip()}
    preserve_store: dict[str, np.ndarray] = {}
    if preserve_heads:
        if args.preserve_npz is None or not args.preserve_npz.is_file():
            raise FileNotFoundError(f"--preserve-npz file not found: {args.preserve_npz}")
        with np.load(str(args.preserve_npz), allow_pickle=False) as arc:
            preserve_store = {k: arc[k] for k in arc.files}

    for tname in tasks:
        d = data[tname]
        splits = np.array(d["split"])
        tr_m, ev_m = splits == "train", splits == "eval"
        y_tr, y_ev = np.array(d["y"], dtype=np.int64)[tr_m], np.array(d["y"], dtype=np.int64)[ev_m]
        v3_ev = np.array(d["v3"], dtype=np.int64)[ev_m]
        meta_ev = [m for m, ok in zip(d["meta"], ev_m, strict=True) if ok]
        Xg_tr, Xg_ev = np.vstack(d["Xg"])[tr_m], np.vstack(d["Xg"])[ev_m]
        Xc_tr_raw, Xc_ev_raw = np.vstack(d["Xc"])[tr_m], np.vstack(d["Xc"])[ev_m]

        if tname in preserve_heads:
            copied = 0
            for k, arr in preserve_store.items():
                if k.startswith(f"{tname}__") or k.startswith(f"{tname}_geom__") or k.startswith(f"{tname}_vis__"):
                    store[k] = arr
                    copied += 1
            if copied == 0:
                raise KeyError(f"No keys found for preserved head `{tname}` in {args.preserve_npz}")
            if int(store[f"{tname}__geom_dim"][0]) != Xg_ev.shape[1]:
                raise ValueError(
                    f"Preserved `{tname}` geom_dim={int(store[f'{tname}__geom_dim'][0])} != {Xg_ev.shape[1]}"
                )
            pca_proj_ev = (Xc_ev_raw[:, 2:] - store[f"{tname}__pca_mean"]) @ store[f"{tname}__pca_components"].T
            Xc_ev = np.hstack([Xc_ev_raw[:, :2], pca_proj_ev]).astype(np.float32)
            X_v_ev = np.hstack([Xg_ev, Xc_ev])
            p_g = numpy_lgbm_predict_proba(f"{tname}_geom", store, Xg_ev)
            p_v = numpy_lgbm_predict_proba(f"{tname}_vis", store, X_v_ev)
            diff_g = 0.0
            diff_v = 0.0
        else:
            pca = PCA(n_components=20, random_state=42).fit(Xc_tr_raw[:, 2:])
            store[f"{tname}__pca_mean"] = pca.mean_.astype(np.float32)
            store[f"{tname}__pca_components"] = pca.components_.astype(np.float32)

            Xc_tr = np.hstack([Xc_tr_raw[:, :2], pca.transform(Xc_tr_raw[:, 2:])]).astype(np.float32)
            Xc_ev = np.hstack([Xc_ev_raw[:, :2], pca.transform(Xc_ev_raw[:, 2:])]).astype(np.float32)

            # ponytail: caption heads are heavily negative-skewed (every non-caption
            # text x asset pair is a negative); balanced weights lift recall at
            # fixed 50-dim feature contract. Other pair heads keep v6 recipe.
            _pair_kw: dict[str, Any] = (
                {"class_weight": "balanced"} if tname in ("caption_match", "table_caption_match") else {}
            )
            store[f"{tname}__geom_dim"] = np.array([Xg_tr.shape[1]], dtype=np.int32)
            gbdt_g = lgb.LGBMClassifier(
                n_estimators=150,
                max_depth=5,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=12,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                verbosity=-1,
                n_jobs=1,
                **_pair_kw,
            ).fit(Xg_tr, y_tr)
            pack_lgbm_arrays(f"{tname}_geom", gbdt_g, store)
            p_g = numpy_lgbm_predict_proba(f"{tname}_geom", store, Xg_ev)
            diff_g = float(np.max(np.abs(p_g - gbdt_g.predict_proba(Xg_ev)[:, 1])))
            assert diff_g < 1e-4, f"{tname}_geom numpy parity drift: {diff_g}"

            X_v_tr = np.hstack([Xg_tr, Xc_tr])
            X_v_ev = np.hstack([Xg_ev, Xc_ev])
            gbdt_v = lgb.LGBMClassifier(
                n_estimators=150,
                max_depth=5,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=12,
                subsample=0.85,
                colsample_bytree=0.85,
                random_state=42,
                verbosity=-1,
                n_jobs=1,
                **_pair_kw,
            ).fit(X_v_tr, y_tr)
            pack_lgbm_arrays(f"{tname}_vis", gbdt_v, store)
            p_v = numpy_lgbm_predict_proba(f"{tname}_vis", store, X_v_ev)
            diff_v = float(np.max(np.abs(p_v - gbdt_v.predict_proba(X_v_ev)[:, 1])))
            assert diff_v < 1e-4, f"{tname}_vis numpy parity drift: {diff_v}"

        v3_f1 = float(f1_score(y_ev, v3_ev, zero_division=0))
        g_f1 = float(f1_score(y_ev, (p_g >= 0.5).astype(int), zero_division=0))
        v_f1 = float(f1_score(y_ev, (p_v >= 0.5).astype(int), zero_division=0))
        lf_pred = ((0.40 * v3_ev + 0.60 * p_v) >= 0.50).astype(int)
        lf_f1 = float(f1_score(y_ev, lf_pred, zero_division=0))

        t_metric: dict[str, Any] = {
            "geom_dim": int(Xg_ev.shape[1]),
            "vis_dim": int(X_v_ev.shape[1]),
            "v3_f1": round(v3_f1, 4),
            "geom_gbdt_f1": round(g_f1, 4),
            "vis_gbdt_f1": round(v_f1, 4),
            "vis_gbdt_prec": round(float(precision_score(y_ev, (p_v >= 0.5).astype(int), zero_division=0)), 4),
            "vis_gbdt_rec": round(float(recall_score(y_ev, (p_v >= 0.5).astype(int), zero_division=0)), 4),
            "late_fusion_04_06_f1": round(lf_f1, 4),
            "numpy_parity_max_diff": round(max(diff_g, diff_v), 6),
        }
        if tname in preserve_heads:
            t_metric["preserved_from_base"] = True
        if tname == "caption_match":
            mf = np.array([m["n_figs"] >= 2 for m in meta_ev])
            t_metric["multifig_v3_f1"] = round(float(f1_score(y_ev[mf], v3_ev[mf], zero_division=0)), 4)
            t_metric["multifig_late_fusion_f1"] = round(float(f1_score(y_ev[mf], lf_pred[mf], zero_division=0)), 4)
        metrics[tname] = t_metric
        if tname == "table_caption_match":
            store[f"{tname}__geom_init"] = np.array([0.0], dtype=np.float32)
            store[f"{tname}__vis_init"] = np.array([0.0], dtype=np.float32)
            t_metric["n_train_pos"] = _tr_pos
            t_metric["n_eval_pos"] = int(y_ev.sum())

    a_splits = np.array(asset_cls_data["split"])
    a_tr, a_ev = a_splits == "train", a_splits == "eval"
    ay_tr, ay_ev = np.array(asset_cls_data["y"], dtype=np.int64)[a_tr], np.array(asset_cls_data["y"], dtype=np.int64)[a_ev]
    aXg_tr, aXg_ev = np.vstack(asset_cls_data["Xg"])[a_tr], np.vstack(asset_cls_data["Xg"])[a_ev]
    aXv_tr_raw, aXv_ev_raw = np.vstack(asset_cls_data["Xv"])[a_tr], np.vstack(asset_cls_data["Xv"])[a_ev]

    a_pca = PCA(n_components=16, random_state=42).fit(aXv_tr_raw)
    store["asset_real_fig__pca_mean"] = a_pca.mean_.astype(np.float32)
    store["asset_real_fig__pca_components"] = a_pca.components_.astype(np.float32)
    aXv_tr = np.hstack([aXg_tr, a_pca.transform(aXv_tr_raw).astype(np.float32)])
    aXv_ev = np.hstack([aXg_ev, a_pca.transform(aXv_ev_raw).astype(np.float32)])

    store["asset_real_fig__geom_dim"] = np.array([aXg_tr.shape[1]], dtype=np.int32)
    gbdt_ag = lgb.LGBMClassifier(
        n_estimators=90, max_depth=4, num_leaves=11, learning_rate=0.05,
        min_child_samples=10, class_weight="balanced", random_state=42, verbosity=-1, n_jobs=1,
    ).fit(aXg_tr, ay_tr)
    pack_lgbm_arrays("asset_real_fig_geom", gbdt_ag, store)
    p_ag = numpy_lgbm_predict_proba("asset_real_fig_geom", store, aXg_ev)
    diff_ag = float(np.max(np.abs(p_ag - gbdt_ag.predict_proba(aXg_ev)[:, 1])))
    assert diff_ag < 1e-4, f"asset_real_fig_geom numpy parity drift: {diff_ag}"

    gbdt_av = lgb.LGBMClassifier(
        n_estimators=90, max_depth=4, num_leaves=11, learning_rate=0.05,
        min_child_samples=10, class_weight="balanced", random_state=42, verbosity=-1, n_jobs=1,
    ).fit(aXv_tr, ay_tr)
    pack_lgbm_arrays("asset_real_fig_vis", gbdt_av, store)
    p_av = numpy_lgbm_predict_proba("asset_real_fig_vis", store, aXv_ev)
    diff_av = float(np.max(np.abs(p_av - gbdt_av.predict_proba(aXv_ev)[:, 1])))
    assert diff_av < 1e-4, f"asset_real_fig_vis numpy parity drift: {diff_av}"

    metrics["asset_real_fig"] = {
        "geom_dim": int(aXg_tr.shape[1]),
        "vis_dim": int(aXv_tr.shape[1]),
        "geom_f1": round(float(f1_score(ay_ev, (p_ag >= 0.5).astype(int), zero_division=0)), 4),
        "vis_f1": round(float(f1_score(ay_ev, (p_av >= 0.5).astype(int), zero_division=0)), 4),
        "neg_chrome_recall_at_025": round(float(recall_score(1 - ay_ev, (p_av < 0.25).astype(int), zero_division=0)), 4),
        "neg_chrome_prec_at_025": round(float(precision_score(1 - ay_ev, (p_av < 0.25).astype(int), zero_division=0)), 4),
        "numpy_parity_max_diff": round(max(diff_ag, diff_av), 6),
    }

    tbl_data: dict[str, list[Any]] = {"split": [], "Xg": [], "Xv": [], "y": []}
    for sp_name in ("train", "eval"):
        for pinfo in split_e1[sp_name]:
            key = pinfo["key"]
            pdf_p = resolve_pdf_path(key, ocr_root, pdf_root=args.pdf_root, vault_dir=args.vault_dir, db_map=pdf_map)
            sb_p = ocr_root / key / "structure" / "blocks.structured.jsonl"
            if not pdf_p or not sb_p.is_file():
                continue
            rows = [json.loads(ln) for ln in sb_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            by_pg: dict[int, list[dict[str, Any]]] = {}
            for b in rows:
                by_pg.setdefault(int(b.get("page") or 0), []).append(b)
            cand_pgs = [
                pg
                for pg, blks in sorted(by_pg.items())
                if pg > 0
                and any(
                    b.get("role") in ("table_html", "figure_asset")
                    or str(b.get("raw_label") or "").lower() in ("table", "image", "figure", "chart")
                    for b in blks
                )
            ][:10]
            for pg in cand_pgs:
                pblks = by_pg[pg]
                items = []
                for b in pblks:
                    rl = str(b.get("raw_label") or "").lower()
                    role = str(b.get("role") or "")
                    if role == "table_html" or rl == "table":
                        items.append((b, 1))
                    elif role == "figure_asset" and rl in ("image", "figure", "chart"):
                        items.append((b, 0))
                if not items:
                    continue
                try:
                    img_rgb = render_page_rgb(pdf_p, pg, target_w=384, target_h=512)
                    vl = extract_page_vector_layout_pdfium(pdf_p, pg)
                except Exception:
                    continue
                feat_chw, _ = run_onnx_page(img_rgb)
                fpw, fph = infer_page_dims(pblks)
                boxes = [bp_norm_box(b, fpw, fph) for b, _ in items]
                vecs = numpy_roi_align_mean(feat_chw, boxes)
                for idx_i, (blk, lbl) in enumerate(items):
                    tbl_data["split"].append(sp_name)
                    tbl_data["Xg"].append(extract_table_asset_geom_features(blk, pblks, vl))
                    tbl_data["Xv"].append(vecs[idx_i])
                    tbl_data["y"].append(lbl)

    t_splits = np.array(tbl_data["split"])
    t_tr, t_ev = t_splits == "train", t_splits == "eval"
    ty_tr, ty_ev = np.array(tbl_data["y"], dtype=np.int64)[t_tr], np.array(tbl_data["y"], dtype=np.int64)[t_ev]
    tXg_tr, tXg_ev = np.vstack(tbl_data["Xg"])[t_tr], np.vstack(tbl_data["Xg"])[t_ev]
    tXv_tr_raw, tXv_ev_raw = np.vstack(tbl_data["Xv"])[t_tr], np.vstack(tbl_data["Xv"])[t_ev]

    t_pca = PCA(n_components=16, random_state=42).fit(tXv_tr_raw)
    store["asset_is_table__pca_mean"] = t_pca.mean_.astype(np.float32)
    store["asset_is_table__pca_components"] = t_pca.components_.astype(np.float32)
    tXv_tr = np.hstack([tXg_tr, t_pca.transform(tXv_tr_raw).astype(np.float32)])
    tXv_ev = np.hstack([tXg_ev, t_pca.transform(tXv_ev_raw).astype(np.float32)])

    gbdt_tg = lgb.LGBMClassifier(
        n_estimators=80, max_depth=4, num_leaves=11, learning_rate=0.05,
        min_child_samples=10, class_weight="balanced", random_state=42, verbosity=-1, n_jobs=1,
    ).fit(tXg_tr, ty_tr)
    pack_lgbm_arrays("asset_is_table_geom", gbdt_tg, store)
    p_tg = numpy_lgbm_predict_proba("asset_is_table_geom", store, tXg_ev)
    diff_tg = float(np.max(np.abs(p_tg - gbdt_tg.predict_proba(tXg_ev)[:, 1])))
    assert diff_tg < 1e-4, f"asset_is_table_geom numpy parity drift: {diff_tg}"

    gbdt_tv = lgb.LGBMClassifier(
        n_estimators=80, max_depth=4, num_leaves=11, learning_rate=0.05,
        min_child_samples=10, class_weight="balanced", random_state=42, verbosity=-1, n_jobs=1,
    ).fit(tXv_tr, ty_tr)
    pack_lgbm_arrays("asset_is_table_vis", gbdt_tv, store)
    p_tv = numpy_lgbm_predict_proba("asset_is_table_vis", store, tXv_ev)
    diff_tv = float(np.max(np.abs(p_tv - gbdt_tv.predict_proba(tXv_ev)[:, 1])))
    assert diff_tv < 1e-4, f"asset_is_table_vis numpy parity drift: {diff_tv}"

    metrics["asset_is_table"] = {
        "geom_dim": int(tXg_tr.shape[1]),
        "vis_dim": int(tXv_tr.shape[1]),
        "n_train": int(len(ty_tr)),
        "n_eval": int(len(ty_ev)),
        "geom_f1": round(float(f1_score(ty_ev, (p_tg >= 0.5).astype(int), zero_division=0)), 4),
        "vis_f1": round(float(f1_score(ty_ev, (p_tv >= 0.5).astype(int), zero_division=0)), 4),
        "vis_prec_at_072": round(float(precision_score(ty_ev, (p_tv >= 0.72).astype(int), zero_division=0)), 4),
        "vis_rec_at_072": round(float(recall_score(ty_ev, (p_tv >= 0.72).astype(int), zero_division=0)), 4),
        "numpy_parity_max_diff": round(max(diff_tg, diff_tv), 6),
    }

    npz_path = models_dir / "ocr_arbiter_heads.npz"
    np.savez_compressed(str(npz_path), **store)
    npz_kb = npz_path.stat().st_size / 1024.0
    total_kb = onnx_kb + npz_kb

    manifest = {
        "schema_version": 1,
        "bundle_version": args.bundle_version,
        "files": {
            "mobilenetv3_small_s16.onnx": {
                "size_bytes": onnx_path.stat().st_size,
                "sha256": sha256_file(onnx_path),
            },
            "ocr_arbiter_heads.npz": {
                "size_bytes": npz_path.stat().st_size,
                "sha256": sha256_file(npz_path),
            },
        },
        "total_size_kb": round(total_kb, 1),
        "feature_dims": {
            "seam1_role_struct": int(X_r_tr.shape[1]),
            "seam1_role_svd": int(L_r_tr.shape[1]),
            "seam1_role_total": int(X_role_tr.shape[1]),
            "pair_geom": int(store["caption_match__geom_dim"][0]),
            "pair_vis_total": int(metrics["caption_match"]["vis_dim"]),
            "same_figure_geom": int(store["same_figure__geom_dim"][0]),
            "same_figure_vis_total": int(metrics["same_figure"]["vis_dim"]),
            "asset_real_fig_geom": int(aXg_tr.shape[1]),
            "asset_real_fig_vis_total": int(aXv_tr.shape[1]),
            "asset_is_table_geom": int(tXg_tr.shape[1]),
            "asset_is_table_vis_total": int(tXv_tr.shape[1]),
            **(
                {
                    "table_caption_match_geom": int(store["table_caption_match__geom_dim"][0]),
                    "table_caption_match_vis_total": int(metrics["table_caption_match"]["vis_dim"]),
                }
                if "table_caption_match" in metrics
                else {}
            ),
        },
        "training_corpus": {
            "role_train_papers": int(split_e1.get("train_count", 0)),
            "role_eval_unseen_journals": int(split_e1.get("eval_journals", 0)),
            "layout_train_pages": int(sum(1 for r in records if r["split"] == "train")),
            "layout_train_journals": len({r["journal"] for r in records if r["split"] == "train"}),
            "layout_eval_pages": int(sum(1 for r in records if r["split"] == "eval")),
            "layout_eval_unseen_journals": len({r["journal"] for r in records if r["split"] == "eval"}),
            "journal_overlap": 0,
        },
        "unseen_journal_metrics": metrics,
    }
    manifest_path = models_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nExported complete bundle -> {models_dir}")
    print(f"  mobilenetv3_small_s16.onnx : {onnx_kb:7.1f} KB")
    print(f"  ocr_arbiter_heads.npz      : {npz_kb:7.1f} KB")
    print(f"  TOTAL BUNDLE SIZE          : {total_kb:7.1f} KB ({total_kb/1024:.2f} MB)")


if __name__ == "__main__":
    main()
