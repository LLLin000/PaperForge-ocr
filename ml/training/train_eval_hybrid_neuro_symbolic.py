"""Hybrid Neuro-Symbolic OCR Layout Verifier (Rules + MobileNetV3-Small RoI + Global Assignment).

Evaluates 4 systems strictly on unseen-journal eval pages (journal_overlap == 0):
  1. Pure V3 Rules (from disk artifacts)
  2. Pure Student A (2D Geometry + Short-Text, zero pixels)
  3. Pure Student B (MobileNetV3-Small[:10] RoI + 2D Geometry, zero V3 signals)
  4. Hybrid Neuro-Symbolic (V3 symbolic signals + Student B + Global 1-to-1 Hungarian Assignment)
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

_ML_DIR = Path(__file__).resolve().parents[1]
_TRAIN_DIR = Path(__file__).resolve().parent
for _p in (str(_ML_DIR), str(_TRAIN_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import train_eval_student_ab as te  # noqa: E402
from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    render_page_rgb,
    require_dir,
    resolve_pdf_path,
)

RE_BODY_VERB_AFTER_FIG = re.compile(
    r"^\s*(?:fig(?:ure|\.)?|table|tbl\.?)\s*[sS]?\d+[a-zA-Z]?\s+"
    r"(?:shows?|demonstrates?|illustrates?|presents?|summarizes?|depicts?|reveals?|"
    r"compares?|indicates?|displays?|lists?|is\s+shown|was\s+used|can\s+be)\b",
    re.I,
)
RE_FIG_CAPTION_SEP = re.compile(
    r"^\s*(?:supplementary\s+|extended\s+data\s+)?fig(?:ure|\.)?\s*[sS]?\d+(?:[a-zA-Z])?\s*[\.\:\|\-\u2013\u2014]",
    re.I,
)


def get_v3_exact_maps(
    ocr_root: Path,
    paper_key: str,
    page_num: int,
    pblocks: list[dict[str, Any]],
) -> tuple[dict[str, str], dict[str, str], dict[str, str], dict[str, float]]:
    """Exact page-filtered, string-normalized V3 ownership maps + V3 match score."""
    fi_p = ocr_root / paper_key / "structure" / "figure_inventory.json"
    fi = json.loads(fi_p.read_text(encoding="utf-8")) if fi_p.exists() else {}

    asset_owner: dict[str, str] = {}
    inner_owner: dict[str, str] = {}
    cap_owner: dict[str, str] = {}
    fig_conf: dict[str, float] = {}

    for fig in fi.get("matched_figures") or []:
        fid = str(fig.get("figure_id") or "")
        fig_pg = int(fig.get("page") or 0)
        fig_conf[fid] = float(fig.get("confidence") or 0.5)
        for ma in fig.get("matched_assets") or []:
            if int(ma.get("page") or fig_pg) == page_num and ma.get("block_id") is not None:
                asset_owner[str(ma["block_id"])] = fid
        if fig_pg == page_num:
            for aid in fig.get("asset_block_ids") or []:
                asset_owner.setdefault(str(aid), fid)
            if fig.get("legend_block_id") is not None:
                cap_owner[str(fig["legend_block_id"])] = fid
            for lid in fig.get("legend_block_ids") or []:
                cap_owner[str(lid)] = fid
            for tid in fig.get("associated_text_block_ids") or []:
                inner_owner[str(tid)] = fid

    for b in pblocks:
        sbid = str(b.get("block_id"))
        own = b.get("_object_owner_id")
        role = str(b.get("role") or "")
        if own:
            if te.is_raw_asset(b) or role in ("figure_asset", "media_asset"):
                asset_owner.setdefault(sbid, str(own))
            elif role == "figure_caption":
                cap_owner.setdefault(sbid, str(own))
            elif role == "figure_inner_text":
                inner_owner.setdefault(sbid, str(own))

    return asset_owner, inner_owner, cap_owner, fig_conf


def symbolic_rule_features(
    bi: dict[str, Any],
    bj: dict[str, Any],
    asset_owner: dict[str, str],
    inner_owner: dict[str, str],
    cap_owner: dict[str, str],
    fig_conf: dict[str, float],
) -> np.ndarray:
    """Explicit symbolic / text-rule signals emitted by V3 before final commit."""
    import numpy as np

    si, sj = str(bi.get("block_id")), str(bj.get("block_id"))
    txt_i = str(bi.get("text") or "").strip()
    role_i = str(bi.get("role") or "")
    seed_i = str(bi.get("seed_role") or "")

    v3_same_asset = 1.0 if (si in asset_owner and sj in asset_owner and asset_owner[si] == asset_owner[sj]) else 0.0
    v3_inner_claim = 1.0 if (si in inner_owner and sj in asset_owner and inner_owner[si] == asset_owner[sj]) else 0.0
    v3_cap_claim = 1.0 if (si in cap_owner and sj in asset_owner and cap_owner[si] == asset_owner[sj]) else 0.0
    v3_j_matched = 1.0 if sj in asset_owner else 0.0
    v3_i_is_cap = 1.0 if role_i == "figure_caption" else 0.0
    v3_i_is_cap_cand = 1.0 if role_i == "figure_caption_candidate" else 0.0
    v3_i_is_inner = 1.0 if role_i == "figure_inner_text" else 0.0
    v3_i_is_body = 1.0 if role_i == "body_paragraph" else 0.0
    v3_i_seed_cap = 1.0 if "caption" in seed_i else 0.0
    v3_conf_j = fig_conf.get(asset_owner.get(sj, ""), 0.0)

    body_verb_after_fig = 1.0 if RE_BODY_VERB_AFTER_FIG.match(txt_i) else 0.0
    strict_cap_sep = 1.0 if RE_FIG_CAPTION_SEP.match(txt_i) else 0.0
    has_panel_subrefs = float(len(re.findall(r"\([a-hA-H]\)|\b[A-H]\s*[,\.]", txt_i)))
    has_eq_marker = 1.0 if re.search(r"(?:Equation|Eq\.?)\s*\(\d+\)|\bwhere\s+[\w\\$]", txt_i, re.I) else 0.0

    return np.array(
        [
            v3_same_asset, v3_inner_claim, v3_cap_claim, v3_j_matched,
            v3_i_is_cap, v3_i_is_cap_cand, v3_i_is_inner, v3_i_is_body, v3_i_seed_cap, v3_conf_j,
            body_verb_after_fig, strict_cap_sep, min(10.0, has_panel_subrefs), has_eq_marker,
        ],
        dtype=np.float32,
    )


def solve_global_caption_assignment(
    page_metas: list[dict[str, Any]],
    probs: np.ndarray,
    preds_sf_by_page: dict[tuple[str, int], dict[tuple[str, str], float]],
    tau: float = 0.45,
) -> np.ndarray:
    """Global 1-to-1 Hungarian assignment per page over predicted figure clusters."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    out = np.zeros(len(probs), dtype=np.int64)
    by_page: dict[tuple[str, int], list[int]] = defaultdict(list)
    for idx, m in enumerate(page_metas):
        by_page[(m["key"], m["page"])].append(idx)

    for pk_pg, idxs in by_page.items():
        assets = sorted({str(page_metas[i]["id_j"]) for i in idxs})
        parent = {a: a for a in assets}

        def find(x: str, _parent: dict[str, str] = parent) -> str:
            while _parent[x] != x:
                _parent[x] = _parent[_parent[x]]
                x = _parent[x]
            return x

        sf_map = preds_sf_by_page.get(pk_pg, {})
        for (a1, a2), p in sf_map.items():
            if p >= 0.5 and a1 in parent and a2 in parent:
                r1, r2 = find(a1), find(a2)
                if r1 != r2:
                    parent[r2] = r1

        clusters: dict[str, list[str]] = defaultdict(list)
        for a in assets:
            clusters[find(a)].append(a)
        cluster_list = list(clusters.values())

        text_to_idxs: dict[str, list[int]] = defaultdict(list)
        for i in idxs:
            text_to_idxs[str(page_metas[i]["id_i"])].append(i)

        cand_texts = [t for t, tis in text_to_idxs.items() if max(probs[i] for i in tis) >= tau]
        if not cand_texts or not cluster_list:
            continue

        score_mat = np.zeros((len(cand_texts), len(cluster_list)), dtype=np.float64)
        for r_idx, t in enumerate(cand_texts):
            asset_probs = {str(page_metas[i]["id_j"]): float(probs[i]) for i in text_to_idxs[t]}
            for c_idx, c_assets in enumerate(cluster_list):
                vals = [asset_probs.get(a, 0.0) for a in c_assets]
                score_mat[r_idx, c_idx] = float(np.mean(vals)) if vals else 0.0

        row_ind, col_ind = linear_sum_assignment(-score_mat)
        assigned: dict[str, set[str]] = defaultdict(set)
        for r_idx, c_idx in zip(row_ind, col_ind, strict=True):
            if score_mat[r_idx, c_idx] >= tau:
                t = cand_texts[r_idx]
                for a in cluster_list[c_idx]:
                    assigned[t].add(a)
        for r_idx, t in enumerate(cand_texts):
            if t not in assigned:
                best_c = int(np.argmax(score_mat[r_idx]))
                if score_mat[r_idx, best_c] >= 0.78:
                    for a in cluster_list[best_c]:
                        assigned[t].add(a)

        for i in idxs:
            ti = str(page_metas[i]["id_i"])
            aj = str(page_metas[i]["id_j"])
            if aj in assigned.get(ti, ()):
                out[i] = 1
    return out


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Hybrid Neuro-Symbolic layout verifier on SoM teacher labels."
    )
    add_common_data_args(parser, include_pdf_root=True, include_db=True)
    parser.add_argument(
        "--labels-jsonl",
        type=Path,
        default=None,
        help="Input teacher labels JSONL (default: <data-dir>/som_teacher_labels.jsonl).",
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output benchmark JSON (default: <output-dir>/hybrid_neuro_symbolic_300p_benchmark.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    labels_jsonl = args.labels_jsonl or (args.data_dir / "som_teacher_labels.jsonl")
    out_json = args.out_json or (args.output_dir / "hybrid_neuro_symbolic_300p_benchmark.json")
    if not labels_jsonl.exists():
        raise FileNotFoundError(labels_jsonl)

    import lightgbm as lgb
    import numpy as np
    import torch
    import torchvision.models as tv_models
    from sklearn.decomposition import PCA
    from sklearn.metrics import f1_score, precision_score, recall_score

    records = [json.loads(line) for line in labels_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    tr_recs = [r for r in records if r["split"] == "train"]
    ev_recs = [r for r in records if r["split"] == "eval"]
    tr_j = {r["journal"] for r in tr_recs}
    ev_j = {r["journal"] for r in ev_recs}
    assert tr_j.isdisjoint(ev_j), "Journal overlap!"
    print(
        f"Loaded {len(records)} Teacher-annotated pages: "
        f"train={len(tr_recs)} ({len(tr_j)} journals) | eval={len(ev_recs)} ({len(ev_j)} unseen journals)"
    )

    pdf_map = build_pdf_map(args.db_path)
    enc_dev = "cuda" if torch.cuda.is_available() else "cpu"
    trunc_gpu = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT).features[:10].to(enc_dev).eval()

    tasks = ("same_figure", "inner_text", "caption_match")
    data: dict[str, dict[str, list[Any]]] = {
        t: {k: [] for k in ("split", "Xg", "Xc", "Xs", "y", "v3", "meta")} for t in tasks
    }

    t0 = time.perf_counter()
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
        pblocks = [
            b
            for b in blocks
            if int(b.get("page") or 0) == pg
            and b.get("role") not in ("noise", "frontmatter_noise", "reference_item")
            and b.get("block_id") is not None
        ]
        if len(pblocks) < 2:
            continue

        asset_owner, inner_owner, cap_owner, fig_conf = get_v3_exact_maps(ocr_root, key, pg, pblocks)

        t_figs = (rec.get("teacher") or {}).get("figures") or []
        t_asset_fig, t_inner_fig, t_cap_fig = {}, {}, {}
        for f_idx, f in enumerate(t_figs):
            for aid in f.get("asset_ids") or []:
                t_asset_fig[str(aid)] = f_idx
            for iid in f.get("inner_text_ids") or []:
                t_inner_fig[str(iid)] = f_idx
            for cid in f.get("caption_ids") or []:
                t_cap_fig[str(cid)] = f_idx

        img_rgb = render_page_rgb(pdf_p, pg, target_w=384, target_h=512).copy()
        boxes_n = [te.norm_box(b) for b in pblocks]
        cnn_vecs, _ = te.extract_cnn_page_features(trunc_gpu, img_rgb, boxes_n, enc_dev)

        asset_indices = [idx for idx, b in enumerate(pblocks) if te.is_raw_asset(b)]
        if not asset_indices:
            continue

        pair_specs: list[tuple[str, int, int, int, int]] = []
        for i, bi in enumerate(pblocks):
            si = str(bi.get("block_id"))
            for j in asset_indices:
                sj = str(pblocks[j].get("block_id"))
                if te.is_raw_asset(bi):
                    if i < j:
                        y_sf = 1 if (si in t_asset_fig and sj in t_asset_fig and t_asset_fig[si] == t_asset_fig[sj]) else 0
                        v3_sf = 1 if (si in asset_owner and sj in asset_owner and asset_owner[si] == asset_owner[sj]) else 0
                        pair_specs.append(("same_figure", i, j, y_sf, v3_sf))
                else:
                    y_in = 1 if (si in t_inner_fig and sj in t_asset_fig and t_inner_fig[si] == t_asset_fig[sj]) else 0
                    v3_in = 1 if (si in inner_owner and sj in asset_owner and inner_owner[si] == asset_owner[sj]) else 0
                    pair_specs.append(("inner_text", i, j, y_in, v3_in))

                    y_cp = 1 if (si in t_cap_fig and sj in t_asset_fig and t_cap_fig[si] == t_asset_fig[sj]) else 0
                    v3_cp = 1 if (si in cap_owner and sj in asset_owner and cap_owner[si] == asset_owner[sj]) else 0
                    pair_specs.append(("caption_match", i, j, y_cp, v3_cp))

        uniq_pairs = sorted({(i, j) for _, i, j, _, _ in pair_specs})
        union_boxes = [
            (
                min(boxes_n[i][0], boxes_n[j][0]),
                min(boxes_n[i][1], boxes_n[j][1]),
                max(boxes_n[i][2], boxes_n[j][2]),
                max(boxes_n[i][3], boxes_n[j][3]),
            )
            for i, j in uniq_pairs
        ]
        union_vecs, _ = (
            te.extract_cnn_page_features(trunc_gpu, img_rgb, union_boxes, enc_dev)
            if union_boxes
            else (np.zeros((0, 96)), 0.0)
        )
        union_map = {pair: union_vecs[idx] for idx, pair in enumerate(uniq_pairs)}

        geom_cache = {
            (i, j): te.pair_geom_features(pblocks[i], pblocks[j], pblocks, asset_indices, j)
            for i, j in uniq_pairs
        }
        sym_cache = {
            (i, j): symbolic_rule_features(pblocks[i], pblocks[j], asset_owner, inner_owner, cap_owner, fig_conf)
            for i, j in uniq_pairs
        }

        for tname, i, j, y_val, v3_val in pair_specs:
            vi, vj, vu = cnn_vecs[i], cnn_vecs[j], union_map[(i, j)]
            cos_ij = float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-6))
            l2_ij = float(np.linalg.norm(vi - vj))
            xc_raw = np.concatenate([[cos_ij, l2_ij], vi, vu]).astype(np.float32)
            d = data[tname]
            d["split"].append(split_name)
            d["Xg"].append(geom_cache[(i, j)])
            d["Xc"].append(xc_raw)
            d["Xs"].append(sym_cache[(i, j)])
            d["y"].append(y_val)
            d["v3"].append(v3_val)
            d["meta"].append(
                {
                    "key": key,
                    "page": pg,
                    "id_i": pblocks[i].get("block_id"),
                    "id_j": pblocks[j].get("block_id"),
                    "n_figs": len(t_figs),
                }
            )

    print(f"Feature extraction completed in {time.perf_counter()-t0:.1f}s")

    summary: dict[str, Any] = {
        "total_pages": len(records),
        "train_pages": len(tr_recs),
        "eval_pages": len(ev_recs),
        "train_journals": len(tr_j),
        "eval_journals": len(ev_j),
        "tasks": {},
    }

    hybrid_sf_probs_by_page: dict[tuple[str, int], dict[tuple[str, str], float]] = defaultdict(dict)

    for tname in tasks:
        d = data[tname]
        splits = np.array(d["split"])
        tr_m, ev_m = splits == "train", splits == "eval"
        y_tr, y_ev = np.array(d["y"], dtype=np.int64)[tr_m], np.array(d["y"], dtype=np.int64)[ev_m]
        v3_ev = np.array(d["v3"], dtype=np.int64)[ev_m]
        meta_ev = [m for m, ok in zip(d["meta"], ev_m, strict=True) if ok]

        Xg_tr, Xg_ev = np.vstack(d["Xg"])[tr_m], np.vstack(d["Xg"])[ev_m]
        Xs_tr, Xs_ev = np.vstack(d["Xs"])[tr_m], np.vstack(d["Xs"])[ev_m]
        Xc_tr_raw, Xc_ev_raw = np.vstack(d["Xc"])[tr_m], np.vstack(d["Xc"])[ev_m]

        n_comp = min(20, Xc_tr_raw.shape[0] - 1, Xc_tr_raw.shape[1] - 2)
        pca = PCA(n_components=n_comp, random_state=42).fit(Xc_tr_raw[:, 2:])
        Xc_tr = np.hstack([Xc_tr_raw[:, :2], pca.transform(Xc_tr_raw[:, 2:])])
        Xc_ev = np.hstack([Xc_ev_raw[:, :2], pca.transform(Xc_ev_raw[:, 2:])])

        def train_predict(
            Xtr: np.ndarray,
            Xev: np.ndarray,
            balanced: bool = False,
            _y_tr: np.ndarray = y_tr,
            _y_ev: np.ndarray = y_ev,
        ):
            clf = lgb.LGBMClassifier(
                n_estimators=120,
                max_depth=5,
                num_leaves=15,
                learning_rate=0.05,
                min_child_samples=12,
                subsample=0.85,
                colsample_bytree=0.85,
                class_weight="balanced" if balanced else None,
                random_state=42,
                verbosity=-1,
                n_jobs=1,
            )
            clf.fit(Xtr, _y_tr)
            probs = clf.predict_proba(Xev)[:, 1]
            preds = (probs >= 0.50).astype(np.int64)
            kb = len(clf.booster_.model_to_string().encode("utf-8")) / 1024.0
            return (
                probs,
                preds,
                {
                    "f1": round(float(f1_score(_y_ev, preds, zero_division=0)), 4),
                    "prec": round(float(precision_score(_y_ev, preds, zero_division=0)), 4),
                    "rec": round(float(recall_score(_y_ev, preds, zero_division=0)), 4),
                    "kb": round(kb, 1),
                },
            )

        v3_res = {
            "f1": round(float(f1_score(y_ev, v3_ev, zero_division=0)), 4),
            "prec": round(float(precision_score(y_ev, v3_ev, zero_division=0)), 4),
            "rec": round(float(recall_score(y_ev, v3_ev, zero_division=0)), 4),
        }
        _, _, res_A = train_predict(Xg_tr, Xg_ev, balanced=False)
        _, _, res_B = train_predict(np.hstack([Xg_tr, Xc_tr]), np.hstack([Xg_ev, Xc_ev]), balanced=False)
        probs_H, _preds_H, res_H = train_predict(
            np.hstack([Xg_tr, Xc_tr, Xs_tr]),
            np.hstack([Xg_ev, Xc_ev, Xs_ev]),
            balanced=False,
        )

        if tname == "same_figure":
            for m, p in zip(meta_ev, probs_H, strict=True):
                hybrid_sf_probs_by_page[(m["key"], m["page"])][(str(m["id_i"]), str(m["id_j"]))] = float(p)

        res_HG = None
        if tname == "caption_match":
            preds_HG = solve_global_caption_assignment(meta_ev, probs_H, hybrid_sf_probs_by_page, tau=0.45)
            res_HG = {
                "f1": round(float(f1_score(y_ev, preds_HG, zero_division=0)), 4),
                "prec": round(float(precision_score(y_ev, preds_HG, zero_division=0)), 4),
                "rec": round(float(recall_score(y_ev, preds_HG, zero_division=0)), 4),
            }
            mf_mask = np.array([m["n_figs"] >= 2 for m in meta_ev])
            if mf_mask.any():
                res_HG["multifig_v3_f1"] = round(float(f1_score(y_ev[mf_mask], v3_ev[mf_mask], zero_division=0)), 4)
                res_HG["multifig_hybrid_global_f1"] = round(
                    float(f1_score(y_ev[mf_mask], preds_HG[mf_mask], zero_division=0)), 4
                )
                res_HG["multifig_pairs"] = int(mf_mask.sum())

        summary["tasks"][tname] = {
            "train_pairs": int(len(y_tr)),
            "eval_pairs": int(len(y_ev)),
            "eval_pos": int(y_ev.sum()),
            "v3_rules": v3_res,
            "pure_geom_A": res_A,
            "pure_vis_B": res_B,
            "hybrid_rule_plus_vis": res_H,
            "hybrid_plus_global": res_HG,
        }
        hg_str = f"{res_HG['f1']:.4f}" if res_HG else "-"
        print(
            f"{tname:<15} | V3={v3_res['f1']:.4f} | A={res_A['f1']:.4f} | "
            f"B={res_B['f1']:.4f} | Hyb={res_H['f1']:.4f} | Hyb+G={hg_str}"
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
