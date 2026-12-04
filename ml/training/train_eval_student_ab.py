"""Head-to-Head Distillation PoC Benchmark:
  0. Baseline: Current OCR V3 Rules (from disk blocks.structured.jsonl + figure_inventory.json)
  1. Student A: Pure 2D Geometry + Short-Text Pairwise LightGBM (zero pixels)
  2. Student A+: 2D Geometry + Fast Pixel Border/Gutter/Color Probes (no neural CNN)
  3. Student B: MobileNetV3-Small Page-Level CNN + RoIAlign + 2D Geometry

Evaluated strictly on unseen-journal eval pages annotated by SoM Teacher across 3 tasks:
  - same_figure(asset_i, asset_j)
  - inner_text(text_i, asset_j)
  - caption_match(text_i, asset_j)
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import numpy as np

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    render_page_rgb,
    require_dir,
    resolve_pdf_path,
)

RAW_LABELS = [
    "text", "image", "figure", "chart", "table", "figure_title",
    "table_title", "paragraph_title", "formula", "number", "caption", "other",
]
RAW_LABEL_TO_ID = {k: i for i, k in enumerate(RAW_LABELS)}
RE_FIG_PREFIX = re.compile(r"^\s*(?:supplementary\s+|extended\s+data\s+)?fig(?:ure|\.)?\s*[sS]?\d+", re.I)
RE_TBL_PREFIX = re.compile(r"^\s*(?:supplementary\s+)?(?:table|tbl\.?)\s*[sS]?\d+", re.I)
RE_PANEL_LETTER = re.compile(r"^\s*\(?[a-zA-Z]\)?\.?\s*$")
RE_AXIS_UNIT = re.compile(
    r"(?:\((?:mV|ms|nm|μm|um|mm|cm|s|h|min|%|pA|nA|kDa|°C|Hz|MHz|mol|mg|ml|mL)\)|"
    r"\b(?:time|days?|hours?|concentration|voltage|current|size|counts?|intensity|wavelength|frequency)\b)",
    re.I,
)


def norm_box(b: dict[str, Any]) -> tuple[float, float, float, float]:
    bb = b.get("bbox")
    pw = float(b.get("page_width") or 1.0)
    ph = float(b.get("page_height") or 1.0)
    if not (isinstance(bb, list) and len(bb) == 4 and pw > 0 and ph > 0):
        return (0.0, 0.0, 0.0, 0.0)
    x0 = max(0.0, min(1.0, float(bb[0]) / pw))
    y0 = max(0.0, min(1.0, float(bb[1]) / ph))
    x1 = max(x0, min(1.0, float(bb[2]) / pw))
    y1 = max(y0, min(1.0, float(bb[3]) / ph))
    return (x0, y0, x1, y1)


def is_raw_asset(b: dict[str, Any]) -> bool:
    rl = str(b.get("raw_label") or "").lower()
    return rl in ("image", "figure", "chart")


def pair_geom_features(
    bi: dict[str, Any],
    bj: dict[str, Any],
    all_page_blocks: list[dict[str, Any]],
    asset_indices: list[int],
    j_idx: int,
) -> np.ndarray:
    import numpy as np

    ax0, ay0, ax1, ay1 = norm_box(bi)
    bx0, by0, bx1, by1 = norm_box(bj)
    aw, ah = max(1e-5, ax1 - ax0), max(1e-5, ay1 - ay0)
    bw, bh = max(1e-5, bx1 - bx0), max(1e-5, by1 - by0)
    acx, acy = 0.5 * (ax0 + ax1), 0.5 * (ay0 + ay1)
    bcx, bcy = 0.5 * (bx0 + bx1), 0.5 * (by0 + by1)

    dx = bcx - acx
    dy = bcy - acy
    dist = math.hypot(dx, dy)
    gap_x = max(0.0, max(ax0, bx0) - min(ax1, bx1))
    gap_y = max(0.0, max(ay0, by0) - min(ay1, by1))
    edge_dist = math.hypot(gap_x, gap_y)

    ov_x = max(0.0, min(ax1, bx1) - max(ax0, bx0))
    ov_y = max(0.0, min(ay1, by1) - max(ay0, by0))
    ov_x_ratio = ov_x / max(1e-5, min(aw, bw))
    ov_y_ratio = ov_y / max(1e-5, min(ah, bh))
    inter = ov_x * ov_y
    union = aw * ah + bw * bh - inter
    iou = inter / max(1e-5, union)
    contain_i_in_j = inter / max(1e-5, aw * ah)

    i_col = -1 if ax1 < 0.53 else (1 if ax0 > 0.47 else 0)
    j_col = -1 if bx1 < 0.53 else (1 if bx0 > 0.47 else 0)
    crosses_col_gutter = 1.0 if (i_col * j_col == -1) else 0.0
    same_col = 1.0 if (i_col == j_col and i_col != 0) else 0.0

    ux0, uy0, ux1, uy1 = min(ax0, bx0), min(ay0, by0), max(ax1, bx1), max(ay1, by1)
    obstruction_text_cnt = 0
    for other in all_page_blocks:
        if other.get("block_id") in (bi.get("block_id"), bj.get("block_id")):
            continue
        if is_raw_asset(other):
            continue
        ot = str(other.get("text") or "").strip()
        if len(ot) < 60:
            continue
        ox0, oy0, ox1, oy1 = norm_box(other)
        ocx, ocy = 0.5 * (ox0 + ox1), 0.5 * (oy0 + oy1)
        if ux0 <= ocx <= ux1 and uy0 <= ocy <= uy1:
            obstruction_text_cnt += 1

    dists_to_assets = []
    for ai in asset_indices:
        ox0, oy0, ox1, oy1 = norm_box(all_page_blocks[ai])
        ogx = max(0.0, max(ax0, ox0) - min(ax1, ox1))
        ogy = max(0.0, max(ay0, oy0) - min(ay1, oy1))
        dists_to_assets.append((math.hypot(ogx, ogy), ai))
    dists_to_assets.sort(key=lambda t: t[0])
    rank_j = next((r for r, (_, ai) in enumerate(dists_to_assets) if ai == j_idx), len(dists_to_assets))
    is_nearest_asset = 1.0 if rank_j == 0 else 0.0
    dist_ratio_to_nearest = edge_dist / max(1e-4, dists_to_assets[0][0] + 0.01) if dists_to_assets else 1.0

    txt = str(bi.get("text") or "").strip()
    tlen = len(txt)
    words = len(txt.split())
    rl_i = RAW_LABEL_TO_ID.get(str(bi.get("raw_label") or "").lower(), RAW_LABEL_TO_ID["other"])
    rl_j = RAW_LABEL_TO_ID.get(str(bj.get("raw_label") or "").lower(), RAW_LABEL_TO_ID["other"])
    is_fig_pref = 1.0 if RE_FIG_PREFIX.match(txt) else 0.0
    is_tbl_pref = 1.0 if RE_TBL_PREFIX.match(txt) else 0.0
    is_panel_let = 1.0 if (tlen <= 4 and RE_PANEL_LETTER.match(txt)) else 0.0
    has_axis_tok = 1.0 if RE_AXIS_UNIT.search(txt) else 0.0
    has_math = 1.0 if ("$" in txt or "=" in txt) else 0.0
    ends_period = 1.0 if txt.endswith(".") else 0.0
    is_long_prose = 1.0 if (tlen >= 120 and not is_fig_pref and not is_tbl_pref) else 0.0

    return np.array(
        [
            ax0, ay0, ax1, ay1, aw, ah,
            bx0, by0, bx1, by1, bw, bh,
            dx, dy, dist, gap_x, gap_y, edge_dist,
            ov_x_ratio, ov_y_ratio, iou, contain_i_in_j,
            crosses_col_gutter, same_col, float(obstruction_text_cnt),
            float(len(asset_indices)), float(rank_j), is_nearest_asset, min(10.0, dist_ratio_to_nearest),
            math.log1p(tlen), math.log1p(words), float(rl_i), float(rl_j),
            is_fig_pref, is_tbl_pref, is_panel_let, has_axis_tok, has_math, ends_period, is_long_prose,
            1.0 if ay0 >= by1 - 0.02 else 0.0,
            1.0 if ay1 <= by0 + 0.02 else 0.0,
        ],
        dtype=np.float32,
    )


def fast_pixel_probes(img_rgb: np.ndarray, bi: dict[str, Any], bj: dict[str, Any]) -> np.ndarray:
    """Zero-weight fast NumPy visual probes (~0.1ms/pair) on a rendered page image."""
    import numpy as np

    H, W, _ = img_rgb.shape
    gray = img_rgb.mean(axis=2)

    def crop_stats(box: tuple[float, float, float, float]) -> tuple[np.ndarray, float, float]:
        x0 = max(0, min(W - 2, int(box[0] * W)))
        y0 = max(0, min(H - 2, int(box[1] * H)))
        x1 = max(x0 + 1, min(W, int(box[2] * W)))
        y1 = max(y0 + 1, min(H, int(box[3] * H)))
        patch = img_rgb[y0:y1, x0:x1]
        g = gray[y0:y1, x0:x1]
        mean_rgb = patch.mean(axis=(0, 1)) / 255.0
        white_frac = float((g > 242).mean())
        gx = np.abs(np.diff(g, axis=1)).mean() / 255.0 if g.shape[1] > 1 else 0.0
        gy = np.abs(np.diff(g, axis=0)).mean() / 255.0 if g.shape[0] > 1 else 0.0
        return mean_rgb, white_frac, float(gx + gy)

    b1 = norm_box(bi)
    b2 = norm_box(bj)
    rgb1, w1, e1 = crop_stats(b1)
    rgb2, w2, e2 = crop_stats(b2)
    rgb_diff = float(np.linalg.norm(rgb1 - rgb2))

    x_sep = max(b1[0], b2[0]) - min(b1[2], b2[2])
    y_sep = max(b1[1], b2[1]) - min(b1[3], b2[3])
    if x_sep >= y_sep and x_sep > 0.005:
        bx0, bx1 = min(b1[2], b2[2]), max(b1[0], b2[0])
        by0, by1 = min(b1[1], b2[1]), max(b1[3], b2[3])
    elif y_sep > 0.005:
        bx0, bx1 = min(b1[0], b2[0]), max(b1[2], b2[2])
        by0, by1 = min(b1[3], b2[3]), max(b1[1], b2[1])
    else:
        bx0, by0, bx1, by1 = min(b1[0], b2[0]), min(b1[1], b2[1]), max(b1[2], b2[2]), max(b1[3], b2[3])

    px0 = max(0, min(W - 2, int(bx0 * W)))
    py0 = max(0, min(H - 2, int(by0 * H)))
    px1 = max(px0 + 1, min(W, int(bx1 * W)))
    py1 = max(py0 + 1, min(H, int(by1 * H)))
    bg = gray[py0:py1, px0:px1]

    bridge_white = float((bg > 245).mean())
    col_white_frac = float(((bg > 245).mean(axis=0) > 0.97).mean()) if bg.shape[1] >= 2 else 0.0
    row_white_frac = float(((bg > 245).mean(axis=1) > 0.97).mean()) if bg.shape[0] >= 2 else 0.0
    dark_col_line = float(((bg < 215).mean(axis=0) > 0.70).any()) if bg.shape[1] >= 2 else 0.0
    dark_row_line = float(((bg < 215).mean(axis=1) > 0.70).any()) if bg.shape[0] >= 2 else 0.0

    ux0 = max(0, min(W - 2, int(max(0.0, min(b1[0], b2[0]) - 0.02) * W)))
    uy0 = max(0, min(H - 2, int(max(0.0, min(b1[1], b2[1]) - 0.02) * H)))
    ux1 = max(ux0 + 2, min(W, int(min(1.0, max(b1[2], b2[2]) + 0.02) * W)))
    uy1 = max(uy0 + 2, min(H, int(min(1.0, max(b1[3], b2[3]) + 0.02) * H)))
    ug = gray[uy0:uy1, ux0:ux1]
    nonwhite_bg = float(((ug > 210) & (ug < 248)).mean())

    return np.array(
        [
            w1, w2, abs(w1 - w2), e1, e2, abs(e1 - e2), rgb_diff,
            bridge_white, col_white_frac, row_white_frac, dark_col_line, dark_row_line, nonwhite_bg,
        ],
        dtype=np.float32,
    )


def extract_cnn_page_features(
    model: Any,
    img_rgb: np.ndarray,
    boxes_norm: list[tuple[float, float, float, float]],
    device: str,
) -> tuple[np.ndarray, float]:
    """Run one MobileNetV3-Small[:10] forward pass and RoIAlign(2x2) over normalized boxes."""
    import numpy as np
    import torch
    from torchvision.ops import roi_align

    t0 = time.perf_counter()
    x = torch.from_numpy(img_rgb.copy()).permute(2, 0, 1).unsqueeze(0).float().to(device) / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    x = (x - mean) / std
    with torch.no_grad():
        feat = model[:10](x)
        fh, fw = feat.shape[2], feat.shape[3]
        rois = [
            [0.0, b[0] * fw, b[1] * fh, max(b[0] * fw + 0.5, b[2] * fw), max(b[1] * fh + 0.5, b[3] * fh)]
            for b in boxes_norm
        ]
        if not rois:
            return np.zeros((0, feat.shape[1]), dtype=np.float32), (time.perf_counter() - t0) * 1000.0
        roi_t = torch.tensor(rois, dtype=torch.float32, device=device)
        pooled = roi_align(feat, roi_t, output_size=(2, 2), aligned=True).mean(dim=(2, 3))
    ms = (time.perf_counter() - t0) * 1000.0
    return pooled.cpu().numpy(), ms


def get_v3_predictions(
    ocr_root: Path,
    paper_key: str,
    pblocks: list[dict[str, Any]],
) -> dict[str, set[tuple[Any, Any]]]:
    """Extract baseline OCR V3 pairwise decisions from disk artifacts."""
    fi_p = ocr_root / paper_key / "structure" / "figure_inventory.json"
    fi = json.loads(fi_p.read_text(encoding="utf-8")) if fi_p.exists() else {}

    asset_owner: dict[Any, str] = {}
    inner_owner: dict[Any, str] = {}
    cap_owner: dict[Any, str] = {}

    for fig in fi.get("matched_figures") or []:
        fid = str(fig.get("figure_id") or "")
        for aid in fig.get("asset_block_ids") or []:
            asset_owner[aid] = fid
        for lid in fig.get("legend_block_ids") or []:
            cap_owner[lid] = fid
        if fig.get("legend_block_id") is not None:
            cap_owner[fig["legend_block_id"]] = fid
        for tid in fig.get("associated_text_block_ids") or []:
            inner_owner[tid] = fid

    for b in pblocks:
        bid = b.get("block_id")
        own = b.get("_object_owner_id")
        role = str(b.get("role") or "")
        if own:
            if is_raw_asset(b) or role in ("figure_asset", "media_asset"):
                asset_owner.setdefault(bid, str(own))
            elif role == "figure_caption":
                cap_owner.setdefault(bid, str(own))
            elif role == "figure_inner_text":
                inner_owner.setdefault(bid, str(own))

    same_fig = set()
    inner_pairs = set()
    cap_pairs = set()
    for i, bi in enumerate(pblocks):
        idi = bi.get("block_id")
        for j, bj in enumerate(pblocks):
            idj = bj.get("block_id")
            if i < j and is_raw_asset(bi) and is_raw_asset(bj):
                if idi in asset_owner and idj in asset_owner and asset_owner[idi] == asset_owner[idj]:
                    same_fig.add((idi, idj))
            if not is_raw_asset(bi) and is_raw_asset(bj):
                if idi in inner_owner and idj in asset_owner and inner_owner[idi] == asset_owner[idj]:
                    inner_pairs.add((idi, idj))
                if idi in cap_owner and idj in asset_owner and cap_owner[idi] == asset_owner[idj]:
                    cap_pairs.add((idi, idj))
    return {"same_figure": same_fig, "inner_text": inner_pairs, "caption_match": cap_pairs}


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Benchmark Student A / A+ / B distillation models on SoM teacher labels."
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
        help="Output benchmark JSON (default: <output-dir>/student_ab_distillation_benchmark.json).",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    labels_jsonl = args.labels_jsonl or (args.data_dir / "som_teacher_labels.jsonl")
    out_json = args.out_json or (args.output_dir / "student_ab_distillation_benchmark.json")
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

    t_m0 = time.perf_counter()
    mobilenet = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT).features.eval()
    trunc_backbone = mobilenet[:10].eval()
    backbone_fp32_kb = sum(p.numel() * 4 for p in trunc_backbone.parameters()) / 1024.0
    backbone_int8_kb = backbone_fp32_kb / 4.0
    print(
        f"MobileNetV3-Small[:10] loaded in {time.perf_counter()-t_m0:.2f}s | "
        f"fp32={backbone_fp32_kb:.1f}KB, int8_est={backbone_int8_kb:.1f}KB"
    )

    cpu_cnn_ms_list: list[float] = []
    pix_probe_ms_list: list[float] = []
    enc_dev = "cuda" if torch.cuda.is_available() else "cpu"
    trunc_gpu = mobilenet[:10].to(enc_dev).eval()
    trunc_cpu = tv_models.mobilenet_v3_small(weights=tv_models.MobileNet_V3_Small_Weights.DEFAULT).features[:10].eval()

    tasks = ("same_figure", "inner_text", "caption_match")
    data: dict[str, dict[str, list[Any]]] = {
        t: {k: [] for k in ("split", "Xg", "Xp", "Xc", "y", "v3", "meta")} for t in tasks
    }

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

        t_figs = (rec.get("teacher") or {}).get("figures") or []
        t_asset_fig: dict[Any, int] = {}
        t_inner_fig: dict[Any, int] = {}
        t_cap_fig: dict[Any, int] = {}
        for f_idx, f in enumerate(t_figs):
            for aid in f.get("asset_ids") or []:
                t_asset_fig[aid] = f_idx
            for iid in f.get("inner_text_ids") or []:
                t_inner_fig[iid] = f_idx
            for cid in f.get("caption_ids") or []:
                t_cap_fig[cid] = f_idx

        v3_sets = get_v3_predictions(ocr_root, key, pblocks)
        img_rgb = render_page_rgb(pdf_p, pg, target_w=384, target_h=512)
        boxes_n = [norm_box(b) for b in pblocks]

        if split_name == "eval" and len(cpu_cnn_ms_list) < 5:
            _, ms_c = extract_cnn_page_features(trunc_cpu, img_rgb, boxes_n, "cpu")
            cpu_cnn_ms_list.append(ms_c)

        cnn_vecs, _ = extract_cnn_page_features(trunc_gpu, img_rgb, boxes_n, enc_dev)
        asset_indices = [idx for idx, b in enumerate(pblocks) if is_raw_asset(b)]
        if not asset_indices:
            continue

        t_pp0 = time.perf_counter()
        pair_specs: list[tuple[str, int, int, int, int]] = []
        for i, bi in enumerate(pblocks):
            idi = bi.get("block_id")
            for j in asset_indices:
                idj = pblocks[j].get("block_id")
                if is_raw_asset(bi):
                    if i < j:
                        y_sf = 1 if (idi in t_asset_fig and idj in t_asset_fig and t_asset_fig[idi] == t_asset_fig[idj]) else 0
                        v3_sf = 1 if (idi, idj) in v3_sets["same_figure"] else 0
                        pair_specs.append(("same_figure", i, j, y_sf, v3_sf))
                else:
                    y_in = 1 if (idi in t_inner_fig and idj in t_asset_fig and t_inner_fig[idi] == t_asset_fig[idj]) else 0
                    v3_in = 1 if (idi, idj) in v3_sets["inner_text"] else 0
                    pair_specs.append(("inner_text", i, j, y_in, v3_in))

                    y_cp = 1 if (idi in t_cap_fig and idj in t_asset_fig and t_cap_fig[idi] == t_asset_fig[idj]) else 0
                    v3_cp = 1 if (idi, idj) in v3_sets["caption_match"] else 0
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
            extract_cnn_page_features(trunc_gpu, img_rgb, union_boxes, enc_dev)
            if union_boxes
            else (np.zeros((0, 96)), 0.0)
        )
        union_map = {pair: union_vecs[idx] for idx, pair in enumerate(uniq_pairs)}

        geom_cache = {
            (i, j): pair_geom_features(pblocks[i], pblocks[j], pblocks, asset_indices, j)
            for i, j in uniq_pairs
        }
        pix_cache = {(i, j): fast_pixel_probes(img_rgb, pblocks[i], pblocks[j]) for i, j in uniq_pairs}
        if split_name == "eval":
            pix_probe_ms_list.append((time.perf_counter() - t_pp0) * 1000.0)

        for tname, i, j, y_val, v3_val in pair_specs:
            vi, vj, vu = cnn_vecs[i], cnn_vecs[j], union_map[(i, j)]
            cos_ij = float(np.dot(vi, vj) / (np.linalg.norm(vi) * np.linalg.norm(vj) + 1e-6))
            l2_ij = float(np.linalg.norm(vi - vj))
            xc_raw = np.concatenate([[cos_ij, l2_ij], vi, vu]).astype(np.float32)
            d = data[tname]
            d["split"].append(split_name)
            d["Xg"].append(geom_cache[(i, j)])
            d["Xp"].append(pix_cache[(i, j)])
            d["Xc"].append(xc_raw)
            d["y"].append(y_val)
            d["v3"].append(v3_val)
            d["meta"].append({"key": key, "page": pg, "id_i": pblocks[i].get("block_id"), "id_j": pblocks[j].get("block_id")})

    summary: dict[str, Any] = {
        "train_pages": len(tr_recs),
        "eval_pages": len(ev_recs),
        "train_journals": len(tr_j),
        "eval_journals": len(ev_j),
        "backbone_fp32_kb": round(backbone_fp32_kb, 1),
        "backbone_int8_est_kb": round(backbone_int8_kb, 1),
        "cnn_cpu_ms_per_page": round(float(np.mean(cpu_cnn_ms_list)), 1) if cpu_cnn_ms_list else 0.0,
        "pixel_probe_ms_per_page": round(float(np.mean(pix_probe_ms_list)), 1) if pix_probe_ms_list else 0.0,
        "tasks": {},
    }

    for tname in tasks:
        d = data[tname]
        splits = np.array(d["split"])
        tr_m, ev_m = splits == "train", splits == "eval"
        y_tr = np.array(d["y"], dtype=np.int64)[tr_m]
        y_ev = np.array(d["y"], dtype=np.int64)[ev_m]
        v3_ev = np.array(d["v3"], dtype=np.int64)[ev_m]

        Xg_tr, Xg_ev = np.vstack(d["Xg"])[tr_m], np.vstack(d["Xg"])[ev_m]
        Xp_tr, Xp_ev = np.vstack(d["Xp"])[tr_m], np.vstack(d["Xp"])[ev_m]
        Xc_tr_raw, Xc_ev_raw = np.vstack(d["Xc"])[tr_m], np.vstack(d["Xc"])[ev_m]

        n_comp = min(16, Xc_tr_raw.shape[0] - 1, Xc_tr_raw.shape[1] - 2)
        pca = PCA(n_components=n_comp, random_state=42).fit(Xc_tr_raw[:, 2:])
        Xc_tr = np.hstack([Xc_tr_raw[:, :2], pca.transform(Xc_tr_raw[:, 2:])])
        Xc_ev = np.hstack([Xc_ev_raw[:, :2], pca.transform(Xc_ev_raw[:, 2:])])

        def fit_eval(
            Xtr: np.ndarray,
            Xev: np.ndarray,
            _y_tr: np.ndarray = y_tr,
            _y_ev: np.ndarray = y_ev,
        ) -> dict[str, Any]:
            clf = lgb.LGBMClassifier(
                n_estimators=100,
                max_depth=5,
                num_leaves=15,
                learning_rate=0.06,
                min_child_samples=10,
                class_weight="balanced",
                random_state=42,
                verbosity=-1,
                n_jobs=1,
            )
            clf.fit(Xtr, _y_tr)
            probs = clf.predict_proba(Xev)[:, 1]
            preds = (probs >= 0.5).astype(np.int64)
            kb = len(clf.booster_.model_to_string().encode("utf-8")) / 1024.0
            return {
                "f1": round(float(f1_score(_y_ev, preds, zero_division=0)), 4),
                "prec": round(float(precision_score(_y_ev, preds, zero_division=0)), 4),
                "rec": round(float(recall_score(_y_ev, preds, zero_division=0)), 4),
                "kb": round(kb, 1),
            }

        v3_res = {
            "f1": round(float(f1_score(y_ev, v3_ev, zero_division=0)), 4),
            "prec": round(float(precision_score(y_ev, v3_ev, zero_division=0)), 4),
            "rec": round(float(recall_score(y_ev, v3_ev, zero_division=0)), 4),
        }
        res_A = fit_eval(Xg_tr, Xg_ev)
        res_Ap = fit_eval(np.hstack([Xg_tr, Xp_tr]), np.hstack([Xg_ev, Xp_ev]))
        res_B = fit_eval(np.hstack([Xg_tr, Xp_tr, Xc_tr]), np.hstack([Xg_ev, Xp_ev, Xc_ev]))

        summary["tasks"][tname] = {
            "train_pairs": int(len(y_tr)),
            "train_pos": int(y_tr.sum()),
            "eval_pairs": int(len(y_ev)),
            "eval_pos": int(y_ev.sum()),
            "v3_rules": v3_res,
            "student_A_geom": res_A,
            "student_Ap_pix": res_Ap,
            "student_B_cnn": res_B,
        }
        print(
            f"{tname:<16} | {len(y_ev):5d} ({int(y_ev.sum()):4d} pos) | "
            f"V3={v3_res['f1']:.4f} | A={res_A['f1']:.4f} | A+={res_Ap['f1']:.4f} | B={res_B['f1']:.4f}"
        )

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_json}")


if __name__ == "__main__":
    main()
