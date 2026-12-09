"""Track B Benchmark: Raw OCR Only vs Raw OCR + PaperForge-ocr (v2).

Quantifies the exact structural, noise-suppression, object-reconstruction,
reading-order, and deterministic assertion lift of `PaperForge-ocr` over
standalone raw OCR (PaddleOCR raw blocks) on strictly unseen evaluation splits:
  B1. Semantic Role / Structural Classification Lift (E1 Eval, 30 papers)
  B2. Document Chrome & Debris Noise Leakage Suppression (E1 + SoM + Blind-100)
  B3. Academic Visual Object Reconstruction Lift (SoM Eval, 100 unseen pages)
  B4. Reading Order & Multi-Column Integrity (E1 Eval + Blind-100)
  B5. olmOCR-Bench-Style Deterministic Structural Assertions (Blind-100, N=100)

All paths are parameterized via CLI flags or PFOCR_* environment variables.
Committed outputs contain zero personal paths, Zotero keys, paper titles, or text.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from eval_migration_vs_legacy import (  # noqa: E402
    CLASS_TO_ID,
    CLASSES,
    ROLE_TO_CLASS,
    _block_lookup,
    _prf,
    _read_jsonl,
    _score_role_classification,
    build_db_pdf_map,
    collect_excluded_keys,
    resolve_pdf_for_key,
    run_engine_batch,
    score_som_eval,
    select_blind_papers,
)
from gold.anti_swallow import (  # noqa: E402
    aggregate_anti_swallow_reports,
    audit_structured_payload_anti_swallow,
)

RAW_ASSET_LABELS = frozenset({"image", "figure", "chart", "table"})
RAW_EXPLICIT_CHROME_LABELS = frozenset(
    {
        "header",
        "footer",
        "number",
        "aside_text",
        "footnote",
        "vision_footnote",
        "header_image",
        "footer_image",
        "formula_number",
    }
)
V2_CHROME_DEBRIS_ROLES = frozenset(
    {
        "page_header",
        "page_footer",
        "watermark",
        "noise",
        "frontmatter_noise",
        "frontmatter_support",
        "figure_inner_text",
        "formula_number",
    }
)
V2_STRICT_CHROME_ROLES = frozenset(
    {"page_header", "page_footer", "watermark", "frontmatter_noise", "noise"}
)
PROSE_COLUMN_ROLES = frozenset(
    {
        "body_paragraph",
        "abstract_body",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "reference_item",
        "backmatter_body",
    }
)
SPANNING_BAND_ROLES = PROSE_COLUMN_ROLES | frozenset(
    {
        "figure_asset",
        "figure_caption",
        "table_asset",
        "table_caption",
        "table_html",
        "media_asset",
        "display_formula",
        "formula",
    }
)
RE_HEUR_FIG = re.compile(r"^\s*(?:supplementary\s+|extended\s+data\s+)?fig(?:ure|\.)?\s*[sS]?\d+", re.I)
RE_HEUR_TBL = re.compile(r"^\s*(?:supplementary\s+)?(?:table|tbl\.?)\s*[sS]?\d+", re.I)


def raw_label_to_class_baseline(raw_label: str) -> int:
    rl = (raw_label or "").strip().lower()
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


def evaluate_b1_role_lift(
    *,
    e1_papers: list[dict[str, Any]],
    vault_ocr_dir: Path,
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """B1: Raw OCR label baseline vs PaperForge-ocr (v2) 6-class role classification."""
    y_true: list[int] = []
    y_raw: list[int] = []
    y_v2: list[int] = []

    for p in e1_papers:
        key = str(p["key"])
        r2 = v2_results.get(key, {})
        if r2.get("status") != "ok":
            continue
        b2_map = _block_lookup(r2["blocks"])
        silver_rows = _read_jsonl(vault_ocr_dir / key / "structure" / "blocks.structured.jsonl")
        for sb in silver_rows:
            if sb.get("role") == "unknown_structural":
                continue
            skey = (int(sb.get("page") or 0), str(sb.get("block_id") or ""))
            b2 = b2_map.get(skey)
            if b2 is None:
                continue
            cls_true = ROLE_TO_CLASS.get(str(sb.get("role") or ""), "other")
            cls_v2 = ROLE_TO_CLASS.get(str(b2.get("role") or ""), "other")
            y_true.append(CLASS_TO_ID[cls_true])
            y_raw.append(raw_label_to_class_baseline(str(sb.get("raw_label") or "")))
            y_v2.append(CLASS_TO_ID[cls_v2])

    raw_scores = _score_role_classification(y_true, y_raw)
    v2_scores = _score_role_classification(y_true, y_v2)
    return {
        "papers_evaluated": len(e1_papers),
        "blocks_evaluated": len(y_true),
        "raw_ocr_only": raw_scores,
        "paperforge_ocr_v2": v2_scores,
        "delta": {
            "macro_f1": round(v2_scores["macro_f1"] - raw_scores["macro_f1"], 4),
            "weighted_f1": round(v2_scores["weighted_f1"] - raw_scores["weighted_f1"], 4),
            "accuracy": round(v2_scores["accuracy"] - raw_scores["accuracy"], 4),
            "per_class_f1": {
                cls: round(v2_scores["per_class_f1"][cls] - raw_scores["per_class_f1"][cls], 4)
                for cls in CLASSES
            },
        },
    }


def _compute_corpus_noise_suppression(
    keys: list[str],
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Measure chrome/debris blocks & chars emitted by Raw-All, Raw-Label-Filtered, and v2."""
    total_noise_blocks = 0
    total_noise_chars = 0
    raw_all_leaked_blocks = 0
    raw_all_leaked_chars = 0
    raw_filt_leaked_blocks = 0
    raw_filt_leaked_chars = 0
    v2_leaked_blocks = 0
    v2_leaked_chars = 0

    for key in keys:
        r2 = v2_results.get(key, {})
        if r2.get("status") != "ok":
            continue
        emitted = {(int(pg), str(bid)) for pg, bid in (r2.get("emitted_block_keys") or [])}
        for b in r2.get("blocks") or []:
            role = str(b.get("role") or "")
            if role not in V2_CHROME_DEBRIS_ROLES:
                continue
            rl = str(b.get("raw_label") or "").lower()
            tlen = int(b.get("text_len") or 0)
            bkey = (int(b.get("page") or 0), str(b.get("block_id") or ""))

            total_noise_blocks += 1
            total_noise_chars += tlen
            if rl not in RAW_ASSET_LABELS:
                raw_all_leaked_blocks += 1
                raw_all_leaked_chars += tlen
                if rl not in RAW_EXPLICIT_CHROME_LABELS:
                    raw_filt_leaked_blocks += 1
                    raw_filt_leaked_chars += tlen
            if bkey in emitted:
                v2_leaked_blocks += 1
                v2_leaked_chars += tlen

    return {
        "evidence_tier": "P1",
        "metric_scope": "self_predicted_chrome_consistency",
        "caveat": "Denominator uses v2-predicted V2_CHROME_DEBRIS_ROLES, not independent ground truth.",
        "total_noise_blocks": total_noise_blocks,
        "total_noise_chars": total_noise_chars,
        "raw_all_leaked_blocks": raw_all_leaked_blocks,
        "raw_all_leaked_chars": raw_all_leaked_chars,
        "raw_label_filtered_leaked_blocks": raw_filt_leaked_blocks,
        "raw_label_filtered_leaked_chars": raw_filt_leaked_chars,
        "v2_leaked_blocks": v2_leaked_blocks,
        "v2_leaked_chars": v2_leaked_chars,
        "eliminated_blocks_pct_vs_raw_all": round(
            100.0 * (raw_all_leaked_blocks - v2_leaked_blocks) / max(1, raw_all_leaked_blocks), 2
        ),
        "eliminated_chars_pct_vs_raw_all": round(
            100.0 * (raw_all_leaked_chars - v2_leaked_chars) / max(1, raw_all_leaked_chars), 2
        ),
        "eliminated_blocks_pct_vs_raw_filtered": round(
            100.0 * (raw_filt_leaked_blocks - v2_leaked_blocks) / max(1, raw_filt_leaked_blocks), 2
        ),
        "eliminated_chars_pct_vs_raw_filtered": round(
            100.0 * (raw_filt_leaked_chars - v2_leaked_chars) / max(1, raw_filt_leaked_chars), 2
        ),
    }


def evaluate_b2_noise_suppression(
    *,
    e1_keys: list[str],
    blind_keys: list[str],
    som_records: list[dict[str, Any]],
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """B2: Document chrome & inner_text leakage suppression + SoM GT body prose recall."""
    gt_inner_blocks = 0
    gt_inner_chars = 0
    raw_all_inner_blocks = 0
    raw_all_inner_chars = 0
    raw_filt_inner_blocks = 0
    raw_filt_inner_chars = 0
    v2_inner_leaked_blocks = 0
    v2_inner_leaked_chars = 0

    gt_body_blocks = 0
    gt_body_chars = 0
    v2_body_retained_blocks = 0
    v2_body_retained_chars = 0

    for rec in som_records:
        key = str(rec["key"])
        r2 = v2_results.get(key, {})
        if r2.get("status") != "ok":
            continue
        pg = int(rec["page"])
        emitted = {(int(epg), str(ebid)) for epg, ebid in (r2.get("emitted_block_keys") or [])}
        by_id = {str(b["block_id"]): b for b in (r2.get("blocks") or []) if int(b.get("page") or 0) == pg}
        teacher = rec.get("teacher") or {}

        inner_ids = {
            str(tid)
            for fig in (teacher.get("figures") or [])
            for tid in (fig.get("inner_text_ids") or [])
        }
        for tid in inner_ids:
            b = by_id.get(tid)
            if b is None:
                continue
            rl = str(b.get("raw_label") or "").lower()
            tlen = int(b.get("text_len") or 0)
            gt_inner_blocks += 1
            gt_inner_chars += tlen
            if rl not in RAW_ASSET_LABELS:
                raw_all_inner_blocks += 1
                raw_all_inner_chars += tlen
                if rl not in RAW_EXPLICIT_CHROME_LABELS:
                    raw_filt_inner_blocks += 1
                    raw_filt_inner_chars += tlen
            if (pg, tid) in emitted:
                v2_inner_leaked_blocks += 1
                v2_inner_leaked_chars += tlen

        for bid in teacher.get("body_or_formula_ids") or []:
            bid_s = str(bid)
            b = by_id.get(bid_s)
            if b is None:
                continue
            tlen = int(b.get("text_len") or 0)
            gt_body_blocks += 1
            gt_body_chars += tlen
            if (pg, bid_s) in emitted or str(b.get("role") or "") in (
                "body_paragraph",
                "abstract_body",
                "backmatter_body",
                "display_formula",
                "formula",
            ) and b.get("render_default", True):
                v2_body_retained_blocks += 1
                v2_body_retained_chars += tlen

    return {
        "e1_eval": _compute_corpus_noise_suppression(e1_keys, v2_results),
        "blind_100": _compute_corpus_noise_suppression(blind_keys, v2_results),
        "som_gt_inner_text_leakage": {
            "gt_inner_text_blocks": gt_inner_blocks,
            "gt_inner_text_chars": gt_inner_chars,
            "raw_all_leaked_blocks": raw_all_inner_blocks,
            "raw_all_leak_rate": round(raw_all_inner_blocks / max(1, gt_inner_blocks), 4),
            "raw_filtered_leaked_blocks": raw_filt_inner_blocks,
            "raw_filtered_leak_rate": round(raw_filt_inner_blocks / max(1, gt_inner_blocks), 4),
            "v2_leaked_blocks": v2_inner_leaked_blocks,
            "v2_leak_rate": round(v2_inner_leaked_blocks / max(1, gt_inner_blocks), 4),
            "v2_leaked_chars": v2_inner_leaked_chars,
            "eliminated_inner_blocks_pct_vs_raw_filtered": round(
                100.0 * (raw_filt_inner_blocks - v2_inner_leaked_blocks) / max(1, raw_filt_inner_blocks), 2
            ),
            "eliminated_inner_chars_pct_vs_raw_filtered": round(
                100.0 * (raw_filt_inner_chars - v2_inner_leaked_chars) / max(1, raw_filt_inner_chars), 2
            ),
        },
        "som_gt_body_prose_recall": {
            "gt_body_or_formula_blocks": gt_body_blocks,
            "v2_retained_blocks": v2_body_retained_blocks,
            "block_recall": round(v2_body_retained_blocks / max(1, gt_body_blocks), 4),
            "gt_body_or_formula_chars": gt_body_chars,
            "v2_retained_chars": v2_body_retained_chars,
            "char_recall": round(v2_body_retained_chars / max(1, gt_body_chars), 4),
        },
    }


def _norm_box(b: dict[str, Any]) -> tuple[float, float, float, float]:
    bb = b.get("bbox") or [0.0, 0.0, 0.0, 0.0]
    pw = max(1.0, float(b.get("page_width") or 1200.0))
    ph = max(1.0, float(b.get("page_height") or 1600.0))
    return (
        max(0.0, min(1.0, float(bb[0]) / pw)),
        max(0.0, min(1.0, float(bb[1]) / ph)),
        max(0.0, min(1.0, float(bb[2]) / pw)),
        max(0.0, min(1.0, float(bb[3]) / ph)),
    )


def _box_edge_dist(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    gx = max(0.0, max(a[0], b[0]) - min(a[2], b[2]))
    gy = max(0.0, max(a[1], b[1]) - min(a[3], b[3]))
    return math.hypot(gx, gy)


def _score_som_raw_and_heuristic(
    *,
    som_records: list[dict[str, Any]],
    vault_ocr_dir: Path,
) -> dict[str, Any]:
    """Score Raw OCR Only (isolated boxes) & Nearest-Below Heuristic on SoM Eval."""
    # Raw OCR Only has 0 grouping, 0 inner_text containment, 0 caption pairing, 0 table pairing
    raw_counts = {
        "same_figure": [0, 0, 0],
        "inner_text": [0, 0, 0],
        "caption_match": [0, 0, 0],
        "complete_figure": [0, 0, 0],
        "table_pairing": [0, 0, 0],
    }
    heur_counts = {k: [0, 0, 0] for k in raw_counts}
    raw_cache: dict[str, dict[int, list[dict[str, Any]]]] = {}

    for rec in som_records:
        key = str(rec["key"])
        pg = int(rec["page"])
        if key not in raw_cache:
            rows = _read_jsonl(vault_ocr_dir / key / "canonical" / "blocks.raw.jsonl")
            by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for row in rows:
                by_pg[int(row.get("page") or 0)].append(row)
            raw_cache[key] = by_pg

        pblocks = raw_cache[key].get(pg, [])
        teacher = rec.get("teacher") or {}
        gt_same: set[tuple[str, str]] = set()
        gt_inner: set[tuple[str, str]] = set()
        gt_cap: set[tuple[str, str]] = set()
        gt_complete: list[tuple[frozenset[str], frozenset[str]]] = []
        for fig in teacher.get("figures") or []:
            assets = sorted(str(a) for a in (fig.get("asset_ids") or []))
            inners = [str(t) for t in (fig.get("inner_text_ids") or [])]
            caps = [str(c) for c in (fig.get("caption_ids") or [])]
            for i in range(len(assets)):
                for j in range(i + 1, len(assets)):
                    gt_same.add((assets[i], assets[j]))
            for t in inners:
                for a in assets:
                    gt_inner.add((t, a))
            for c in caps:
                for a in assets:
                    gt_cap.add((c, a))
            if assets:
                gt_complete.append((frozenset(assets), frozenset(caps)))

        gt_tbl: set[tuple[str, str]] = set()
        for tbl in teacher.get("tables") or []:
            for c in tbl.get("caption_ids") or []:
                for a in tbl.get("asset_ids") or []:
                    gt_tbl.add((str(c), str(a)))

        # Raw OCR Only baseline
        raw_fig_assets = [b for b in pblocks if str(b.get("raw_label") or "").lower() in ("image", "figure", "chart")]
        raw_complete = [(frozenset({str(b.get("block_id"))}), frozenset()) for b in raw_fig_assets]
        for name, gt_set in (
            ("same_figure", gt_same),
            ("inner_text", gt_inner),
            ("caption_match", gt_cap),
            ("table_pairing", gt_tbl),
        ):
            raw_counts[name][2] += len(gt_set)
        matched_gt_raw: set[int] = set()
        raw_tp = 0
        for p_item in raw_complete:
            for g_idx, g_item in enumerate(gt_complete):
                if g_idx not in matched_gt_raw and p_item == g_item:
                    matched_gt_raw.add(g_idx)
                    raw_tp += 1
                    break
        raw_counts["complete_figure"][0] += raw_tp
        raw_counts["complete_figure"][1] += len(raw_complete) - raw_tp
        raw_counts["complete_figure"][2] += len(gt_complete) - raw_tp

        # Nearest-Below Heuristic baseline
        # 1. Group nearby figure assets (edge distance <= 0.03)
        n_a = len(raw_fig_assets)
        parent = list(range(n_a))
        boxes_a = [_norm_box(b) for b in raw_fig_assets]

        def find(x: int, _p: list[int] = parent) -> int:
            while _p[x] != x:
                _p[x] = _p[_p[x]]
                x = _p[x]
            return x

        for i in range(n_a):
            for j in range(i + 1, n_a):
                if _box_edge_dist(boxes_a[i], boxes_a[j]) <= 0.03:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[rj] = ri
        clusters: dict[int, list[int]] = defaultdict(list)
        for i in range(n_a):
            clusters[find(i)].append(i)

        h_same: set[tuple[str, str]] = set()
        cluster_list: list[tuple[list[str], tuple[float, float, float, float]]] = []
        for idxs in clusters.values():
            aids = sorted(str(raw_fig_assets[i].get("block_id")) for i in idxs)
            for i in range(len(aids)):
                for j in range(i + 1, len(aids)):
                    h_same.add((aids[i], aids[j]))
            ubox = (
                min(boxes_a[i][0] for i in idxs),
                min(boxes_a[i][1] for i in idxs),
                max(boxes_a[i][2] for i in idxs),
                max(boxes_a[i][3] for i in idxs),
            )
            cluster_list.append((aids, ubox))

        # 2. Pair fig captions by nearest cluster (greedy)
        fig_caps = [
            b
            for b in pblocks
            if str(b.get("raw_label") or "").lower() in ("figure_title", "caption")
            or RE_HEUR_FIG.match(str(b.get("text") or ""))
        ]
        cand_pairs: list[tuple[float, str, int]] = []
        for cb in fig_caps:
            cid = str(cb.get("block_id"))
            cbox = _norm_box(cb)
            for c_idx, (_aids, ubox) in enumerate(cluster_list):
                dist = _box_edge_dist(cbox, ubox)
                if dist <= 0.25:
                    # Slight preference for caption below figure
                    penalty = 0.0 if cbox[1] >= ubox[3] - 0.02 else 0.04
                    cand_pairs.append((dist + penalty, cid, c_idx))
        cand_pairs.sort()
        used_c: set[str] = set()
        used_cl: set[int] = set()
        cl_caps: dict[int, set[str]] = defaultdict(set)
        h_cap: set[tuple[str, str]] = set()
        for _d, cid, c_idx in cand_pairs:
            if cid in used_c or c_idx in used_cl:
                continue
            used_c.add(cid)
            used_cl.add(c_idx)
            cl_caps[c_idx].add(cid)
            for aid in cluster_list[c_idx][0]:
                h_cap.add((cid, aid))

        h_complete = [(frozenset(aids), frozenset(cl_caps.get(c_idx, ()))) for c_idx, (aids, _u) in enumerate(cluster_list)]

        # 3. Pair tables by nearest table caption
        tbl_assets = [b for b in pblocks if str(b.get("raw_label") or "").lower() == "table"]
        tbl_caps = [
            b
            for b in pblocks
            if str(b.get("raw_label") or "").lower() == "table_title"
            or RE_HEUR_TBL.match(str(b.get("text") or ""))
        ]
        t_cands: list[tuple[float, str, str]] = []
        for cb in tbl_caps:
            cid = str(cb.get("block_id"))
            cbox = _norm_box(cb)
            for tb in tbl_assets:
                tid = str(tb.get("block_id"))
                tbox = _norm_box(tb)
                dist = _box_edge_dist(cbox, tbox)
                if dist <= 0.25:
                    t_cands.append((dist, cid, tid))
        t_cands.sort()
        used_tc: set[str] = set()
        used_ta: set[str] = set()
        h_tbl: set[tuple[str, str]] = set()
        for _d, cid, tid in t_cands:
            if cid in used_tc or tid in used_ta:
                continue
            used_tc.add(cid)
            used_ta.add(tid)
            h_tbl.add((cid, tid))

        for name, pred_s, gt_s in (
            ("same_figure", h_same, gt_same),
            ("inner_text", set(), gt_inner),
            ("caption_match", h_cap, gt_cap),
            ("table_pairing", h_tbl, gt_tbl),
        ):
            heur_counts[name][0] += len(pred_s & gt_s)
            heur_counts[name][1] += len(pred_s - gt_s)
            heur_counts[name][2] += len(gt_s - pred_s)

        matched_gt_h: set[int] = set()
        h_tp = 0
        for p_item in h_complete:
            for g_idx, g_item in enumerate(gt_complete):
                if g_idx not in matched_gt_h and p_item == g_item:
                    matched_gt_h.add(g_idx)
                    h_tp += 1
                    break
        heur_counts["complete_figure"][0] += h_tp
        heur_counts["complete_figure"][1] += len(h_complete) - h_tp
        heur_counts["complete_figure"][2] += len(gt_complete) - h_tp

    return {
        "raw_ocr_only": {k: _prf(*v) for k, v in raw_counts.items()},
        "nearest_below_heuristic": {k: _prf(*v) for k, v in heur_counts.items()},
    }


def _col_tag(b: dict[str, Any]) -> str:
    x0, _y0, x1, _y1 = _norm_box(b)
    w = x1 - x0
    if w > 0.60 or (x0 < 0.43 and x1 > 0.57):
        return "S"
    if x1 <= 0.53:
        return "L"
    if x0 >= 0.47:
        return "R"
    return "S"


def _order_metrics_for_seq(seq: list[dict[str, Any]]) -> tuple[int, int, int, int]:
    """Return (lr_transitions, backward_rl_jumps, same_col_transitions, y_inversions).

    Spanning ``S`` blocks reset the active column state instead of being stripped
    out, so a legitimate ``L -> R -> [Spanning Figure/Heading] -> L -> R`` band
    transition is never miscounted as an ``R -> L`` backward jump.
    """
    lr_trans = 0
    rl_jumps = 0
    same_col_trans = 0
    y_invs = 0
    prev_col: str | None = None
    prev_y: float | None = None

    for b in seq:
        c = _col_tag(b)
        if c == "S":
            prev_col = None
            prev_y = None
            continue
        y = _norm_box(b)[1]
        if prev_col is not None:
            if c != prev_col:
                lr_trans += 1
                if prev_col == "R" and c == "L":
                    rl_jumps += 1
            else:
                same_col_trans += 1
                if prev_y is not None and y + 0.015 < prev_y:
                    y_invs += 1
        prev_col = c
        prev_y = y
    return lr_trans, rl_jumps, same_col_trans, y_invs


def evaluate_b4_reading_order(
    *,
    keys: list[str],
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """B4: Multi-column cross-column jump rate & reading-order preservation."""
    multi_pages = 0
    single_pages = 0
    multi_reordered_pages = 0
    single_reordered_pages = 0

    raw_lr_trans = raw_rl_jumps = raw_sc_trans = raw_y_inv = 0
    v2_lr_trans = v2_rl_jumps = v2_sc_trans = v2_y_inv = 0
    total_multi_blocks = 0

    for key in keys:
        r2 = v2_results.get(key, {})
        if r2.get("status") != "ok":
            continue
        emitted_order = [
            (int(pg), str(bid))
            for pg, bid in (r2.get("emitted_block_keys") or [])
        ]
        rank_map = {pk: idx for idx, pk in enumerate(emitted_order)}

        by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for b in r2.get("blocks") or []:
            by_pg[int(b.get("page") or 0)].append(b)

        for pg, pblocks in by_pg.items():
            # Focus on emitted prose/heading blocks to measure body reading-order integrity
            prose = [
                b
                for b in pblocks
                if (pg, str(b["block_id"])) in rank_map
                and str(b.get("role") or "") in PROSE_COLUMN_ROLES
            ]
            if len(prose) < 4:
                continue
            cols = [_col_tag(b) for b in prose]
            is_multi = cols.count("L") >= 2 and cols.count("R") >= 2

            prose_ids = {str(b["block_id"]) for b in prose}
            band_blocks = [
                b
                for b in pblocks
                if str(b["block_id"]) in prose_ids
                or (str(b.get("role") or "") in SPANNING_BAND_ROLES and _col_tag(b) == "S")
            ]

            raw_prose = sorted(
                prose,
                key=lambda b: (int(b["raw_order"]) if b.get("raw_order") is not None else 10**9, str(b["block_id"])),
            )
            v2_prose = sorted(prose, key=lambda b: rank_map[(pg, str(b["block_id"]))])
            reordered = [str(b["block_id"]) for b in raw_prose] != [str(b["block_id"]) for b in v2_prose]

            if is_multi:
                multi_pages += 1
                total_multi_blocks += len(prose)
                if reordered:
                    multi_reordered_pages += 1
                raw_seq = sorted(
                    band_blocks,
                    key=lambda b: (int(b["raw_order"]) if b.get("raw_order") is not None else 10**9, str(b["block_id"])),
                )
                v2_seq = band_blocks
                lt1, rj1, st1, yi1 = _order_metrics_for_seq(raw_seq)
                lt2, rj2, st2, yi2 = _order_metrics_for_seq(v2_seq)
                raw_lr_trans += lt1
                raw_rl_jumps += rj1
                raw_sc_trans += st1
                raw_y_inv += yi1
                v2_lr_trans += lt2
                v2_rl_jumps += rj2
                v2_sc_trans += st2
                v2_y_inv += yi2
            else:
                single_pages += 1
                if reordered:
                    single_reordered_pages += 1

    return {
        "multi_column_pages": multi_pages,
        "single_column_pages": single_pages,
        "multi_column_prose_blocks": total_multi_blocks,
        "multi_column_reordered_pages_pct": round(100.0 * multi_reordered_pages / max(1, multi_pages), 2),
        "single_column_reordered_pages_pct": round(100.0 * single_reordered_pages / max(1, single_pages), 2),
        "raw_ocr_order": {
            "lr_transitions": raw_lr_trans,
            "backward_rl_jumps": raw_rl_jumps,
            "rl_jumps_per_100_lr_transitions": round(100.0 * raw_rl_jumps / max(1, raw_lr_trans), 2),
            "backward_rl_jumps_per_page": round(raw_rl_jumps / max(1, multi_pages), 3),
            "same_col_y_inversions": raw_y_inv,
            "y_inversions_per_100_same_col": round(100.0 * raw_y_inv / max(1, raw_sc_trans), 2),
        },
        "paperforge_ocr_v2_order": {
            "lr_transitions": v2_lr_trans,
            "backward_rl_jumps": v2_rl_jumps,
            "rl_jumps_per_100_lr_transitions": round(100.0 * v2_rl_jumps / max(1, v2_lr_trans), 2),
            "backward_rl_jumps_per_page": round(v2_rl_jumps / max(1, multi_pages), 3),
            "same_col_y_inversions": v2_y_inv,
            "y_inversions_per_100_same_col": round(100.0 * v2_y_inv / max(1, v2_sc_trans), 2),
        },
    }


def evaluate_b5_olmocr_assertions(
    *,
    blind_items: list[dict[str, Any]],
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """B5: 8 deterministic olmOCR-Bench-style binary assertions across Blind-100."""
    assertion_names = (
        "zero_unowned_inner_text_leak",
        "zero_duplicate_figure_ids",
        "zero_double_owned_assets",
        "chrome_suppression_in_markdown",
        "reference_zone_integrity",
        "raw_immutability_preserved",
        "markdown_embed_integrity",
        "bundle_consistency_pass",
    )
    pass_counts: Counter[str] = Counter()
    all_8_pass = 0
    evaluated = 0
    failures_sample: list[dict[str, Any]] = []

    for it in blind_items:
        r2 = v2_results.get(it["key"], {})
        if r2.get("status") != "ok":
            continue
        evaluated += 1
        blocks = r2.get("blocks") or []
        figs = (r2.get("figures") or {}).get("matched_figures") or []
        tbls = (r2.get("tables") or {}).get("tables") or []
        emitted = {(int(pg), str(bid)) for pg, bid in (r2.get("emitted_block_keys") or [])}

        # 1. zero_unowned_inner_text_leak (actual Markdown leak + matched-page ownership)
        matched_fig_pages = {int(f.get("page") or 0) for f in figs}
        for f in figs:
            for ma in f.get("matched_assets") or []:
                matched_fig_pages.add(int(ma.get("page") or 0))
        a1 = True
        for b in blocks:
            bkey = (int(b.get("page") or 0), str(b.get("block_id") or ""))
            role = str(b.get("role") or "")
            if role == "figure_inner_text" or b.get("_object_owner_role") == "inner_text":
                if bkey in emitted:
                    a1 = False
                    break
                if (not b.get("_object_owner_id") or not b.get("_object_consumed")) and (
                    int(b.get("page") or 0) in matched_fig_pages or b.get("_object_owner_id") or b.get("_object_owner_role")
                ):
                    a1 = False
                    break

        # 2. zero_duplicate_figure_ids
        fig_ids = [str(f.get("figure_id") or "") for f in figs]
        fnum_keys = [
            (str(f.get("figure_namespace") or "main"), f.get("figure_number"))
            for f in figs
            if f.get("figure_number") is not None
        ]
        a2 = len(fig_ids) == len(set(fig_ids)) and len(fnum_keys) == len(set(fnum_keys))

        # 3. zero_double_owned_assets (actual multi-owner or unresolved ownership_conflicts)
        asset_owners: dict[tuple[int, str], set[str]] = defaultdict(set)
        for f in figs:
            fid = str(f.get("figure_id") or "")
            for ma in f.get("matched_assets") or []:
                asset_owners[(int(ma.get("page") or f.get("page") or 0), str(ma["block_id"]))].add(fid)
        for t in tbls:
            tid = str(t.get("table_id") or "")
            if t.get("asset_block_id") is not None:
                asset_owners[(int(t.get("asset_page") or t.get("page") or 0), str(t["asset_block_id"]))].add(tid)
        a3 = (
            int((r2.get("figures") or {}).get("ownership_conflicts_count") or 0) == 0
            and int((r2.get("tables") or {}).get("ownership_conflicts_count") or 0) == 0
            and all(len(owners) <= 1 for owners in asset_owners.values())
        )

        # 4. chrome_suppression_in_markdown
        a4 = all(
            (int(b.get("page") or 0), str(b.get("block_id") or "")) not in emitted
            for b in blocks
            if str(b.get("role") or "") in V2_STRICT_CHROME_ROLES
        )

        # 5. reference_zone_integrity
        rank_map = {
            (int(pg), str(bid)): i
            for i, (pg, bid) in enumerate(r2.get("emitted_block_keys") or [])
        }
        ref_blocks = [b for b in blocks if str(b.get("role") or "") == "reference_item" and str(b.get("zone") or "") == "reference_zone"]
        ref_swallowed = any(bool(b.get("_object_consumed")) for b in ref_blocks)
        body_ranks = [
            rank_map[(int(b.get("page") or 0), str(b.get("block_id") or ""))]
            for b in blocks
            if str(b.get("role") or "") == "body_paragraph"
            and str(b.get("zone") or "") == "body_zone"
            and (int(b.get("page") or 0), str(b.get("block_id") or "")) in rank_map
        ]
        ref_ranks = [
            rank_map[(int(b.get("page") or 0), str(b.get("block_id") or ""))]
            for b in ref_blocks
            if (int(b.get("page") or 0), str(b.get("block_id") or "")) in rank_map
        ]
        # Reference zone must not be swallowed and must not precede main body prose
        a5 = (not ref_swallowed) and (not body_ranks or not ref_ranks or min(ref_ranks) > min(body_ranks))

        # 6. raw_immutability_preserved
        a6 = bool(r2.get("raw_immutability_ok"))

        # 7. markdown_embed_integrity
        a7 = bool(r2.get("embed_ok"))

        # 8. bundle_consistency_pass
        a8 = bool(r2.get("consistency_passed"))

        results_map = {
            "zero_unowned_inner_text_leak": a1,
            "zero_duplicate_figure_ids": a2,
            "zero_double_owned_assets": a3,
            "chrome_suppression_in_markdown": a4,
            "reference_zone_integrity": a5,
            "raw_immutability_preserved": a6,
            "markdown_embed_integrity": a7,
            "bundle_consistency_pass": a8,
        }
        failed = [name for name, ok in results_map.items() if not ok]
        for name, ok in results_map.items():
            if ok:
                pass_counts[name] += 1
        if not failed:
            all_8_pass += 1
        elif len(failures_sample) < 10:
            failures_sample.append({"paper_id": it["paper_id"], "failed": failed})

    return {
        "papers_evaluated": evaluated,
        "all_8_assertions_pass_count": all_8_pass,
        "all_8_assertions_pass_rate": round(all_8_pass / max(1, evaluated), 4),
        "per_assertion": {
            name: {
                "passed": pass_counts[name],
                "total": evaluated,
                "pass_rate": round(pass_counts[name] / max(1, evaluated), 4),
            }
            for name in assertion_names
        },
        "failures_sample": failures_sample,
    }


def evaluate_b6_anti_swallow(
    *,
    items: list[dict[str, Any]],
    v2_results: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """B6: Zero-API deterministic anti-swallow assertions (headings, cross-page IDs, cardinality)."""
    reports: list[dict[str, Any]] = []
    for it in items:
        r2 = v2_results.get(it["key"], {})
        if r2.get("status") != "ok":
            continue
        emitted = {(int(pg), str(bid)) for pg, bid in (r2.get("emitted_block_keys") or [])}
        rep = audit_structured_payload_anti_swallow(
            blocks=r2.get("blocks") or [],
            fig_inv=r2.get("figures") or {},
            tbl_inv=r2.get("tables") or {},
            emitted_keys=emitted,
            paper_id=str(it.get("paper_id") or it["key"]),
        )
        reports.append(rep)
    return aggregate_anti_swallow_reports(reports)


def run_track_b(
    *,
    vault_ocr_dir: Path,
    zotero_storage_dir: Path | None,
    db_path: Path | None,
    e1_split_json: Path,
    som_labels_jsonl: Path,
    holdout_audit_json: Path | None = None,
    spotlight_keys: list[str] | None = None,
    cache_dir: Path | None = None,
    blind_limit: int = 100,
    workers: int = 6,
    seed: int = 20261202,
) -> dict[str, Any]:
    db_map = build_db_pdf_map(db_path)
    e1_split = json.loads(e1_split_json.read_text(encoding="utf-8"))
    e1_eval_papers = list(e1_split["eval"])
    e1_train_keys = {str(p["key"]) for p in e1_split["train"]}
    e1_keys = [str(p["key"]) for p in e1_eval_papers]

    som_all = _read_jsonl(som_labels_jsonl)
    som_eval = [r for r in som_all if r.get("split") == "eval"]
    som_unique_keys = sorted({str(r["key"]) for r in som_eval})

    excl = collect_excluded_keys(
        e1_split_json=e1_split_json,
        som_labels_jsonl=som_labels_jsonl,
        holdout_audit_json=holdout_audit_json,
        spotlight_keys=spotlight_keys,
    )
    n_half = blind_limit // 2
    blind_chosen = select_blind_papers(
        vault_ocr_dir=vault_ocr_dir,
        zotero_storage_dir=zotero_storage_dir,
        db_map=db_map,
        excluded_keys=excl,
        n_regular=blind_limit - n_half,
        n_complex=n_half,
        seed=seed,
    )
    blind_items = [
        {
            "key": k,
            "paper_id": f"blind_{i + 1:03d}",
            "stratum": stratum,
            "raw_jsonl": str(vault_ocr_dir / k / "canonical" / "blocks.raw.jsonl"),
            "source_metadata_json": str(vault_ocr_dir / k / "raw" / "source_metadata.json"),
            "pdf_path": str(pdf),
            "materialize": True,
            "check_determinism": False,
        }
        for i, (k, pdf, stratum) in enumerate(blind_chosen)
    ]
    blind_keys = [it["key"] for it in blind_items]

    all_items_by_key: dict[str, dict[str, Any]] = {}
    for k in e1_keys + som_unique_keys:
        if k not in all_items_by_key:
            pdf = resolve_pdf_for_key(k, vault_ocr_dir, zotero_storage_dir, db_map)
            all_items_by_key[k] = {
                "key": k,
                "paper_id": k,
                "raw_jsonl": str(vault_ocr_dir / k / "canonical" / "blocks.raw.jsonl"),
                "source_metadata_json": str(vault_ocr_dir / k / "raw" / "source_metadata.json"),
                "pdf_path": str(pdf) if pdf else "",
                "materialize": False,
                "check_determinism": False,
            }
    for it in blind_items:
        all_items_by_key[it["key"]] = it

    with tempfile.TemporaryDirectory(prefix="pfocr_track_b_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        v2_cache = (cache_dir / "v2") if cache_dir is not None else (tmp_dir / "v2")
        v2_res = run_engine_batch(
            engine="v2",
            items=list(all_items_by_key.values()),
            out_dir=v2_cache,
            legacy_repo_dir=None,
            workers=workers,
            tmp_manifest_dir=tmp_dir,
        )

    b1 = evaluate_b1_role_lift(
        e1_papers=e1_eval_papers,
        vault_ocr_dir=vault_ocr_dir,
        v2_results=v2_res,
    )
    b2 = evaluate_b2_noise_suppression(
        e1_keys=e1_keys,
        blind_keys=blind_keys,
        som_records=som_eval,
        v2_results=v2_res,
    )

    b3_raw_heur_all = _score_som_raw_and_heuristic(som_records=som_eval, vault_ocr_dir=vault_ocr_dir)
    b3_v2_all = score_som_eval(som_records=som_eval, results_by_key=v2_res)
    som_disjoint = [r for r in som_eval if str(r["key"]) not in e1_train_keys]
    b3_raw_heur_disjoint = _score_som_raw_and_heuristic(som_records=som_disjoint, vault_ocr_dir=vault_ocr_dir)
    b3_v2_disjoint = score_som_eval(som_records=som_disjoint, results_by_key=v2_res)

    b4_e1 = evaluate_b4_reading_order(keys=e1_keys, v2_results=v2_res)
    b4_blind = evaluate_b4_reading_order(keys=blind_keys, v2_results=v2_res)
    b5 = evaluate_b5_olmocr_assertions(blind_items=blind_items, v2_results=v2_res)
    b6 = evaluate_b6_anti_swallow(items=blind_items, v2_results=v2_res)

    return {
        "schema_version": "1.0",
        "track": "B_raw_ocr_vs_paperforge_ocr_v2",
        "b1_role_classification_lift": b1,
        "b2_noise_and_inner_text_suppression": b2,
        "b3_som_visual_object_lift": {
            "all_100_pages": {
                **b3_raw_heur_all,
                "paperforge_ocr_v2": b3_v2_all["metrics"],
            },
            "strictly_e1_disjoint": {
                **b3_raw_heur_disjoint,
                "paperforge_ocr_v2": b3_v2_disjoint["metrics"],
            },
        },
        "b4_reading_order_integrity": {
            "e1_eval": b4_e1,
            "blind_100": b4_blind,
        },
        "b5_olmocr_deterministic_assertions": b5,
        "b6_anti_swallow_gate": b6,
    }


def _env_path(name: str) -> Path | None:
    raw = os.environ.get(name, "").strip()
    return Path(raw).expanduser() if raw else None


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Track B Benchmark: Raw OCR Only vs Raw OCR + PaperForge-ocr v2")
    parser.add_argument("--vault-ocr-dir", type=Path, default=_env_path("PFOCR_VAULT_OCR_DIR"))
    parser.add_argument("--zotero-storage-dir", type=Path, default=_env_path("PFOCR_ZOTERO_STORAGE"))
    parser.add_argument("--db-path", type=Path, default=_env_path("PFOCR_DB_PATH"))
    parser.add_argument("--e1-split-json", type=Path, default=_env_path("PFOCR_E1_SPLIT_JSON"))
    parser.add_argument("--som-labels-jsonl", type=Path, default=_env_path("PFOCR_SOM_LABELS_JSONL"))
    parser.add_argument("--holdout-audit-json", type=Path, default=_env_path("PFOCR_HOLDOUT_AUDIT_JSON"))
    parser.add_argument("--spotlight-keys", default=os.environ.get("PFOCR_SPOTLIGHT_KEYS", ""))
    parser.add_argument("--cache-dir", type=Path, default=_env_path("PFOCR_BENCH_CACHE_DIR"))
    parser.add_argument("--output-json", type=Path, default=_env_path("PFOCR_TRACK_B_OUT"))
    parser.add_argument("--blind-limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=20261202)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    required = {
        "--vault-ocr-dir": args.vault_ocr_dir,
        "--e1-split-json": args.e1_split_json,
        "--som-labels-jsonl": args.som_labels_jsonl,
    }
    missing = [k for k, v in required.items() if v is None]
    if missing:
        print(f"Skipped: missing required arguments/env vars: {', '.join(missing)}", file=sys.stderr)
        return 0

    spot = [k.strip() for k in args.spotlight_keys.split(",") if k.strip()] or None
    result = run_track_b(
        vault_ocr_dir=args.vault_ocr_dir,
        zotero_storage_dir=args.zotero_storage_dir,
        db_path=args.db_path,
        e1_split_json=args.e1_split_json,
        som_labels_jsonl=args.som_labels_jsonl,
        holdout_audit_json=args.holdout_audit_json,
        spotlight_keys=spot,
        cache_dir=args.cache_dir,
        blind_limit=args.blind_limit,
        workers=args.workers,
        seed=args.seed,
    )
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
