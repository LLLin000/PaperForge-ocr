"""Phase 0 Loss Attribution Funnel for the Unified Visual Object Engine (VOE).

Measures exact apples-to-apples stage-by-stage recall drop-offs on the SoM-100
unseen-journal evaluation split (strictly excluding ``sealed_holdout``) for:
  1. ``same_figure`` (asset-pair clustering)
  2. ``caption_match`` (caption-to-asset figure pairing)
  3. ``table_pairing`` (caption-to-asset table pairing)
  4. ``inner_text`` (text-to-asset figure containment)
  5. Per-stage CPU timing breakdown (p50 / p95 ms per page).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
for p in (str(SRC_ROOT), str(REPO_ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from ml.common import resolve_pdf_path  # noqa: E402

from paperforge_ocr.arbiter import create_ocr_arbiter  # noqa: E402
from paperforge_ocr.arbiter.hybrid import infer_page_dims, norm_box  # noqa: E402
from paperforge_ocr.association import commit_object_roles, run_association_stage  # noqa: E402
from paperforge_ocr.association.figures.domain import (  # noqa: E402
    FigureCandidateIndex,
    FigureCorpus,
)
from paperforge_ocr.association.figures.scoring import (  # noqa: E402
    _cluster_semantic_page_assets,
    _compute_caption_attachment_hard_cuts,
    column_band_id,
    filter_figure_assets,
    has_text_separator,
)
from paperforge_ocr.association.tables.domain import TableCorpus  # noqa: E402
from paperforge_ocr.association.tables.scoring import score_table_match  # noqa: E402
from paperforge_ocr.evidence import (  # noqa: E402
    backfill_missing_text_from_pdf,
    backfill_span_metadata_from_pdf,
    extract_document_evidence,
    pdf_lines_from_evidences,
)
from paperforge_ocr.evidence.blueprint import has_separator_between  # noqa: E402
from paperforge_ocr.evidence.pdf_spans import TEXT_LIKE_RAW_LABELS  # noqa: E402
from paperforge_ocr.layout import order_document_blocks  # noqa: E402
from paperforge_ocr.layout.ordering import merge_box_content  # noqa: E402
from paperforge_ocr.pdf import PdfiumBackend  # noqa: E402
from paperforge_ocr.providers import resolve_provider  # noqa: E402
from paperforge_ocr.runtime.pipeline import (  # noqa: E402
    _raw_document_to_working_blocks,
    _sync_render_index_defaults,
)
from paperforge_ocr.semantics import (  # noqa: E402
    assign_seed_roles,
    post_match_normalize,
    pre_match_normalize,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / den, 2) if den > 0 else 0.0


def _run_phase0(
    *,
    som_labels_path: Path,
    vault_ocr_dir: Path,
    split: str = "eval",
    max_papers: int | None = None,
) -> dict[str, Any]:
    # Strictly guard against sealed_holdout contamination
    sealed_keys: set[str] = set()
    corpus_v1 = REPO_ROOT / "ml" / "data" / "visual_benchmark_corpus_v1.json"
    if corpus_v1.exists():
        c = json.loads(corpus_v1.read_text(encoding="utf-8"))
        for item in c.get("papers") or c.get("items") or []:
            if item.get("split") == "sealed_holdout":
                sealed_keys.add(str(item.get("key") or ""))

    records = [r for r in _read_jsonl(som_labels_path) if r.get("split") == split]
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    skipped_sealed = 0
    for rec in records:
        k = str(rec["key"])
        if k in sealed_keys:
            skipped_sealed += 1
            continue
        by_paper[k].append(rec)

    paper_keys = sorted(by_paper.keys())
    if max_papers is not None:
        paper_keys = paper_keys[:max_papers]

    provider = resolve_provider("preparsed")
    pdf_backend = PdfiumBackend()

    same_f: Counter[str] = Counter()
    same_drop_reasons: Counter[str] = Counter()
    cap_f: Counter[str] = Counter()
    cap_drop_reasons: Counter[str] = Counter()
    tbl_f: Counter[str] = Counter()
    tbl_drop_reasons: Counter[str] = Counter()
    inner_f: Counter[str] = Counter()
    inner_drop_reasons: Counter[str] = Counter()
    timings_ms_per_page: dict[str, list[float]] = defaultdict(list)

    papers_evaluated = 0
    pages_evaluated = 0

    for idx, key in enumerate(paper_keys, 1):
        raw_path = vault_ocr_dir / key / "canonical" / "blocks.raw.jsonl"
        if not raw_path.exists():
            continue
        raw_rows = _read_jsonl(raw_path)
        pdf_path = resolve_pdf_path(key, vault_ocr_dir)
        pdf_file = pdf_path if (pdf_path and pdf_path.is_file()) else None

        raw_doc = provider.parse_document(raw_rows, doc_id=key)
        n_pages = max(1, len(raw_doc.pages))

        doc_handle = pdf_backend.open(pdf_file) if pdf_file is not None else None
        try:
            t0 = time.perf_counter()
            pdf_page_dims: dict[int, tuple[float, float]] = {}
            page_evidences = []
            native_hints = None
            page_pdf_lines: dict[int, list[dict[str, Any]]] = {}
            vector_layouts_by_page: dict[int, Any] = {}
            if doc_handle is not None and pdf_file is not None:
                for pno in range(doc_handle.page_count):
                    pdf_page_dims[pno + 1] = doc_handle.page_size(pno)
                prewarm_words_pages = {
                    rp.page - 1
                    for rp in raw_doc.pages
                    if any(
                        rb.raw_label in TEXT_LIKE_RAW_LABELS
                        and rb.text.strip() in ("", "[]", "[ ]")
                        for rb in rp.blocks
                    )
                }
                page_evidences = extract_document_evidence(
                    raw_doc,
                    doc_handle=doc_handle,
                    prewarm_words_pages=prewarm_words_pages or None,
                )
                native_hints = doc_handle.extract_native_hints()
                page_pdf_lines = pdf_lines_from_evidences(page_evidences)
                for ev in page_evidences:
                    if ev.vector_layout is not None:
                        vector_layouts_by_page[ev.page] = ev.vector_layout

            working_blocks, _ = _raw_document_to_working_blocks(raw_doc, pdf_page_dims=pdf_page_dims)
            if doc_handle is not None and pdf_file is not None:
                backfill_span_metadata_from_pdf(
                    working_blocks,
                    pdf_file,
                    doc_handle=doc_handle,
                    page_evidences=page_evidences,
                )
                backfill_missing_text_from_pdf(working_blocks, pdf_file, doc_handle=doc_handle)
            t1 = time.perf_counter()
            timings_ms_per_page["l2_pdf_evidence"].append((t1 - t0) * 1000.0 / n_pages)

            seeded = assign_seed_roles(working_blocks)
            merge_box_content(seeded)
            ordered, _ = order_document_blocks(seeded)

            arbiter = create_ocr_arbiter(
                mode="hybrid",
                pdf_path=pdf_file,
                pdf_backend=pdf_backend,
                allow_onnx=True,
            )
            if doc_handle is not None and hasattr(arbiter, "_pdf_doc"):
                arbiter._pdf_doc = doc_handle
            if hasattr(arbiter, "set_preloaded_evidence"):
                arbiter.set_preloaded_evidence(
                    pdf_hints=native_hints,
                    vector_layouts=vector_layouts_by_page or None,
                )

            live_rows, doc_struct = pre_match_normalize(ordered, arbiter=arbiter)
            t2 = time.perf_counter()
            timings_ms_per_page["seam1_roles_and_order"].append((t2 - t1) * 1000.0 / n_pages)

            # Snapshot pre-association state for proposal/filter diagnostics
            pre_blocks = [dict(b) for b in live_rows]
            pre_by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for b in pre_blocks:
                pre_by_pg[int(b.get("page") or 0)].append(b)

            fig_corpus = FigureCorpus.from_blocks(pre_blocks)
            fig_cidx = FigureCandidateIndex.from_corpus(fig_corpus, arbiter=arbiter)
            tbl_corpus = TableCorpus.from_blocks(pre_blocks)

            t3 = time.perf_counter()
            stage_res = run_association_stage(
                live_rows,
                page_pdf_lines_by_page=page_pdf_lines or None,
                arbiter=arbiter,
            )
            final_rows, _ = post_match_normalize(
                live_rows,
                stage_res.figures,
                stage_res.tables,
                document_structure=doc_struct,
                arbiter=arbiter,
            )
            commit_object_roles(final_rows, stage_res.figures, stage_res.tables, arbiter=arbiter)
            _sync_render_index_defaults(final_rows)
            t4 = time.perf_counter()
            timings_ms_per_page["association_and_writeback"].append((t4 - t3) * 1000.0 / n_pages)
            timings_ms_per_page["total_post_ocr"].append((t4 - t0) * 1000.0 / n_pages)

            fig_inv = stage_res.figures or {}
            tbl_inv = stage_res.tables or {}

            final_fig_by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for fig in fig_inv.get("matched_figures") or []:
                final_fig_by_pg[int(fig.get("page") or 0)].append(fig)

            final_tbl_by_pg: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for tbl in tbl_inv.get("tables") or []:
                if tbl.get("status") == "matched" or tbl.get("asset_block_ids") or tbl.get("segments"):
                    final_tbl_by_pg[int(tbl.get("page") or 0)].append(tbl)

            post_by_pg: dict[int, dict[str, dict[str, Any]]] = defaultdict(dict)
            for b in final_rows:
                post_by_pg[int(b.get("page") or 0)][str(b.get("block_id") or "")] = b

            def _resolve_bid(
                pg_num: int,
                raw_id: Any,
                _pmaps: dict[int, dict[str, dict[str, Any]]] = post_by_pg,
            ) -> str:
                s = str(raw_id)
                pmap = _pmaps.get(pg_num, {})
                if s in pmap:
                    return s
                cand = f"p{pg_num}_b{s}"
                if cand in pmap:
                    return cand
                for b in pmap.values():
                    if str(b.get("provider_block_id") or "") == s:
                        return str(b.get("block_id") or s)
                return s

            papers_evaluated += 1

            for rec in by_paper[key]:
                pg = int(rec["page"])
                pages_evaluated += 1
                teacher = rec.get("teacher") or {}
                pblocks = pre_by_pg.get(pg, [])
                pblock_map = {str(b.get("block_id") or ""): b for b in pblocks}
                post_map = post_by_pg.get(pg, {})
                pw, ph = infer_page_dims(pblocks) if pblocks else (1000.0, 1000.0)
                vlayout = arbiter.get_page_vector_layout(pg)

                # --- Final output pair sets ---
                out_same: set[tuple[str, str]] = set()
                out_cap: set[tuple[str, str]] = set()
                out_inner: set[tuple[str, str]] = set()
                asset_to_fig_id: dict[str, str] = {}
                for fig in final_fig_by_pg.get(pg, []):
                    fid = str(fig.get("figure_id") or "")
                    aids_set = {
                        str(a)
                        for a in (
                            list(fig.get("asset_block_ids") or [])
                            + list(fig.get("embedded_table_block_ids") or [])
                        )
                    }
                    for ma in fig.get("matched_assets") or []:
                        if int(ma.get("page") or pg) == pg and ma.get("block_id") is not None:
                            aids_set.add(str(ma["block_id"]))
                    cids = {
                        str(c)
                        for c in (
                            ([fig["caption_block_id"]] if fig.get("caption_block_id") else [])
                            + ([fig["legend_block_id"]] if fig.get("legend_block_id") else [])
                            + list(fig.get("caption_continuation_block_ids") or [])
                            + list(fig.get("legend_block_ids") or [])
                        )
                    }
                    for bid, pb in post_map.items():
                        owner = str(pb.get("_object_owner_id") or pb.get("owner_id") or "")
                        if owner and owner == fid:
                            r = str(pb.get("role") or "")
                            if r == "figure_inner_text":
                                for a in aids_set:
                                    out_inner.add((bid, a))
                            elif r in ("figure_caption", "figure_caption_candidate"):
                                cids.add(bid)
                            elif r in ("figure_asset", "media_asset"):
                                aids_set.add(bid)
                    aids = sorted(aids_set)
                    for a in aids:
                        asset_to_fig_id[a] = fid
                    for i in range(len(aids)):
                        for j in range(i + 1, len(aids)):
                            out_same.add((aids[i], aids[j]))
                    for c in cids:
                        for a in aids:
                            out_cap.add((c, a))

                out_tbl: set[tuple[str, str]] = set()
                for tbl in final_tbl_by_pg.get(pg, []):
                    t_cids = set()
                    if tbl.get("caption_block_id"):
                        t_cids.add(str(tbl["caption_block_id"]))
                    for c in tbl.get("caption_continuation_block_ids") or []:
                        t_cids.add(str(c))
                    t_aids = {str(a) for a in (tbl.get("asset_block_ids") or [])}
                    for seg in tbl.get("segments") or []:
                        if int(seg.get("page") or pg) == pg:
                            if seg.get("asset_block_id"):
                                t_aids.add(str(seg["asset_block_id"]))
                            if seg.get("caption_block_id"):
                                t_cids.add(str(seg["caption_block_id"]))
                    for c in t_cids:
                        for a in t_aids:
                            out_tbl.add((c, a))

                # --- Pre-association pools ---
                pg_fig_assets_raw = [b for b in fig_corpus.raw_assets if int(b.get("page") or 0) == pg]
                fig_raw_assets = filter_figure_assets(pg_fig_assets_raw)
                fig_raw_asset_ids = {str(a.get("block_id") or "") for a in fig_raw_assets}
                fig_raw_legend_ids = {
                    str(leg.get("block_id") or "")
                    for leg in fig_corpus.raw_legends
                    if int(leg.get("page") or 0) == pg
                }
                fig_formal_ids: set[str] = set()
                for fl in fig_cidx.formal_legends:
                    if int(fl.get("page") or 0) == pg:
                        fig_formal_ids.add(str(fl.get("block_id") or ""))
                        for cid in fl.get("_merged_continuation_ids") or []:
                            fig_formal_ids.add(str(cid))

                clusters = _cluster_semantic_page_assets(
                    fig_raw_assets,
                    pblocks,
                    pw,
                    ph,
                    arbiter=arbiter,
                )
                cluster_same: set[tuple[str, str]] = set()
                for cl in clusters:
                    c_ids = sorted(str(x.get("block_id") or "") for x in cl)
                    for i in range(len(c_ids)):
                        for j in range(i + 1, len(c_ids)):
                            cluster_same.add((c_ids[i], c_ids[j]))

                cap_hard_cuts, _ = _compute_caption_attachment_hard_cuts(fig_raw_assets, pblocks, pg, pw, ph)
                idx_by_bid = {str(a.get("block_id") or ""): i for i, a in enumerate(fig_raw_assets)}

                # 1. SAME_FIGURE FUNNEL
                gt_same: set[tuple[str, str]] = set()
                for fig in teacher.get("figures") or []:
                    assets = sorted(_resolve_bid(pg, a) for a in (fig.get("asset_ids") or []))
                    for i in range(len(assets)):
                        for j in range(i + 1, len(assets)):
                            gt_same.add((assets[i], assets[j]))

                valid_same_pairs = [
                    (a, b) for (a, b) in sorted(gt_same) if a in pblock_map and b in pblock_map
                ]
                ml_same_scores: dict[tuple[str, str], float] = {}
                if valid_same_pairs:
                    scores = arbiter.score_same_figure_batch(
                        pg,
                        [(pblock_map[a], pblock_map[b]) for a, b in valid_same_pairs],
                        pblocks,
                    )
                    if scores is not None:
                        for pair, sc in zip(valid_same_pairs, scores, strict=False):
                            if sc is not None:
                                ml_same_scores[pair] = float(sc)

                for a, b in gt_same:
                    same_f["0_gold"] += 1
                    ml_p = ml_same_scores.get((a, b), -1.0)
                    if ml_p >= 0.50:
                        same_f["oracle_ml_all_gold_ge_050"] += 1
                    if not (a in fig_raw_asset_ids and b in fig_raw_asset_ids):
                        missing_parts = []
                        for x in (a, b):
                            if x not in fig_raw_asset_ids:
                                bx = pblock_map.get(x) or {}
                                missing_parts.append(f"{bx.get('raw_label','?')}/{bx.get('role','?')}")
                        same_drop_reasons[f"1_not_in_pool({'+'.join(sorted(set(missing_parts)))})"] += 1
                        continue
                    same_f["1_proposal_pool"] += 1
                    if ml_p >= 0.50:
                        same_f["1b_ml_ge_050_in_pool"] += 1

                    ba, bb = pblock_map[a], pblock_map[b]
                    ia, ib = idx_by_bid[a], idx_by_bid[b]
                    pair_idx = (min(ia, ib), max(ia, ib))
                    ab = [float(x) for x in (ba.get("bbox") or [0.0, 0.0, 0.0, 0.0])]
                    bbb = [float(x) for x in (bb.get("bbox") or [0.0, 0.0, 0.0, 0.0])]
                    h_gap = max(0.0, bbb[0] - ab[2], ab[0] - bbb[2])
                    v_gap = max(0.0, bbb[1] - ab[3], ab[1] - bbb[3])
                    has_tsep = has_text_separator(ba, bb, pblocks)
                    has_ccut = pair_idx in cap_hard_cuts
                    has_vsep = False
                    if vlayout is not None:
                        na, nb = norm_box(ba, pw, ph), norm_box(bb, pw, ph)
                        has_vsep = has_separator_between(vlayout, na, nb)
                    a_band = column_band_id(ab, pw)
                    b_band = column_band_id(bbb, pw)
                    y_ov = max(0.0, min(ab[3], bbb[3]) - max(ab[1], bbb[1])) / max(
                        min(ab[3] - ab[1], bbb[3] - bbb[1]), 1.0
                    )
                    h_thresh = max(0.03 * pw, 40.0)
                    v_thresh = max(0.08 * min(pw, ph), 40.0)
                    cross_col_veto = (
                        h_gap > 0
                        and a_band is not None
                        and b_band is not None
                        and a_band != b_band
                        and not (y_ov >= 0.65 and h_gap <= h_thresh)
                    )

                    blocked = has_tsep or has_ccut or has_vsep or cross_col_veto
                    if blocked:
                        if has_tsep:
                            same_drop_reasons["2_hard_cut_text_separator"] += 1
                        elif has_ccut:
                            same_drop_reasons["2_hard_cut_caption_attach"] += 1
                        elif has_vsep:
                            same_drop_reasons["2_hard_cut_vector_sep"] += 1
                        else:
                            same_drop_reasons["2_hard_cut_cross_col_veto"] += 1
                    else:
                        same_f["2_passed_hard_cuts"] += 1

                    eff_h = 0.14 * pw * 1.5
                    eff_v = 0.10 * ph * 1.5
                    in_window = (h_gap <= eff_h and v_gap <= eff_v) or (h_gap <= h_thresh and v_gap <= v_thresh)
                    if not blocked:
                        if in_window:
                            same_f["3_in_ml_candidate_window"] += 1
                            if ml_p >= 0.50:
                                same_f["4_ml_ge_050_in_window"] += 1
                        else:
                            same_drop_reasons["3_outside_distance_window"] += 1

                    if (a, b) in cluster_same:
                        same_f["5_clustered_seam3"] += 1
                        if (a, b) in out_same:
                            same_f["6_final_matched"] += 1
                        else:
                            same_drop_reasons["6_lost_in_passes_or_conflict"] += 1
                    elif not blocked and in_window:
                        if ml_p < 0.50:
                            same_drop_reasons["4_ml_score_below_050"] += 1
                        else:
                            same_drop_reasons["5_cluster_threshold_or_min_edge"] += 1

                # 2. CAPTION_MATCH FUNNEL
                gt_cap: set[tuple[str, str]] = set()
                for fig in teacher.get("figures") or []:
                    assets = [_resolve_bid(pg, a) for a in (fig.get("asset_ids") or [])]
                    caps = [_resolve_bid(pg, c) for c in (fig.get("caption_ids") or [])]
                    for c in caps:
                        for a in assets:
                            gt_cap.add((c, a))

                valid_cap_pairs = [
                    (c, a) for (c, a) in sorted(gt_cap) if c in pblock_map and a in pblock_map
                ]
                ml_cap_scores: dict[tuple[str, str], float] = {}
                if valid_cap_pairs:
                    scores = arbiter.score_caption_match_batch(
                        pg,
                        [(pblock_map[c], [pblock_map[a]]) for c, a in valid_cap_pairs],
                        pblocks,
                    )
                    if scores is not None:
                        for pair, sc in zip(valid_cap_pairs, scores, strict=False):
                            if sc is not None:
                                ml_cap_scores[pair] = float(sc)

                for c, a in gt_cap:
                    cap_f["0_gold"] += 1
                    ml_p = ml_cap_scores.get((c, a), -1.0)
                    if ml_p >= 0.50:
                        cap_f["oracle_ml_all_gold_ge_050"] += 1
                    a_ok = a in fig_raw_asset_ids
                    c_ok = c in fig_raw_legend_ids
                    if not (a_ok and c_ok):
                        if not a_ok and not c_ok:
                            cap_drop_reasons["1_both_missing_from_pool"] += 1
                        elif not a_ok:
                            r = str(pblock_map.get(a, {}).get("role") or "missing")
                            cap_drop_reasons[f"1_asset_not_in_fig_pool({r})"] += 1
                        else:
                            r = str(pblock_map.get(c, {}).get("role") or "missing")
                            cap_drop_reasons[f"1_caption_not_in_fig_pool({r})"] += 1
                        continue
                    cap_f["1_both_in_pool"] += 1
                    if c in fig_formal_ids:
                        cap_f["2_caption_formal_or_merged"] += 1
                    else:
                        cap_drop_reasons["2_caption_rejected_nonformal"] += 1
                    if ml_p >= 0.50:
                        cap_f["3_ml_ge_050_in_pool"] += 1
                    if (c, a) in out_cap:
                        cap_f["4_final_matched"] += 1
                    elif c in fig_formal_ids:
                        if a not in asset_to_fig_id:
                            cap_drop_reasons["4_asset_unmatched_in_passes"] += 1
                        else:
                            cap_drop_reasons["4_paired_to_wrong_fig_or_split"] += 1

                # 3. TABLE_PAIRING FUNNEL
                gt_tbl: set[tuple[str, str]] = set()
                for tbl in teacher.get("tables") or []:
                    for c in tbl.get("caption_ids") or []:
                        for a in tbl.get("asset_ids") or []:
                            gt_tbl.add((_resolve_bid(pg, c), _resolve_bid(pg, a)))

                if gt_tbl:
                    tbl_cap_ids = {
                        str(x.get("block_id") or "")
                        for x in tbl_corpus.raw_captions
                        if int(x.get("page") or 0) == pg
                    }
                    tbl_asset_ids = {
                        str(x.get("block_id") or "")
                        for x in tbl_corpus.raw_assets
                        if int(x.get("page") or 0) == pg
                    }
                    hybrid_assets = [
                        b for b in pblocks
                        if str(b.get("raw_label") or "").lower() in ("image", "figure", "chart")
                    ]
                    p_is_tbl_map: dict[str, float] = {}
                    if hybrid_assets:
                        pts = arbiter.score_assets_is_table_batch(pg, hybrid_assets, pblocks, vlayout=vlayout)
                        if pts is not None:
                            for ha, pt in zip(hybrid_assets, pts, strict=False):
                                if pt is not None:
                                    p_is_tbl_map[str(ha.get("block_id") or "")] = float(pt)

                    for c, a in gt_tbl:
                        tbl_f["0_gold"] += 1
                        c_in = c in tbl_cap_ids
                        a_in = a in tbl_asset_ids
                        if c_in:
                            tbl_f["1a_caption_in_tbl_pool"] += 1
                        if a_in:
                            tbl_f["1b_asset_in_tbl_pool"] += 1
                        if not (c_in and a_in):
                            if not c_in:
                                r = str(pblock_map.get(c, {}).get("role") or "missing")
                                tbl_drop_reasons[f"1_caption_not_in_tbl_pool({r})"] += 1
                            if not a_in:
                                r = str(pblock_map.get(a, {}).get("role") or "missing")
                                rl = str(pblock_map.get(a, {}).get("raw_label") or "missing")
                                tbl_drop_reasons[f"1_asset_not_in_tbl_pool({rl}/{r})"] += 1
                            continue
                        tbl_f["1_both_in_pool"] += 1
                        ba, bc = pblock_map[a], pblock_map[c]
                        is_native_tbl = str(ba.get("raw_label") or "").lower() == "table" or str(ba.get("role") or "") in ("table_html", "table_asset")
                        p_tbl = 1.0 if is_native_tbl else p_is_tbl_map.get(a, 0.0)
                        passes_gate = is_native_tbl or p_tbl >= 0.72
                        if passes_gate:
                            tbl_f["2_passes_precision_gate"] += 1
                        else:
                            tbl_drop_reasons[f"2_blocked_by_hybrid_gate(p={p_tbl:.2f})"] += 1
                        res_tm = score_table_match(bc, ba)
                        base_sc = float(res_tm.get("score") or 0.0)
                        if base_sc >= 0.40:
                            tbl_f["3_geom_score_ge_040"] += 1
                        elif passes_gate:
                            tbl_drop_reasons[f"3_base_geom_below_040({base_sc:.2f})"] += 1
                        if (c, a) in out_tbl:
                            tbl_f["4_final_matched"] += 1
                        elif passes_gate and base_sc >= 0.40:
                            tbl_drop_reasons["4_lost_in_table_passes_or_conflict"] += 1

                # 4. INNER_TEXT FUNNEL
                gt_inner: set[tuple[str, str]] = set()
                for fig in teacher.get("figures") or []:
                    assets = [_resolve_bid(pg, a) for a in (fig.get("asset_ids") or [])]
                    inners = [_resolve_bid(pg, t) for t in (fig.get("inner_text_ids") or [])]
                    for t in inners:
                        for a in assets:
                            gt_inner.add((t, a))

                valid_inner_pairs = [
                    (t, a) for (t, a) in sorted(gt_inner) if t in pblock_map and a in pblock_map
                ]
                ml_inner_scores: dict[tuple[str, str], float] = {}
                if valid_inner_pairs:
                    scores = arbiter._score_pair_task_batch(
                        "inner_text",
                        pg,
                        [(pblock_map[t], pblock_map[a]) for t, a in valid_inner_pairs],
                        pblocks,
                    )
                    if scores is not None:
                        for pair, sc in zip(valid_inner_pairs, scores, strict=False):
                            if sc is not None:
                                ml_inner_scores[pair] = float(sc)
                for t, a in gt_inner:
                    inner_f["0_gold"] += 1
                    ml_p = ml_inner_scores.get((t, a), -1.0)
                    if ml_p >= 0.50:
                        inner_f["oracle_ml_all_gold_ge_050"] += 1
                    if a not in asset_to_fig_id:
                        inner_drop_reasons["1_parent_asset_not_in_matched_fig"] += 1
                        continue
                    inner_f["1_parent_asset_matched"] += 1
                    if ml_p >= 0.50:
                        inner_f["1b_ml_ge_050_on_matched_asset"] += 1
                    pb_t = post_map.get(t, {})
                    was_contained = bool(pb_t.get("_figure_contained"))
                    if was_contained:
                        inner_f["2_tagged_figure_contained"] += 1
                    if (t, a) in out_inner:
                        inner_f["3_final_owned_inner_text"] += 1
                    else:
                        final_role = str(pb_t.get("role") or "missing")
                        if not was_contained:
                            inner_drop_reasons[f"2_not_contained_or_rescued(final={final_role})"] += 1
                        else:
                            inner_drop_reasons[f"3_vetoed_or_wrong_owner(final={final_role})"] += 1
        finally:
            if doc_handle is not None:
                doc_handle.close()

        if idx % 10 == 0 or idx == len(paper_keys):
            print(f"[phase0] {idx}/{len(paper_keys)} papers ({pages_evaluated} pages)", flush=True)

    timing_summary = {}
    for k, vals in timings_ms_per_page.items():
        arr = np.asarray(vals, dtype=np.float64)
        timing_summary[k] = {
            "p50_ms_per_page": round(float(np.percentile(arr, 50)), 2) if len(arr) else 0.0,
            "p95_ms_per_page": round(float(np.percentile(arr, 95)), 2) if len(arr) else 0.0,
            "mean_ms_per_page": round(float(arr.mean()), 2) if len(arr) else 0.0,
        }

    return {
        "split": split,
        "papers_evaluated": papers_evaluated,
        "pages_evaluated": pages_evaluated,
        "sealed_holdout_skipped": skipped_sealed,
        "same_figure": {
            "counts": dict(same_f),
            "recall_pct": {k: _pct(v, same_f["0_gold"]) for k, v in same_f.items()},
            "drop_reasons": dict(same_drop_reasons.most_common(12)),
        },
        "caption_match": {
            "counts": dict(cap_f),
            "recall_pct": {k: _pct(v, cap_f["0_gold"]) for k, v in cap_f.items()},
            "drop_reasons": dict(cap_drop_reasons.most_common(12)),
        },
        "table_pairing": {
            "counts": dict(tbl_f),
            "recall_pct": {k: _pct(v, tbl_f["0_gold"]) for k, v in tbl_f.items()},
            "drop_reasons": dict(tbl_drop_reasons.most_common(12)),
        },
        "inner_text": {
            "counts": dict(inner_f),
            "recall_pct": {k: _pct(v, inner_f["0_gold"]) for k, v in inner_f.items()},
            "drop_reasons": dict(inner_drop_reasons.most_common(12)),
        },
        "timing_ms_per_page": timing_summary,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="VOE Phase 0 Loss Attribution Funnel")
    parser.add_argument(
        "--som-labels",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "som_teacher_labels.jsonl",
    )
    parser.add_argument(
        "--vault-ocr-dir",
        type=Path,
        default=Path(os.environ.get("PFOCR_VAULT_OCR_DIR", "")),
    )
    parser.add_argument("--split", default="eval")
    parser.add_argument("--max-papers", type=int, default=None)
    parser.add_argument(
        "--output-json",
        type=Path,
        default=REPO_ROOT / "ml" / "outputs" / "voe_phase0_loss_attribution.json",
    )
    args = parser.parse_args()
    report = _run_phase0(
        som_labels_path=args.som_labels,
        vault_ocr_dir=args.vault_ocr_dir,
        split=args.split,
        max_papers=args.max_papers,
    )
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== PHASE 0 LOSS ATTRIBUTION SUMMARY ===")
    for task in ("same_figure", "caption_match", "table_pairing", "inner_text"):
        t = report[task]
        print(f"\n[{task}] gold={t['counts'].get('0_gold', 0)}")
        for k, v in sorted(t["counts"].items()):
            print(f"  {k:34s}: {v:5d} ({t['recall_pct'][k]:6.2f}%)")
        print("  Top drop reasons:")
        for rk, rv in t["drop_reasons"].items():
            print(f"    - {rk}: {rv}")
    print("\n[CPU Timing (ms/page)]")
    for k, tv in report["timing_ms_per_page"].items():
        print(f"  {k:28s}: p50={tv['p50_ms_per_page']:6.2f} ms | p95={tv['p95_ms_per_page']:6.2f} ms | mean={tv['mean_ms_per_page']:6.2f} ms")


if __name__ == "__main__":
    main()
