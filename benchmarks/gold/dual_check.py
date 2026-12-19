"""Dual-VLM Structural Consensus Reconciler & Gold Evaluator.

Reconciles independent predictions from two heterogeneous VLMs (e.g., Gemini +
SiliconFlow Qwen-VL) on unbiased raw-only Set-of-Mark pages into:
  - ``V2-Consensus`` blocks & objects (where VLM-A == VLM-B),
  - ``disagreement`` blocks & objects (routed to human adjudication -> ``H2``),
and scores PaperForge-ocr outputs against consensus/adjudicated Gold with
explicit tracking of swallowed headings, swallowed body blocks, collapsed figures,
and independent-ground-truth chrome suppression.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import threading
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from gold.som_renderer import load_raw_page_blocks, render_raw_som_pair  # noqa: E402
from gold.vlm_clients import GeminiVLMClient, SiliconFlowVLMClient, VLMResponse  # noqa: E402

GOLD_ROLES = (
    "paper_title",
    "frontmatter_meta",
    "heading",
    "figure_asset",
    "figure_inner_text",
    "figure_caption",
    "table_asset",
    "table_caption",
    "body_or_formula",
    "reference",
    "chrome_noise",
    "callout_box",
    "other",
    "duplicate_ghost_box",
    "uncertain",
)

_ENGINE_HEADING_ROLES = frozenset(
    {
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_heading",
        "reference_heading",
        "backmatter_heading",
    }
)
_ENGINE_FRONTMATTER_META_ROLES = frozenset(
    {
        "authors",
        "affiliation",
        "email",
        "correspondence",
        "doi",
        "keywords",
        "frontmatter_noise",
        "frontmatter_support",
        "frontmatter_heading",
        "footnote",
    }
)
_ENGINE_BODY_ROLES = frozenset(
    {
        "body_paragraph",
        "abstract_body",
        "backmatter_body",
        "display_formula",
        "formula",
        "formula_number",
    }
)
_ENGINE_CHROME_ROLES = frozenset(
    {
        "page_header",
        "page_footer",
        "watermark",
        "noise",
    }
)


_ENGINE_CALLOUT_ROLES = frozenset(
    {
        "non_body_insert",
        "structured_insert",
        "callout_box",
    }
)
_ENGINE_OTHER_ROLES = frozenset(
    {
        "author_bio_asset",
        "algorithm",
        "seal",
    }
)


def map_engine_role_to_gold(role: str) -> str:
    r = (role or "").strip()
    if r == "paper_title":
        return "paper_title"
    if r in _ENGINE_FRONTMATTER_META_ROLES:
        return "frontmatter_meta"
    if r in _ENGINE_HEADING_ROLES:
        return "heading"
    if r in {"figure_asset", "media_asset"}:
        return "figure_asset"
    if r == "figure_inner_text":
        return "figure_inner_text"
    if r in {"figure_caption", "figure_caption_candidate"}:
        return "figure_caption"
    if r in {"table_asset", "table_html"}:
        return "table_asset"
    if r in {"table_caption", "table_caption_candidate"}:
        return "table_caption"
    if r in _ENGINE_BODY_ROLES:
        return "body_or_formula"
    if r == "reference_item":
        return "reference"
    if r in _ENGINE_CHROME_ROLES:
        return "chrome_noise"
    if r in _ENGINE_CALLOUT_ROLES:
        return "callout_box"
    if r in _ENGINE_OTHER_ROLES:
        return "other"
    if r == "ocr_raw_error":
        return "duplicate_ghost_box"
    return "uncertain"


def normalize_vlm_annotation(
    parsed: Mapping[str, Any] | None,
    valid_ids: Sequence[str],
) -> dict[str, Any]:
    """Normalize raw VLM JSON into deterministic per-block roles & object sets."""
    valid_set = {str(x) for x in valid_ids}
    role_by_id: dict[str, str] = {}
    heading_levels: dict[str, str] = {}
    conflicts: list[str] = []

    def _assign(bid_raw: Any, role: str) -> None:
        bid = str(bid_raw)
        if bid not in valid_set:
            return
        prev = role_by_id.get(bid)
        if prev is not None and prev != role:
            conflicts.append(bid)
            role_by_id[bid] = "uncertain"
        else:
            role_by_id[bid] = role

    if isinstance(parsed, Mapping):
        for bid in parsed.get("paper_title_ids") or ():
            _assign(bid, "paper_title")
        for bid in parsed.get("frontmatter_meta_ids") or ():
            _assign(bid, "frontmatter_meta")
        for h in parsed.get("headings") or ():
            if isinstance(h, Mapping) and h.get("id") is not None:
                bid = str(h["id"])
                _assign(bid, "heading")
                if bid in valid_set and h.get("level"):
                    heading_levels[bid] = str(h["level"])
            elif h is not None:
                _assign(h, "heading")

        norm_figs: list[dict[str, Any]] = []
        for fig in parsed.get("figures") or ():
            if not isinstance(fig, Mapping):
                continue
            assets = sorted({str(x) for x in (fig.get("asset_ids") or ()) if str(x) in valid_set})
            inners = sorted({str(x) for x in (fig.get("inner_text_ids") or ()) if str(x) in valid_set})
            caps = sorted({str(x) for x in (fig.get("caption_ids") or ()) if str(x) in valid_set})
            for a in assets:
                _assign(a, "figure_asset")
            for t in inners:
                _assign(t, "figure_inner_text")
            for c in caps:
                _assign(c, "figure_caption")
            if assets or caps or inners:
                norm_figs.append({"asset_ids": assets, "inner_text_ids": inners, "caption_ids": caps})

        norm_tbls: list[dict[str, Any]] = []
        for tbl in parsed.get("tables") or ():
            if not isinstance(tbl, Mapping):
                continue
            assets = sorted({str(x) for x in (tbl.get("asset_ids") or ()) if str(x) in valid_set})
            caps = sorted({str(x) for x in (tbl.get("caption_ids") or ()) if str(x) in valid_set})
            for a in assets:
                _assign(a, "table_asset")
            for c in caps:
                _assign(c, "table_caption")
            if assets or caps:
                norm_tbls.append({"asset_ids": assets, "caption_ids": caps})

        for bid in parsed.get("body_or_formula_ids") or ():
            _assign(bid, "body_or_formula")
        for bid in parsed.get("reference_ids") or ():
            _assign(bid, "reference")
        for bid in parsed.get("chrome_noise_ids") or ():
            _assign(bid, "chrome_noise")
        for bid in parsed.get("callout_box_ids") or ():
            _assign(bid, "callout_box")
        for bid in parsed.get("other_ids") or ():
            _assign(bid, "other")
        for bid in parsed.get("uncertain_ids") or ():
            _assign(bid, "uncertain")
    else:
        norm_figs = []
        norm_tbls = []

    for bid in valid_set:
        role_by_id.setdefault(bid, "uncertain")

    return {
        "role_by_id": role_by_id,
        "heading_levels": heading_levels,
        "figures": norm_figs,
        "tables": norm_tbls,
        "multi_assigned_conflicts": sorted(set(conflicts)),
    }


def _figure_pair_sets(figures: Sequence[Mapping[str, Any]]) -> dict[str, set[tuple[str, str]]]:
    same_fig: set[tuple[str, str]] = set()
    inner_text: set[tuple[str, str]] = set()
    caption_match: set[tuple[str, str]] = set()
    for fig in figures:
        assets = sorted(str(a) for a in (fig.get("asset_ids") or ()))
        for i in range(len(assets)):
            for j in range(i + 1, len(assets)):
                same_fig.add((assets[i], assets[j]))
        for t in fig.get("inner_text_ids") or ():
            for a in assets:
                inner_text.add((str(t), a))
        for c in fig.get("caption_ids") or ():
            for a in assets:
                caption_match.add((str(c), a))
    return {
        "same_figure": same_fig,
        "inner_text": inner_text,
        "caption_match": caption_match,
    }


def _table_pair_set(tables: Sequence[Mapping[str, Any]]) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for tbl in tables:
        for c in tbl.get("caption_ids") or ():
            for a in tbl.get("asset_ids") or ():
                pairs.add((str(c), str(a)))
    return pairs


def reconcile_dual_vlm(
    *,
    valid_ids: Sequence[str],
    resp_a: VLMResponse,
    resp_b: VLMResponse | None = None,
    ghost_map: Mapping[str, Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Reconcile VLM-A and VLM-B annotations into V2-Consensus vs Disagreements."""
    norm_a = normalize_vlm_annotation(resp_a.parsed, valid_ids)
    has_b = resp_b is not None and resp_b.parsed is not None
    norm_b = normalize_vlm_annotation(resp_b.parsed, valid_ids) if (resp_b and resp_b.parsed) else None

    block_labels: dict[str, dict[str, Any]] = {}
    consensus_count = 0
    disagreement_count = 0
    ghost_count = 0

    for bid in sorted({str(x) for x in valid_ids}, key=lambda s: (len(s), s)):
        ra = norm_a["role_by_id"][bid]
        if norm_b is None:
            block_labels[bid] = {
                "status": "single_vlm",
                "role": ra,
                "vlm_a": ra,
                "vlm_b": None,
            }
            continue
        rb = norm_b["role_by_id"][bid]
        if ra == rb and ra != "uncertain":
            consensus_count += 1
            block_labels[bid] = {
                "status": "v2_consensus",
                "role": ra,
                "vlm_a": ra,
                "vlm_b": rb,
                "heading_level": norm_a["heading_levels"].get(bid) or norm_b["heading_levels"].get(bid),
            }
        else:
            disagreement_count += 1
            block_labels[bid] = {
                "status": "disagreement",
                "role": "uncertain",
                "vlm_a": ra,
                "vlm_b": rb,
            }

    for gid, ginfo in sorted((ghost_map or {}).items(), key=lambda kv: (len(kv[0]), kv[0])):
        gid_s = str(gid)
        if gid_s in block_labels:
            continue
        ghost_count += 1
        block_labels[gid_s] = {
            "status": "deterministic_ghost",
            "role": "duplicate_ghost_box",
            "vlm_a": "duplicate_ghost_box",
            "vlm_b": "duplicate_ghost_box",
            "ghost_meta": dict(ginfo),
        }

    # Reconcile figures & tables
    figs_a = norm_a["figures"]
    tables_a = norm_a["tables"]
    if norm_b is None:
        figs_consensus = figs_a
        figs_disagreements: list[dict[str, Any]] = []
        tables_consensus = tables_a
        tables_disagreements: list[dict[str, Any]] = []
        evidence_tier = "V1"
    else:
        sig_a = {(frozenset(f["asset_ids"]), frozenset(f["caption_ids"])): f for f in figs_a}
        sig_b = {(frozenset(f["asset_ids"]), frozenset(f["caption_ids"])): f for f in norm_b["figures"]}
        figs_consensus = []
        figs_disagreements = []
        for k in sig_a.keys() | sig_b.keys():
            if k in sig_a and k in sig_b:
                fa, fb = sig_a[k], sig_b[k]
                inners = sorted(set(fa["inner_text_ids"]) & set(fb["inner_text_ids"]))
                figs_consensus.append(
                    {
                        "asset_ids": fa["asset_ids"],
                        "caption_ids": fa["caption_ids"],
                        "inner_text_ids": inners,
                        "inner_text_disagreements": sorted(set(fa["inner_text_ids"]) ^ set(fb["inner_text_ids"])),
                    }
                )
            else:
                figs_disagreements.append(
                    {
                        "vlm_a": sig_a.get(k),
                        "vlm_b": sig_b.get(k),
                    }
                )

        tsig_a = {(frozenset(t["asset_ids"]), frozenset(t["caption_ids"])): t for t in tables_a}
        tsig_b = {(frozenset(t["asset_ids"]), frozenset(t["caption_ids"])): t for t in norm_b["tables"]}
        tables_consensus = [tsig_a[k] for k in (tsig_a.keys() & tsig_b.keys())]
        tables_disagreements = [
            {"vlm_a": tsig_a.get(k), "vlm_b": tsig_b.get(k)}
            for k in (tsig_a.keys() ^ tsig_b.keys())
        ]
        evidence_tier = "V2-Consensus"

    total = len(block_labels)
    vlm_total = total - ghost_count
    return {
        "schema_version": "2.1",
        "evidence_tier": evidence_tier,
        "annotators": {
            "vlm_a": {"provider": resp_a.provider, "model": resp_a.model, "prompt_sha256": resp_a.prompt_sha256},
            "vlm_b": (
                {"provider": resp_b.provider, "model": resp_b.model, "prompt_sha256": resp_b.prompt_sha256}
                if has_b and resp_b is not None
                else None
            ),
        },
        "agreement_stats": {
            "total_blocks": total,
            "vlm_annotated_blocks": vlm_total,
            "ghost_blocks": ghost_count,
            "consensus_blocks": consensus_count,
            "disagreement_blocks": disagreement_count,
            "agreement_rate": round(consensus_count / max(1, vlm_total), 4) if has_b else None,
        },
        "block_labels": block_labels,
        "figures_consensus": figs_consensus,
        "figures_disagreements": figs_disagreements,
        "tables_consensus": tables_consensus,
        "tables_disagreements": tables_disagreements,
    }


def _prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    prec = tp / max(1, tp + fp) if (tp + fp) > 0 else (1.0 if fn == 0 else 0.0)
    rec = tp / max(1, tp + fn) if (tp + fn) > 0 else (1.0 if fp == 0 else 0.0)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return {
        "precision": round(prec, 4),
        "recall": round(rec, 4),
        "f1": round(f1, 4),
        "tp": tp,
        "fp": fp,
        "fn": fn,
    }


def _with_masked_interval(bucket: Mapping[str, Any], masked: int) -> dict[str, Any]:
    """Attach worst-case precision accounting for masked (disagreement) preds.

    Consensus precision excludes preds touching disagreed blocks; those preds are
    neither confirmed TP nor FP, so honest precision lies in
    ``[tp / (tp + fp + masked), tp / (tp + fp)]``.
    """
    tp = int(bucket.get("tp") or 0)
    fp = int(bucket.get("fp") or 0)
    masked = int(masked)
    denom = tp + fp + masked
    precision = float(bucket.get("precision") or 0.0)
    worst = 1.0 if denom == 0 else round(tp / denom, 4)
    return {
        **dict(bucket),
        "masked_disagreement_preds": masked,
        "precision_worst_case": worst,
        "precision_interval": [worst, round(precision, 4)],
        "masked_fraction": round(masked / max(1, denom), 4),
    }



def _bootstrap_ci(
    values: Sequence[float],
    *,
    n_boot: int = 2000,
    seed: int = 20261209,
) -> list[float] | None:
    if len(values) < 2:
        return None
    rng = random.Random(seed)
    n = len(values)
    means: list[float] = []
    for _ in range(n_boot):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo = means[int(0.025 * n_boot)]
    hi = means[min(n_boot - 1, int(0.975 * n_boot))]
    return [round(lo, 4), round(hi, 4)]


def apply_gold_adjudications(
    gold_records: Sequence[Mapping[str, Any]],
    adjudications: Path | Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    """Apply append-only human/H2 adjudications to in-memory Gold records."""
    if adjudications is None:
        return [dict(r) for r in gold_records]
    if isinstance(adjudications, Path):
        if not adjudications.is_file():
            return [dict(r) for r in gold_records]
        adj_data = json.loads(adjudications.read_text(encoding="utf-8"))
    else:
        adj_data = dict(adjudications)

    entries = adj_data.get("adjudications") or {}
    out: list[dict[str, Any]] = []
    for raw_rec in gold_records:
        rec = json.loads(json.dumps(raw_rec))
        page_key = f"{rec.get('key')}:p{int(rec.get('page') or 0)}"
        patch = entries.get(page_key)
        if isinstance(patch, Mapping):
            bl = rec.setdefault("block_labels", {})
            for bid, bpatch in (patch.get("block_labels") or {}).items():
                cur = dict(bl.get(str(bid)) or {})
                cur.update(bpatch)
                bl[str(bid)] = cur
            for field_name in ("figures_consensus", "figures_disagreements", "tables_consensus", "tables_disagreements"):
                if field_name in patch:
                    rec[field_name] = json.loads(json.dumps(patch[field_name]))
            if patch.get("evidence_tier"):
                rec["evidence_tier"] = str(patch["evidence_tier"])
        out.append(rec)
    return out


def evaluate_engine_against_gold(
    *,
    gold_records: Sequence[Mapping[str, Any]],
    results_by_key: Mapping[str, Mapping[str, Any]],
    include_missing: bool = False,
) -> dict[str, Any]:
    """Evaluate PaperForge-ocr outputs against V2-Consensus / H2 gold records."""
    gold_eval_roles = [r for r in GOLD_ROLES if r not in {"uncertain", "duplicate_ghost_box"}]
    cls_counts: dict[str, list[int]] = {r: [0, 0, 0] for r in gold_eval_roles}  # tp, fp, fn
    confusion: dict[str, Counter[str]] = defaultdict(Counter)

    heading_total = heading_survived = 0
    swallowed_headings: list[dict[str, Any]] = []

    body_total = body_survived = body_swallowed = body_broad_swallowed = 0
    swallowed_bodies: list[dict[str, Any]] = []

    chrome_total = chrome_suppressed = chrome_leaked = 0
    ghost_total = ghost_suppressed = ghost_leaked = 0

    fig_same = [0, 0, 0]
    fig_inner = [0, 0, 0]
    fig_cap = [0, 0, 0]
    tbl_pair = [0, 0, 0]
    comp_fig = [0, 0, 0]
    masked_preds = {
        "same_figure": 0,
        "inner_text": 0,
        "caption_match": 0,
        "table_pairing": 0,
        "complete_figure": 0,
    }

    # Compact disagreement concentration over all supplied gold records.
    _dis_pair_counts: Counter[tuple[str, str]] = Counter()
    for _rec in gold_records:
        for _info in ((_rec.get("block_labels") or {}).values() if isinstance(_rec.get("block_labels"), Mapping) else ()):
            if isinstance(_info, Mapping) and str(_info.get("status") or "") == "disagreement":
                _dis_pair_counts[
                    (str(_info.get("vlm_a") or "uncertain"), str(_info.get("vlm_b") or "uncertain"))
                ] += 1
    _dis_total = sum(_dis_pair_counts.values())
    disagreement_summary = {
        "total_disagreement_blocks": _dis_total,
        "total": _dis_total,
        "top_pairs": [
            {"vlm_a_role": a, "vlm_b_role": b, "count": c}
            for (a, b), c in sorted(_dis_pair_counts.items(), key=lambda kv: (-kv[1], kv[0]))[:10]
        ],
        "by_pair": {f"{a}|{b}": c for (a, b), c in sorted(_dis_pair_counts.items())},
    }

    per_doc_heading_recalls: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    per_doc_body_recalls: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    pages_evaluated = 0
    evidence_tiers: Counter[str] = Counter()

    for rec in gold_records:
        key = str(rec.get("key") or "")
        pg = int(rec.get("page") or 0)
        res = results_by_key.get(key)
        if not res or res.get("status") != "ok":
            continue

        pages_evaluated += 1
        evidence_tiers[str(rec.get("evidence_tier") or "V2-Consensus")] += 1
        emitted = {(int(epg), str(ebid)) for epg, ebid in (res.get("emitted_block_keys") or ())}
        by_id = {
            str(b.get("block_id") or ""): b
            for b in (res.get("blocks") or ())
            if int(b.get("page") or 0) == pg
        }

        is_legacy_v20 = str(rec.get("schema_version") or "2.0") == "2.0"
        block_labels = rec.get("block_labels") or {}
        for bid, info in block_labels.items():
            status = str(info.get("status") or "")
            if status not in {"v2_consensus", "h2_adjudicated", "h1_adjudicated", "single_vlm", "deterministic_ghost"}:
                continue
            gt_role = str(info.get("role") or "uncertain")
            if gt_role == "uncertain":
                continue
            blk = by_id.get(str(bid))
            if blk is None:
                if not include_missing:
                    continue
                blk = {
                    "page": pg,
                    "block_id": str(bid),
                    "role": "__missing__",
                    "render_default": False,
                }
            pred_role = map_engine_role_to_gold(str(blk.get("role") or ""))
            if is_legacy_v20 and pred_role == "callout_box":
                pred_role = "other"
            if gt_role == "duplicate_ghost_box":
                ghost_total += 1
                if (pg, str(bid)) not in emitted:
                    ghost_suppressed += 1
                else:
                    ghost_leaked += 1
                continue
            confusion[gt_role][pred_role] += 1
            if gt_role == pred_role:
                cls_counts[gt_role][0] += 1
            else:
                cls_counts[gt_role][2] += 1
                if pred_role in cls_counts:
                    cls_counts[pred_role][1] += 1

            is_emitted = (pg, str(bid)) in emitted
            is_consumed = bool(blk.get("_object_consumed"))
            eng_role = str(blk.get("role") or "")
            # `abstract_heading` is synthetically emitted as `## Abstract` when abstract_body exists
            is_synthetic_abstract_heading = (
                eng_role == "abstract_heading"
                and not is_consumed
                and any(
                    str(ob.get("role") or "") == "abstract_body"
                    and (int(ob.get("page") or 0), str(ob.get("block_id") or "")) in emitted
                    for ob in (res.get("blocks") or ())
                )
            )

            if gt_role == "heading":
                heading_total += 1
                per_doc_heading_recalls[key][1] += 1
                if (is_emitted and not is_consumed) or is_synthetic_abstract_heading:
                    heading_survived += 1
                    per_doc_heading_recalls[key][0] += 1
                else:
                    swallowed_headings.append(
                        {
                            "key": key,
                            "page": pg,
                            "block_id": str(bid),
                            "pred_role": str(blk.get("role") or ""),
                            "object_consumed": is_consumed,
                            "owner_id": blk.get("_object_owner_id"),
                        }
                    )
            elif gt_role == "body_or_formula":
                body_total += 1
                per_doc_body_recalls[key][1] += 1
                if is_emitted and not is_consumed:
                    body_survived += 1
                    per_doc_body_recalls[key][0] += 1
                if is_consumed or str(blk.get("role") or "") == "figure_inner_text":
                    body_swallowed += 1
                    swallowed_bodies.append(
                        {
                            "key": key,
                            "page": pg,
                            "block_id": str(bid),
                            "pred_role": str(blk.get("role") or ""),
                            "object_consumed": is_consumed,
                        }
                    )
                # Broad (SoM-comparable): consumed, non-body role, not emitted, or render_default=False.
                if (
                    is_consumed
                    or not is_emitted
                    or not blk.get("render_default", True)
                    or pred_role != "body_or_formula"
                ):
                    body_broad_swallowed += 1
            elif gt_role == "chrome_noise":
                chrome_total += 1
                if not is_emitted:
                    chrome_suppressed += 1
                else:
                    chrome_leaked += 1

        # Object-level scoring (mask blocks/objects with Dual-VLM disagreements)
        disagreed_block_ids = {
            str(bid)
            for bid, info in (rec.get("block_labels") or {}).items()
            if str(info.get("status") or "") == "disagreement"
        }
        gt_figs = rec.get("figures_consensus") or ()
        gt_fig_sets = _figure_pair_sets(gt_figs)
        fig_disagree_ids: set[str] = set(disagreed_block_ids)
        for d in rec.get("figures_disagreements") or ():
            if not isinstance(d, Mapping):
                continue
            for side in ("vlm_a", "vlm_b"):
                sub = d.get(side)
                if isinstance(sub, Mapping):
                    for k_ids in ("asset_ids", "caption_ids", "inner_text_ids"):
                        fig_disagree_ids.update(str(x) for x in (sub.get(k_ids) or ()))
        inner_disagree_ids: set[str] = set()
        for f in gt_figs:
            if isinstance(f, Mapping):
                inner_disagree_ids.update(str(x) for x in (f.get("inner_text_disagreements") or ()))

        pred_figs = [
            {
                "asset_ids": [str(ma.get("block_id")) for ma in (f.get("matched_assets") or ()) if int(ma.get("page") or f.get("page") or 0) == pg],
                "inner_text_ids": [
                    str(b.get("block_id"))
                    for b in by_id.values()
                    if b.get("_object_owner_id") == f.get("figure_id") and b.get("_object_owner_role") == "inner_text"
                ],
                "caption_ids": list(
                    dict.fromkeys(
                        [
                            *(
                                [str(f["legend_block_id"])]
                                if f.get("legend_block_id") is not None and int(f.get("legend_page") or f.get("page") or 0) == pg
                                else []
                            ),
                            *(
                                str(x)
                                for x in (
                                    f.get("legend_block_ids")
                                    or f.get("caption_block_ids")
                                    or f.get("caption_ids")
                                    or ()
                                )
                                if x is not None and int(f.get("legend_page") or f.get("page") or 0) == pg
                            ),
                        ]
                    )
                ),
            }
            for f in ((res.get("figures") or {}).get("matched_figures") or ())
            if int(f.get("page") or 0) == pg
            or any(int(ma.get("page") or 0) == pg for ma in (f.get("matched_assets") or ()))
        ]
        pred_fig_sets = _figure_pair_sets(pred_figs)

        for bucket, k in ((fig_same, "same_figure"), (fig_inner, "inner_text"), (fig_cap, "caption_match")):
            p_s, g_s = pred_fig_sets[k], gt_fig_sets[k]
            mask = fig_disagree_ids | inner_disagree_ids if k == "inner_text" else fig_disagree_ids
            raw_fp = p_s - g_s
            valid_fp = {pair for pair in raw_fp if pair[0] not in mask and pair[1] not in mask}
            masked_preds[k] += len(raw_fp) - len(valid_fp)
            bucket[0] += len(p_s & g_s)
            bucket[1] += len(valid_fp)
            bucket[2] += len(g_s - p_s)
        # Complete-figure exact match: (frozenset(assets), frozenset(captions)), 1-to-1.
        gt_complete = [
            (frozenset(str(a) for a in (f.get("asset_ids") or ())), frozenset(str(c) for c in (f.get("caption_ids") or ())))
            for f in gt_figs
            if isinstance(f, Mapping) and (f.get("asset_ids") or ())
        ]
        pred_complete = [
            (frozenset(pf["asset_ids"]), frozenset(pf["caption_ids"]))
            for pf in pred_figs
            if pf.get("asset_ids")
        ]
        _matched_gt: set[int] = set()
        _comp_tp = 0
        for _p_item in pred_complete:
            _hit = next(
                (gi for gi, g_item in enumerate(gt_complete) if gi not in _matched_gt and _p_item == g_item),
                None,
            )
            if _hit is not None:
                _matched_gt.add(_hit)
                _comp_tp += 1
            elif (_p_item[0] | _p_item[1]) & fig_disagree_ids:
                masked_preds["complete_figure"] += 1
            else:
                comp_fig[1] += 1
        comp_fig[0] += _comp_tp
        comp_fig[2] += len(gt_complete) - _comp_tp

        gt_tbls = _table_pair_set(rec.get("tables_consensus") or ())
        tbl_disagree_ids: set[str] = set(disagreed_block_ids)
        for d in rec.get("tables_disagreements") or ():
            if not isinstance(d, Mapping):
                continue
            for side in ("vlm_a", "vlm_b"):
                sub = d.get(side)
                if isinstance(sub, Mapping):
                    for k_ids in ("asset_ids", "caption_ids"):
                        tbl_disagree_ids.update(str(x) for x in (sub.get(k_ids) or ()))

        def _tbl_page_of(obj: Mapping[str, Any], tbl: Mapping[str, Any], *keys: str) -> int:
            for _k in keys:
                if obj.get(_k) is not None:
                    return int(obj.get(_k) or 0)  # type: ignore[arg-type]
            return int(tbl.get("page") or 0)

        pred_tbl_objs: list[dict[str, Any]] = []
        for _t in ((res.get("tables") or {}).get("tables") or ()):
            if not isinstance(_t, Mapping):
                continue
            _assets: list[str] = []
            _caps: list[str] = []
            if _t.get("asset_block_id") is not None and _tbl_page_of(_t, _t, "asset_page", "page") == pg:
                _assets.append(str(_t["asset_block_id"]))
            for _x in (_t.get("asset_block_ids") or ()):
                if _x is not None and int(_t.get("asset_page") or _t.get("page") or 0) == pg:
                    _assets.append(str(_x))
            if _t.get("caption_block_id") is not None and int(_t.get("page") or 0) == pg:
                _caps.append(str(_t["caption_block_id"]))
            for _key in ("caption_block_ids", "caption_ids", "continuation_ids", "continuation_caption_ids"):
                for _x in (_t.get(_key) or ()):
                    if _x is not None and int(_t.get("page") or 0) == pg:
                        _caps.append(str(_x))
            for _seg in (_t.get("segments") or ()):
                if not isinstance(_seg, Mapping):
                    continue
                _seg_pg = _tbl_page_of(_seg, _t, "page", "asset_page")
                if _seg_pg != pg:
                    continue
                if _seg.get("asset_block_id") is not None:
                    _assets.append(str(_seg["asset_block_id"]))
                for _x in (_seg.get("asset_block_ids") or ()):
                    if _x is not None:
                        _assets.append(str(_x))
                if _seg.get("caption_block_id") is not None:
                    _caps.append(str(_seg["caption_block_id"]))
                for _key in ("caption_block_ids", "caption_ids", "continuation_ids"):
                    for _x in (_seg.get(_key) or ()):
                        if _x is not None:
                            _caps.append(str(_x))
            pred_tbl_objs.append(
                {"asset_ids": list(dict.fromkeys(_assets)), "caption_ids": list(dict.fromkeys(_caps))}
            )
        pred_tbls = _table_pair_set(pred_tbl_objs)
        raw_tbl_fp = pred_tbls - gt_tbls
        valid_tbl_fp = {pair for pair in raw_tbl_fp if pair[0] not in tbl_disagree_ids and pair[1] not in tbl_disagree_ids}
        masked_preds["table_pairing"] += len(raw_tbl_fp) - len(valid_tbl_fp)
        tbl_pair[0] += len(pred_tbls & gt_tbls)
        tbl_pair[1] += len(valid_tbl_fp)
        tbl_pair[2] += len(gt_tbls - pred_tbls)

    per_class = {r: _prf(*cls_counts[r]) for r in gold_eval_roles if sum(cls_counts[r]) > 0}
    macro_f1 = round(sum(v["f1"] for v in per_class.values()) / max(1, len(per_class)), 4)

    doc_h_rates = [ok / tot for ok, tot in per_doc_heading_recalls.values() if tot > 0]
    doc_b_rates = [ok / tot for ok, tot in per_doc_body_recalls.values() if tot > 0]

    return {
        "evidence_tiers": dict(evidence_tiers),
        "papers_evaluated": len({str(r.get("key") or "") for r in gold_records if results_by_key.get(str(r.get("key") or ""), {}).get("status") == "ok"}),
        "pages_evaluated": pages_evaluated,
        "macro_f1": macro_f1,
        "per_class": per_class,
        "heading_survival": {
            "total": heading_total,
            "survived": heading_survived,
            "recall": round(heading_survived / max(1, heading_total), 4),
            "doc_bootstrap_95ci": _bootstrap_ci(doc_h_rates),
            "swallowed_examples": swallowed_headings[:20],
        },
        "body_survival": {
            "total": body_total,
            "survived": body_survived,
            "recall": round(body_survived / max(1, body_total), 4),
            "false_swallowed": body_swallowed,
            "false_swallow_rate": round(body_swallowed / max(1, body_total), 4),
            "broad_swallowed": body_broad_swallowed,
            "broad_swallow_rate": round(body_broad_swallowed / max(1, body_total), 4),
            "doc_bootstrap_95ci": _bootstrap_ci(doc_b_rates),
            "swallowed_examples": swallowed_bodies[:20],
        },
        "independent_chrome_suppression": {
            "total_gt_chrome": chrome_total,
            "suppressed": chrome_suppressed,
            "leaked": chrome_leaked,
            "suppression_rate": round(chrome_suppressed / max(1, chrome_total), 4),
        },
        "duplicate_ghost_suppression": {
            "total_ghosts": ghost_total,
            "suppressed": ghost_suppressed,
            "leaked": ghost_leaked,
            "suppression_rate": round(ghost_suppressed / max(1, ghost_total), 4),
        },
        "visual_objects": {
            "same_figure": _with_masked_interval(_prf(*fig_same), masked_preds["same_figure"]),
            "inner_text": _with_masked_interval(_prf(*fig_inner), masked_preds["inner_text"]),
            "caption_match": _with_masked_interval(_prf(*fig_cap), masked_preds["caption_match"]),
            "table_pairing": _with_masked_interval(_prf(*tbl_pair), masked_preds["table_pairing"]),
            "complete_figure": _with_masked_interval(_prf(*comp_fig), masked_preds["complete_figure"]),
        },
        "disagreement_summary": disagreement_summary,
        "confusion_matrix": {gt: dict(cnt) for gt, cnt in confusion.items()},
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Raw-Only Dual-VLM Consensus Structural Gold Annotation.")
    parser.add_argument("--vault-ocr-dir", type=Path, default=Path(os.environ["PFOCR_VAULT_OCR_DIR"]) if os.environ.get("PFOCR_VAULT_OCR_DIR") else None)
    parser.add_argument("--zotero-storage-dir", type=Path, default=Path(os.environ["PFOCR_ZOTERO_STORAGE"]) if os.environ.get("PFOCR_ZOTERO_STORAGE") else None)
    parser.add_argument("--db-path", type=Path, default=Path(os.environ["PFOCR_DB_PATH"]) if os.environ.get("PFOCR_DB_PATH") else None)
    parser.add_argument("--targets-json", type=Path, required=True, help="JSON list, corpus JSON (targets), or anomaly_miner JSON (candidates).")
    parser.add_argument("--out-jsonl", type=Path, required=True, help="Output dual-VLM consensus JSONL.")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--workers", type=int, default=4, help="Concurrent page workers.")
    parser.add_argument("--pace-sec", type=float, default=0.3)
    parser.add_argument("--single-vlm-ok", action="store_true", help="Allow running Gemini alone if SILICONFLOW_API_KEY is unset.")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    if args.vault_ocr_dir is None or not args.vault_ocr_dir.is_dir():
        print("Skipped: --vault-ocr-dir (or PFOCR_VAULT_OCR_DIR) is required.", file=sys.stderr)
        return 0

    from eval_migration_vs_legacy import build_db_pdf_map, resolve_pdf_for_key  # noqa: E402

    gemini = GeminiVLMClient()
    sf_client: SiliconFlowVLMClient | None = None
    if os.environ.get("SILICONFLOW_API_KEY", "").strip():
        sf_client = SiliconFlowVLMClient()
    elif not args.single_vlm_ok:
        print("ERROR: SILICONFLOW_API_KEY not set (pass --single-vlm-ok for Gemini-only dry run).", file=sys.stderr)
        return 2

    raw_targets = json.loads(args.targets_json.read_text(encoding="utf-8"))
    if isinstance(raw_targets, dict):
        targets = raw_targets.get("targets") or raw_targets.get("candidates") or []
    else:
        targets = raw_targets
    targets = list(targets or [])[: args.limit]
    db_map = build_db_pdf_map(args.db_path)

    done: set[tuple[str, int]] = set()
    if args.out_jsonl.is_file():
        for ln in args.out_jsonl.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                obj = json.loads(ln)
                done.add((str(obj["key"]), int(obj["page"])))

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    pending = [
        (idx, item)
        for idx, item in enumerate(targets, 1)
        if (str(item["key"]), int(item["page"])) not in done
    ]
    write_lock = threading.Lock()
    render_lock = threading.Lock()
    saved = 0

    def _process_one(idx: int, item: dict[str, Any]) -> dict[str, Any] | None:
        key = str(item["key"])
        pg = int(item["page"])
        pdf_p = resolve_pdf_for_key(key, args.vault_ocr_dir, args.zotero_storage_dir, db_map)
        if pdf_p is None:
            print(f"[{idx}/{len(targets)}] SKIP {key} p{pg}: pdf not found", file=sys.stderr, flush=True)
            return None
        raw_blocks = load_raw_page_blocks(args.vault_ocr_dir / key / "canonical" / "blocks.raw.jsonl", pg)
        with render_lock:
            rendered = render_raw_som_pair(pdf_path=pdf_p, page_num=pg, raw_blocks=raw_blocks)
        if rendered is None or len(rendered.manifest) < 2:
            print(
                f"[{idx}/{len(targets)}] SKIP {key} p{pg}: render={rendered is not None} manifest={len(rendered.manifest) if rendered else 0}",
                file=sys.stderr,
                flush=True,
            )
            return None

        with ThreadPoolExecutor(max_workers=2) as pair_pool:
            fut_a = pair_pool.submit(
                gemini.annotate_page,
                clean_jpeg_b64=rendered.clean_jpeg_b64,
                som_jpeg_b64=rendered.som_jpeg_b64,
                manifest=rendered.manifest,
            )
            fut_b = (
                pair_pool.submit(
                    sf_client.annotate_page,
                    clean_jpeg_b64=rendered.clean_jpeg_b64,
                    som_jpeg_b64=rendered.som_jpeg_b64,
                    manifest=rendered.manifest,
                )
                if sf_client is not None
                else None
            )
            resp_a = fut_a.result()
            resp_b = fut_b.result() if fut_b is not None else None

        if resp_a.parsed is None:
            print(f"[{idx}/{len(targets)}] FAIL Gemini {key} p{pg}: {resp_a.status}", file=sys.stderr, flush=True)
            return None
        if resp_b is not None and resp_b.parsed is None:
            print(f"[{idx}/{len(targets)}] WARN SiliconFlow {key} p{pg}: {resp_b.status}", file=sys.stderr, flush=True)

        valid_ids = [m["id"] for m in rendered.manifest]
        reconciled = reconcile_dual_vlm(
            valid_ids=valid_ids,
            resp_a=resp_a,
            resp_b=resp_b,
            ghost_map=rendered.ghost_map,
        )
        all_block_ids = sorted(set(valid_ids) | set(rendered.ghost_map.keys()), key=lambda s: (len(s), s))
        record = {
            "key": key,
            "page": pg,
            "stratum": item.get("stratum") or item.get("reason") or "sampled",
            "block_ids": all_block_ids,
            **reconciled,
        }
        if args.pace_sec > 0:
            time.sleep(args.pace_sec)
        return {"idx": idx, "record": record}

    with args.out_jsonl.open("a", encoding="utf-8") as fh:
        with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
            futs = [pool.submit(_process_one, idx, item) for idx, item in pending]
            for fut in as_completed(futs):
                res_obj = fut.result()
                if res_obj is None:
                    continue
                record = res_obj["record"]
                idx = res_obj["idx"]
                key, pg = str(record["key"]), int(record["page"])
                with write_lock:
                    fh.write(json.dumps(record, ensure_ascii=False) + "\n")
                    fh.flush()
                    done.add((key, pg))
                    saved += 1
                ag = record["agreement_stats"]
                print(
                    f"[{idx}/{len(targets)}] {key} p{pg} tier={record['evidence_tier']} "
                    f"consensus={ag['consensus_blocks']}/{ag['total_blocks']} dis={ag['disagreement_blocks']}",
                    flush=True,
                )

    print(f"Saved {saved} new dual-VLM pages (total={len(done)}) -> {args.out_jsonl}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
