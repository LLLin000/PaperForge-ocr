"""Maintained Standard Visual Conversion Benchmark Runner.

Runs live PaperForge-ocr (`PdfiumBackend`) over a curated structural-archetype
corpus, evaluates:
  1. Dual-VLM (`V2-Consensus` / `H2`) Gold accuracy:
     - Heading Survival Recall & Swallowed Headings
     - Body Prose Recall & False Body-Swallow Rate
     - Independent-GT Chrome Suppression Rate
     - Figure Grouping / inner_text / Caption Pairing / Table Pairing F1
     - Per-Stratum Breakdown + Paper-Level Bootstrap 95% CI
  2. Layer 1 Zero-API Anti-Swallow Gate & `audit_bundle_consistency` (`I1`)
  3. Optional `arbiter_mode` Ablation (`off` / `geom_only` / `hybrid`)
  4. Visual HTML Error Gallery with rendered PDF page overlays for every failure

Emits sanitized public JSON + Markdown reports (zero personal paths, zero Zotero
keys, zero paper titles, zero API keys).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
SRC_ROOT = REPO_ROOT / "src"
for p in (BENCH_DIR, SRC_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from eval_migration_vs_legacy import build_db_pdf_map, resolve_pdf_for_key  # noqa: E402
from gold.anti_swallow import (  # noqa: E402
    aggregate_anti_swallow_reports,
    audit_bundle_anti_swallow,
    run_arbiter_mode_ablation,
)
from gold.dual_check import apply_gold_adjudications, evaluate_engine_against_gold  # noqa: E402
from gold.error_gallery import write_error_gallery  # noqa: E402
from gold.manifest import assert_manifest_hygiene, build_run_manifest  # noqa: E402
from gold.som_renderer import load_raw_page_blocks, render_raw_som_pair  # noqa: E402


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def run_visual_benchmark(
    *,
    corpus: dict[str, Any],
    gold_records: list[dict[str, Any]],
    vault_ocr_dir: Path | None = None,
    zotero_storage_dir: Path | None = None,
    db_path: Path | None = None,
    ablate_arbiter: bool = False,
    gallery_html_out: Path | None = None,
) -> dict[str, Any]:
    """Run live PaperForge-ocr over ``corpus`` and score against ``gold_records``."""
    from paperforge_ocr.runtime import EngineOptions, parse_document  # noqa: E402

    db_map = build_db_pdf_map(db_path) if db_path else {}
    raw_papers = list(corpus.get("papers") or ())
    papers: list[dict[str, Any]] = []
    for p in raw_papers:
        key = str(p["key"])
        raw_p = Path(p["raw_jsonl"]) if p.get("raw_jsonl") else (
            vault_ocr_dir / key / "canonical" / "blocks.raw.jsonl" if vault_ocr_dir else None
        )
        pdf_p = Path(p["pdf_path"]) if p.get("pdf_path") else (
            resolve_pdf_for_key(key, vault_ocr_dir, zotero_storage_dir, db_map) if vault_ocr_dir else None
        )
        papers.append(
            {
                **p,
                "raw_jsonl": str(raw_p) if raw_p else "",
                "pdf_path": str(pdf_p) if pdf_p else "",
            }
        )
    key_to_doc_id = {str(p["key"]): str(p["doc_id"]) for p in papers}
    key_to_paper = {str(p["key"]): p for p in papers}

    opts = EngineOptions(
        arbiter_mode="hybrid",
        pdf_backend="pdfium",
        materialize_assets=False,
        export_markdown=True,
    )

    results_by_key: dict[str, dict[str, Any]] = {}
    anti_swallow_reports: list[dict[str, Any]] = []
    consistency_pass = 0
    crash_free = 0

    with tempfile.TemporaryDirectory(prefix="pfocr_visbench_") as tmp_str:
        tmp_root = Path(tmp_str)
        for idx, paper in enumerate(papers):
            key = str(paper["key"])
            doc_id = str(paper["doc_id"])
            raw_rows = _read_jsonl(Path(paper["raw_jsonl"]))
            pdf_p = Path(paper["pdf_path"]) if paper.get("pdf_path") else None
            has_pdf = bool(pdf_p and pdf_p.is_file())
            bdir = tmp_root / doc_id
            try:
                res = parse_document(
                    raw_rows,
                    bdir,
                    doc_id=doc_id,
                    pdf_path=pdf_p if has_pdf else None,
                    options=opts,
                )
                crash_free += 1
                if res.consistency.passed:
                    consistency_pass += 1
                anti_swallow_reports.append(audit_bundle_anti_swallow(bdir, paper_id=doc_id))

                sblocks = _read_jsonl(bdir / "derived" / "blocks.structured.jsonl")
                fig_inv = json.loads((bdir / "derived" / "figure_inventory.json").read_text(encoding="utf-8"))
                tbl_inv = json.loads((bdir / "derived" / "table_inventory.json").read_text(encoding="utf-8"))
                rmap = json.loads((bdir / "exports" / "render-map.json").read_text(encoding="utf-8"))
                emitted_keys = [
                    [int(eb.get("page") or 0), str(eb.get("block_id") or "")]
                    for eb in (rmap.get("emitted_blocks") or ())
                    if isinstance(eb, dict) and eb.get("block_id") is not None
                ]
                results_by_key[key] = {
                    "status": "ok",
                    "blocks": sblocks,
                    "figures": fig_inv,
                    "tables": tbl_inv,
                    "emitted_block_keys": emitted_keys,
                }
            except Exception as exc:
                results_by_key[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

            if (idx + 1) % 10 == 0 or idx + 1 == len(papers):
                print(f"[visbench] parsed {idx + 1}/{len(papers)} papers", flush=True)

    anti_swallow_summary = aggregate_anti_swallow_reports(anti_swallow_reports)
    overall_gold = evaluate_engine_against_gold(gold_records=gold_records, results_by_key=results_by_key)

    # Per-stratum Gold breakdown
    gold_by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        gold_by_stratum[str(rec.get("stratum") or "unknown")].append(rec)
    by_stratum: dict[str, Any] = {}
    for st, recs in sorted(gold_by_stratum.items()):
        by_stratum[st] = evaluate_engine_against_gold(gold_records=recs, results_by_key=results_by_key)

    # Per-split Gold breakdown (dev vs sealed_holdout when corpus defines splits)
    gold_by_split: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        sp = str((key_to_paper.get(str(rec.get("key") or "")) or {}).get("split") or "")
        if sp:
            gold_by_split[sp].append(rec)
    by_split: dict[str, Any] = {}
    for sp, recs in sorted(gold_by_split.items()):
        by_split[sp] = evaluate_engine_against_gold(gold_records=recs, results_by_key=results_by_key)

    # Sanitize swallowed examples (replace raw Zotero key with anonymous doc_id)
    for sec_name in ("heading_survival", "body_survival"):
        examples = overall_gold.get(sec_name, {}).get("swallowed_examples") or []
        for ex in examples:
            ex["doc_id"] = key_to_doc_id.get(str(ex.pop("key", "")), "unknown")

    # Build Visual Error Gallery (local HTML with PDF page render + SVG overlays)
    if gallery_html_out is not None:
        gallery_entries: list[dict[str, Any]] = []
        # Map (key, page) -> gold record
        gold_map = {(str(r["key"]), int(r["page"])): r for r in gold_records}
        # Collect pages with any engine swallow/failure or VLM disagreement
        interesting_pages: list[tuple[str, int, str, list[str], list[dict[str, Any]]]] = []
        seen_pages: set[tuple[str, int]] = set()

        for rec in gold_records:
            key = str(rec["key"])
            pg = int(rec["page"])
            res = results_by_key.get(key)
            if not res or res.get("status") != "ok":
                continue
            emitted = {(int(epg), str(ebid)) for epg, ebid in (res.get("emitted_block_keys") or ())}
            by_id = {str(b["block_id"]): b for b in res["blocks"] if int(b.get("page") or 0) == pg}
            hi_ids: list[str] = []
            tags: list[str] = []
            notes: list[dict[str, Any]] = []
            blabels: dict[str, dict[str, Any]] = {}

            for bid, info in (rec.get("block_labels") or {}).items():
                blk = by_id.get(str(bid), {})
                erole = str(blk.get("role") or "")
                merged_info = {**info, "engine_role": erole}
                blabels[str(bid)] = merged_info
                gt_role = str(info.get("role") or "")
                status = str(info.get("status") or "")
                if status == "v2_consensus":
                    is_synth_abs = (
                        erole == "abstract_heading"
                        and not blk.get("_object_consumed")
                        and any(
                            str(ob.get("role") or "") == "abstract_body"
                            and (int(ob.get("page") or 0), str(ob.get("block_id") or "")) in emitted
                            for ob in res["blocks"]
                        )
                    )
                    if gt_role == "heading" and not is_synth_abs and ((pg, str(bid)) not in emitted or blk.get("_object_consumed")):
                        hi_ids.append(str(bid))
                        tags.append("swallowed_heading")
                        notes.append({"issue": "swallowed_heading", "block_id": bid, "engine_role": erole, "text": str(blk.get("text") or "")[:90]})
                    elif gt_role == "body_or_formula" and (blk.get("_object_consumed") or erole == "figure_inner_text"):
                        hi_ids.append(str(bid))
                        tags.append("swallowed_body")
                        notes.append({"issue": "swallowed_body", "block_id": bid, "engine_role": erole, "text": str(blk.get("text") or "")[:90]})
                    elif gt_role == "chrome_noise" and (pg, str(bid)) in emitted:
                        hi_ids.append(str(bid))
                        tags.append("leaked_chrome")
                        notes.append({"issue": "leaked_chrome", "block_id": bid, "engine_role": erole, "text": str(blk.get("text") or "")[:90]})

            if hi_ids:
                seen_pages.add((key, pg))
                interesting_pages.append((key, pg, "P0" if "swallowed_heading" in tags else "P1", sorted(set(tags)), notes))

        for key, pg, sev, tags, notes in interesting_pages[:30]:
            paper = key_to_paper.get(key)
            rec = gold_map.get((key, pg), {})
            clean_b64 = ""
            manifest: list[dict[str, Any]] = []
            if paper:
                raw_blks = load_raw_page_blocks(Path(paper["raw_jsonl"]), pg)
                rendered = render_raw_som_pair(pdf_path=Path(paper["pdf_path"]), page_num=pg, raw_blocks=raw_blks, dpi=110.0)
                if rendered:
                    clean_b64 = rendered.clean_jpeg_b64
                    manifest = rendered.manifest
            by_id_map = {
                str(b["block_id"]): b
                for b in (results_by_key.get(key, {}).get("blocks") or ())
                if int(b.get("page") or 0) == pg
            }
            blabels = {
                str(bid): {**info, "engine_role": str(by_id_map.get(str(bid), {}).get("role") or "")}
                for bid, info in (rec.get("block_labels") or {}).items()
            }
            gallery_entries.append(
                {
                    "key": key_to_doc_id.get(key, "doc"),
                    "page": pg,
                    "severity": sev,
                    "tags": tags,
                    "clean_jpeg_b64": clean_b64,
                    "manifest": manifest,
                    "block_labels": blabels,
                    "highlight_ids": [str(n["block_id"]) for n in notes if "block_id" in n],
                    "notes": notes,
                }
            )
        write_error_gallery(
            gallery_html_out,
            gallery_entries,
            title="PaperForge-ocr Visual Conversion Benchmark Error Gallery",
            summary={
                "papers": len(papers),
                "pages_scored": overall_gold["pages_evaluated"],
                "heading_recall": overall_gold["heading_survival"]["recall"],
                "body_recall": overall_gold["body_survival"]["recall"],
                "anti_swallow_pass_rate": anti_swallow_summary["all_pass_rate"],
            },
        )

    ablation = None
    if ablate_arbiter and papers:
        ablation_items = [
            {
                "paper_id": p["doc_id"],
                "raw_jsonl": p["raw_jsonl"],
                "pdf_path": p["pdf_path"],
            }
            for p in papers[: min(15, len(papers))]
        ]
        ablation = run_arbiter_mode_ablation(ablation_items)

    # Agreement stats across Dual-VLM records
    total_all_blocks = sum((r.get("agreement_stats") or {}).get("total_blocks", 0) for r in gold_records)
    ghost_blocks = sum((r.get("agreement_stats") or {}).get("ghost_blocks", 0) for r in gold_records)
    total_vlm_blocks = sum(
        (r.get("agreement_stats") or {}).get("vlm_annotated_blocks", (r.get("agreement_stats") or {}).get("total_blocks", 0))
        for r in gold_records
    )
    consensus_vlm_blocks = sum((r.get("agreement_stats") or {}).get("consensus_blocks", 0) for r in gold_records)
    disagreement_vlm_blocks = sum((r.get("agreement_stats") or {}).get("disagreement_blocks", 0) for r in gold_records)
    annotator_models = sorted(
        {
            f"{(r.get('annotators') or {}).get('vlm_a', {}).get('provider')}:{(r.get('annotators') or {}).get('vlm_a', {}).get('model')}"
            for r in gold_records
            if (r.get("annotators") or {}).get("vlm_a")
        }
        | {
            f"{(r.get('annotators') or {}).get('vlm_b', {}).get('provider')}:{(r.get('annotators') or {}).get('vlm_b', {}).get('model')}"
            for r in gold_records
            if (r.get("annotators") or {}).get("vlm_b")
        }
    )

    manifest = build_run_manifest(
        run_kind="visual_conversion_benchmark_v1",
        seed=corpus.get("seed"),
        options_summary={"arbiter_mode": "hybrid", "pdf_backend": "pdfium", "materialize_assets": False},
        dataset_meta={
            "corpus_name": corpus.get("corpus_name"),
            "papers_count": len(papers),
            "unique_journals_count": corpus.get("unique_journals_count"),
            "gold_pages_count": len(gold_records),
            "page_stratum_counts": corpus.get("page_stratum_counts"),
        },
        providers=[{"annotator": m} for m in annotator_models],
        execution_counts={
            "papers_evaluated": len(papers),
            "crash_free": crash_free,
            "consistency_pass": consistency_pass,
            "anti_swallow_pass": anti_swallow_summary["all_pass_count"],
        },
    )

    sanitized_results = {
        "schema_version": "1.0",
        "run_manifest": manifest,
        "corpus_summary": {
            "corpus_name": corpus.get("corpus_name"),
            "papers_count": len(papers),
            "unique_journals_count": corpus.get("unique_journals_count"),
            "target_pages_count": corpus.get("target_pages_count"),
            "page_stratum_counts": corpus.get("page_stratum_counts"),
            "dual_vlm_annotators": annotator_models,
            "dual_vlm_agreement": {
                "total_blocks": total_all_blocks,
                "vlm_annotated_blocks": total_vlm_blocks,
                "ghost_blocks": ghost_blocks,
                "consensus_blocks": consensus_vlm_blocks,
                "disagreement_blocks": disagreement_vlm_blocks,
                "agreement_rate": round(consensus_vlm_blocks / max(1, total_vlm_blocks), 4),
            },
        },
        "engineering_integrity": {
            "evidence_tier": "I1",
            "crash_free_count": crash_free,
            "consistency_pass_count": consistency_pass,
            "anti_swallow": anti_swallow_summary,
        },
        "dual_vlm_gold_eval": overall_gold,
        "by_stratum": by_stratum,
        "by_split": by_split,
        "arbiter_ablation": ablation,
    }
    assert_manifest_hygiene(sanitized_results, label="visual_benchmark_results")
    return sanitized_results


def render_visual_benchmark_markdown(results: dict[str, Any]) -> str:
    """Render sanitized Markdown report for the Standard Visual Conversion Benchmark."""
    rm = results["run_manifest"]
    eng = rm["engine"]
    cs = results["corpus_summary"]
    ag = cs["dual_vlm_agreement"]
    ei = results["engineering_integrity"]
    asw = ei["anti_swallow"]
    ge = results["dual_vlm_gold_eval"]

    vlm_ann = ag.get("vlm_annotated_blocks", ag.get("total_blocks", 0))
    ghost_cnt = ag.get("ghost_blocks", 0)
    ghost_sup = ge.get("duplicate_ghost_suppression") or {}
    _vo_all = ge.get("visual_objects") or {}

    def _vo(name: str) -> dict[str, Any]:
        return _vo_all.get(name) or {}

    def _vo_detail(name: str) -> str:
        b = _vo(name)
        prec = float(b.get("precision", 0.0) or 0.0)
        interval = b.get("precision_interval") or [float(b.get("precision_worst_case", prec) or 0.0), prec]
        masked_frac = float(b.get("masked_fraction", 0.0) or 0.0)
        return (
            f"P=`{prec:.4f}` R=`{float(b.get('recall', 0.0) or 0.0):.4f}` "
            f"P-interval=`[{float(interval[0]):.4f}, {float(interval[1]):.4f}]` masked=`{masked_frac * 100:.2f}%`"
        )

    _bs = ge.get("body_survival") or {}
    _broad_rate = float(_bs.get("broad_swallow_rate", _bs.get("false_swallow_rate", 0.0)) or 0.0)
    _broad_n = _bs.get("broad_swallowed", _bs.get("false_swallowed", 0))
    _dis = ge.get("disagreement_summary") or {}
    lines = [
        "# PaperForge-ocr Standard Visual Conversion Benchmark Report",
        "",
        f"> **Run ID**: `{rm['run_id']}` | **Git**: `{eng['git_short_commit']}` (`dirty={eng['git_dirty']}`) | **Engine**: `{eng['package_version']}` | **Arbiter**: `{eng['arbiter_bundle_version']}`",
        f"> **Annotators (`V2-Consensus`)**: `{', '.join(cs['dual_vlm_annotators'])}` | **Dual-VLM Block Agreement**: `{ag['consensus_blocks']}/{vlm_ann}` (`{ag['agreement_rate']*100:.2f}%`) | **Deterministic Ghost Boxes**: `{ghost_cnt}`",
        "",
        "## 1. Corpus Design (Structural Archetype Stratified, Zero Train Leakage)",
        "",
        f"- **Papers**: `{cs['papers_count']}` papers across **`{cs['unique_journals_count']}`** unique journals (`{ge['pages_evaluated']}` Dual-VLM consensus pages scored)",
        f"- **Page Archetypes**: `{json.dumps(cs['page_stratum_counts'], ensure_ascii=False)}`",
        "",
        "## 2. Core Visual-Conversion & Anti-Swallow Metrics (`V2-Consensus` + `I1`)",
        "",
        "| Metric | Evidence Tier | Value | Detail / 95% CI |",
        "|---|---|---:|---|",
        f"| **Crash-Free / Consistency Pass** | `I1` | `{ei['crash_free_count']}/{cs['papers_count']}` / `{ei['consistency_pass_count']}/{cs['papers_count']}` | Full PDF-backed `parse_document` |",
        f"| **Layer 1 Anti-Swallow Gate All-Pass** | `I1` | **`{asw['all_pass_count']}/{asw['papers_evaluated']}`** (`{asw['all_pass_rate']*100:.2f}%`) | Headings, cross-page IDs, cardinality, retention |",
        f"| **Heading Survival Recall** | `V2-Consensus` | **`{ge['heading_survival']['recall']*100:.2f}%`** | `{ge['heading_survival']['survived']}/{ge['heading_survival']['total']}` (`95% CI: {ge['heading_survival']['doc_bootstrap_95ci']}`) |",
        f"| **Body / Formula Survival Recall** | `V2-Consensus` | **`{ge['body_survival']['recall']*100:.2f}%`** | `{ge['body_survival']['survived']}/{ge['body_survival']['total']}` (`95% CI: {ge['body_survival']['doc_bootstrap_95ci']}`) |",
        f"| **False Body-Swallow Rate** (lower better) | `V2-Consensus` | **`{ge['body_survival']['false_swallow_rate']*100:.2f}%`** | `{ge['body_survival']['false_swallowed']}/{ge['body_survival']['total']}` |",
        f"| **Broad Body-Swallow Rate** (lower better, SoM-comparable) | `V2-Consensus` | **`{_broad_rate*100:.2f}%`** | `{_broad_n}/{ge['body_survival']['total']}` |",
        f"| **Independent Chrome Suppression** | `V2-Consensus` | **`{ge['independent_chrome_suppression']['suppression_rate']*100:.2f}%`** | `{ge['independent_chrome_suppression']['suppressed']}/{ge['independent_chrome_suppression']['total_gt_chrome']}` (leaked: `{ge['independent_chrome_suppression']['leaked']}`) |",
        f"| **Duplicate Ghost Box Suppression** | `I1` | **`{ghost_sup.get('suppression_rate', 1.0)*100:.2f}%`** | `{ghost_sup.get('suppressed', 0)}/{ghost_sup.get('total_ghosts', 0)}` (leaked: `{ghost_sup.get('leaked', 0)}`) |",
        f"| **Overall Role Macro-F1** (consensus blocks) | `V2-Consensus` | **`{ge['macro_f1']:.4f}`** | Across {len(ge['per_class'])} active roles |",
        f"| **Figure Multi-Panel Grouping F1** | `V2-Consensus` | **`{float(_vo('same_figure').get('f1', 0.0) or 0.0):.4f}`** | {_vo_detail('same_figure')} |",
        f"| **Figure `inner_text` Containment F1** | `V2-Consensus` | **`{float(_vo('inner_text').get('f1', 0.0) or 0.0):.4f}`** | {_vo_detail('inner_text')} |",
        f"| **Figure-Caption Pairing F1** | `V2-Consensus` | **`{float(_vo('caption_match').get('f1', 0.0) or 0.0):.4f}`** | {_vo_detail('caption_match')} |",
        f"| **Table-Caption Pairing F1** | `V2-Consensus` | **`{float(_vo('table_pairing').get('f1', 0.0) or 0.0):.4f}`** | {_vo_detail('table_pairing')} |",
        f"| **Complete Figure Exact-Match F1** | `V2-Consensus` | **`{float(_vo('complete_figure').get('f1', 0.0) or 0.0):.4f}`** | {_vo_detail('complete_figure')} (masked preds: `{_vo('complete_figure').get('masked_disagreement_preds', 0)}`) |",
        "",
        "### 2.1 Per-Class Structural Classification (`V2-Consensus`)",
        "",
        "| Role | Precision | Recall | F1 | Support (TP+FN) |",
        "|---|---:|---:|---:|---:|",
    ]
    for role, sc in ge["per_class"].items():
        lines.append(f"| `{role}` | `{sc['precision']:.4f}` | `{sc['recall']:.4f}` | **`{sc['f1']:.4f}`** | `{sc['tp'] + sc['fn']}` |")
    if _dis:
        lines.append(
            f"- **Dual-VLM Disagreement Blocks**: `{_dis.get('total_disagreement_blocks', _dis.get('total', 0))}` "
            f"(top pairs: `{json.dumps(_dis.get('top_pairs') or [], ensure_ascii=False)}`)"
        )

    lines.extend(
        [
            "",
            "### 2.2 Per-Stratum Breakdown (`V2-Consensus`)",
            "",
            "| Stratum | Pages | Heading Recall | Body Recall | False Swallow | Fig Group F1 | Fig Cap F1 | Tbl Pair F1 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for st, sdata in (results.get("by_stratum") or {}).items():
        lines.append(
            f"| `{st}` | `{sdata['pages_evaluated']}` | "
            f"`{sdata['heading_survival']['recall']*100:.1f}%` | "
            f"`{sdata['body_survival']['recall']*100:.1f}%` | "
            f"`{sdata['body_survival']['false_swallow_rate']*100:.1f}%` | "
            f"`{sdata['visual_objects']['same_figure']['f1']:.3f}` | "
            f"`{sdata['visual_objects']['caption_match']['f1']:.3f}` | "
            f"`{sdata['visual_objects']['table_pairing']['f1']:.3f}` |"
        )

    by_sp = results.get("by_split") or {}
    if by_sp:
        lines.extend(
            [
                "",
                "### 2.3 Split Isolation (`dev` vs Unseen-Journal `sealed_holdout`)",
                "",
                "| Split | Papers | Pages | Macro-F1 | `frontmatter_meta` F1 | `frontmatter_meta` Recall | `body_or_formula` Prec | Heading Recall | Body Recall |",
                "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for sp_name, sdata in by_sp.items():
            fm_m = (sdata.get("per_class") or {}).get("frontmatter_meta") or {}
            bf_m = (sdata.get("per_class") or {}).get("body_or_formula") or {}
            lines.append(
                f"| `{sp_name}` | `{sdata['papers_evaluated']}` | `{sdata['pages_evaluated']}` | "
                f"**`{sdata['macro_f1']:.4f}`** | **`{fm_m.get('f1', 0.0):.4f}`** | `{fm_m.get('recall', 0.0)*100:.1f}%` | "
                f"`{bf_m.get('precision', 0.0)*100:.1f}%` | `{sdata['heading_survival']['recall']*100:.1f}%` | "
                f"`{sdata['body_survival']['recall']*100:.1f}%` |"
            )

    ab = results.get("arbiter_ablation")
    if ab:
        lines.extend(
            [
                "",
                "### 2.3 `arbiter_mode` Ablation (`off` / `geom_only` / `hybrid`)",
                "",
                "| Mode | Papers | Unknown Rate | Matched Figs | Unmatched Legends | Matched Tbls | Anti-Swallow Pass |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for mname, md in (ab.get("results") or {}).items():
            asw_m = md["anti_swallow"]
            lines.append(
                f"| `{mname}` | `{md['papers_evaluated']}` | `{md['unknown_structural_rate']*100:.2f}%` | "
                f"`{md['matched_figures']}` | `{md['unmatched_legends']}` | `{md['matched_tables']}` | "
                f"`{asw_m['all_pass_count']}/{asw_m['papers_evaluated']}` |"
            )

    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Standard Visual Conversion Benchmark.")
    parser.add_argument("--corpus-json", type=Path, required=True)
    parser.add_argument("--gold-jsonl", type=Path, required=True)
    parser.add_argument(
        "--adjudications-json",
        type=Path,
        default=REPO_ROOT / "ml" / "data" / "gold_v3_adjudications.json",
    )
    parser.add_argument("--vault-ocr-dir", type=Path, default=Path(os.environ["PFOCR_VAULT_OCR_DIR"]) if os.environ.get("PFOCR_VAULT_OCR_DIR") else None)
    parser.add_argument("--zotero-storage-dir", type=Path, default=Path(os.environ["PFOCR_ZOTERO_STORAGE"]) if os.environ.get("PFOCR_ZOTERO_STORAGE") else None)
    parser.add_argument("--db-path", type=Path, default=Path(os.environ["PFOCR_DB_PATH"]) if os.environ.get("PFOCR_DB_PATH") else None)
    parser.add_argument("--output-json", type=Path, default=REPO_ROOT / "docs" / "visual_benchmark_results.json")
    parser.add_argument("--output-md", type=Path, default=REPO_ROOT / "docs" / "VISUAL_BENCHMARK_REPORT.md")
    parser.add_argument("--gallery-html", type=Path, default=REPO_ROOT / "ml" / "outputs" / "visual_error_gallery.html")
    parser.add_argument("--ablate-arbiter", action="store_true")
    args = parser.parse_args(argv)

    corpus = json.loads(args.corpus_json.read_text(encoding="utf-8"))
    gold_records = apply_gold_adjudications(_read_jsonl(args.gold_jsonl), args.adjudications_json)
    results = run_visual_benchmark(
        corpus=corpus,
        gold_records=gold_records,
        vault_ocr_dir=args.vault_ocr_dir,
        zotero_storage_dir=args.zotero_storage_dir,
        db_path=args.db_path,
        ablate_arbiter=args.ablate_arbiter,
        gallery_html_out=args.gallery_html,
    )
    md_text = render_visual_benchmark_markdown(results)
    assert_manifest_hygiene(md_text, label="VISUAL_BENCHMARK_REPORT.md")

    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(results, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    args.output_md.parent.mkdir(parents=True, exist_ok=True)
    args.output_md.write_text(md_text, encoding="utf-8")
    print(f"Wrote {args.output_json}, {args.output_md}, and {args.gallery_html}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
