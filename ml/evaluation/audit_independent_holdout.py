"""Independent Holdout Stress-Test & Blind-Spot Audit (strictly read-only).

Excludes all papers touched during Seam 1 (`phase_e1_split.json`) or Seams 2-4
(`som_teacher_labels.jsonl`), then stratifies the remaining holdout pool across
7 tough layout categories and compares `mode='off'` vs `mode='hybrid'`.
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import (  # noqa: E402
    add_common_data_args,
    build_pdf_map,
    load_excluded_keys,
    load_pipeline_runtime,
    load_seed_blocks,
    parse_spotlight_keys,
    require_dir,
    resolve_pdf_path,
)

RE_CJK = re.compile(r"[\u4e00-\u9fff]")
RE_ROMAN_HEAD = re.compile(r"^\s*[IVX]{1,4}\.\s+[A-Z]")
RE_NUM_HEAD = re.compile(r"^\s*\d+(?:\.\d+){0,3}\.?\s+[A-Za-z\u4e00-\u9fff]")


def scan_holdout_pool(
    ocr_root: Path,
    excluded: set[str],
    *,
    pdf_root: Path | None,
    vault_dir: Path | None,
    db_map: dict[str, str],
) -> dict[str, dict[str, Any]]:
    """Fast read-only census of untouched papers to stratify stress categories."""
    pool: dict[str, dict[str, Any]] = {}
    for pdir in sorted(ocr_root.iterdir()):
        if not pdir.is_dir():
            continue
        key = pdir.name
        if key in excluded:
            continue
        blk_p = pdir / "structure" / "blocks.structured.jsonl"
        fig_p = pdir / "structure" / "figure_inventory.json"
        if not blk_p.exists():
            continue

        n_blocks = n_unknown = n_headings = n_cjk = n_landscape = n_narrow_cap = n_box = n_inner = 0
        n_assets_by_pg: Counter[int] = Counter()
        n_caps_by_pg: Counter[int] = Counter()
        has_roman = False
        try:
            with open(blk_p, "r", encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    b = json.loads(line)
                    n_blocks += 1
                    role = str(b.get("role") or "")
                    txt = str(b.get("text") or "")
                    pg = int(b.get("page") or 0)
                    pw = float(b.get("page_width") or 0)
                    ph = float(b.get("page_height") or 0)
                    bb = b.get("bbox") or [0, 0, 0, 0]
                    if pw > ph > 100:
                        n_landscape += 1
                    if role == "unknown_structural":
                        n_unknown += 1
                    if role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
                        n_headings += 1
                        if RE_ROMAN_HEAD.match(txt):
                            has_roman = True
                    if role == "figure_inner_text":
                        n_inner += 1
                    if role in ("figure_asset", "media_asset"):
                        n_assets_by_pg[pg] += 1
                    if role in ("figure_caption", "figure_caption_candidate"):
                        n_caps_by_pg[pg] += 1
                        if pw > 0 and len(bb) >= 4 and (bb[2] - bb[0]) / pw < 0.38:
                            n_narrow_cap += 1
                    if b.get("_container_of") or role in ("callout_box", "sidebar_box", "box_body"):
                        n_box += 1
                    if RE_CJK.search(txt):
                        n_cjk += 1
        except Exception:
            continue

        n_unmatched_leg = n_unmatched_ast = n_unresolved = n_cross_page = n_sidecar = n_conflicts = 0
        if fig_p.exists():
            try:
                fi = json.loads(fig_p.read_text(encoding="utf-8"))
                n_unmatched_leg = len(fi.get("unmatched_legends") or [])
                n_unmatched_ast = len(fi.get("unmatched_assets") or [])
                n_unresolved = len(fi.get("unresolved_clusters") or [])
                n_conflicts = len(fi.get("ownership_conflicts") or [])
                for m in fi.get("matched_figures") or []:
                    st = str(m.get("settlement_type") or "")
                    if "cross" in st or "prev" in st or "next" in st or "bundle" in st:
                        n_cross_page += 1
                    if "sidecar" in st:
                        n_sidecar += 1
            except Exception:
                pass

        max_assets_pg = max(n_assets_by_pg.values(), default=0)
        max_caps_pg = max(n_caps_by_pg.values(), default=0)

        tags = []
        if n_sidecar > 0 or n_narrow_cap >= 2 or n_landscape >= 3:
            tags.append("A_sidecar_landscape")
        if n_cross_page > 0 or n_unmatched_leg >= 1:
            tags.append("B_crosspage_unmatched")
        if n_unknown >= 2 or n_headings <= 2 or n_cjk >= 5 or has_roman:
            tags.append("C_headings_hierarchy")
        if max_assets_pg >= 4 or max_caps_pg >= 2:
            tags.append("D_multifig_dense")
        if n_inner >= 3:
            tags.append("E_inner_text_heavy")
        if n_conflicts > 0 or n_unresolved >= 1 or n_box >= 1:
            tags.append("F_conflicts_boxes_unresolved")

        has_pdf = resolve_pdf_path(key, ocr_root, pdf_root=pdf_root, vault_dir=vault_dir, db_map=db_map) is not None
        pool[key] = {
            "key": key,
            "has_pdf": has_pdf,
            "n_blocks": n_blocks,
            "n_unknown": n_unknown,
            "n_headings": n_headings,
            "n_cjk": n_cjk,
            "n_landscape": n_landscape,
            "n_narrow_cap": n_narrow_cap,
            "n_box": n_box,
            "n_sidecar": n_sidecar,
            "n_cross_page": n_cross_page,
            "n_unmatched_leg": n_unmatched_leg,
            "n_unmatched_ast": n_unmatched_ast,
            "n_unresolved": n_unresolved,
            "n_conflicts": n_conflicts,
            "max_assets_pg": max_assets_pg,
            "max_caps_pg": max_caps_pg,
            "n_inner": n_inner,
            "tags": tags,
        }
    return pool


def select_stress_sample(pool: dict[str, dict[str, Any]], seed: int = 20261201) -> list[tuple[str, str]]:
    """Select stratified independent holdout papers across all 7 categories."""
    rng = random.Random(seed)
    selected: list[tuple[str, str]] = []
    used: set[str] = set()

    def _pick(tag: str, k: int, sort_key) -> None:
        cands = [v for v in pool.values() if tag in v["tags"] and v["key"] not in used and v["has_pdf"]]
        cands.sort(key=sort_key, reverse=True)
        top = cands[: min(len(cands), 40)]
        chosen = top[: k // 2]
        rem = [x for x in top[k // 2 :] if x["key"] not in {c["key"] for c in chosen}]
        rng.shuffle(rem)
        chosen.extend(rem[: k - len(chosen)])
        for c in chosen:
            selected.append((tag, c["key"]))
            used.add(c["key"])

    _pick("A_sidecar_landscape", 10, lambda v: (v["n_sidecar"] * 5 + v["n_narrow_cap"] * 2 + v["n_landscape"]))
    _pick("B_crosspage_unmatched", 10, lambda v: (v["n_unmatched_leg"] * 4 + v["n_cross_page"] * 3 + v["n_unresolved"]))
    _pick("C_headings_hierarchy", 10, lambda v: (v["n_unknown"] * 4 + (5 if v["n_headings"] <= 2 else 0) + min(5, v["n_cjk"])))
    _pick("D_multifig_dense", 10, lambda v: (v["max_caps_pg"] * 5 + v["max_assets_pg"]))
    _pick("E_inner_text_heavy", 8, lambda v: v["n_inner"])
    _pick("F_conflicts_boxes_unresolved", 8, lambda v: (v["n_conflicts"] * 5 + v["n_unresolved"] * 3 + v["n_box"] * 2))

    ctrl = [v["key"] for v in pool.values() if v["key"] not in used and v["has_pdf"]]
    rng.shuffle(ctrl)
    for key in ctrl[:8]:
        selected.append(("G_random_control", key))
        used.add(key)
    return selected


def load_resolved_metadata(ocr_root: Path, key: str) -> dict[str, Any]:
    p = ocr_root / key / "metadata" / "resolved_metadata.json"
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {}


def run_full_pipeline(
    rt: dict[str, Any],
    rows_seed: list[dict[str, Any]],
    pdf_path: Path | None,
    mode: str,
    resolved_meta: dict[str, Any] | None = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rows = copy.deepcopy(rows_seed)
    rows, doc_struct = rt["pre_match_normalize"](rows, document_structure=rt["DocumentStructure"]())
    arbiter = rt["create_ocr_arbiter"](mode=mode, pdf_path=pdf_path)
    try:
        stage = rt["run_association_stage"](rows, arbiter=arbiter)
        rows, doc_struct = rt["post_match_normalize"](
            rows,
            stage.figures,
            stage.tables,
            document_structure=doc_struct,
            arbiter=arbiter,
        )
        rt["commit_object_roles"](rows, stage.figures, stage.tables, arbiter=arbiter)
        events = arbiter.drain_shadow_events()
    finally:
        arbiter.close()

    rendered = rt["render_fulltext_markdown"](
        structured_blocks=rows,
        resolved_metadata=resolved_meta or {},
        figure_inventory=stage.figures,
        table_inventory=stage.tables,
        document_structure=doc_struct,
        return_events=True,
    )
    tree = {}
    if rt.get("build_structure_tree") is not None:
        tree = rt["build_structure_tree"](
            heading_events=rendered.heading_events,
            emitted_block_events=rendered.emitted_block_events,
            structured_blocks=rows,
        )
    dt_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "rows": rows,
        "figures": stage.figures,
        "tables": stage.tables,
        "events": events,
        "rendered": rendered,
        "tree": tree,
        "ms": dt_ms,
    }


def analyze_blind_spots(res: dict[str, Any]) -> dict[str, Any]:
    rows = res["rows"]
    figs = res["figures"]
    tree = res["tree"]
    rendered = res["rendered"]

    unmatched_legs = [
        {"page": l.get("page"), "block_id": l.get("block_id"), "text": str(l.get("text") or "")[:90]}
        for l in (figs.get("unmatched_legends") or [])
    ]
    unmatched_asts = [
        {"page": a.get("page"), "block_id": a.get("block_id")}
        for a in (figs.get("unmatched_assets") or [])
    ]
    dup_fig_nums = [
        num
        for num, cnt in Counter(
            m.get("figure_number") for m in (figs.get("matched_figures") or []) if m.get("figure_number") is not None
        ).items()
        if cnt > 1
    ]

    rem_unknown = [
        {"page": b.get("page"), "block_id": b.get("block_id"), "raw_label": b.get("raw_label"), "text": str(b.get("text") or "")[:80]}
        for b in rows
        if b.get("role") == "unknown_structural"
    ]
    missed_headings = []
    for b in rows:
        role = str(b.get("role") or "")
        txt = str(b.get("text") or "").strip()
        rl = str(b.get("raw_label") or "").lower()
        if role == "body_paragraph" and 4 <= len(txt) <= 95 and not txt.endswith("."):
            if rl == "paragraph_title" or RE_ROMAN_HEAD.match(txt) or (RE_NUM_HEAD.match(txt) and len(txt.split()) <= 10):
                missed_headings.append({"page": b.get("page"), "block_id": b.get("block_id"), "raw_label": rl, "text": txt[:80]})

    over_headings = []
    for b in rows:
        role = str(b.get("role") or "")
        txt = str(b.get("text") or "").strip()
        if role in ("section_heading", "subsection_heading", "sub_subsection_heading"):
            if len(txt) > 130 or (len(txt) > 70 and txt.endswith(".")):
                over_headings.append({"page": b.get("page"), "block_id": b.get("block_id"), "role": role, "text": txt[:90]})

    nodes = tree.get("sections") or tree.get("nodes") or []
    heading_events = getattr(rendered, "heading_events", []) or []
    heading_levels = [h.get("level") for h in heading_events]
    max_level_jump = 0
    for a, b in zip(heading_levels, heading_levels[1:]):
        if a and b and (b - a) > max_level_jump:
            max_level_jump = b - a
    opening_chars = 0
    for n in nodes:
        if n.get("section_id") == "sec:opening" or n.get("id") == "sec:opening":
            opening_chars = int(n.get("char_count") or len(str(n.get("text") or "")))

    long_inner = [
        {"page": b.get("page"), "block_id": b.get("block_id"), "len": len(str(b.get("text") or "")), "text": str(b.get("text") or "")[:90]}
        for b in rows
        if b.get("role") == "figure_inner_text" and len(str(b.get("text") or "").strip()) >= 120
    ]
    unmatched_tbl_caps = [
        {"page": c.get("page"), "block_id": c.get("block_id"), "text": str(c.get("text") or "")[:80]}
        for c in (res["tables"].get("unmatched_captions") or [])
    ]

    return {
        "n_matched_figs": len(figs.get("matched_figures") or []),
        "unmatched_legends": unmatched_legs,
        "unmatched_assets_count": len(unmatched_asts),
        "unresolved_clusters": len(figs.get("unresolved_clusters") or []),
        "held_figures": len(figs.get("held_figures") or []),
        "ownership_conflicts": len(figs.get("ownership_conflicts") or []),
        "dup_fig_nums": dup_fig_nums,
        "rem_unknown": rem_unknown,
        "missed_headings": missed_headings,
        "over_headings": over_headings,
        "n_heading_events": len(heading_events),
        "max_level_jump": max_level_jump,
        "opening_chars": opening_chars,
        "long_inner_text": long_inner,
        "n_tables": len(res["tables"].get("tables") or []),
        "unmatched_table_captions": unmatched_tbl_caps,
    }


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run stratified independent holdout stress audit (off vs hybrid)."
    )
    add_common_data_args(parser, include_pdf_root=True, include_db=True, include_host_repo=True)
    parser.add_argument(
        "--out-json",
        type=Path,
        default=None,
        help="Output audit JSON path (default: <output-dir>/independent_holdout_audit.json).",
    )
    parser.add_argument(
        "--spotlight-keys",
        default=None,
        help="Comma-separated extra keys to exclude from holdout (env: PFOCR_SPOTLIGHT_KEYS).",
    )
    parser.add_argument("--seed", type=int, default=20261201, help="Random seed for sampling.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    out_json = args.out_json or (args.output_dir / "independent_holdout_audit.json")
    rt = load_pipeline_runtime(args.host_repo)
    db_map = build_pdf_map(args.db_path)

    excluded = load_excluded_keys(
        phase_e1_split=args.data_dir / "phase_e1_split.json",
        som_labels_jsonl=args.data_dir / "som_teacher_labels.jsonl",
        extra_keys=parse_spotlight_keys(args.spotlight_keys),
    )
    print(f"Excluded train/eval/spotlight keys: {len(excluded)}")
    pool = scan_holdout_pool(ocr_root, excluded, pdf_root=args.pdf_root, vault_dir=args.vault_dir, db_map=db_map)
    print(f"Independent holdout pool: {len(pool)} papers")

    tag_counts: Counter[str] = Counter()
    for v in pool.values():
        for t in v["tags"]:
            tag_counts[t] += 1

    sample = select_stress_sample(pool, seed=args.seed)
    print(f"Selected {len(sample)} stratified independent holdout papers...")

    _w = rt["create_ocr_arbiter"](mode="hybrid")
    print(f"Arbiter initialized: mode={_w.mode}, has_vision={_w.has_vision}")
    _w.close()

    results = []
    totals: Counter[str] = Counter()
    seam_actions: Counter[str] = Counter()
    off_ms: list[float] = []
    hyb_ms: list[float] = []

    for idx, (stratum, key) in enumerate(sample, 1):
        seed = load_seed_blocks(ocr_root, key)
        pdf_p = resolve_pdf_path(key, ocr_root, pdf_root=args.pdf_root, vault_dir=args.vault_dir, db_map=db_map)
        rmeta = load_resolved_metadata(ocr_root, key)
        r_off = run_full_pipeline(rt, seed, pdf_p, "off", rmeta)
        r_hyb = run_full_pipeline(rt, seed, pdf_p, "hybrid", rmeta)
        off_ms.append(r_off["ms"])
        hyb_ms.append(r_hyb["ms"])

        bs_off = analyze_blind_spots(r_off)
        bs_hyb = analyze_blind_spots(r_hyb)

        for ev in r_hyb["events"]:
            seam_actions[f"{ev.get('seam')}:{ev.get('action') or ev.get('reason')}"] += 1

        off_by_id = {(b.get("page"), str(b.get("block_id"))): b for b in r_off["rows"]}
        role_flips = []
        for b in r_hyb["rows"]:
            bo = off_by_id.get((b.get("page"), str(b.get("block_id"))))
            if bo and bo.get("role") != b.get("role"):
                role_flips.append(
                    {
                        "page": b.get("page"),
                        "block_id": b.get("block_id"),
                        "old_role": bo.get("role"),
                        "new_role": b.get("role"),
                        "reason": b.get("_object_association_reason") or b.get("role_source"),
                        "text": str(b.get("text") or "")[:90],
                    }
                )

        fig_off_map = {
            (m.get("figure_id"), m.get("page")): sorted(str(x) for x in (m.get("asset_block_ids") or []))
            for m in (r_off["figures"].get("matched_figures") or [])
        }
        fig_hyb_map = {
            (m.get("figure_id"), m.get("page")): sorted(str(x) for x in (m.get("asset_block_ids") or []))
            for m in (r_hyb["figures"].get("matched_figures") or [])
        }

        results.append(
            {
                "stratum": stratum,
                "key": key,
                "n_blocks": len(seed),
                "ms_off": round(r_off["ms"], 1),
                "ms_hyb": round(r_hyb["ms"], 1),
                "n_events": len(r_hyb["events"]),
                "events": r_hyb["events"],
                "role_flips": role_flips,
                "fig_changed": fig_off_map != fig_hyb_map,
                "figs_off": {f"{k[0]}@p{k[1]}": v for k, v in fig_off_map.items()},
                "figs_hyb": {f"{k[0]}@p{k[1]}": v for k, v in fig_hyb_map.items()},
                "blind_off": bs_off,
                "blind_hyb": bs_hyb,
            }
        )

        totals["papers"] += 1
        if bs_hyb["unmatched_legends"]:
            totals["papers_with_unmatched_legends"] += 1
            totals["total_unmatched_legends"] += len(bs_hyb["unmatched_legends"])
        if bs_hyb["unmatched_assets_count"] > 0:
            totals["papers_with_unmatched_assets"] += 1
            totals["total_unmatched_assets"] += bs_hyb["unmatched_assets_count"]
        if bs_hyb["unresolved_clusters"] > 0:
            totals["papers_with_unresolved_clusters"] += 1
        if bs_hyb["dup_fig_nums"]:
            totals["papers_with_dup_fig_nums"] += 1
        if bs_hyb["rem_unknown"]:
            totals["papers_with_rem_unknown"] += 1
            totals["total_rem_unknown"] += len(bs_hyb["rem_unknown"])
        if bs_hyb["missed_headings"]:
            totals["papers_with_missed_headings"] += 1
            totals["total_missed_headings"] += len(bs_hyb["missed_headings"])
        if bs_hyb["over_headings"]:
            totals["papers_with_over_headings"] += 1
            totals["total_over_headings"] += len(bs_hyb["over_headings"])
        if bs_hyb["n_heading_events"] <= 2:
            totals["papers_sectionless_or_lt3_headings"] += 1
        if bs_hyb["long_inner_text"]:
            totals["papers_with_long_inner_text"] += 1
        if bs_hyb["unmatched_table_captions"]:
            totals["papers_with_unmatched_table_caps"] += 1
            totals["total_unmatched_table_caps"] += len(bs_hyb["unmatched_table_captions"])

        if idx % 10 == 0 or idx == len(sample):
            print(f"  progress: {idx}/{len(sample)} papers replayed...")

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(
        json.dumps(
            {
                "excluded_count": len(excluded),
                "holdout_pool_size": len(pool),
                "holdout_tag_counts": dict(tag_counts),
                "sample_size": len(sample),
                "seam_actions": dict(seam_actions),
                "totals_post_hybrid": dict(totals),
                "median_ms_off": round(sorted(off_ms)[len(off_ms) // 2], 1) if off_ms else 0.0,
                "median_ms_hyb": round(sorted(hyb_ms)[len(hyb_ms) // 2], 1) if hyb_ms else 0.0,
                "records": results,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"Full audit JSON saved -> {out_json}")


if __name__ == "__main__":
    main()
