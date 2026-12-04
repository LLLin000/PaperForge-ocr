"""Read-only Set-of-Mark (SoM) complex figure-page sampler for distillation.

1. Indexes complex / ambiguous figure pages across an OCR vault.
2. Produces a strictly journal-disjoint & paper-disjoint distillation split
   (default 200 train pages / 100 eval pages, journal_overlap == 0, paper_overlap == 0).
3. Optionally renders representative eval pages with numbered Set-of-Mark bounding
   boxes for visual inspection.
"""

from __future__ import annotations

import argparse
import json
import random
import sqlite3
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

_ML_DIR = Path(__file__).resolve().parents[1]
if str(_ML_DIR) not in sys.path:
    sys.path.insert(0, str(_ML_DIR))

from common import (  # noqa: E402
    add_common_data_args,
    render_page_rgb,
    require_dir,
    resolve_pdf_path,
)

COLOR_MAP = {
    "asset": (220, 38, 38),
    "caption": (37, 99, 235),
    "inner": (22, 163, 74),
    "body": (217, 119, 6),
}


def bucket_role(role: str) -> str:
    if role in ("figure_asset", "media_asset"):
        return "asset"
    if "caption" in role:
        return "caption"
    if role == "figure_inner_text":
        return "inner"
    return "body"


def render_som_overlay(
    pdf_path: Path,
    page_num: int,
    page_blocks: list[dict[str, Any]],
    out_png: Path,
    title_bar: str,
) -> bool:
    """Render a 150 DPI page image with color-coded Set-of-Mark bounding boxes."""
    from PIL import Image, ImageDraw, ImageFont

    try:
        arr = render_page_rgb(pdf_path, page_num, dpi=150.0)
    except Exception:
        return False
    img = Image.fromarray(arr)

    banner_h = 36
    canvas = Image.new("RGB", (img.width, img.height + banner_h), (24, 24, 27))
    canvas.paste(img, (0, banner_h))
    draw = ImageDraw.Draw(canvas)
    try:
        font = ImageFont.truetype("arial.ttf", 14)
        font_sm = ImageFont.truetype("arial.ttf", 12)
    except Exception:
        font = ImageFont.load_default()
        font_sm = font

    draw.text((10, 9), title_bar, fill=(250, 250, 250), font=font)

    w_img, h_img = img.width, img.height
    for b in page_blocks:
        role = str(b.get("role") or "")
        if role in ("noise", "frontmatter_noise", "reference_item"):
            continue
        bb = b.get("bbox")
        pw = float(b.get("page_width") or 0)
        ph = float(b.get("page_height") or 0)
        if not (isinstance(bb, list) and len(bb) == 4 and pw > 0 and ph > 0):
            continue
        x0 = int(bb[0] / pw * w_img)
        y0 = int(bb[1] / ph * h_img) + banner_h
        x1 = int(bb[2] / pw * w_img)
        y1 = int(bb[3] / ph * h_img) + banner_h
        if x1 <= x0 + 2 or y1 <= y0 + 2:
            continue

        bkt = bucket_role(role)
        color = COLOR_MAP[bkt]
        width = 3 if bkt in ("asset", "caption") else 2
        draw.rectangle([x0, y0, x1, y1], outline=color, width=width)

        tag = f"#{b.get('block_id')} {bkt[0].upper()}"
        if b.get("_object_owner_id"):
            tag += f"->{b.get('_object_owner_id')}"
        tw = len(tag) * 7 + 8
        th = 16
        ly = max(banner_h, y0 - th)
        draw.rectangle([x0, ly, min(w_img, x0 + tw), ly + th], fill=color)
        draw.text((x0 + 3, ly + 1), tag, fill=(255, 255, 255), font=font_sm)

    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(str(out_png), optimize=True)
    return True


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Sample a journal-disjoint Set-of-Mark complex figure-page split."
    )
    add_common_data_args(parser, include_pdf_root=True, include_db=True)
    parser.add_argument(
        "--output-split",
        type=Path,
        default=None,
        help="Output split JSON path (default: <data-dir>/som_distillation_split.json).",
    )
    parser.add_argument(
        "--preview-dir",
        type=Path,
        default=None,
        help="Directory for SoM preview PNGs (default: <output-dir>/som_previews).",
    )
    parser.add_argument("--train-pages", type=int, default=200, help="Target train page count.")
    parser.add_argument("--eval-pages", type=int, default=100, help="Target eval page count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for journal shuffle.")
    parser.add_argument("--no-previews", action="store_true", help="Skip rendering preview PNGs.")
    return parser


def _load_paper_meta(db_path: Path | None) -> dict[str, dict[str, Any]]:
    if db_path is None or not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        return {
            r[0]: {"journal": (r[1] or "unknown").strip().lower(), "pdf_path": r[2]}
            for r in conn.execute("SELECT zotero_key, journal, pdf_path FROM papers").fetchall()
        }
    finally:
        conn.close()


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    ocr_root = require_dir(args.vault_ocr_dir, "OCR vault")
    out_split = args.output_split or (args.data_dir / "som_distillation_split.json")
    preview_dir = args.preview_dir or (args.output_dir / "som_previews")

    paper_meta = _load_paper_meta(args.db_path)

    candidates: list[dict[str, Any]] = []
    for pdir in sorted(ocr_root.iterdir()):
        sf = pdir / "structure" / "blocks.structured.jsonl"
        fi_p = pdir / "structure" / "figure_inventory.json"
        if not sf.exists() or not fi_p.exists():
            continue
        key = pdir.name
        pm = paper_meta.get(key, {})
        journal = pm.get("journal") or f"unknown_{key}"
        fi = json.loads(fi_p.read_text(encoding="utf-8"))
        blocks = [json.loads(line) for line in sf.read_text(encoding="utf-8").splitlines() if line.strip()]

        by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for b in blocks:
            pg = int(b.get("page") or 0)
            if pg > 0:
                by_page[pg].append(b)

        res_by_page: dict[int, list[str]] = defaultdict(list)
        for rk in (
            "unmatched_assets",
            "unmatched_legends",
            "rejected_legends",
            "unresolved_clusters",
            "ownership_conflicts",
            "ambiguous_figures",
        ):
            for it in fi.get(rk) or []:
                pg = it.get("page") or (
                    it.get("pages")[0] if isinstance(it.get("pages"), list) and it.get("pages") else None
                )
                if pg:
                    res_by_page[int(pg)].append(rk)

        for pg, pblocks in by_page.items():
            n_assets = sum(1 for b in pblocks if b.get("role") in ("figure_asset", "media_asset"))
            n_caps = sum(1 for b in pblocks if "caption" in str(b.get("role") or ""))
            n_inner = sum(1 for b in pblocks if b.get("role") == "figure_inner_text")
            res = res_by_page.get(pg, [])
            if not res and n_assets < 2:
                continue
            if "unresolved_clusters" in res or "ownership_conflicts" in res or "ambiguous_figures" in res:
                stratum = "cluster_or_conflict"
            elif "unmatched_legends" in res or "rejected_legends" in res:
                stratum = "legend_residual"
            elif "unmatched_assets" in res and n_assets >= 2:
                stratum = "multi_asset_unmatched"
            elif n_assets >= 3 and n_inner >= 2:
                stratum = "dense_multipanel"
            elif "unmatched_assets" in res:
                stratum = "single_unmatched_asset"
            else:
                stratum = "clean_multipanel_control"

            candidates.append(
                {
                    "key": key,
                    "page": pg,
                    "journal": journal,
                    "stratum": stratum,
                    "n_assets": n_assets,
                    "n_caps": n_caps,
                    "n_inner": n_inner,
                    "residuals": dict(Counter(res)),
                }
            )

    rng = random.Random(args.seed)
    by_paper: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for c in candidates:
        by_paper[c["key"]].append(c)

    per_paper_picked: list[dict[str, Any]] = []
    prio = {
        "cluster_or_conflict": 0,
        "legend_residual": 1,
        "multi_asset_unmatched": 2,
        "dense_multipanel": 3,
        "single_unmatched_asset": 4,
        "clean_multipanel_control": 5,
    }
    for rows in by_paper.values():
        rows.sort(key=lambda r: (prio[r["stratum"]], -r["n_assets"], -r["n_inner"], r["page"]))
        per_paper_picked.extend(rows[:2])

    by_journal: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in per_paper_picked:
        by_journal[r["journal"]].append(r)

    journals = list(by_journal.keys())
    rng.shuffle(journals)

    train_pages: list[dict[str, Any]] = []
    eval_pages: list[dict[str, Any]] = []
    for j in journals:
        grp = by_journal[j]
        if len(eval_pages) < args.eval_pages and len(eval_pages) + len(grp) <= args.eval_pages + 5:
            eval_pages.extend(grp)
        elif len(train_pages) < args.train_pages and len(train_pages) + len(grp) <= args.train_pages + 5:
            train_pages.extend(grp)
        if len(train_pages) >= args.train_pages and len(eval_pages) >= args.eval_pages:
            break

    train_pages = train_pages[: args.train_pages]
    eval_pages = eval_pages[: args.eval_pages]
    tr_j = {r["journal"] for r in train_pages}
    ev_j = {r["journal"] for r in eval_pages}
    tr_k = {r["key"] for r in train_pages}
    ev_k = {r["key"] for r in eval_pages}
    assert tr_j.isdisjoint(ev_j), "Journal overlap!"
    assert tr_k.isdisjoint(ev_k), "Paper overlap!"

    split = {
        "total_complex_candidate_pages": len(candidates),
        "train_pages_count": len(train_pages),
        "eval_pages_count": len(eval_pages),
        "train_journals": len(tr_j),
        "eval_journals": len(ev_j),
        "journal_overlap": 0,
        "paper_overlap": 0,
        "train_strata": dict(Counter(r["stratum"] for r in train_pages)),
        "eval_strata": dict(Counter(r["stratum"] for r in eval_pages)),
        "train": train_pages,
        "eval": eval_pages,
    }
    out_split.parent.mkdir(parents=True, exist_ok=True)
    out_split.write_text(json.dumps(split, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved strictly journal-disjoint SoM split -> {out_split}")
    print("  train strata:", split["train_strata"])
    print("  eval  strata:", split["eval_strata"])

    if args.no_previews:
        return

    picked_previews: list[dict[str, Any]] = []
    seen_strata: set[str] = set()
    for target_s in (
        "cluster_or_conflict",
        "legend_residual",
        "multi_asset_unmatched",
        "dense_multipanel",
    ):
        for r in eval_pages:
            if r["stratum"] == target_s and r["stratum"] not in seen_strata:
                pdf_p = resolve_pdf_path(
                    r["key"],
                    ocr_root,
                    pdf_root=args.pdf_root,
                    vault_dir=args.vault_dir,
                    meta_pdf=paper_meta.get(r["key"], {}).get("pdf_path"),
                )
                if pdf_p and pdf_p.is_file():
                    picked_previews.append({**r, "pdf_path": str(pdf_p)})
                    seen_strata.add(target_s)
                    break

    rendered = 0
    for idx, r in enumerate(picked_previews, 1):
        sf = ocr_root / r["key"] / "structure" / "blocks.structured.jsonl"
        pblocks = [
            json.loads(line)
            for line in sf.read_text(encoding="utf-8").splitlines()
            if line.strip() and int(json.loads(line).get("page") or 0) == r["page"]
        ]
        out_png = preview_dir / f"som-preview-{idx}-{r['key']}-p{r['page']}.png"
        bar = (
            f"[{r['stratum']}] {r['key']} p{r['page']} | "
            f"assets={r['n_assets']} caps={r['n_caps']} inner={r['n_inner']} | res={r['residuals']}"
        )
        if render_som_overlay(Path(r["pdf_path"]), r["page"], pblocks, out_png, bar):
            rendered += 1
            print(f"  Rendered SoM preview {idx}: {out_png.name} | {bar}")

    print(f"Done. Rendered {rendered} Set-of-Mark previews.")


if __name__ == "__main__":
    main()
