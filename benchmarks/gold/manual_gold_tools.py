#!/usr/bin/env python3
"""Wave-1 manual gold preparation for the OCR benchmark (1.8 raw blocks).

The candidate page regions come from the 1.8 raw bundle; annotators visually verify
every page and assign structural roles rather than trusting raw_label.

Commands:
  sample  - pick a stratified 36-paper / 5-page-per-paper sample and render pages
  validate - validate one or more JSONL record files
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "benchmarks") not in sys.path:
    sys.path.insert(0, str(ROOT / "benchmarks"))

ALLOWED_ROLES = {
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
    "uncertain",
}


def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _raw_rows(vault: Path, key: str) -> list[dict[str, Any]]:
    return _jsonl(vault / key / "canonical" / "blocks.raw.jsonl")


def _classify_raw_page(rows: list[dict[str, Any]]) -> str:
    labels = [str(r.get("raw_label") or "").lower() for r in rows]
    n_fig = sum(1 for lb in labels if lb in {"image", "figure", "chart"})
    n_tbl = sum(1 for lb in labels if lb == "table")
    n_formula = sum(1 for lb in labels if "formula" in lb)
    n_ref = sum(1 for lb in labels if "reference" in lb)
    n_head = sum(1 for lb in labels if lb in {"paragraph_title", "doc_title"})
    n_doc_title = sum(1 for lb in labels if lb == "doc_title")
    if n_doc_title or any(lb == "abstract" for lb in labels):
        return "frontmatter_abstract"
    if n_fig >= 2:
        return "multipanel_figures"
    if n_tbl >= 1:
        return "table_layouts"
    if n_formula >= 1:
        return "formula_methods"
    if n_ref >= 3:
        return "reference_tail"
    if n_head >= 1:
        return "two_column_headings"
    return "general_page"


def _pick_pages(rows_by_page: dict[int, list[dict[str, Any]]]) -> list[tuple[int, str]]:
    pages = sorted(rows_by_page)
    if len(pages) <= 5:
        return [(pg, _classify_raw_page(rows_by_page[pg])) for pg in pages]
    chosen: list[tuple[int, str]] = []
    used: set[int] = set()

    def take(pg: int) -> None:
        if pg in used or pg not in rows_by_page:
            return
        used.add(pg)
        chosen.append((pg, _classify_raw_page(rows_by_page[pg])))

    # first page / frontmatter
    take(1)
    if len(chosen) < 5:
        fm = [pg for pg in pages if _classify_raw_page(rows_by_page[pg]) == "frontmatter_abstract"]
        for pg in fm:
            if len(chosen) < 2:
                take(pg)
            break
    # figure-rich, table-rich, formula-rich, reference-tail, body
    for arch, target_count in (
        ("multipanel_figures", 1),
        ("table_layouts", 1),
        ("formula_methods", 1),
        ("reference_tail", 1),
        ("two_column_headings", 1),
    ):
        got = 0
        candidates = [pg for pg in pages if pg not in used and _classify_raw_page(rows_by_page[pg]) == arch]
        candidates.sort(key=lambda pg: (-len(rows_by_page[pg]), pg))
        for pg in candidates[:target_count]:
            if len(chosen) >= 5:
                break
            take(pg)
            got += 1
        if len(chosen) >= 5:
            break
        if got:
            continue
    # last page and dense pages
    if len(chosen) < 5:
        take(pages[-1])
    if len(chosen) < 5:
        rest = [pg for pg in pages if pg not in used]
        rest.sort(key=lambda pg: (-len(rows_by_page[pg]), pg))
        for pg in rest:
            if len(chosen) >= 5:
                break
            take(pg)
    return chosen[:5]


def cmd_sample(args: argparse.Namespace) -> int:
    from eval_migration_vs_legacy import build_db_pdf_map, resolve_pdf_for_key

    corpus = json.loads(args.corpus_json.read_text(encoding="utf-8"))
    vault = args.vault
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    page_dir = out / "pages"
    page_dir.mkdir(exist_ok=True)
    db_map = build_db_pdf_map(args.db_path) if args.db_path else {}

    # Select 36 papers: stratified by primary_stratum, balanced dev/sealed, unique journals.
    by_stratum: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for paper in corpus.get("papers", []):
        key = str(paper.get("key"))
        if key == "7TG7U4U4" or not (vault / key / "canonical" / "blocks.raw.jsonl").is_file():
            continue
        by_stratum[str(paper.get("primary_stratum") or "general_page")].append(paper)
    quotas = {
        "multipanel_figures": 12,
        "table_layouts": 8,
        "two_column_headings": 6,
        "formula_methods": 5,
        "frontmatter_abstract": 5,
    }
    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    used_journals: set[str] = set()
    for stratum, quota in quotas.items():
        items = sorted(by_stratum.get(stratum, []), key=lambda p: str(p.get("key")))
        for paper in items:
            if len(selected) >= sum(quotas.values()):
                break
            j = str(paper.get("journal") or "")
            if paper["key"] in used_keys or (j and j in used_journals):
                continue
            selected.append(paper)
            used_keys.add(paper["key"])
            if j:
                used_journals.add(j)
            if sum(1 for p in selected if p.get("primary_stratum") == stratum) >= quota:
                break
    # fill if journal uniqueness left gaps
    for stratum, _quota in quotas.items():
        if len(selected) >= 36:
            break
        for paper in sorted(by_stratum.get(stratum, []), key=lambda p: str(p.get("key"))):
            if len(selected) >= 36:
                break
            if paper["key"] in used_keys:
                continue
            selected.append(paper)
            used_keys.add(paper["key"])
    selected = selected[:36]

    import pypdfium2 as pdfium
    from PIL import ImageDraw

    entries: list[dict[str, Any]] = []
    for paper in selected:
        key = str(paper["key"])
        pdf_path = resolve_pdf_for_key(key, vault, args.zotero_storage, db_map)
        if pdf_path is None:
            continue
        rows = _raw_rows(vault, key)
        by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for row in rows:
            by_page[int(row.get("page") or 0)].append(row)
        picks = _pick_pages(by_page)
        doc = pdfium.PdfDocument(str(pdf_path))
        for page_no, stratum in picks:
            blocks = by_page[page_no]
            if not blocks:
                continue
            pdf_page = doc[page_no - 1]
            scale = 1700.0 / float(pdf_page.get_width())
            image = pdf_page.render(scale=scale).to_pil().convert("RGB")
            draw = ImageDraw.Draw(image)
            page_w = float(blocks[0].get("page_width") or pdf_page.get_width())
            page_h = float(blocks[0].get("page_height") or pdf_page.get_height())
            sx = image.width / page_w
            sy = image.height / page_h
            for block in blocks:
                x0, y0, x1, y1 = [float(v) for v in block["bbox"]]
                rect = [x0 * sx, y0 * sy, x1 * sx, y1 * sy]
                raw_label = str(block.get("raw_label") or "")
                color = (210, 30, 30) if raw_label in {"image", "figure", "table", "chart"} else (20, 90, 220)
                draw.rectangle(rect, outline=color, width=2)
                bid = str(block.get("block_id"))
                tx, ty = rect[0], rect[1]
                tb = draw.textbbox((tx, ty), bid)
                draw.rectangle([tb[0] - 1, tb[1] - 1, tb[2] + 1, tb[3] + 1], fill=(255, 240, 0))
                draw.text((tx, ty), bid, fill=(0, 0, 0))
            image_path = page_dir / f"{key}_p{page_no:03d}.png"
            image.save(image_path)
            text_path = page_dir / f"{key}_p{page_no:03d}.txt"
            lines = [
                f"PAPER {key}  PAGE {page_no}  STRATUM {stratum}  JOURNAL {paper.get('journal', '')}",
                f"PDF {pdf_path.name}",
                f"PAGE_SIZE {page_w:.1f} x {page_h:.1f} (raw block coords; image {image.width}x{image.height})",
                f"BLOCKS {len(blocks)}",
            ]
            for block in blocks:
                bid = str(block.get("block_id"))
                raw_label = str(block.get("raw_label") or "")
                text = str(block.get("text") or "").replace("\n", "\\n")
                lines.append(f"[{bid}] raw={raw_label} bbox={block.get('bbox')} text={text!r}")
            text_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            entries.append(
                {
                    "key": key,
                    "page": page_no,
                    "stratum": stratum,
                    "split": paper.get("split", ""),
                    "journal": paper.get("journal", ""),
                    "image": str(image_path),
                    "text": str(text_path),
                    "block_count": len(blocks),
                }
            )
        doc.close()

    # 3 batches by paper, 12 papers each.
    by_key: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for entry in entries:
        by_key[entry["key"]].append(entry)
    keys = list(by_key)
    batches = [keys[i::3] for i in range(3)]
    manifest = {
        "schema_version": "3.0-pilot",
        "entries": entries,
        "batches": {
            str(i + 1): [
                e
                for key in batch
                for e in sorted(by_key[key], key=lambda x: x["page"])
            ]
            for i, batch in enumerate(batches)
        },
    }
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    batch_page_counts = [sum(len(by_key[k]) for k in batch) for batch in batches]
    print(f"papers={len(keys)} pages={len(entries)} batches={batch_page_counts}")
    return 0


def _validate_record(record: dict[str, Any], vault: Path) -> list[str]:
    errors: list[str] = []
    key = str(record.get("key") or "")
    try:
        page = int(record.get("page") or 0)
    except Exception:
        return [f"{key}: invalid page"]
    if not key or page <= 0:
        return ["missing key/page"]
    raw = _raw_rows(vault, key)
    ids = [str(r["block_id"]) for r in raw if int(r.get("page") or 0) == page]
    if not ids:
        return [f"{key} p{page}: no raw blocks"]
    if set(str(x) for x in record.get("block_ids") or []) != set(ids):
        errors.append(f"{key} p{page}: block_ids mismatch")
    labels = record.get("block_labels")
    if not isinstance(labels, dict) or set(labels) != set(ids):
        return errors + [f"{key} p{page}: block_labels ids mismatch"]
    roles: dict[str, str] = {}
    for bid, info in labels.items():
        role = str((info or {}).get("role") or "") if isinstance(info, dict) else ""
        if role not in ALLOWED_ROLES:
            errors.append(f"{key} p{page} block {bid}: invalid role {role!r}")
        roles[str(bid)] = role
    for section, asset_role, caption_role in (
        ("figures_consensus", "figure_asset", "figure_caption"),
        ("tables_consensus", "table_asset", "table_caption"),
    ):
        for idx, obj in enumerate(record.get(section) or []):
            if not isinstance(obj, dict):
                errors.append(f"{key} p{page} {section}[{idx}] not object")
                continue
            for aid in obj.get("asset_ids") or []:
                if str(aid) not in roles:
                    errors.append(f"{key} p{page} {section}[{idx}] unknown asset {aid}")
                elif roles[str(aid)] != asset_role:
                    errors.append(f"{key} p{page} {section}[{idx}] asset {aid} role={roles[str(aid)]} expected {asset_role}")
            for cid in obj.get("caption_ids") or []:
                if str(cid) not in roles:
                    errors.append(f"{key} p{page} {section}[{idx}] unknown caption {cid}")
                elif roles[str(cid)] != caption_role:
                    errors.append(f"{key} p{page} {section}[{idx}] caption {cid} role={roles[str(cid)]} expected {caption_role}")
            for iid in obj.get("inner_text_ids") or []:
                if str(iid) not in roles:
                    errors.append(f"{key} p{page} {section}[{idx}] unknown inner_text {iid}")
                elif roles[str(iid)] != "figure_inner_text":
                    errors.append(f"{key} p{page} {section}[{idx}] inner_text {iid} role={roles[str(iid)]} expected figure_inner_text")
    return errors


def cmd_validate(args: argparse.Namespace) -> int:
    files = [Path(p) for p in args.records]
    records: list[dict[str, Any]] = []
    errors: list[str] = []
    for path in files:
        if not path.is_file():
            errors.append(f"missing file: {path}")
            continue
        try:
            records.extend(_jsonl(path))
        except Exception as exc:
            errors.append(f"{path}: parse error {exc}")
    seen: set[tuple[str, int]] = set()
    for rec in records:
        pair = (str(rec.get("key") or ""), int(rec.get("page") or 0))
        if pair in seen:
            errors.append(f"duplicate record {pair}")
        seen.add(pair)
        errors.extend(_validate_record(rec, args.vault))
    if args.manifest:
        manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
        entries = manifest.get("entries")
        if entries is None:
            entries = [e for items in (manifest.get("batches") or {}).values() for e in items]
        expected = {(str(e["key"]), int(e["page"])) for e in entries}
        missing = sorted(expected - seen)
        extra = sorted(seen - expected)
        if not args.partial and missing:
            errors.append(f"missing {len(missing)} pages: {missing[:8]}")
        if extra:
            errors.append(f"unexpected pages: {extra[:8]}")
    if errors:
        print(f"FAILED: {len(errors)} errors; records={len(records)}")
        for err in errors[:60]:
            print(" -", err)
        return 1
    print(f"OK: {len(records)} records validated")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    s = sub.add_parser("sample")
    s.add_argument("--corpus-json", type=Path, default=ROOT / "ml" / "data" / "visual_benchmark_corpus_v2.json")
    s.add_argument("--vault", type=Path, required=True)
    s.add_argument("--zotero-storage", type=Path, required=True)
    s.add_argument("--db-path", type=Path, default=None)
    s.add_argument("--out", type=Path, required=True)
    s.set_defaults(func=cmd_sample)
    v = sub.add_parser("validate")
    v.add_argument("--vault", type=Path, required=True)
    v.add_argument("--manifest", type=Path, default=None)
    v.add_argument("--partial", action="store_true")
    v.add_argument("records", nargs="+")
    v.set_defaults(func=cmd_validate)
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
