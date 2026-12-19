#!/usr/bin/env python3
"""Project manual gold (1.8 OCR block ids) onto PDF-native content.

Extracts native text lines / images / vectors with PdfiumBackend and assigns
them to gold blocks (converted from raw OCR bboxes to PDF points), so gold
regions no longer depend on any OCR model's boxes. Figure_asset blocks that
share one native image/frame are merged into a single region.

CLI:
  python benchmarks/gold/native_content.py --out <dir>
Writes <out>/native_gold_v1.jsonl, native_projection_summary.json and
native_index.jsonl (per-page native units).
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

BBox = list[float]  # [x0, y0, x1, y1] in PDF points, top-left origin


# ---------------------------------------------------------------- geometry
def _overlap(a: BBox, b: BBox) -> float:
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    return dx * dy if dx > 0 and dy > 0 else 0.0


def _area(b: BBox) -> float:
    return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _union(boxes: list[BBox]) -> BBox:
    return [
        min(b[0] for b in boxes),
        min(b[1] for b in boxes),
        max(b[2] for b in boxes),
        max(b[3] for b in boxes),
    ]


def _center(b: BBox) -> tuple[float, float]:
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _contains_point(b: BBox, pt: tuple[float, float], pad: float = 0.0) -> bool:
    return b[0] - pad <= pt[0] <= b[2] + pad and b[1] - pad <= pt[1] <= b[3] + pad


def _round(b: BBox) -> BBox:
    return [round(float(v), 3) for v in b]


def _clamp(b: BBox, w: float, h: float) -> BBox:
    return [
        min(max(b[0], 0.0), w),
        min(max(b[1], 0.0), h),
        min(max(b[2], 0.0), w),
        min(max(b[3], 0.0), h),
    ]


# ---------------------------------------------------------------- PDF resolve
def build_db_pdf_map(db_path: Path | None) -> dict[str, str]:
    if db_path is None or not db_path.is_file():
        return {}
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    try:
        return {
            str(r[0]): str(r[1] or "")
            for r in conn.execute("SELECT zotero_key, pdf_path FROM papers").fetchall()
        }
    finally:
        conn.close()


def resolve_pdf_for_key(
    key: str,
    zotero_storage: Path | None,
    db_map: dict[str, str] | None = None,
) -> Path | None:
    candidates: list[str] = []
    if db_map and key in db_map:
        candidates.append(db_map[key])
    for raw_loc in candidates:
        s = raw_loc.strip().strip("[]")
        if not s:
            continue
        p = Path(s)
        if p.is_absolute() and p.is_file():
            return p
        if zotero_storage is not None and zotero_storage.is_dir():
            norm = s.replace("\\", "/")
            low = norm.lower()
            if low.startswith("storage:"):
                rel = norm[len("storage:") :]
                cand = zotero_storage / rel
                if cand.is_file():
                    return cand
                att_dir = zotero_storage / rel.split("/", 1)[0]
                if att_dir.is_dir():
                    pdfs = sorted(att_dir.glob("*.pdf"))
                    if pdfs:
                        return pdfs[0]
            if "storage/" in low:
                rel = norm[low.index("storage/") + len("storage/") :]
                cand = zotero_storage / rel
                if cand.is_file():
                    return cand
    if zotero_storage is not None and zotero_storage.is_dir():
        key_dir = zotero_storage / key
        if key_dir.is_dir():
            pdfs = sorted(key_dir.glob("*.pdf"))
            if pdfs:
                return pdfs[0]
    return None


# ---------------------------------------------------------------- extraction
def _norm_to_pdf(bbox: Any, w: float, h: float) -> BBox:
    return [bbox.x0 * w, bbox.y0 * h, bbox.x1 * w, bbox.y1 * h]


def _is_visible(box: BBox, w: float, h: float) -> bool:
    """True iff box has positive-area intersection with page [0,w]x[0,h].
    Rejects hidden/off-page content (e.g. y1 <= 0) before clamping."""
    return min(box[2], w) > max(box[0], 0.0) and min(box[3], h) > max(box[1], 0.0)


def extract_native_page(doc: Any, page_index: int) -> dict[str, Any]:
    """Native units for one page (0-based), bboxes in PDF points."""
    w, h = (float(v) for v in doc.page_size(page_index))

    lines = []
    for ln in doc.extract_page_lines(page_index):
        sb = getattr(ln, "source_bbox_pdf", None)
        box = (
            [sb.x0, sb.y0, sb.x1, sb.y1]
            if sb is not None
            else _norm_to_pdf(ln.bbox, w, h)
        )
        if _area(box) <= 0 or not _is_visible(box, w, h) or not str(ln.text).strip():
            continue
        lines.append(
            {
                "unit_id": "",  # filled after sort
                "kind": "line",
                "text": str(ln.text),
                "bbox": _round(_clamp(box, w, h)),
                "font_size": getattr(ln, "font_size", None),
            }
        )
    lines.sort(key=lambda u: (u["bbox"][1], u["bbox"][0]))
    for i, u in enumerate(lines):
        u["unit_id"] = f"line:{i:04d}"
        if u["font_size"] is None:
            del u["font_size"]

    layout, images = doc.extract_page_vectors_and_images(page_index)
    img_units = []
    for im in images:
        box = _norm_to_pdf(im.visible_bbox, w, h)
        if _area(box) <= 0 or not _is_visible(box, w, h):
            continue
        img_units.append(
            {
                "unit_id": f"img:{im.source_obj_id}",
                "kind": "image",
                "text": "",
                "bbox": _round(_clamp(box, w, h)),
            }
        )

    vec_units: list[dict[str, Any]] = []
    for i, b in enumerate(layout.figure_frames):
        vec_units.append({"unit_id": f"vf:{i}", "kind": "figure_frame", "text": "", "bbox": _round(_clamp(_norm_to_pdf(b, w, h), w, h))})
    for i, b in enumerate(layout.table_bands):
        vec_units.append({"unit_id": f"tb:{i}", "kind": "table_band", "text": "", "bbox": _round(_clamp(_norm_to_pdf(b, w, h), w, h))})
    for i, r in enumerate(layout.rects):
        vec_units.append({"unit_id": f"rec:{i}", "kind": "rect", "text": "", "bbox": _round(_clamp(_norm_to_pdf(r.bbox, w, h), w, h))})
    for i, r in enumerate(layout.h_rules):
        vec_units.append({"unit_id": f"hr:{i}", "kind": "h_rule", "text": "", "bbox": _round(_clamp(_norm_to_pdf(r.bbox, w, h), w, h))})
    for i, r in enumerate(layout.v_rules):
        vec_units.append({"unit_id": f"vr:{i}", "kind": "v_rule", "text": "", "bbox": _round(_clamp(_norm_to_pdf(r.bbox, w, h), w, h))})
    vec_units = [u for u in vec_units if _area(u["bbox"]) > 0 and _is_visible(u["bbox"], w, h)]

    return {"page_width": w, "page_height": h, "lines": lines, "images": img_units, "vectors": vec_units}


# ---------------------------------------------------------------- projection
class _UF:
    def __init__(self, items: list[str]) -> None:
        self.p = {x: x for x in items}

    def find(self, x: str) -> str:
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a: str, b: str) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _fig_match(unit_box: BBox, block_box: BBox) -> bool:
    ov = _overlap(unit_box, block_box)
    if ov <= 0:
        return False
    return (
        _contains_point(block_box, _center(unit_box), 3.0)
        or _contains_point(unit_box, _center(block_box))
        or ov / max(1e-9, min(_area(unit_box), _area(block_box))) >= 0.2
    )


def _vec_match_table(unit_box: BBox, block_box: BBox) -> bool:
    ov = _overlap(unit_box, block_box)
    if ov <= 0:
        return False
    return _contains_point(block_box, _center(unit_box)) or ov / max(1e-9, _area(unit_box)) >= 0.5


def assign_lines(
    lines: list[dict[str, Any]], block_boxes: dict[str, BBox]
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, Any]]]:
    """Assign each line to exactly one block: contained (expanded 3pt) first,
    else max overlap. Returns (block_id -> lines, unassigned lines)."""
    by_block: dict[str, list[dict[str, Any]]] = {bid: [] for bid in block_boxes}
    unassigned: list[dict[str, Any]] = []
    for ln in lines:
        box, c = ln["bbox"], _center(ln["bbox"])
        best: tuple[tuple[Any, ...], str] | None = None
        for bid, bb in block_boxes.items():
            if _area(bb) <= 0:
                continue
            ov = _overlap(box, bb)
            if _contains_point(bb, c, 3.0):
                rank: tuple[Any, ...] = (0, -ov, _area(bb))
            elif ov > 0:
                rank = (1, -ov, _area(bb))
            else:
                continue
            if best is None or rank < best[0]:
                best = (rank, bid)
        if best is None:
            unassigned.append(ln)
        else:
            by_block[best[1]].append(ln)
    return by_block, unassigned


def project_record(
    rec: dict[str, Any],
    block_boxes_pdf: dict[str, BBox],
    native: dict[str, Any],
) -> dict[str, Any]:
    """Build one native-gold record. block_boxes_pdf: old_id -> PDF-point bbox
    (may be missing/empty for raw-missing blocks)."""
    page = int(rec["page"])
    labels: dict[str, dict[str, Any]] = rec.get("block_labels") or {}
    block_ids = [str(b) for b in rec.get("block_ids") or []]

    lines_by_block, unassigned_lines = assign_lines(native["lines"], block_boxes_pdf)
    images, vectors = native["images"], native["vectors"]
    frames = [v for v in vectors if v["kind"] == "figure_frame"]

    # --- merge figure_asset blocks sharing a native image/frame
    fig_blocks = [b for b in block_ids if (labels.get(b) or {}).get("role") == "figure_asset" and b in block_boxes_pdf]
    uf = _UF(fig_blocks)
    fig_units: dict[str, list[dict[str, Any]]] = {b: [] for b in fig_blocks}
    for unit in images + frames:
        matched = [b for b in fig_blocks if _fig_match(unit["bbox"], block_boxes_pdf[b])]
        for b in matched:
            fig_units[b].append(unit)
        for b in matched[1:]:
            uf.union(matched[0], b)
    fig_groups: dict[str, list[str]] = {}
    for b in fig_blocks:
        fig_groups.setdefault(uf.find(b), []).append(b)

    def region_units_for_fig(group: list[str]) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for b in group:
            for u in fig_units.get(b, []):
                seen[u["unit_id"]] = u
            for u in lines_by_block.get(b, []):
                seen[u["unit_id"]] = u
        return list(seen.values())

    # --- build raw regions (unsorted): each = dict with old_block_ids etc.
    raw_regions: list[dict[str, Any]] = []
    handled: set[str] = set()

    for _root, group in fig_groups.items():
        handled.update(group)
        units = region_units_for_fig(group)
        role = "figure_asset"
        status = str((labels.get(group[0]) or {}).get("status") or "")
        if units:
            bbox = _union([u["bbox"] for u in units])
            fallback = False
        else:
            bbox = _union([block_boxes_pdf[b] for b in group])
            fallback = True
        raw_regions.append(
            {
                "role": role,
                "status": status,
                "old_block_ids": sorted(group, key=lambda x: block_ids.index(x) if x in block_ids else 0),
                "bbox": bbox,
                "units": units,
                "fallback": fallback,
            }
        )

    for bid in block_ids:
        if bid in handled:
            continue
        lab = labels.get(bid) or {}
        role = str(lab.get("role") or "other")
        status = str(lab.get("status") or "")
        own_lines = lines_by_block.get(bid, [])
        units: list[dict[str, Any]] = list(own_lines)
        if role == "table_asset":
            for u in vectors:
                if u["kind"] == "figure_frame":
                    continue
                if bid in block_boxes_pdf and _vec_match_table(u["bbox"], block_boxes_pdf[bid]):
                    units.append(u)
        if units:
            bbox = _union([u["bbox"] for u in units])
            fallback = False
        elif bid in block_boxes_pdf and _area(block_boxes_pdf[bid]) > 0:
            bbox = list(block_boxes_pdf[bid])
            fallback = True
        else:  # raw missing: last-resort full-page bbox, flagged via fallback
            bbox = [0.0, 0.0, native["page_width"], native["page_height"]]
            fallback = True
        # dedupe units by id preserving order (lines first, then vectors)
        seen: dict[str, dict[str, Any]] = {}
        for u in units:
            seen.setdefault(u["unit_id"], u)
        raw_regions.append(
            {
                "role": role,
                "status": status,
                "old_block_ids": [bid],
                "bbox": bbox,
                "units": list(seen.values()),
                "fallback": fallback,
            }
        )

    # --- order regions top-to-bottom/left-to-right, assign region ids
    raw_regions.sort(key=lambda r: (r["bbox"][1], r["bbox"][0], r["role"], r["old_block_ids"][0]))
    regions: list[dict[str, Any]] = []
    block_labels_out: dict[str, Any] = {}
    old_to_region: dict[str, str] = {}
    for i, r in enumerate(raw_regions, start=1):
        rid = f"N{page}_{i:02d}"
        line_units = [u for u in r["units"] if u["kind"] == "line"]
        text = " ".join(u["text"] for u in line_units).strip()
        for old in r["old_block_ids"]:
            old_to_region[old] = rid
        block_labels_out[rid] = {
            "role": r["role"],
            "status": r["status"],
            "old_block_ids": list(r["old_block_ids"]),
            "fallback": bool(r["fallback"]),
        }
        regions.append(
            {
                "region_id": rid,
                "role": r["role"],
                "bbox": _round(_clamp(r["bbox"], native["page_width"], native["page_height"])),
                "text": text,
                "old_block_ids": list(r["old_block_ids"]),
                "native_unit_ids": [u["unit_id"] for u in r["units"]],
                "fallback": bool(r["fallback"]),
                "source": "ocr_bbox_fallback" if r["fallback"] else "pdf_native",
            }
        )

    def map_ids(old_ids: list[Any]) -> list[str]:
        out: list[str] = []
        for o in old_ids or []:
            rid = old_to_region.get(str(o))
            if rid and rid not in out:
                out.append(rid)
        return out

    figures_consensus = [
        {
            "figure_idx": f.get("figure_idx"),
            "asset_ids": map_ids(f.get("asset_ids") or []),
            "caption_ids": map_ids(f.get("caption_ids") or []),
            "inner_text_ids": map_ids(f.get("inner_text_ids") or []),
        }
        for f in rec.get("figures_consensus") or []
    ]
    tables_consensus = [
        {
            "table_idx": t.get("table_idx"),
            "asset_ids": map_ids(t.get("asset_ids") or []),
            "caption_ids": map_ids(t.get("caption_ids") or []),
        }
        for t in rec.get("tables_consensus") or []
    ]

    used_img_ids = {u["unit_id"] for r in raw_regions for u in r["units"] if u["kind"] == "image"}
    quality = {
        "lines_total": len(native["lines"]),
        "lines_assigned": len(native["lines"]) - len(unassigned_lines),
        "images_total": len(images),
        "images_used": len(used_img_ids),
        "blocks_total": len(block_ids),
        "blocks_fallback": sum(len(r["old_block_ids"]) for r in raw_regions if r["fallback"]),
        "blocks_merged_figure": sum(
            len(r["old_block_ids"]) for r in raw_regions if r["role"] == "figure_asset" and len(r["old_block_ids"]) > 1
        ),
    }

    return {
        "key": rec["key"],
        "page": page,
        "stratum": rec.get("stratum"),
        "schema_version": "4.0-native",
        "evidence_tier": "manual_agent_adjudicated_native_v1",
        "page_width": round(float(native["page_width"]), 3),
        "page_height": round(float(native["page_height"]), 3),
        "block_ids": [r["region_id"] for r in regions],
        "block_labels": block_labels_out,
        "figures_consensus": figures_consensus,
        "tables_consensus": tables_consensus,
        "regions": regions,
        "unassigned_native_units": [
            {"unit_id": u["unit_id"], "text": u["text"], "bbox": u["bbox"], "page": page}
            for u in unassigned_lines
        ],
        "mapping_quality": quality,
    }


def validate_record(out: dict[str, Any], src: dict[str, Any]) -> list[str]:
    errors: list[str] = []
    covered: list[str] = []
    for r in out["regions"]:
        covered.extend(r["old_block_ids"])
        if not r.get("role"):
            errors.append(f"{out['key']} p{out['page']} region {r['region_id']} missing role")
        bb = r.get("bbox") or []
        if len(bb) != 4 or not (bb[2] > bb[0] and bb[3] > bb[1]):
            errors.append(f"{out['key']} p{out['page']} region {r['region_id']} empty bbox {bb}")
        if r["region_id"] not in out["block_labels"]:
            errors.append(f"{out['key']} p{out['page']} region {r['region_id']} not in block_labels")
    src_ids = [str(b) for b in src.get("block_ids") or []]
    if sorted(covered) != sorted(src_ids) or len(covered) != len(set(covered)):
        errors.append(
            f"{out['key']} p{out['page']} coverage mismatch covered={len(covered)} unique={len(set(covered))} src={len(src_ids)}"
        )
    return errors


# ---------------------------------------------------------------- IO / CLI
def _jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def run(gold_path: Path, vault: Path, zotero_storage: Path, db_path: Path | None, out_dir: Path) -> dict[str, Any]:
    from paperforge_ocr.pdf.pdfium import PdfiumBackend

    records = _jsonl(gold_path)
    db_map = build_db_pdf_map(db_path)
    backend = PdfiumBackend()

    raw_cache: dict[str, dict[tuple[int, str], dict[str, Any]]] = {}

    def raw_block(key: str, page: int, bid: str) -> dict[str, Any] | None:
        if key not in raw_cache:
            p = vault / key / "canonical" / "blocks.raw.jsonl"
            raw_cache[key] = {}
            if p.is_file():
                for row in _jsonl(p):
                    raw_cache[key][(int(row["page"]), str(row["block_id"]))] = row
        return raw_cache[key].get((page, bid))

    doc_cache: dict[str, Any] = {}
    native_cache: dict[tuple[str, int], dict[str, Any]] = {}

    def get_native(key: str, page: int) -> dict[str, Any] | None:
        cache_key = (key, page)
        if cache_key in native_cache:
            return native_cache[cache_key]
        pdf = resolve_pdf_for_key(key, zotero_storage, db_map)
        if pdf is None:
            native_cache[cache_key] = None  # type: ignore[assignment]
            return None
        if key not in doc_cache:
            doc_cache[key] = backend.open(pdf)
        doc = doc_cache[key]
        if page < 1 or page > doc.page_count:
            native_cache[cache_key] = None  # type: ignore[assignment]
            return None
        native = extract_native_page(doc, page - 1)
        native_cache[cache_key] = native
        return native

    out_records: list[dict[str, Any]] = []
    index_records: list[dict[str, Any]] = []
    errors: list[str] = []
    fallback_examples: list[dict[str, Any]] = []
    missing_pdfs: set[str] = set()

    try:
        for rec in records:
            key, page = str(rec["key"]), int(rec["page"])
            native = get_native(key, page)
            block_ids = [str(b) for b in rec.get("block_ids") or []]

            if native is None:
                missing_pdfs.add(key)
                # Estimate PDF size as raw/2 (raw is ~2x PDF points); all fallback.
                sample = raw_block(key, page, block_ids[0]) if block_ids else None
                if sample:
                    pw, ph = float(sample["page_width"]) / 2.0, float(sample["page_height"]) / 2.0
                else:
                    pw, ph = 612.0, 792.0
                native = {"page_width": pw, "page_height": ph, "lines": [], "images": [], "vectors": []}

            boxes: dict[str, BBox] = {}
            for bid in block_ids:
                row = raw_block(key, page, bid)
                if row is None:
                    errors.append(f"{key} p{page} raw block {bid} missing in vault")
                    continue
                rw, rh = float(row["page_width"]), float(row["page_height"])
                bx = row["bbox"]
                boxes[bid] = [
                    float(bx[0]) * native["page_width"] / rw,
                    float(bx[1]) * native["page_height"] / rh,
                    float(bx[2]) * native["page_width"] / rw,
                    float(bx[3]) * native["page_height"] / rh,
                ]

            out = project_record(rec, boxes, native)
            errs = validate_record(out, rec)
            errors.extend(errs)
            out_records.append(out)
            index_records.append(
                {
                    "key": key,
                    "page": page,
                    "page_width": out["page_width"],
                    "page_height": out["page_height"],
                    "lines": native["lines"],
                    "images": native["images"],
                    "vectors": native["vectors"],
                }
            )
            for r in out["regions"]:
                if r["fallback"] and len(fallback_examples) < 20:
                    fallback_examples.append(
                        {"key": key, "page": page, "old_block_ids": r["old_block_ids"], "role": r["role"], "bbox": r["bbox"]}
                    )
    finally:
        for doc in doc_cache.values():
            try:
                doc.close()
            except Exception:
                pass

    agg = {
        "lines_total": sum(r["mapping_quality"]["lines_total"] for r in out_records),
        "lines_assigned": sum(r["mapping_quality"]["lines_assigned"] for r in out_records),
        "images_total": sum(r["mapping_quality"]["images_total"] for r in out_records),
        "images_used": sum(r["mapping_quality"]["images_used"] for r in out_records),
        "blocks_total": sum(r["mapping_quality"]["blocks_total"] for r in out_records),
        "blocks_fallback": sum(r["mapping_quality"]["blocks_fallback"] for r in out_records),
        "blocks_merged_figure": sum(r["mapping_quality"]["blocks_merged_figure"] for r in out_records),
        "unassigned_lines": sum(r["mapping_quality"]["lines_total"] - r["mapping_quality"]["lines_assigned"] for r in out_records),
        "regions_total": sum(len(r["regions"]) for r in out_records),
    }
    summary = {
        "records": len(out_records),
        "keys": len({r["key"] for r in records}),
        "schema_version": "4.0-native",
        "evidence_tier": "manual_agent_adjudicated_native_v1",
        **agg,
        "fallback_examples": fallback_examples,
        "missing_pdfs": sorted(missing_pdfs),
        "validation_errors": errors,
    }

    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "native_gold_v1.jsonl", "w", encoding="utf-8") as f:
        for r in out_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out_dir / "native_index.jsonl", "w", encoding="utf-8") as f:
        for r in index_records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (out_dir / "native_projection_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gold", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/manual_gold_v3/manual_gold_v3_adjudicated.jsonl"))
    ap.add_argument("--vault", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/pocr18_vault"))
    ap.add_argument("--zotero-storage", type=Path, default=Path("D:/L/Med/Research/99_System/Zotero/storage"))
    ap.add_argument("--db-path", type=Path, default=Path("D:/L/OB/Literature-hub/.paperforge/indexes/paperforge.db"))
    ap.add_argument("--out", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/native_gold_v1"))
    args = ap.parse_args(argv)
    summary = run(args.gold, args.vault, args.zotero_storage, args.db_path, args.out)
    print(json.dumps({k: summary[k] for k in (
        "records", "keys", "lines_total", "lines_assigned", "unassigned_lines",
        "images_total", "images_used", "blocks_total", "blocks_fallback",
        "blocks_merged_figure", "regions_total",
    )}, ensure_ascii=False))
    print(f"missing_pdfs={summary['missing_pdfs']}")
    print(f"validation_errors={len(summary['validation_errors'])}")
    for e in summary["validation_errors"][:20]:
        print("ERR", e)
    print(f"fallback_examples={json.dumps(summary['fallback_examples'][:5], ensure_ascii=False)}")
    return 1 if summary["validation_errors"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
