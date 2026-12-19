"""Model-independent native-PDF gold evaluation layer.

Maps OCR engine blocks (arbitrary raw/model coordinate spaces and block IDs)
onto native-PDF gold regions (real PDF points, region IDs), then scores the
remapped engine output with ``gold.dual_check.evaluate_engine_against_gold``
using ``include_missing=True`` so unmatched gold regions count as FN.

Matching is deterministic greedy 1-to-1 per page:
    score = 0.50*IoU + 0.30*text_similarity + 0.20*center_containment
with gate IoU >= 0.10 or text_similarity >= 0.55.
"""

from __future__ import annotations

import argparse
import copy
import difflib
import json
import re
import sys
import tempfile
import time
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

BENCH_DIR = Path(__file__).resolve().parents[1]
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from gold.dual_check import evaluate_engine_against_gold  # noqa: E402

MISSING_ROLE = "__missing__"
_ACCEPTED_STATUSES = {
    "v2_consensus",
    "h2_adjudicated",
    "h1_adjudicated",
    "single_vlm",
    "deterministic_ghost",
}
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_FIG_ID_FIELDS = (
    "legend_block_ids",
    "caption_block_ids",
    "caption_ids",
    "asset_block_ids",
    "inner_text_block_ids",
    "associated_text_block_ids",
    "consumed_block_ids",
    "embedded_table_block_ids",
)
_TBL_LIST_FIELDS = (
    "asset_block_ids",
    "caption_block_ids",
    "caption_ids",
    "continuation_ids",
    "continuation_caption_ids",
)


def _norm_text(text: Any) -> str:
    return " ".join(_TOKEN_RE.findall(str(text or "").lower()))


def _text_similarity(a: Any, b: Any) -> float:
    na, nb = _norm_text(a), _norm_text(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    seq = difflib.SequenceMatcher(None, na, nb).ratio()
    ta, tb = set(na.split()), set(nb.split())
    jac = len(ta & tb) / max(1, len(ta | tb))
    return max(seq, jac)


def _bbox(b: Any) -> list[float] | None:
    if not isinstance(b, Sequence) or isinstance(b, (str, bytes)) or len(b) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in b)
    except (TypeError, ValueError):
        return None
    if x1 < x0:
        x0, x1 = x1, x0
    if y1 < y0:
        y0, y1 = y1, y0
    return [x0, y0, x1, y1]


def _iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _center_containment(a: Sequence[float], b: Sequence[float]) -> float:
    def _inside(px: float, py: float, box: Sequence[float]) -> bool:
        return box[0] <= px <= box[2] and box[1] <= py <= box[3]

    cax, cay = (a[0] + a[2]) / 2.0, (a[1] + a[3]) / 2.0
    cbx, cby = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
    return 1.0 if (_inside(cax, cay, b) or _inside(cbx, cby, a)) else 0.0


def _scale_bbox(
    bbox: Sequence[float],
    block_page_w: Any,
    block_page_h: Any,
    native_w: float,
    native_h: float,
) -> list[float]:
    """Scale an engine bbox into native PDF points (top-left origin assumed)."""
    bw = float(block_page_w) if block_page_w else 0.0
    bh = float(block_page_h) if block_page_h else 0.0
    fx = native_w / bw if bw > 0 and native_w > 0 else 1.0
    fy = native_h / bh if bh > 0 and native_h > 0 else 1.0
    if bw <= 0 and bbox[2] > native_w > 0:
        fx = native_w / bbox[2]
    if bh <= 0 and bbox[3] > native_h > 0:
        fy = native_h / bbox[3]
    if abs(fx - 1.0) < 0.02:
        fx = 1.0
    if abs(fy - 1.0) < 0.02:
        fy = 1.0
    return [bbox[0] * fx, bbox[1] * fy, bbox[2] * fx, bbox[3] * fy]


def _records_for_paper(native_record: Any) -> list[Mapping[str, Any]]:
    if native_record is None:
        return []
    if isinstance(native_record, Mapping):
        return [native_record]
    return [r for r in native_record if isinstance(r, Mapping)]


def _regions_of(rec: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    regions = rec.get("regions")
    if isinstance(regions, Sequence) and regions:
        return [r for r in regions if isinstance(r, Mapping)]
    labels = rec.get("block_labels") or {}
    out = []
    for rid, info in labels.items():
        entry: dict[str, Any] = {"region_id": str(rid), "role": (info or {}).get("role", "")}
        if isinstance(info, Mapping):
            entry.update({k: info.get(k) for k in ("bbox", "text", "old_block_ids") if info.get(k)})
        out.append(entry)
    return out


def _empty_stats() -> dict[str, Any]:
    return {
        "blocks_total": 0,
        "blocks_matched": 0,
        "gold_regions": 0,
        "missing_regions": 0,
        "extra_blocks": 0,
        "extra_by_role": {},
        "unmapped_figure_ids": 0,
        "unmapped_table_ids": 0,
        "unmapped_emitted_keys": 0,
        "dropped_unmapped_figure_ids": 0,
        "dropped_unmapped_table_ids": 0,
        "dropped_unmapped_emitted_keys": 0,
        "geom_mapped_blocks": 0,
        "pages": 0,
    }


def _merge_stats(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for k in ("blocks_total", "blocks_matched", "gold_regions", "missing_regions",
              "extra_blocks", "unmapped_figure_ids", "unmapped_table_ids",
              "unmapped_emitted_keys", "dropped_unmapped_figure_ids",
              "dropped_unmapped_table_ids", "dropped_unmapped_emitted_keys",
              "geom_mapped_blocks", "pages"):
        dst[k] = int(dst.get(k, 0)) + int(src.get(k, 0) or 0)
    extra = dst.setdefault("extra_by_role", Counter())
    for role, n in (src.get("extra_by_role") or {}).items():
        extra[str(role)] += int(n)


def remap_result_to_native(
    res: Mapping[str, Any],
    native_record: Any,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Map one paper's engine result onto native gold regions for its pages."""
    stats = _empty_stats()
    stats["extra_by_role"] = Counter()
    mapped_res: dict[str, Any] = copy.deepcopy(dict(res))
    records = _records_for_paper(native_record)
    if not records or str(res.get("status") or "") != "ok":
        stats["extra_by_role"] = dict(stats["extra_by_role"])
        return mapped_res, stats

    blocks = list(res.get("blocks") or ())
    by_page_blocks: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for b in blocks:
        if isinstance(b, Mapping):
            by_page_blocks[int(b.get("page") or 0)].append(b)

    id_map: dict[tuple[int, str], str] = {}
    # Many-to-one geometric map for object association: native gold may merge
    # several engine blocks (e.g. figure assets over one native image) into a
    # single region, so object IDs must resolve geometrically even when the
    # block lost the 1:1 role-classification match.
    geom_id_map: dict[tuple[int, str], str] = {}
    new_blocks: list[dict[str, Any]] = []
    matched_engine_idx: set[int] = set()
    page_native_size: dict[int, tuple[float, float]] = {}

    for rec in records:
        pg = int(rec.get("page") or 0)
        nw = float(rec.get("page_width") or 0.0)
        nh = float(rec.get("page_height") or 0.0)
        page_native_size[pg] = (nw, nh)
        regions = _regions_of(rec)
        eng = by_page_blocks.get(pg, [])
        stats["pages"] += 1
        stats["gold_regions"] += len(regions)
        stats["blocks_total"] += len(eng)

        scaled: dict[str, list[float]] = {}
        for b in eng:
            bb = _bbox(b.get("bbox"))
            if bb is not None and nw > 0 and nh > 0:
                scaled[str(b.get("block_id") or "")] = _scale_bbox(
                    bb, b.get("page_width"), b.get("page_height"), nw, nh
                )

        candidates: list[tuple[float, str, str, int, int]] = []
        for ri, region in enumerate(regions):
            rbb = _bbox(region.get("bbox") or region.get("region_bbox"))
            rid = str(region.get("region_id") or "")
            if not rid or rbb is None:
                continue
            for ei, b in enumerate(eng):
                ebb = scaled.get(str(b.get("block_id") or ""))
                if ebb is None:
                    continue
                iou = _iou(rbb, ebb)
                tsim = _text_similarity(region.get("text"), b.get("text"))
                if iou < 0.10 and tsim < 0.55:
                    continue
                score = 0.50 * iou + 0.30 * tsim + 0.20 * _center_containment(rbb, ebb)
                candidates.append((-score, rid, str(b.get("block_id") or ""), ri, ei))
        candidates.sort()
        _geom_best: dict[int, tuple[float, str]] = {}
        for _neg, rid, _eid, _ri, ei in candidates:
            _cur = _geom_best.get(ei)
            if _cur is None or (-_neg, rid) > (_cur[0], _cur[1]):
                _geom_best[ei] = (-_neg, rid)
        for ei, (_score, rid) in _geom_best.items():
            geom_id_map[(pg, str(eng[ei].get("block_id") or ""))] = rid
            stats["geom_mapped_blocks"] += 1
        used_regions: set[int] = set()
        used_engine: set[int] = set()
        region_match: dict[int, int] = {}
        for _neg, rid, _eid, ri, ei in candidates:
            if ri in used_regions or ei in used_engine:
                continue
            used_regions.add(ri)
            used_engine.add(ei)
            region_match[ri] = ei
            id_map[(pg, str(eng[ei].get("block_id") or ""))] = rid
            matched_engine_idx.add(id(eng[ei]))

        for ri, region in enumerate(regions):
            rid = str(region.get("region_id") or "")
            if ri in region_match:
                src = eng[region_match[ri]]
                nb = copy.deepcopy(dict(src))
                nb["block_id"] = rid
                nb["page"] = pg
                ebb = scaled.get(str(src.get("block_id") or ""))
                if ebb is not None:
                    nb["bbox"] = ebb
                if "render_default" not in nb:
                    nb["render_default"] = True
                new_blocks.append(nb)
                stats["blocks_matched"] += 1
            else:
                new_blocks.append(
                    {"page": pg, "block_id": rid, "role": MISSING_ROLE, "render_default": False}
                )
                stats["missing_regions"] += 1

        for b in eng:
            if id(b) not in matched_engine_idx:
                nb = copy.deepcopy(dict(b))
                # Extras keep their old (non-gold) IDs; strip object-owner keys
                # so the evaluator's inner-text derivation cannot leak old IDs
                # into gold-namespace figure pair sets.
                nb.pop("_object_owner_id", None)
                nb.pop("_object_owner_role", None)
                new_blocks.append(nb)
                stats["extra_blocks"] += 1
                stats["extra_by_role"][str(nb.get("role") or "")] += 1

    # Engine blocks on pages with no gold record: keep, count as extra.
    gold_pages = {int(r.get("page") or 0) for r in records}
    for b in blocks:
        if isinstance(b, Mapping) and int(b.get("page") or 0) not in gold_pages:
            new_blocks.append(copy.deepcopy(dict(b)))

    # Dropped (unmappable, non-gold-namespace) IDs are counted separately and
    # never leaked into mapped object structures as raw old IDs.
    unmapped = {"figure": 0, "table": 0, "emitted": 0}

    def _resolve(page: Any, bid: Any) -> str | None:
        key = (int(page or 0), str(bid))
        return id_map.get(key) or geom_id_map.get(key)

    def _map_one(page: Any, bid: Any, kind: str) -> Any:
        """Resolve to a region ID, or None (counted as dropped) if unmappable."""
        if bid is None:
            return None
        hit = _resolve(page, bid)
        if hit is None:
            unmapped[kind] += 1
            return None
        return hit

    def _map_list(page: Any, ids: Any, kind: str) -> list[Any]:
        if not isinstance(ids, Sequence) or isinstance(ids, (str, bytes)):
            return []
        out: list[Any] = []
        for x in ids:
            if x is None:
                continue
            y = _map_one(page, x, kind)
            if y is not None and y not in out:
                out.append(y)
        return out

    def _remap_asset_owners(obj: Any, kind: str) -> None:
        if not isinstance(obj, dict) or not isinstance(obj.get("asset_owners"), Mapping):
            return
        new_owners: dict[str, Any] = {}
        for k, v in obj["asset_owners"].items():
            ks = str(k)
            if ":" in ks:
                p_s, bid = ks.rsplit(":", 1)
                try:
                    p_i = int(p_s)
                except ValueError:
                    unmapped[kind] += 1
                    continue
                mapped_key = _map_one(p_i, bid, kind)
                if mapped_key is not None:
                    new_owners[f"{p_i}:{mapped_key}"] = v
            else:
                new_owners[ks] = v
        obj["asset_owners"] = new_owners

    figures = mapped_res.get("figures")
    if isinstance(figures, dict):
        _remap_asset_owners(figures, "figure")
        for fig in figures.get("matched_figures") or ():
            if not isinstance(fig, dict):
                continue
            fpage = fig.get("page") or 0
            _seen_assets: set[tuple[int, str]] = set()
            _kept_assets: list[dict[str, Any]] = []
            for ma in fig.get("matched_assets") or ():
                if not (isinstance(ma, dict) and ma.get("block_id") is not None):
                    continue
                _mpg = int(ma.get("page") or fpage or 0)
                _mapped = _map_one(_mpg, ma["block_id"], "figure")
                if _mapped is None or (_mpg, _mapped) in _seen_assets:
                    continue
                _seen_assets.add((_mpg, _mapped))
                ma = dict(ma)
                ma["block_id"] = _mapped
                ma["page"] = _mpg
                _kept_assets.append(ma)
            if isinstance(fig.get("matched_assets"), Sequence):
                fig["matched_assets"] = _kept_assets
            if fig.get("legend_block_id") is not None:
                fig["legend_block_id"] = _map_one(
                    fig.get("legend_page") or fpage, fig["legend_block_id"], "figure"
                )
            for field in _FIG_ID_FIELDS:
                if isinstance(fig.get(field), Sequence) and not isinstance(fig.get(field), (str, bytes)):
                    fig[field] = _map_list(fig.get("legend_page") or fpage, fig[field], "figure")
            _remap_asset_owners(fig, "figure")

    tables = mapped_res.get("tables")
    if isinstance(tables, dict):
        _remap_asset_owners(tables, "table")

        def _remap_table_obj(t: dict[str, Any]) -> None:
            tpage = t.get("page") or t.get("asset_page") or 0
            if t.get("asset_block_id") is not None:
                t["asset_block_id"] = _map_one(
                    t.get("asset_page") or tpage, t["asset_block_id"], "table"
                )
            if t.get("caption_block_id") is not None:
                t["caption_block_id"] = _map_one(tpage, t["caption_block_id"], "table")
            for field in _TBL_LIST_FIELDS:
                if isinstance(t.get(field), Sequence) and not isinstance(t.get(field), (str, bytes)):
                    t[field] = _map_list(tpage, t[field], "table")
            for seg in t.get("segments") or ():
                if isinstance(seg, dict):
                    _remap_table_obj(seg)
            _remap_asset_owners(t, "table")

        for t in tables.get("tables") or ():
            if isinstance(t, dict):
                _remap_table_obj(t)
        for seg in tables.get("segments") or ():
            if isinstance(seg, dict):
                _remap_table_obj(seg)

    emitted: list[list[Any]] = []
    for item in res.get("emitted_block_keys") or ():
        if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
            epg, ebid = int(item[0] or 0), item[1]
            hit = _resolve(epg, ebid)
            if hit is None:
                unmapped["emitted"] += 1
            elif [epg, hit] not in emitted:
                emitted.append([epg, hit])
        else:
            emitted.append(item)  # type: ignore[arg-type]

    mapped_res["blocks"] = new_blocks
    mapped_res["emitted_block_keys"] = emitted
    stats["unmapped_figure_ids"] = unmapped["figure"]
    stats["unmapped_table_ids"] = unmapped["table"]
    stats["unmapped_emitted_keys"] = unmapped["emitted"]
    stats["dropped_unmapped_figure_ids"] = unmapped["figure"]
    stats["dropped_unmapped_table_ids"] = unmapped["table"]
    stats["dropped_unmapped_emitted_keys"] = unmapped["emitted"]
    stats["extra_by_role"] = dict(stats["extra_by_role"])
    return mapped_res, stats


def _normalize_gold_records(
    gold_records: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Copy records, mapping unknown/native statuses to an accepted status."""
    out: list[dict[str, Any]] = []
    for rec in gold_records:
        r = copy.deepcopy(dict(rec))
        labels = r.get("block_labels")
        if isinstance(labels, Mapping):
            new_labels: dict[str, Any] = {}
            for bid, info in labels.items():
                info = dict(info) if isinstance(info, Mapping) else {}
                if str(info.get("status") or "") not in _ACCEPTED_STATUSES:
                    info["status"] = "h2_adjudicated"
                new_labels[str(bid)] = info
            r["block_labels"] = new_labels
        out.append(r)
    return out


def evaluate_native_gold(
    gold_records: Sequence[Mapping[str, Any]],
    results_by_key: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Remap engine results to native regions, then evaluate with include_missing."""
    gold_by_key: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        gold_by_key[str(rec.get("key") or "")].append(rec)

    mapped_by_key: dict[str, Any] = {}
    agg = _empty_stats()
    agg["extra_by_role"] = Counter()
    per_key: dict[str, Any] = {}
    for key, recs in gold_by_key.items():
        res = results_by_key.get(key)
        if not res:
            continue
        mapped, stats = remap_result_to_native(res, list(recs))
        mapped_by_key[key] = mapped
        _merge_stats(agg, stats)
        per_key[key] = {k: v for k, v in stats.items() if k != "extra_by_role"}
        per_key[key]["extra_by_role"] = dict(stats.get("extra_by_role") or {})

    result = evaluate_engine_against_gold(
        gold_records=_normalize_gold_records(gold_records),
        results_by_key=mapped_by_key,
        include_missing=True,
    )
    agg["extra_by_role"] = dict(agg["extra_by_role"])
    agg["match_rate"] = round(agg["blocks_matched"] / max(1, agg["gold_regions"]), 4)
    result["native_mapping"] = agg
    result["native_mapping_by_key"] = per_key
    result["missing_role"] = MISSING_ROLE
    return result


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [
        json.loads(ln)
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]


def _run_variant(
    *,
    vault: Path,
    zotero_storage: Path | None,
    db_map: dict[str, str],
    keys: Sequence[str],
) -> dict[str, Any]:
    from eval_migration_vs_legacy import resolve_pdf_for_key  # noqa: E402

    from paperforge_ocr.runtime import EngineOptions, parse_document  # noqa: E402

    opts = EngineOptions(
        arbiter_mode="hybrid",
        pdf_backend="pdfium",
        materialize_assets=False,
        export_markdown=True,
    )
    results_by_key: dict[str, Any] = {}
    errors: dict[str, str] = {}
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix="pfocr_native_eval_") as tmp_str:
        tmp_root = Path(tmp_str)
        for idx, key in enumerate(keys):
            raw_rows = _read_jsonl(vault / key / "canonical" / "blocks.raw.jsonl")
            if not raw_rows:
                results_by_key[key] = {"status": "error", "error": "missing raw rows"}
                errors[key] = "missing raw rows"
                continue
            pdf_p = resolve_pdf_for_key(key, vault, zotero_storage, db_map)
            bdir = tmp_root / key
            try:
                parse_document(
                    raw_rows,
                    bdir,
                    doc_id=key,
                    pdf_path=pdf_p if pdf_p and Path(pdf_p).is_file() else None,
                    options=opts,
                )
                sblocks = _read_jsonl(bdir / "derived" / "blocks.structured.jsonl")
                fig_inv = json.loads(
                    (bdir / "derived" / "figure_inventory.json").read_text(encoding="utf-8")
                )
                tbl_inv = json.loads(
                    (bdir / "derived" / "table_inventory.json").read_text(encoding="utf-8")
                )
                rmap = json.loads(
                    (bdir / "exports" / "render-map.json").read_text(encoding="utf-8")
                )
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
            except Exception as exc:  # noqa: BLE001 - record and continue
                results_by_key[key] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
                errors[key] = results_by_key[key]["error"]
            if (idx + 1) % 10 == 0 or idx + 1 == len(keys):
                print(f"[native-eval] {vault} parsed {idx + 1}/{len(keys)} papers", flush=True)
    return {
        "results_by_key": results_by_key,
        "errors": errors,
        "runtime_s": round(time.time() - t0, 1),
    }


def _delta(a: Any, b: Any) -> float | None:
    if a is None or b is None:
        return None
    try:
        return round(float(a) - float(b), 4)
    except (TypeError, ValueError):
        return None


def _paired_delta(v16: Mapping[str, Any], v18: Mapping[str, Any]) -> dict[str, Any]:
    o16 = v16.get("overall") or {}
    o18 = v18.get("overall") or {}
    out: dict[str, Any] = {
        "macro_f1_18_minus_16": _delta(o18.get("macro_f1"), o16.get("macro_f1")),
        "per_class_f1_delta": {},
        "heading_recall_delta": _delta(
            (o18.get("heading_survival") or {}).get("recall"),
            (o16.get("heading_survival") or {}).get("recall"),
        ),
        "body_recall_delta": _delta(
            (o18.get("body_survival") or {}).get("recall"),
            (o16.get("body_survival") or {}).get("recall"),
        ),
        "body_false_swallow_rate_delta": _delta(
            (o18.get("body_survival") or {}).get("false_swallow_rate"),
            (o16.get("body_survival") or {}).get("false_swallow_rate"),
        ),
        "body_broad_swallow_rate_delta": _delta(
            (o18.get("body_survival") or {}).get("broad_swallow_rate"),
            (o16.get("body_survival") or {}).get("broad_swallow_rate"),
        ),
        "chrome_suppression_rate_delta": _delta(
            (o18.get("independent_chrome_suppression") or {}).get("suppression_rate"),
            (o16.get("independent_chrome_suppression") or {}).get("suppression_rate"),
        ),
        "visual_objects_f1_delta": {},
        "mapping_blocks_matched_delta": _delta(
            (o18.get("native_mapping") or {}).get("blocks_matched"),
            (o16.get("native_mapping") or {}).get("blocks_matched"),
        ),
        "mapping_missing_regions_delta": _delta(
            (o18.get("native_mapping") or {}).get("missing_regions"),
            (o16.get("native_mapping") or {}).get("missing_regions"),
        ),
    }
    for role, vals in ((o18.get("per_class") or {}).items()):
        out["per_class_f1_delta"][role] = _delta(
            vals.get("f1"), ((o16.get("per_class") or {}).get(role) or {}).get("f1")
        )
    for name, vals in ((o18.get("visual_objects") or {}).items()):
        out["visual_objects_f1_delta"][name] = _delta(
            vals.get("f1"), ((o16.get("visual_objects") or {}).get(name) or {}).get("f1")
        )
    return out


def _eval_variant(
    gold_records: list[dict[str, Any]],
    run: Mapping[str, Any],
) -> dict[str, Any]:
    results_by_key = run.get("results_by_key") or {}
    overall = evaluate_native_gold(gold_records, results_by_key)
    by_stratum: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        grouped[str(rec.get("stratum") or "unknown")].append(rec)
    for stratum, recs in sorted(grouped.items()):
        by_stratum[stratum] = evaluate_native_gold(recs, results_by_key)
    return {
        "overall": overall,
        "by_stratum": by_stratum,
        "papers_ok": sum(1 for v in results_by_key.values() if (v or {}).get("status") == "ok"),
        "papers_error": dict(run.get("errors") or {}),
        "runtime_s": run.get("runtime_s"),
    }


def _render_md(report: Mapping[str, Any]) -> str:
    lines = [
        "# Native-PDF Gold Evaluation (1.6 vs 1.8 raw OCR)",
        "",
        f"- Gold records: `{report.get('gold_records')}` pages, `{report.get('gold_papers')}` papers",
        f"- Runtime (s): `{report.get('runtime_s')}`",
        "",
    ]

    def _section(name: str, v: Mapping[str, Any]) -> None:
        o = v.get("overall") or {}
        m = o.get("native_mapping") or {}
        hs, bs = o.get("heading_survival") or {}, o.get("body_survival") or {}
        ch = o.get("independent_chrome_suppression") or {}
        lines.extend(
            [
                f"## {name}",
                "",
                f"- Papers ok: `{v.get('papers_ok')}`; errors: `{len(v.get('papers_error') or {})}`; runtime_s: `{v.get('runtime_s')}`",
                f"- Pages evaluated: `{o.get('pages_evaluated')}`; Macro-F1 (roles): `{o.get('macro_f1')}`",
                f"- Heading survival: `{hs.get('survived')}/{hs.get('total')}` recall `{hs.get('recall')}`",
                f"- Body survival: `{bs.get('survived')}/{bs.get('total')}` recall `{bs.get('recall')}`; "
                f"false swallow `{bs.get('false_swallowed')}` ({bs.get('false_swallow_rate')}), "
                f"broad swallow `{bs.get('broad_swallowed')}` ({bs.get('broad_swallow_rate')})",
                f"- Chrome suppression: `{ch.get('suppressed')}/{ch.get('total_gt_chrome')}` = `{ch.get('suppression_rate')}`",
                f"- Mapping: matched `{m.get('blocks_matched')}` / gold `{m.get('gold_regions')}` "
                f"(match_rate `{m.get('match_rate')}`), missing `{m.get('missing_regions')}`, "
                f"extra `{m.get('extra_blocks')}`, geom-mapped `{m.get('geom_mapped_blocks')}`, "
                f"dropped unmapped figure/table/emitted ids "
                f"`{m.get('dropped_unmapped_figure_ids')}/{m.get('dropped_unmapped_table_ids')}/{m.get('dropped_unmapped_emitted_keys')}`",
                "",
                "| Role | P | R | F1 | TP | FP | FN |",
                "|---|---|---|---|---|---|---|",
            ]
        )
        for role, vals in sorted((o.get("per_class") or {}).items()):
            lines.append(
                f"| {role} | {vals.get('precision')} | {vals.get('recall')} | {vals.get('f1')} "
                f"| {vals.get('tp')} | {vals.get('fp')} | {vals.get('fn')} |"
            )
        lines.extend(["", "| Object metric | P | R | F1 |", "|---|---|---|---|"])
        for oname, vals in sorted((o.get("visual_objects") or {}).items()):
            lines.append(
                f"| {oname} | {vals.get('precision')} | {vals.get('recall')} | {vals.get('f1')} |"
            )
        lines.extend(["", "| Stratum | Macro-F1 | Heading R | Body R | Pages |", "|---|---|---|---|---|"])
        for stratum, sv in sorted((v.get("by_stratum") or {}).items()):
            lines.append(
                f"| {stratum} | {sv.get('macro_f1')} | {(sv.get('heading_survival') or {}).get('recall')} "
                f"| {(sv.get('body_survival') or {}).get('recall')} | {sv.get('pages_evaluated')} |"
            )
        lines.append("")

    for name in ("1.6", "1.8"):
        if name in (report.get("variants") or {}):
            _section(f"Variant {name}", report["variants"][name])

    if "paired_delta" in report:
        d = report["paired_delta"]
        lines.extend(
            [
                "## Paired delta (1.8 − 1.6)",
                "",
                f"- Macro-F1 delta: `{d.get('macro_f1_18_minus_16')}`",
                f"- Heading recall delta: `{d.get('heading_recall_delta')}`; body recall delta: `{d.get('body_recall_delta')}`",
                f"- False swallow rate delta: `{d.get('body_false_swallow_rate_delta')}`; broad: `{d.get('body_broad_swallow_rate_delta')}`",
                f"- Chrome suppression delta: `{d.get('chrome_suppression_rate_delta')}`",
                f"- Mapping matched delta: `{d.get('mapping_blocks_matched_delta')}`; missing delta: `{d.get('mapping_missing_regions_delta')}`",
                "",
                "| Role | ΔF1 (1.8−1.6) |",
                "|---|---|",
            ]
        )
        for role, dv in sorted((d.get("per_class_f1_delta") or {}).items()):
            lines.append(f"| {role} | {dv} |")
        lines.extend(["", "| Object metric | ΔF1 |", "|---|---|"])
        for oname, dv in sorted((d.get("visual_objects_f1_delta") or {}).items()):
            lines.append(f"| {oname} | {dv} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate OCR variants against native-PDF gold.")
    p.add_argument("--gold", type=Path, required=True)
    p.add_argument("--zotero-storage", type=Path, default=Path("D:/L/Med/Research/99_System/Zotero/storage"))
    p.add_argument("--db-path", type=Path, default=Path("D:/L/OB/Literature-hub/.paperforge/indexes/paperforge.db"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--vault-16", type=Path, default=Path("D:/L/OB/Literature-hub/.paperforge/ocr"))
    p.add_argument("--vault-18", type=Path, default=Path("D:/L/AI/PaperForge-trans/target/pocr18_vault"))
    p.add_argument("--only-18", action="store_true", help="Skip the 1.6 variant.")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.time()
    from eval_migration_vs_legacy import build_db_pdf_map  # noqa: E402

    gold_records = _read_jsonl(args.gold)
    keys = sorted({str(r.get("key") or "") for r in gold_records if r.get("key")})
    db_map = build_db_pdf_map(args.db_path) if args.db_path else {}

    variants: dict[str, Any] = {}
    variant_specs = [("1.8", args.vault_18)]
    if not args.only_18:
        variant_specs = [("1.6", args.vault_16), ("1.8", args.vault_18)]
    for name, vault in variant_specs:
        run = _run_variant(
            vault=vault,
            zotero_storage=args.zotero_storage,
            db_map=db_map,
            keys=keys,
        )
        variants[name] = _eval_variant(gold_records, run)

    report: dict[str, Any] = {
        "gold": str(args.gold),
        "gold_records": len(gold_records),
        "gold_papers": len(keys),
        "vault_16": str(args.vault_16),
        "vault_18": str(args.vault_18),
        "variants": variants,
        "runtime_s": round(time.time() - t_start, 1),
    }
    if "1.6" in variants and "1.8" in variants:
        report["paired_delta"] = _paired_delta(variants["1.6"], variants["1.8"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "native_eval_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (args.out / "native_eval_report.md").write_text(_render_md(report), encoding="utf-8")
    print(
        f"Wrote {args.out / 'native_eval_report.json'} and native_eval_report.md "
        f"in {report['runtime_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
