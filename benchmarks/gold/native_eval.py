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


# ---------------------------------------------------------------------------
# Content-level metrics (CER/WER, formula/table proxies, reading order)
# ---------------------------------------------------------------------------
# Normalization (documented): Unicode NFKC; soft hyphens removed; end-of-line
# hyphenation ("exam-\nple" -> "example") rejoined; all whitespace runs
# (incl. newlines) collapsed to single spaces; ends stripped. CER is computed
# case-sensitively on this normalized string; WER tokens are whitespace-split
# and lowercased. Missing/unmatched gold regions count as CER=WER=1.0.
CONTENT_TEXT_ROLES = (
    "paper_title", "frontmatter_meta", "heading", "figure_caption",
    "table_caption", "body_or_formula", "reference", "callout_box",
    "figure_inner_text", "table_asset",
)
PROSE_ROLES = (
    "paper_title", "heading", "body_or_formula", "figure_caption",
    "table_caption", "figure_inner_text", "callout_box",
)
_MATH_CHARS = set("=±×÷≤≥≈∑∫√^_∞αβγδλμσθφ→←⇌℃°%")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+")


def normalize_content_text(text: Any) -> str:
    """NFKC + dehyphenate + collapse whitespace (see module comment above)."""
    import unicodedata

    s = unicodedata.normalize("NFKC", str(text or ""))
    s = s.replace("\u00ad", "")
    s = re.sub(r"(\w)-\s*\n\s*", r"\1", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def _content_tokens(normalized: str) -> list[str]:
    return [t.lower() for t in normalized.split() if t]


def _edit_distance_seq(a: Sequence[Any], b: Sequence[Any]) -> int:
    """Levenshtein distance with common prefix/suffix trimming.

    Uses rapidfuzz's C Levenshtein for plain strings when available;
    falls back to a difflib-alignment distance for pathologically long
    middles (still a valid edit alignment, marginally non-minimal).
    """
    try:
        from rapidfuzz.distance import Levenshtein as _RFLev  # noqa: PLC0415

        return int(_RFLev.distance(list(a), list(b))) if not isinstance(a, str) else int(_RFLev.distance(a, b))
    except Exception:  # noqa: BLE001 - fall through to pure-Python DP
        pass
    a, b = list(a), list(b)
    pre = 0
    while pre < len(a) and pre < len(b) and a[pre] == b[pre]:
        pre += 1
    suf = 0
    while suf < len(a) - pre and suf < len(b) - pre and a[len(a) - 1 - suf] == b[len(b) - 1 - suf]:
        suf += 1
    a_mid, b_mid = a[pre:len(a) - suf or None][: len(a) - suf] if suf else a[pre:], b[pre:len(b) - suf or None][: len(b) - suf] if suf else b[pre:]
    if not a_mid:
        return len(b_mid)
    if not b_mid:
        return len(a_mid)
    if len(a_mid) * len(b_mid) > 4_000_000:
        import difflib

        dist = 0
        for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=a_mid, b=b_mid, autojunk=False).get_opcodes():
            if tag in ("replace", "delete"):
                dist += i2 - i1
            if tag in ("replace", "insert"):
                dist += max(0, (j2 - j1) - (i2 - i1)) if tag == "replace" else (j2 - j1)
        return dist
    prev = list(range(len(b_mid) + 1))
    for i, ca in enumerate(a_mid, 1):
        cur = [i]
        for j, cb in enumerate(b_mid, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (0 if ca == cb else 1)))
        prev = cur
    return prev[-1]


def _symbol_seq(normalized: str) -> list[str]:
    """Ordered math symbols: single MATH_CHARS plus LaTeX commands (proxy)."""
    # Order in text: scan positions (commands as one unit).
    positioned: list[tuple[int, str]] = []
    idx = 0
    while idx < len(normalized):
        if normalized[idx] == "\\":
            m = _LATEX_CMD_RE.match(normalized, idx)
            if m:
                positioned.append((idx, m.group(0)))
                idx = m.end()
                continue
        if normalized[idx] in _MATH_CHARS:
            positioned.append((idx, normalized[idx]))
        idx += 1
    return [s for _, s in sorted(positioned)]


def _empty_content_agg() -> dict[str, Any]:
    return {
        "regions_total": 0, "regions_matched": 0, "regions_missing": 0,
        "char_ref": 0, "char_edits": 0, "word_ref": 0, "word_edits": 0,
        "cer_sum": 0.0, "wer_sum": 0.0,
        "matched_char_ref": 0, "matched_char_edits": 0,
        "matched_word_ref": 0, "matched_word_edits": 0,
        "matched_cer_sum": 0.0, "matched_wer_sum": 0.0,
    }


def _finalize_content_agg(agg: Mapping[str, Any]) -> dict[str, Any]:
    n = int(agg.get("regions_total") or 0)
    nm = int(agg.get("regions_matched") or 0)
    out = dict(agg)
    out["cer_micro"] = round(agg["char_edits"] / agg["char_ref"], 4) if agg.get("char_ref") else None
    out["wer_micro"] = round(agg["word_edits"] / agg["word_ref"], 4) if agg.get("word_ref") else None
    out["cer_macro"] = round(agg["cer_sum"] / n, 4) if n else None
    out["wer_macro"] = round(agg["wer_sum"] / n, 4) if n else None
    out["cer_matched_micro"] = round(agg["matched_char_edits"] / agg["matched_char_ref"], 4) if agg.get("matched_char_ref") else None
    out["wer_matched_micro"] = round(agg["matched_word_edits"] / agg["matched_word_ref"], 4) if agg.get("matched_word_ref") else None
    out["cer_matched_macro"] = round(agg["matched_cer_sum"] / nm, 4) if nm else None
    out["wer_matched_macro"] = round(agg["matched_wer_sum"] / nm, 4) if nm else None
    out["text_coverage"] = round(nm / n, 4) if n else None
    return out


def compute_content_metrics(
    gold_records: Sequence[Mapping[str, Any]],
    results_by_key: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """CER/WER + formula/table proxies + XY-cut reading order vs native gold.

    Gold text = native region ``text``; engine text = mapped engine block
    ``text`` (1:1 role match; missing placeholders count CER=WER=1.0).
    Formula/table numbers are proxies (no full LaTeX CDM / TEDS exists in
    this gold). Reading order is reference-based (XY-cut over gold native
    bboxes), not manual reading-order gold.
    """
    from gold.reading_order_eval import _tau_and_counts, _xy_cut_order  # noqa: PLC2701

    gold_by_key: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        gold_by_key[str(rec.get("key") or "")].append(rec)

    overall = _empty_content_agg()
    per_role: dict[str, dict[str, Any]] = {}
    formula = {"gold_regions": 0, "sym_gold": 0, "sym_pred": 0, "sym_tp": 0, "sym_edits": 0, "sym_ref": 0}
    checks = {
        "heading_total": 0, "heading_text_present": 0, "heading_missing": 0,
        "body_total": 0, "body_text_present": 0, "body_missing": 0,
        "text_regions_total": 0, "text_regions_engine_nonempty": 0,
    }
    ro_taus: list[float] = []
    ro_conc = ro_disc = ro_pages = 0

    for key, recs in gold_by_key.items():
        res = results_by_key.get(key)
        mapped: dict[str, Any] = {}
        if res and str(res.get("status") or "") == "ok":
            mapped, _stats = remap_result_to_native(res, list(recs))
        blocks_by_pr: dict[tuple[int, str], Mapping[str, Any]] = {}
        for b in mapped.get("blocks") or ():
            if isinstance(b, Mapping):
                blocks_by_pr[(int(b.get("page") or 0), str(b.get("block_id") or ""))] = b
        emitted = mapped.get("emitted_block_keys") or []

        for rec in recs:
            pg = int(rec.get("page") or 0)
            regions = _regions_of(rec)
            # Reading order: XY-cut reference over gold prose bboxes.
            prose_items: list[tuple[str, tuple[float, float, float, float]]] = []
            gold_role_by_id: dict[str, str] = {}
            for region in regions:
                rid = str(region.get("region_id") or "")
                role = str(region.get("role") or "")
                gold_role_by_id[rid] = role
                if role in PROSE_ROLES:
                    bb = _bbox(region.get("bbox") or region.get("region_bbox"))
                    if rid and bb is not None:
                        prose_items.append((rid, (bb[0], bb[1], bb[2], bb[3])))
            if len(prose_items) >= 2:
                ref_order = _xy_cut_order(list(prose_items))
                emitted_prose: list[str] = []
                for item in emitted:
                    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)) and len(item) >= 2:
                        if int(item[0] or 0) == pg and gold_role_by_id.get(str(item[1])) in PROSE_ROLES:
                            if str(item[1]) not in emitted_prose:
                                emitted_prose.append(str(item[1]))
                tau, conc, disc = _tau_and_counts(emitted_prose, ref_order)
                if tau is not None:
                    ro_taus.append(float(tau))
                    ro_conc += conc
                    ro_disc += disc
                    ro_pages += 1

            for region in regions:
                role = str(region.get("role") or "")
                if role not in CONTENT_TEXT_ROLES:
                    continue
                gold_norm = normalize_content_text(region.get("text"))
                if not gold_norm:
                    continue
                rid = str(region.get("region_id") or "")
                blk = blocks_by_pr.get((pg, rid))
                is_missing = blk is None or str(blk.get("role") or "") == MISSING_ROLE
                eng_norm = "" if is_missing else normalize_content_text(blk.get("text"))
                gold_tokens = _content_tokens(gold_norm)
                eng_tokens = _content_tokens(eng_norm)
                if is_missing or not eng_norm:
                    if is_missing:
                        c_edits, w_edits = len(gold_norm), len(gold_tokens)
                        cer = wer = 1.0
                    else:
                        c_edits, w_edits = len(gold_norm), len(gold_tokens)
                        cer = wer = 1.0
                else:
                    c_edits = _edit_distance_seq(gold_norm, eng_norm)
                    w_edits = _edit_distance_seq(gold_tokens, eng_tokens)
                    cer = c_edits / max(1, len(gold_norm))
                    wer = w_edits / max(1, len(gold_tokens))
                for agg in (overall, per_role.setdefault(role, _empty_content_agg())):
                    agg["regions_total"] += 1
                    agg["char_ref"] += len(gold_norm)
                    agg["char_edits"] += c_edits
                    agg["word_ref"] += len(gold_tokens)
                    agg["word_edits"] += w_edits
                    agg["cer_sum"] += cer
                    agg["wer_sum"] += wer
                    if not is_missing:
                        agg["regions_matched"] += 1
                        agg["matched_char_ref"] += len(gold_norm)
                        agg["matched_char_edits"] += c_edits
                        agg["matched_word_ref"] += len(gold_tokens)
                        agg["matched_word_edits"] += w_edits
                        agg["matched_cer_sum"] += cer
                        agg["matched_wer_sum"] += wer
                    else:
                        agg["regions_missing"] += 1
                checks["text_regions_total"] += 1
                if eng_norm:
                    checks["text_regions_engine_nonempty"] += 1
                if role == "heading":
                    checks["heading_total"] += 1
                    checks["heading_text_present"] += 1 if eng_norm else 0
                    checks["heading_missing"] += 1 if is_missing else 0
                if role == "body_or_formula":
                    checks["body_total"] += 1
                    checks["body_text_present"] += 1 if eng_norm else 0
                    checks["body_missing"] += 1 if is_missing else 0
                # Formula proxy subset (gold or engine carries math signals).
                if _symbol_seq(gold_norm) or _symbol_seq(eng_norm):
                    g_syms, e_syms = _symbol_seq(gold_norm), _symbol_seq(eng_norm)
                    formula["gold_regions"] += 1
                    formula["sym_gold"] += len(g_syms)
                    formula["sym_pred"] += len(e_syms)
                    gc, ec = Counter(g_syms), Counter(e_syms)
                    formula["sym_tp"] += sum(min(gc[s], ec[s]) for s in gc.keys() & ec.keys())
                    formula["sym_ref"] += len(g_syms)
                    formula["sym_edits"] += _edit_distance_seq(g_syms, e_syms) if g_syms else len(e_syms)

    total_pairs = ro_conc + ro_disc
    fp = formula["sym_tp"]
    f_prec = fp / formula["sym_pred"] if formula["sym_pred"] else None
    f_rec = fp / formula["sym_gold"] if formula["sym_gold"] else None
    f_f1 = (2 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec is not None and f_rec is not None and (f_prec + f_rec) > 0) else None
    table_agg = per_role.get("table_asset") or _empty_content_agg()
    return {
        "normalization": "NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0",
        "roles_included": list(CONTENT_TEXT_ROLES),
        "overall": _finalize_content_agg(overall),
        "per_role": {r: _finalize_content_agg(a) for r, a in sorted(per_role.items())},
        "formula_math_proxy": {
            "note": "PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)",
            "gold_regions": formula["gold_regions"],
            "symbol_precision": round(f_prec, 4) if f_prec is not None else None,
            "symbol_recall": round(f_rec, 4) if f_rec is not None else None,
            "symbol_f1": round(f_f1, 4) if f_f1 is not None else None,
            "symbol_cer_micro": round(formula["sym_edits"] / formula["sym_ref"], 4) if formula["sym_ref"] else None,
            "sym_gold": formula["sym_gold"], "sym_pred": formula["sym_pred"], "sym_tp": fp,
        },
        "table_text_proxy": {
            "note": "PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)",
            **_finalize_content_agg(table_agg),
        },
        "reading_order": {
            "note": "Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)",
            "pages_evaluated": ro_pages,
            "mean_kendall_tau": round(sum(ro_taus) / len(ro_taus), 4) if ro_taus else None,
            "concordant_pairs": ro_conc, "discordant_pairs": ro_disc,
            "concordant_rate": round(ro_conc / total_pairs, 4) if total_pairs else None,
            "prose_roles": list(PROSE_ROLES),
        },
        "content_checks": checks,
    }


_SPLIT_ALIASES = {"dev": "dev", "sealed_holdout": "sealed_holdout", "holdout": "sealed_holdout", "sealed": "sealed_holdout", "test": "sealed_holdout"}


def load_split_manifest(path: Path, gold_keys: Sequence[str]) -> dict[str, Any]:
    """Load split manifest; fail if any gold key is missing. Returns mapping+meta."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    entries: Any = raw.get("papers") if isinstance(raw, Mapping) else raw
    if isinstance(entries, Mapping):
        entries = [{"key": k, **(v if isinstance(v, Mapping) else {})} for k, v in entries.items()]
    key_to_split: dict[str, str] = {}
    key_to_journal: dict[str, str] = {}
    for e in entries or ():
        if not isinstance(e, Mapping):
            continue
        k = str(e.get("key") or e.get("paper_key") or e.get("id") or "")
        sp = _SPLIT_ALIASES.get(str(e.get("split") or "").strip().lower())
        if not k or sp is None:
            continue
        key_to_split[k] = sp
        key_to_journal[k] = str(e.get("journal") or "")
    missing = sorted(set(str(k) for k in gold_keys) - set(key_to_split))
    if missing:
        raise ValueError(
            f"split manifest {path} missing {len(missing)} gold keys (e.g. {missing[:5]}); refusing to evaluate"
        )
    by_split_keys: dict[str, list[str]] = defaultdict(list)
    for k, sp in key_to_split.items():
        by_split_keys[sp].append(k)
    # Placeholder journal identities (empty / unknown_journal) carry no usable
    # journal identity and are excluded from the overlap metric.
    _placeholder_journals = {"", "unknown_journal", "unknown"}
    journals = {sp: sorted({key_to_journal[k] for k in ks if key_to_journal.get(k) not in _placeholder_journals}) for sp, ks in by_split_keys.items()}
    overlap = sorted(set(journals.get("dev", [])) & set(journals.get("sealed_holdout", [])))
    return {
        "key_to_split": key_to_split,
        "key_to_journal": key_to_journal,
        "by_split": dict(by_split_keys),
        "journals_by_split": journals,
        "journal_overlap": overlap,
        "papers_by_split": {sp: len(ks) for sp, ks in by_split_keys.items()},
    }


def split_gold_records(
    gold_records: Sequence[Mapping[str, Any]],
    key_to_split: Mapping[str, str],
) -> dict[str, list[dict[str, Any]]]:
    out: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        sp = key_to_split.get(str(rec.get("key") or ""))
        if sp:
            out[sp].append(dict(rec))
    return dict(out)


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
    split_map: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    results_by_key = run.get("results_by_key") or {}
    print("[native-eval] scoring overall...", flush=True)
    overall = evaluate_native_gold(gold_records, results_by_key)
    print("[native-eval] scoring strata...", flush=True)
    by_stratum: dict[str, Any] = {}
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in gold_records:
        grouped[str(rec.get("stratum") or "unknown")].append(rec)
    for stratum, recs in sorted(grouped.items()):
        by_stratum[stratum] = evaluate_native_gold(recs, results_by_key)
    print("[native-eval] scoring content metrics (overall)...", flush=True)
    out: dict[str, Any] = {
        "overall": overall,
        "by_stratum": by_stratum,
        "papers_ok": sum(1 for v in results_by_key.values() if (v or {}).get("status") == "ok"),
        "papers_error": dict(run.get("errors") or {}),
        "runtime_s": run.get("runtime_s"),
        "content_metrics": compute_content_metrics(gold_records, results_by_key),
    }
    if split_map:
        print("[native-eval] scoring splits...", flush=True)
        split_recs = split_gold_records(gold_records, split_map)
        by_split: dict[str, Any] = {}
        for sp in ("dev", "sealed_holdout"):
            recs = split_recs.get(sp) or []
            if not recs:
                continue
            by_split[sp] = {
                "papers": len({str(r.get("key") or "") for r in recs}),
                "pages": len(recs),
                "evaluation": evaluate_native_gold(recs, results_by_key),
                "content_metrics": compute_content_metrics(recs, results_by_key),
            }
        out["by_split"] = by_split
    return out


def _render_md(report: Mapping[str, Any]) -> str:
    lines = [
        "# Native-PDF Gold Evaluation (1.6 vs 1.8 raw OCR)",
        "",
        f"- Gold records: `{report.get('gold_records')}` pages, `{report.get('gold_papers')}` papers",
        f"- Runtime (s): `{report.get('runtime_s')}`",
        "",
    ]
    splits = report.get("splits") or {}
    if splits:
        lines.extend([
            "## Splits",
            "",
            f"- Manifest: `{report.get('split_manifest')}`",
            f"- Papers by split: `{splits.get('papers_by_split')}`; pages by split: `{splits.get('pages_by_split')}`",
            f"- Journals by split: `{splits.get('journals_by_split')}`",
            f"- Journal overlap (dev ∩ sealed_holdout): `{splits.get('journal_overlap')}`",
            "",
        ])

    def _content_section(cm: Mapping[str, Any]) -> None:
        o = cm.get("overall") or {}
        lines.extend([
            f"- Content normalization: {cm.get('normalization')}",
            f"- Content overall: regions `{o.get('regions_total')}` matched `{o.get('regions_matched')}` "
            f"missing `{o.get('regions_missing')}` coverage `{o.get('text_coverage')}`; "
            f"CER micro `{o.get('cer_micro')}` macro `{o.get('cer_macro')}` (matched-only micro `{o.get('cer_matched_micro')}` macro `{o.get('cer_matched_macro')}`); "
            f"WER micro `{o.get('wer_micro')}` macro `{o.get('wer_macro')}` (matched-only micro `{o.get('wer_matched_micro')}` macro `{o.get('wer_matched_macro')}`)",
            "",
            "| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |",
            "|---|---|---|---|---|---|---|",
        ])
        for role, vals in sorted((cm.get("per_role") or {}).items()):
            lines.append(
                f"| {role} | {vals.get('regions_total')} | {vals.get('cer_micro')} | {vals.get('wer_micro')} "
                f"| {vals.get('cer_macro')} | {vals.get('wer_macro')} | {vals.get('text_coverage')} |"
            )
        fp = cm.get("formula_math_proxy") or {}
        tp = cm.get("table_text_proxy") or {}
        ro = cm.get("reading_order") or {}
        ck = cm.get("content_checks") or {}
        lines.extend([
            "",
            f"- Formula proxy ({fp.get('note')}): gold_regions `{fp.get('gold_regions')}` "
            f"symbol P/R/F1 `{fp.get('symbol_precision')}`/`{fp.get('symbol_recall')}`/`{fp.get('symbol_f1')}` "
            f"symbol CER `{fp.get('symbol_cer_micro')}` (gold/pred/tp `{fp.get('sym_gold')}`/`{fp.get('sym_pred')}`/`{fp.get('sym_tp')}`)",
            f"- Table proxy ({tp.get('note')}): regions `{tp.get('regions_total')}` CER micro `{tp.get('cer_micro')}` macro `{tp.get('cer_macro')}`; WER micro `{tp.get('wer_micro')}` macro `{tp.get('wer_macro')}`",
            f"- Reading order ({ro.get('note')}): pages `{ro.get('pages_evaluated')}` mean Kendall tau `{ro.get('mean_kendall_tau')}` "
            f"concordant rate `{ro.get('concordant_rate')}` (concordant `{ro.get('concordant_pairs')}` / discordant `{ro.get('discordant_pairs')}`)",
            f"- Content checks: heading present `{ck.get('heading_text_present')}/{ck.get('heading_total')}` (missing `{ck.get('heading_missing')}`); "
            f"body present `{ck.get('body_text_present')}/{ck.get('body_total')}` (missing `{ck.get('body_missing')}`); "
            f"text regions engine-nonempty `{ck.get('text_regions_engine_nonempty')}/{ck.get('text_regions_total')}`",
            "",
        ])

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
        # Split tables + content metrics for this variant.
        for sp, sv in sorted((v.get("by_split") or {}).items()):
            ev = sv.get("evaluation") or {}
            sm = ev.get("native_mapping") or {}
            hs2, bs2 = ev.get("heading_survival") or {}, ev.get("body_survival") or {}
            ch2 = ev.get("independent_chrome_suppression") or {}
            lines.extend([
                f"### Split `{sp}` (papers `{sv.get('papers')}`, pages `{sv.get('pages')}`)",
                "",
                f"- Macro-F1: `{ev.get('macro_f1')}`; heading R `{hs2.get('recall')}` ({hs2.get('survived')}/{hs2.get('total')}); "
                f"body R `{bs2.get('recall')}` ({bs2.get('survived')}/{bs2.get('total')}); chrome `{ch2.get('suppression_rate')}`",
                f"- Mapping: matched `{sm.get('blocks_matched')}`/`{sm.get('gold_regions')}` rate `{sm.get('match_rate')}`, missing `{sm.get('missing_regions')}`, extra `{sm.get('extra_blocks')}`",
                "",
                "| Role | P | R | F1 | TP | FP | FN |",
                "|---|---|---|---|---|---|---|",
            ])
            for role, vals in sorted((ev.get("per_class") or {}).items()):
                lines.append(
                    f"| {role} | {vals.get('precision')} | {vals.get('recall')} | {vals.get('f1')} "
                    f"| {vals.get('tp')} | {vals.get('fp')} | {vals.get('fn')} |"
                )
            lines.extend(["", "| Object metric | P | R | F1 |", "|---|---|---|---|"])
            for oname, vals in sorted((ev.get("visual_objects") or {}).items()):
                lines.append(f"| {oname} | {vals.get('precision')} | {vals.get('recall')} | {vals.get('f1')} |")
            lines.append("")
            _content_section(sv.get("content_metrics") or {})
        if v.get("content_metrics"):
            lines.append("### Content metrics (overall)")
            lines.append("")
            _content_section(v["content_metrics"])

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
    p.add_argument("--split-json", type=Path, default=None,
                   help="Split manifest (papers key/journal/split); fails if any gold key missing.")
    p.add_argument("--report-stem", default="native_eval_report",
                   help="Report file stem (e.g. native_eval_report_v5).")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_arg_parser().parse_args(argv)
    t_start = time.time()
    from eval_migration_vs_legacy import build_db_pdf_map  # noqa: E402

    gold_records = _read_jsonl(args.gold)
    keys = sorted({str(r.get("key") or "") for r in gold_records if r.get("key")})
    split_meta: dict[str, Any] | None = None
    split_map: dict[str, str] | None = None
    if args.split_json:
        try:
            split_meta = load_split_manifest(args.split_json, keys)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            print(f"ERROR: split manifest unusable: {exc}")
            return 2
        split_map = split_meta["key_to_split"]
        pages_by_split = {
            sp: sum(1 for r in gold_records if split_map.get(str(r.get("key") or "")) == sp)
            for sp in split_meta["papers_by_split"]
        }
        split_meta["pages_by_split"] = pages_by_split
        print(
            f"[native-eval] splits: papers={split_meta['papers_by_split']} pages={pages_by_split} "
            f"journal_overlap={split_meta['journal_overlap']}"
        )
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
        variants[name] = _eval_variant(gold_records, run, split_map=split_map)

    report: dict[str, Any] = {
        "gold": str(args.gold),
        "gold_records": len(gold_records),
        "gold_papers": len(keys),
        "vault_16": str(args.vault_16),
        "vault_18": str(args.vault_18),
        "variants": variants,
        "runtime_s": round(time.time() - t_start, 1),
        "split_manifest": str(args.split_json) if args.split_json else None,
        "splits": split_meta,
    }
    if "1.6" in variants and "1.8" in variants:
        report["paired_delta"] = _paired_delta(variants["1.6"], variants["1.8"])

    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / f"{args.report_stem}.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8"
    )
    (args.out / f"{args.report_stem}.md").write_text(_render_md(report), encoding="utf-8")
    print(
        f"Wrote {args.out / f'{args.report_stem}.json'} and {args.report_stem}.md "
        f"in {report['runtime_s']}s"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
