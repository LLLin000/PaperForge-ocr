"""Zero-API reading-order evaluation for emitted prose blocks on a page.

Given a page's emitted prose blocks (in emitted order, each with ``bbox``
and ``block_id``) and optional ``pdf_lines`` in PDF content-stream order
(as produced by ``PdfiumBackend`` line extraction), this module compares
the emitted order against two independent references:

- Reference A: pure geometric column-segmented XY order (recursive XY-cut).
- Reference B: PDF content-stream line order mapped to blocks by bbox
  containment of line centers.

``dual_discordant`` is True only when the emitted order disagrees with
*both* references on at least one pair, avoiding false positives when the
PDF stream order is quirky or the layout has sidebars that geometry alone
cannot adjudicate.

No API calls, no learned parameters, threshold-free aggregation.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def _bbox(block: Mapping[str, Any]) -> tuple[float, float, float, float] | None:
    raw = block.get("bbox")
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)) or len(raw) != 4:
        return None
    try:
        x0, y0, x1, y1 = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    return (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))


def _block_id(block: Mapping[str, Any]) -> str | None:
    raw = block.get("block_id", block.get("id"))
    return None if raw is None else str(raw)


def _find_cut(
    items: list[tuple[str, tuple[float, float, float, float]]],
    *,
    vertical: bool,
) -> tuple[int, float] | None:
    """Best (largest-gap) split index along one axis, or None if no empty gutter."""
    if vertical:
        ordered = sorted(items, key=lambda it: (it[1][0], it[1][1], it[0]))
        starts = [it[1][0] for it in ordered]
        ends = [it[1][2] for it in ordered]
    else:
        ordered = sorted(items, key=lambda it: (it[1][1], it[1][0], it[0]))
        starts = [it[1][1] for it in ordered]
        ends = [it[1][3] for it in ordered]
    best: tuple[int, float] | None = None
    running_max = ends[0]
    for idx in range(1, len(ordered)):
        gap = starts[idx] - running_max
        if gap > 0 and (best is None or gap > best[1]):
            best = (idx, gap)
        running_max = max(running_max, ends[idx])
    if best is None:
        return None
    return best[0], best[1]


def _xy_cut_order(
    items: list[tuple[str, tuple[float, float, float, float]]],
) -> list[str]:
    """Recursive XY-cut: vertical (column) cuts first, then horizontal, else XY sort."""
    if len(items) <= 1:
        return [bid for bid, _ in items]
    v_cut = _find_cut(items, vertical=True)
    if v_cut is not None:
        ordered = sorted(items, key=lambda it: (it[1][0], it[1][1], it[0]))
        left_items = ordered[: v_cut[0]]
        right_items = ordered[v_cut[0] :]
        return _xy_cut_order(left_items) + _xy_cut_order(right_items)
    h_cut = _find_cut(items, vertical=False)
    if h_cut is not None:
        ordered = sorted(items, key=lambda it: (it[1][1], it[1][0], it[0]))
        top_items = ordered[: h_cut[0]]
        bottom_items = ordered[h_cut[0] :]
        return _xy_cut_order(top_items) + _xy_cut_order(bottom_items)
    return [bid for bid, _ in sorted(items, key=lambda it: (it[1][1], it[1][0], it[0]))]


def _tau_and_counts(
    emitted: Sequence[str],
    reference: Sequence[str],
) -> tuple[float | None, int, int]:
    """Kendall tau over pairs present in both orders; returns (tau, concordant, discordant)."""
    pos_in_ref = {bid: i for i, bid in enumerate(reference)}
    common = [bid for bid in emitted if bid in pos_in_ref]
    concordant = discordant = 0
    for i in range(len(common)):
        for j in range(i + 1, len(common)):
            if pos_in_ref[common[i]] < pos_in_ref[common[j]]:
                concordant += 1
            else:
                discordant += 1
    total = concordant + discordant
    if total == 0:
        return None, concordant, discordant
    return round((concordant - discordant) / total, 4), concordant, discordant


def _pdf_reference_order(
    items: list[tuple[str, tuple[float, float, float, float]]],
    pdf_lines: Sequence[Mapping[str, Any]] | None,
) -> list[str]:
    if not pdf_lines:
        return []
    first_index: dict[str, int] = {}
    for line_idx, line in enumerate(pdf_lines):
        if not isinstance(line, Mapping):
            continue
        lb = _bbox(line)
        if lb is None:
            continue
        cx, cy = (lb[0] + lb[2]) / 2.0, (lb[1] + lb[3]) / 2.0
        owner: str | None = None
        owner_area = float("inf")
        for bid, (x0, y0, x1, y1) in items:
            if x0 <= cx <= x1 and y0 <= cy <= y1:
                area = max(0.0, x1 - x0) * max(0.0, y1 - y0)
                if area < owner_area:
                    owner, owner_area = bid, area
        if owner is not None and owner not in first_index:
            first_index[owner] = line_idx
    return [bid for bid, _ in sorted(first_index.items(), key=lambda kv: kv[1])]


def evaluate_reading_order(
    blocks: Sequence[Mapping[str, Any]],
    pdf_lines: Sequence[Mapping[str, Any]] | None = None,
    *,
    page: int | None = None,
) -> dict[str, Any]:
    """Score one page's emitted prose order against geometric and PDF references.

    ``blocks`` must be the emitted prose blocks in emitted order, each with
    ``block_id`` (or ``id``) and ``bbox`` ``[x0, y0, x1, y1]``.
    ``pdf_lines`` are dicts with ``bbox`` in PDF content-stream order.
    """
    items: list[tuple[str, tuple[float, float, float, float]]] = []
    seen: set[str] = set()
    for block in blocks or ():
        if not isinstance(block, Mapping):
            continue
        bid = _block_id(block)
        bb = _bbox(block)
        if bid is None or bb is None or bid in seen:
            continue
        seen.add(bid)
        items.append((bid, bb))
    emitted = [bid for bid, _ in items]
    geom_order = _xy_cut_order(items)
    pdf_order = _pdf_reference_order(items, pdf_lines)

    tau_geom, conc_g, disc_g = _tau_and_counts(emitted, geom_order)
    tau_pdf, conc_p, disc_p = _tau_and_counts(emitted, pdf_order)
    dual = bool(disc_g > 0 and disc_p > 0)
    return {
        "page": page,
        "n_blocks": len(emitted),
        "emitted_order": emitted,
        "geometric_order": geom_order,
        "pdf_order": pdf_order,
        "kendall_tau_against_geom": tau_geom,
        "kendall_tau_against_pdf": tau_pdf,
        "geom_concordant_pairs": conc_g,
        "geom_discordant_pairs": disc_g,
        "pdf_concordant_pairs": conc_p,
        "pdf_discordant_pairs": disc_p,
        "dual_discordant": dual,
    }


# Aliases for callers that prefer page-explicit naming.
evaluate_page_reading_order = evaluate_reading_order
reading_order_for_page = evaluate_reading_order


def _percentile(sorted_vals: Sequence[float], pct: float) -> float | None:
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return round(float(sorted_vals[0]), 4)
    rank = (pct / 100.0) * (len(sorted_vals) - 1)
    lo = int(rank)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = rank - lo
    val = sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac
    return round(float(val), 4)


def _tau_summary(values: list[float]) -> dict[str, Any]:
    if not values:
        return {"p10": None, "p50": None, "mean": None, "n": 0}
    ordered = sorted(values)
    return {
        "p10": _percentile(ordered, 10),
        "p50": _percentile(ordered, 50),
        "mean": round(sum(values) / len(values), 4),
        "n": len(values),
    }


def aggregate_reading_order_eval(page_reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate per-page reports into tau quantiles and dual-discordant rate (threshold-free)."""
    reports = [r for r in (page_reports or ()) if isinstance(r, Mapping)]
    geom_taus = [
        float(r["kendall_tau_against_geom"])
        for r in reports
        if r.get("kendall_tau_against_geom") is not None
    ]
    pdf_taus = [
        float(r["kendall_tau_against_pdf"])
        for r in reports
        if r.get("kendall_tau_against_pdf") is not None
    ]
    geom = _tau_summary(geom_taus)
    pdf = _tau_summary(pdf_taus)
    dual_count = sum(1 for r in reports if r.get("dual_discordant"))
    return {
        "pages": len(reports),
        "kendall_tau_against_geom": geom,
        "kendall_tau_against_pdf": pdf,
        "tau_geom_p10": geom["p10"],
        "tau_geom_p50": geom["p50"],
        "tau_geom_mean": geom["mean"],
        "tau_pdf_p10": pdf["p10"],
        "tau_pdf_p50": pdf["p50"],
        "tau_pdf_mean": pdf["mean"],
        "dual_discordant_pages": dual_count,
        "dual_discordant_rate": round(dual_count / max(1, len(reports)), 4) if reports else 0.0,
    }
