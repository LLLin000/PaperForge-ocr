"""Fast geometric page layout ordering built on `xy_cut_plus_order`.

Replaces the legacy multi-pass `worker/layout/*` engine with:
- Primary spatial ordering via `evidence.blueprint.xy_cut_plus_order` (<0.2 ms/pg)
- Baseline-jitter-immune row quantization within atomic container groups
- Container-atomic grouping (heading-first inside callouts/tables)
- `split_merged_heading_blocks` & `merge_box_content` salvaged from `ocr_document.py`
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from typing import Any

from paperforge_ocr.evidence.blueprint import is_layout_chrome_block, xy_cut_plus_order
from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import LayoutOrderCandidate, PageVectorLayout

_BOX_HEADING_PATTERN = re.compile(
    r"^(?:Box\s+\d+|Key\s+(?:insights?|points?)|Highlights?|Research\s+in\s+context|"
    r"Clinical\s+perspective|Added\s+value\s+of\s+this\s+study|What\s+is\s+already\s+known|"
    r"What\s+this\s+(?:paper|study)\s+adds|Plain\s+language\s+summary|"
    r"Editor(?:'s|s')?\s+note|In\s+brief|Summary\s+box)\b",
    re.IGNORECASE,
)
_BOX_BODY_ROLES = frozenset({"backmatter_body", "body_paragraph", "unknown_structural"})
_FIRST_HEADING_RE = re.compile(r"^\s*\d+(?:\.\d+)*\.?\s+[A-Z]")
_SECOND_HEADING_RE = re.compile(r"\b\d+\.\d+(?:\.\d+)*\.?\s+[A-Z]")


def _get(b: Any, key: str, default: Any = None) -> Any:
    if isinstance(b, Mapping):
        return b.get(key, default)
    return getattr(b, key, default)


def _bbox_tuple(b: Any) -> tuple[float, float, float, float] | None:
    bb = _get(b, "bbox") or _get(b, "block_bbox")
    if isinstance(bb, BBox):
        return None if bb.is_empty else bb.to_tuple()
    if isinstance(bb, (list, tuple)) and len(bb) >= 4:
        x0, y0, x1, y1 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
        if x1 > x0 and y1 > y0:
            return (x0, y0, x1, y1)
    return None


def _page_dims(blocks: Sequence[Any]) -> tuple[float, float]:
    max_x, max_y = 0.0, 0.0
    for b in blocks:
        pw = float(_get(b, "page_width", 0.0) or 0.0)
        ph = float(_get(b, "page_height", 0.0) or 0.0)
        if pw > 1.0 and ph > 1.0:
            return (pw, ph)
        bb = _bbox_tuple(b)
        if bb is not None:
            max_x = max(max_x, bb[2])
            max_y = max(max_y, bb[3])
    if 0.0 < max_x <= 1.0 and 0.0 < max_y <= 1.0:
        return (1.0, 1.0)
    return (max(1.0, max_x), max(1.0, max_y))


def _is_heading_role(block: Any) -> bool:
    role = str(_get(block, "role", "") or "").lower().replace("-", "_")
    return any(tok in role for tok in ("heading", "title"))


def quantize_row_key(block: Any, page_height: float) -> tuple[float, float, str]:
    """Quantize Y into 1%-of-page-height rows before comparing X to suppress baseline jitter."""
    bb = _bbox_tuple(block)
    bid = str(_get(block, "block_id", "") or "")
    if bb is None:
        return (float("inf"), float("inf"), bid)
    ph = max(page_height * 0.01, 1e-4)
    row = round(bb[1] / ph)
    return (float(row), bb[0], bid)


def _group_atomic_containers(ordered: list[Any], page_height: float) -> list[Any]:
    """Keep explicit `_container_of` groups atomic in reading order, heading-first."""
    children_by_parent: dict[str, list[Any]] = defaultdict(list)
    child_ids: set[int] = set()

    for idx, blk in enumerate(ordered):
        parent_id = _get(blk, "_container_of")
        if parent_id:
            children_by_parent[str(parent_id)].append(blk)
            child_ids.add(idx)

    if not children_by_parent:
        return ordered

    out: list[Any] = []
    emitted_parents: set[str] = set()
    for idx, blk in enumerate(ordered):
        if idx in child_ids:
            continue
        bid = str(_get(blk, "block_id", "") or "")
        out.append(blk)
        if bid in children_by_parent and bid not in emitted_parents:
            emitted_parents.add(bid)
            kids = sorted(children_by_parent[bid], key=lambda k: quantize_row_key(k, page_height))
            heading = next((k for k in kids if _is_heading_role(k)), None)
            if heading is not None:
                kids.remove(heading)
                kids.insert(0, heading)
            out.extend(kids)

    # Append any orphan children whose parent block was not present on this page
    for pid, kids in children_by_parent.items():
        if pid not in emitted_parents:
            out.extend(sorted(kids, key=lambda k: quantize_row_key(k, page_height)))
    return out


def _split_chrome_blocks(
    blocks: Sequence[Any],
    page_height: float,
) -> tuple[list[Any], list[Any], list[Any]]:
    """Separate non-content chrome blocks into (top_chrome, content, bottom_chrome)."""
    top_items: list[tuple[float, float, int, Any]] = []
    bot_items: list[tuple[float, float, int, Any]] = []
    content: list[Any] = []
    half_h = page_height * 0.5
    for idx, blk in enumerate(blocks):
        if not is_layout_chrome_block(blk):
            content.append(blk)
            continue
        bb = _bbox_tuple(blk)
        if bb is None:
            bot_items.append((float("inf"), float("inf"), idx, blk))
        elif 0.5 * (bb[1] + bb[3]) < half_h:
            top_items.append((bb[1], bb[0], idx, blk))
        else:
            bot_items.append((bb[1], bb[0], idx, blk))
    top_items.sort(key=lambda t: (t[0], t[1], t[2]))
    bot_items.sort(key=lambda t: (t[0], t[1], t[2]))
    return [t[3] for t in top_items], content, [t[3] for t in bot_items]


def order_page_blocks(
    blocks: Sequence[Any],
    *,
    page_width: float | None = None,
    page_height: float | None = None,
    vlayout: PageVectorLayout | None = None,
) -> list[Any]:
    """Order blocks on a single page using XY-Cut++ and container-atomic grouping."""
    if len(blocks) <= 1:
        return list(blocks)

    inferred_w, inferred_h = _page_dims(blocks)
    pw = float(page_width or inferred_w)
    ph = float(page_height or inferred_h)

    top_chrome, content, bot_chrome = _split_chrome_blocks(blocks, ph)
    ordered_content = (
        xy_cut_plus_order(content, page_width=pw, page_height=ph, vlayout=vlayout)
        if len(content) > 1
        else content
    )
    grouped_content = _group_atomic_containers(ordered_content, ph)
    return top_chrome + grouped_content + bot_chrome


def order_document_blocks(
    blocks: Sequence[Any],
    *,
    vlayouts_by_page: Mapping[int, PageVectorLayout] | None = None,
) -> tuple[list[Any], tuple[LayoutOrderCandidate, ...]]:
    """Order blocks page-by-page across an entire document and emit L3 LayoutOrderCandidates."""
    if not blocks:
        return [], ()

    by_page: dict[int, list[Any]] = defaultdict(list)
    for b in blocks:
        pg = int(_get(b, "page", 1) or 1)
        by_page[pg].append(b)

    ordered_all: list[Any] = []
    candidates: list[LayoutOrderCandidate] = []

    for pg in sorted(by_page):
        pblocks = by_page[pg]
        pw, ph = _page_dims(pblocks)
        vl = vlayouts_by_page.get(pg) if vlayouts_by_page else None
        ordered_pg = order_page_blocks(pblocks, page_width=pw, page_height=ph, vlayout=vl)
        ordered_all.extend(ordered_pg)

        col_xs = []
        for b in ordered_pg:
            if is_layout_chrome_block(b):
                continue
            bb = _bbox_tuple(b)
            if bb is not None and (bb[2] - bb[0]) < pw * 0.52:
                col_xs.append(0 if (bb[0] + bb[2]) * 0.5 < pw * 0.5 else 1)
        col_count = 2 if (0 in col_xs and 1 in col_xs) else 1

        candidates.append(
            LayoutOrderCandidate(
                page=pg,
                ordered_block_ids=tuple(str(_get(b, "block_id", "") or "") for b in ordered_pg),
                column_count=col_count,
                region_boxes=(BBox(0.0, 0.0, 1.0, 1.0, CoordinateSpace.PAGE_NORMALIZED),),
                method="xy_cut_plus",
            )
        )

    return ordered_all, tuple(candidates)


def split_merged_heading_blocks(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Split blocks that contain two numbered headings merged into one OCR block.

    Example: ``"3. Composite biomaterials ... 3.1. The materials nexus"`` splits into
    two heading blocks with appropriate hierarchy depth.
    """
    result: list[dict[str, Any]] = []
    for block in blocks:
        text = str(block.get("text") or block.get("block_content") or "")
        role = str(block.get("role") or "")
        if role not in {"section_heading", "subsection_heading"} or not block.get("render_default", True):
            result.append(block)
            continue

        first_match = _FIRST_HEADING_RE.search(text)
        if not first_match:
            result.append(block)
            continue
        second_match = _SECOND_HEADING_RE.search(text, first_match.end())
        if not second_match:
            result.append(block)
            continue

        split_pos = second_match.start()
        first_text = text[:split_pos].strip()
        second_text = text[split_pos:].strip()
        if not first_text or not second_text:
            result.append(block)
            continue

        second_depth = len([p for p in second_text.split(". ")[0].split(".") if p.strip().isdigit()])

        first_block = dict(block)
        first_block["text"] = first_text
        if "block_content" in first_block:
            first_block["block_content"] = first_text
        first_block["evidence"] = list(first_block.get("evidence") or []) + [
            f"split merged heading: kept '{first_text[:50]}'"
        ]

        second_block = dict(block)
        if block.get("block_id") is not None:
            second_block["block_id"] = f"{block['block_id']}__split2"
        second_block["text"] = second_text
        if "block_content" in second_block:
            second_block["block_content"] = second_text
        second_block["role"] = "subsection_heading" if second_depth >= 2 else "section_heading"
        second_block["evidence"] = list(second_block.get("evidence") or []) + [
            f"split from merged heading: extracted '{second_text[:50]}'"
        ]

        result.append(first_block)
        result.append(second_block)

    return result


_DEDUP_MEDIA_LABELS = frozenset(
    {"figure", "table", "image", "figure_image", "table_image", "chart", "diagram", "illustration", "photo", "media_asset"}
)
_DEDUP_MEDIA_ROLES = frozenset({"media_asset", "figure_image", "table_image", "figure", "table", "image"})


def _norm_text_for_dedup(s: str) -> str:
    return re.sub(r"[^\w]+", "", s.lower(), flags=re.UNICODE)


def _suppress_nested_duplicate_text_boxes(blocks: list[dict[str, Any]]) -> None:
    """Suppress non-empty sub-boxes whose text is a verbatim subset of a larger
    overlapping parent on the same page (e.g. OCR re-detecting one catalog
    line inside a wider frontmatter block). Parent and non-subset blocks stay."""
    by_page: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for b in blocks:
        by_page[int(b.get("page") or 0)].append(b)
    for page_blocks in by_page.values():
        cands: list[tuple[dict[str, Any], tuple[float, float, float, float], float, str]] = []
        for b in page_blocks:
            if str(b.get("role") or "").lower() == "noise":
                continue
            labels = {
                str(b.get(k) or "").lower()
                for k in ("raw_label", "block_label", "label", "role")
            }
            if labels & _DEDUP_MEDIA_LABELS or labels & _DEDUP_MEDIA_ROLES:
                continue
            text = str(b.get("text") or b.get("block_content") or "").strip()
            if not text:
                continue
            bb = _bbox_tuple(b)
            if bb is None:
                continue
            area = max(0.0, bb[2] - bb[0]) * max(0.0, bb[3] - bb[1])
            if area <= 0.0:
                continue
            cands.append((b, bb, area, _norm_text_for_dedup(text)))
        if len(cands) < 2:
            continue
        parents = sorted(cands, key=lambda c: -c[2])
        for b, bb, area_b, norm_b in cands:
            if len(norm_b) < 4:
                continue
            for a, abb, area_a, norm_a in parents:
                if a is b or area_a <= area_b:
                    continue
                if norm_b not in norm_a:
                    continue
                ix = max(0.0, min(bb[2], abb[2]) - max(bb[0], abb[0]))
                iy = max(0.0, min(bb[3], abb[3]) - max(bb[1], abb[1]))
                if (ix * iy) / area_b >= 0.85:
                    b["role"] = "noise"
                    b["render_default"] = False
                    b["index_default"] = False
                    b["_duplicate_of"] = str(a.get("block_id") or "")
                    break


def merge_box_content(blocks: list[dict[str, Any]]) -> None:
    """Merge callout box body blocks (`Box N` / `Key insights`) into `_container_text`."""
    _suppress_nested_duplicate_text_boxes(blocks)
    page_widths: dict[int, float] = {}
    for b in blocks:
        pg = int(b.get("page") or 0)
        pw = float(b.get("page_width") or 0.0)
        if pw > 0.0 and pg not in page_widths:
            page_widths[pg] = pw

    def _y_top(item: dict[str, Any]) -> float:
        bb = _bbox_tuple(item)
        return bb[1] if bb is not None else 0.0

    ordered = sorted(blocks, key=lambda item: (int(item.get("page") or 0), _y_top(item), str(item.get("block_id") or "")))
    for block in ordered:
        if "_container_text" in block:
            continue
        text = str(block.get("text") or "").strip()
        if not _BOX_HEADING_PATTERN.match(text):
            continue
        if block.get("role", "") not in {"structured_insert", "paragraph_title", "subsection_heading"}:
            continue
        heading_bbox = _bbox_tuple(block)
        if heading_bbox is None:
            continue
        pg = int(block.get("page") or 0)
        page_width = page_widths.get(pg, 0.0)
        if page_width <= 0.0:
            continue

        gutter = page_width * 0.05
        heading_col = 0 if (heading_bbox[0] + heading_bbox[2]) * 0.5 < page_width * 0.5 else 1
        parts = [text]
        consumed: list[dict[str, Any]] = []
        previous_bottom = heading_bbox[3]
        line_height = max(1e-3, heading_bbox[3] - heading_bbox[1])
        found_heading = False

        for candidate in ordered:
            if candidate is block:
                found_heading = True
                continue
            if not found_heading or int(candidate.get("page") or 0) != pg:
                continue
            cand_bbox = _bbox_tuple(candidate)
            if cand_bbox is None or cand_bbox[1] < heading_bbox[3]:
                continue
            cand_col = 0 if (cand_bbox[0] + cand_bbox[2]) * 0.5 < page_width * 0.5 else 1
            if cand_col != heading_col:
                continue
            if candidate.get("role", "") not in _BOX_BODY_ROLES:
                break
            cand_text = str(candidate.get("text") or "").strip()
            if not cand_text:
                continue

            if heading_bbox[2] - heading_bbox[0] > page_width * 0.6:
                frame_left = heading_bbox[0] - gutter
                frame_right = heading_bbox[2] + gutter
            else:
                frame_left = heading_bbox[0] - gutter
                frame_right = (page_width * 0.5 if heading_col == 0 else page_width) + gutter
                if not (
                    abs(cand_bbox[0] - heading_bbox[0]) <= gutter
                    or heading_bbox[0] <= cand_bbox[0] <= heading_bbox[2]
                ):
                    continue
            if cand_bbox[0] < frame_left or cand_bbox[2] > frame_right:
                continue

            gap = cand_bbox[1] - previous_bottom
            if gap < 0.0 or gap > line_height * 1.5:
                break
            parts.append(cand_text)
            consumed.append(candidate)
            previous_bottom = cand_bbox[3]
            line_height = max(line_height, cand_bbox[3] - cand_bbox[1])

        if len(parts) <= 1:
            continue
        is_explicit_insert = block.get("role", "") == "structured_insert"
        if is_explicit_insert:
            block["_container_text"] = "\n".join(parts)
            for cb in consumed:
                cb["render_default"] = False
                cb["_container_of"] = str(block.get("block_id") or "")
                cb.setdefault("_decision_log", []).append(
                    {"stage": "box_content_merge", "reason": f"consumed by box heading '{text[:60]}'"}
                )
        else:
            # Keep heading + children rendered while locking reading-order contiguity via `_container_of`.
            anchor_id = str(block.get("block_id") or "")
            if anchor_id:
                for cb in consumed:
                    cb["_container_of"] = anchor_id
                    cb.setdefault("_decision_log", []).append(
                        {"stage": "box_content_merge", "reason": f"grouped under callout heading '{text[:60]}'"}
                    )

    # Second pass: group unmerged blocks sharing identical visual PDF VectorRect containers
    # (excluding abstracts, figures, tables, references, titles, and chrome).
    _excluded_visual_roles = frozenset(
        {
            "paper_title",
            "abstract_heading",
            "abstract_body",
            "figure_caption",
            "figure_caption_candidate",
            "table_caption",
            "table_caption_candidate",
            "media_asset",
            "table_html",
            "reference_heading",
            "reference_item",
            "frontmatter_noise",
            "noise",
            "page_header",
            "page_footer",
        }
    )
    by_vcontainer: dict[tuple[int, tuple[float, ...]], list[dict[str, Any]]] = defaultdict(list)
    for b in ordered:
        if not b.get("_in_visual_container") or b.get("_container_of") or b.get("_container_text"):
            continue
        cbb = b.get("_container_bbox")
        if not isinstance(cbb, (list, tuple)) or len(cbb) < 4:
            continue
        pg = int(b.get("page") or 0)
        key = (pg, tuple(round(float(x), 1) for x in cbb[:4]))
        by_vcontainer[key].append(b)

    for grp in by_vcontainer.values():
        if len(grp) < 2:
            continue
        if any(str(b.get("role") or "") in _excluded_visual_roles for b in grp):
            continue
        anchor = next(
            (b for b in grp if str(b.get("role") or "") in {"structured_insert", "section_heading", "subsection_heading", "sub_subsection_heading", "paragraph_title"}),
            grp[0],
        )
        anchor_id = str(anchor.get("block_id") or "")
        if not anchor_id:
            continue
        is_explicit_insert = str(anchor.get("role") or "") == "structured_insert"
        children = [b for b in grp if b is not anchor]
        has_heading_children = any(
            str(cb.get("role") or "") in {"section_heading", "subsection_heading", "sub_subsection_heading"}
            for cb in children
        )
        parts = [str(anchor.get("text") or "").strip()]
        for cb in children:
            t = str(cb.get("text") or "").strip()
            if t:
                parts.append(t)
            cb["_container_of"] = anchor_id
            if is_explicit_insert and not has_heading_children:
                cb["render_default"] = False
        if is_explicit_insert and not has_heading_children and len(parts) > 1:
            anchor["_container_text"] = "\n".join(parts)
