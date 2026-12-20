"""MinerU provider adapter normalizing content_list.json and middle.json into L1 RawDocument."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
import zipfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import RawBlock, RawDocument, RawPage
from paperforge_ocr.providers.base import (
    ExecutionMode,
    OCRProvider,
    ProviderCancelled,
    ProviderCapabilities,
    compute_raw_hash,
)

# Canonical mapping from MinerU block types -> PaperForge-ocr seed_roles raw_label vocabulary
MINERU_LABEL_MAP: dict[str, str] = {
    "text": "text",
    "title": "paragraph_title",
    "paragraph_title": "paragraph_title",
    "doc_title": "doc_title",
    "abstract": "abstract",
    "image": "image",
    "image_body": "image",
    "figure": "image",
    "figure_body": "image",
    "figure_caption": "figure_title",
    "image_caption": "figure_title",
    "image_footnote": "footnote",
    "table": "table",
    "table_body": "table",
    "table_caption": "table_title",
    "table_footnote": "footnote",
    "equation": "display_formula",
    "interline_equation": "display_formula",
    "header": "header",
    "footer": "footer",
    "page_number": "number",
    "ref_text": "reference_content",
    "reference": "reference_content",
    "aside_text": "aside_text",
    "page_footnote": "footnote",
    "footnote": "footnote",
    "discarded": "header",
    "list": "text",
    "index": "reference_content",
    "chart": "image",
    "chart_body": "image",
    "chart_caption": "figure_title",
    "chart_footnote": "footnote",
}


class MinerUProviderError(Exception):
    """Raised when MinerU parsing or payload normalization fails."""


def map_mineru_label(
    mineru_type: str,
    *,
    text_level: int | None = None,
    page: int = 1,
    order_on_page: int = 0,
) -> str:
    """Map a MinerU block type into PaperForge-ocr canonical raw_label vocabulary."""
    key = (mineru_type or "text").strip().lower()
    if key == "title":
        if text_level == 0 or (page == 1 and order_on_page == 0 and text_level in (None, 1)):
            return "doc_title"
        return "paragraph_title"
    return MINERU_LABEL_MAP.get(key, "text")


def _extract_lines_text(block: Mapping[str, Any]) -> str:
    """Extract concatenated text/equation/table content from a MinerU middle.json block."""
    if block.get("html"):
        return str(block["html"])
    if block.get("text"):
        return str(block["text"])
    if block.get("content"):
        return str(block["content"])
    lines = block.get("lines")
    if not isinstance(lines, Sequence):
        return ""
    line_texts: list[str] = []
    for line in lines:
        if not isinstance(line, Mapping):
            continue
        spans = line.get("spans")
        if not isinstance(spans, Sequence):
            continue
        parts: list[str] = []
        for sp in spans:
            if not isinstance(sp, Mapping):
                continue
            sp_type = str(sp.get("type") or "text").lower()
            if sp_type == "table" and sp.get("html"):
                parts.append(str(sp["html"]))
            elif sp.get("content") is not None:
                val = str(sp["content"])
                if sp_type == "inline_equation" and val and not val.startswith("$"):
                    val = f"${val}$"
                elif sp_type == "interline_equation" and val and not val.startswith("$$"):
                    val = f"$${val}$$"
                parts.append(val)
        joined = "".join(parts).strip()
        if joined:
            line_texts.append(joined)
    return "\n".join(line_texts)


def _coerce_caption_text(val: Any) -> str:
    if val is None:
        return ""
    if isinstance(val, str):
        return val.strip()
    if isinstance(val, Sequence):
        return " ".join(str(x).strip() for x in val if str(x).strip()).strip()
    return str(val).strip()


def _safe_bbox(coords: Any) -> list[float]:
    if isinstance(coords, Sequence) and not isinstance(coords, (str, bytes)) and len(coords) >= 4:
        x0, y0, x1, y1 = float(coords[0]), float(coords[1]), float(coords[2]), float(coords[3])
        if x1 < x0:
            x0, x1 = x1, x0
        if y1 < y0:
            y0, y1 = y1, y0
        return [x0, y0, x1, y1]
    return [0.0, 0.0, 0.0, 0.0]


def _is_docvortex_middle(payload: Any) -> bool:
    if not isinstance(payload, Mapping):
        return False
    schema = str(payload.get("schema") or payload.get("schema_id") or "")
    return "docvortex.middle" in schema


_INLINE_MATH_TYPES = {"equation_inline", "inline_equation", "inline_formula", "formula_inline"}
_DISPLAY_MATH_TYPES = {
    "equation_display",
    "display_equation",
    "interline_equation",
    "display_formula",
    "equation_block",
}


def _wrap_math_text(value: Any, node_type: str) -> str:
    text = str(value or "").strip()
    if not text:
        return ""
    kind = (node_type or "").strip().lower()
    if kind in _INLINE_MATH_TYPES:
        if text.startswith("$") or text.startswith("\\("):
            return text
        return f"${text}$"
    if kind in _DISPLAY_MATH_TYPES:
        if text.startswith("$$") or text.startswith("\\["):
            return text
        return f"$${text}$$"
    return text


def _middle_content_item_text(item: Mapping[str, Any]) -> str:
    node_type = str(item.get("type") or "").strip().lower()
    raw = item.get("text")
    if raw is None:
        raw = item.get("content")
    if raw is None:
        raw = item.get("html")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        parts = [_middle_content_item_text(child) for child in raw if isinstance(child, Mapping)]
        text = "\n".join(part for part in parts if part)
    else:
        text = str(raw or "")
    return _wrap_math_text(text, node_type)


def _middle_block_text(block: Mapping[str, Any]) -> str:
    for key in ("text", "html"):
        if block.get(key):
            return _wrap_math_text(block[key], str(block.get("type") or ""))
    content = block.get("content")
    if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
        parts = [_middle_content_item_text(item) for item in content if isinstance(item, Mapping)]
        text = "\n".join(part for part in parts if part)
        if text:
            return text
    elif content is not None:
        wrapped = _wrap_math_text(content, str(block.get("type") or ""))
        if wrapped:
            return wrapped
    return _extract_lines_text(block)


def _flatten_docvortex_blocks(blocks: Sequence[Any]) -> list[Mapping[str, Any]]:
    """Flatten MinerU 4.x composite blocks whose ``content`` children carry bboxes.

    For example ``chart``/``image``/``table`` parents can nest ``*_body`` and
    ``*_caption`` children; two-column grouped blocks can nest paragraph blocks.
    Leaf text spans have no bbox and stay inside their parent.
    """
    flattened: list[Mapping[str, Any]] = []
    for block in blocks:
        if not isinstance(block, Mapping):
            continue
        content = block.get("content")
        children: list[Mapping[str, Any]] = []
        if isinstance(content, Sequence) and not isinstance(content, (str, bytes)):
            for item in content:
                if not isinstance(item, Mapping):
                    continue
                bbox = item.get("bbox")
                if (
                    isinstance(bbox, Sequence)
                    and not isinstance(bbox, (str, bytes))
                    and len(bbox) >= 4
                ):
                    children.append(item)
        if children:
            flattened.extend(_flatten_docvortex_blocks(children))
        else:
            flattened.append(block)
    return flattened


def _normalize_docvortex_middle(
    payload: Mapping[str, Any],
    *,
    doc_id: str,
    provider_version: str,
) -> RawDocument:
    pages: list[RawPage] = []
    layout_pages = (
        payload.get("extensions", {}).get("docvortex_layout", {}).get("pages", [])
        if isinstance(payload.get("extensions"), Mapping) else []
    )
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), Mapping) else {}
    producer = metadata.get("producer") if isinstance(metadata.get("producer"), Mapping) else {}
    version = str(producer.get("version") or provider_version)
    source_pages = payload.get("pages") or []
    for idx, page_info in enumerate(source_pages):
        if not isinstance(page_info, Mapping):
            continue
        pg_idx = int(page_info.get("page_idx", idx) or 0)
        pg = pg_idx + 1
        layout = layout_pages[pg_idx] if isinstance(layout_pages, Sequence) and pg_idx < len(layout_pages) and isinstance(layout_pages[pg_idx], Mapping) else {}
        size = layout.get("page_size") or page_info.get("page_size") or metadata.get("page_size")
        if isinstance(size, Sequence) and len(size) >= 2:
            pw, ph = float(size[0]), float(size[1])
        else:
            pw = float(layout.get("width_pt") or page_info.get("width_pt") or 595.0)
            ph = float(layout.get("height_pt") or page_info.get("height_pt") or 842.0)
        raw_blocks = page_info.get("blocks") or []
        if not any(isinstance(b, Mapping) and any(b.get(k) is not None for k in ("bbox", "box", "position")) for b in raw_blocks):
            raise MinerUProviderError(
                f"MinerU 4.x docvortex.middle page {pg} has no block bbox; without bbox, L1 geometry cannot be constructed"
            )
        blocks = _flatten_docvortex_blocks(raw_blocks)
        ir_blocks: list[RawBlock] = []
        for order_idx, blk in enumerate(blocks):
            if not isinstance(blk, Mapping):
                continue
            mtype = str(blk.get("type") or blk.get("block_type") or "text").strip().lower()
            subtype = str(blk.get("subtype") or blk.get("role") or "").strip().lower()
            if mtype == "caption" and subtype:
                mtype = {"figure": "image_caption", "image": "image_caption", "table": "table_caption"}.get(
                    subtype, subtype if subtype.endswith("_caption") else f"{subtype}_caption"
                )
            label = map_mineru_label(
                mtype,
                text_level=blk.get("text_level", blk.get("level")),
                page=pg,
                order_on_page=order_idx,
            )
            coords = _safe_bbox(blk.get("bbox") or blk.get("box") or blk.get("position"))
            # MinerU 4.x docvortex.middle emits [0, 1] normalized bboxes.
            # Treat those directly as PAGE_NORMALIZED instead of dividing by page points.
            if 0.0 <= coords[0] <= coords[2] <= 1.5 and 0.0 <= coords[1] <= coords[3] <= 1.5:
                raw_box = BBox.from_xyxy(
                    [coords[0] * pw, coords[1] * ph, coords[2] * pw, coords[3] * ph],
                    CoordinateSpace.PROVIDER,
                )
                normalized_box = BBox.from_xyxy(coords, CoordinateSpace.PAGE_NORMALIZED)
            else:
                raw_box = BBox.from_xyxy(coords, CoordinateSpace.PROVIDER)
                normalized_box = raw_box.normalize(pw, ph, clamp=True)
            text = _middle_block_text(blk)
            extra: dict[str, Any] = {"mineru_type": mtype}
            if blk.get("type") and str(blk.get("type")).lower() not in MINERU_LABEL_MAP:
                extra["mineru_type"] = str(blk.get("type"))
            if subtype:
                extra["mineru_subtype"] = subtype
            text_level = blk.get("text_level", blk.get("level"))
            if text_level is not None:
                extra["text_level"] = text_level
            image_path = blk.get("image_path") or blk.get("img_path")
            if image_path:
                extra["img_path"] = str(image_path)
            ir_blocks.append(RawBlock(
                block_id=f"p{pg}_b{order_idx}", page=pg, text=text, raw_label=label,
                raw_order=order_idx, bbox=normalized_box,
                raw_bbox=raw_box, extra=extra,
            ))
        pages.append(RawPage(page=pg, width=pw, height=ph, blocks=tuple(ir_blocks), rotation=0))
    return RawDocument(
        doc_id=doc_id, provider_name="mineru", provider_version=version,
        schema_version="2.0.0", raw_hash=compute_raw_hash(pages), pages=tuple(pages),
        metadata={"source_format": "mineru_docvortex_middle"},
    )


def _is_middle_json(payload: Any) -> bool:
    return isinstance(payload, Mapping) and isinstance(payload.get("pdf_info"), Sequence)


def _is_structured_content_json(payload: Any) -> bool:
    """MinerU 4.x ``structured_content.json`` shares docvortex page/block shape without a schema tag."""
    if not isinstance(payload, Mapping):
        return False
    pages = payload.get("pages")
    return (
        isinstance(pages, Sequence)
        and not isinstance(pages, (str, bytes))
        and bool(pages)
        and isinstance(pages[0], Mapping)
        and isinstance(pages[0].get("blocks"), Sequence)
    )


def _is_content_list_json(payload: Any) -> bool:
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)):
        if not payload:
            return True
        first = payload[0]
        return isinstance(first, Mapping) and (
            "page_idx" in first or "type" in first or "img_path" in first or "table_body" in first
        )
    return isinstance(payload, Mapping) and isinstance(payload.get("content_list"), Sequence)


def _normalize_content_list(
    items: Sequence[Mapping[str, Any]],
    *,
    doc_id: str,
    provider_version: str,
) -> RawDocument:
    by_page: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    max_x = 0.0
    max_y = 0.0
    explicit_page_sizes: dict[int, tuple[float, float]] = {}

    for item in items:
        if not isinstance(item, Mapping):
            continue
        pg = int(item.get("page_idx", 0) or 0) + 1
        by_page[pg].append(item)
        bb = _safe_bbox(item.get("bbox"))
        max_x = max(max_x, bb[2])
        max_y = max(max_y, bb[3])
        ps = item.get("page_size")
        if isinstance(ps, Sequence) and len(ps) >= 2 and float(ps[0]) > 0 and float(ps[1]) > 0:
            explicit_page_sizes[pg] = (float(ps[0]), float(ps[1]))

    # MinerU content_list.json uses [0, 1000] normalized coordinates by default
    if max_x <= 1.0 and max_y <= 1.0 and max_x > 0.0:
        default_pw, default_ph = 1.0, 1.0
    elif max_x <= 1000.0 and max_y <= 1000.0:
        default_pw, default_ph = 1000.0, 1000.0
    else:
        default_pw, default_ph = max(1000.0, max_x), max(1000.0, max_y)

    pages: list[RawPage] = []
    for pg in sorted(by_page):
        pw, ph = explicit_page_sizes.get(pg, (default_pw, default_ph))
        ir_blocks: list[RawBlock] = []
        order_idx = 0

        for item in by_page[pg]:
            mtype = str(item.get("type") or "text").strip().lower()
            text_level = item.get("text_level")
            text_level_int = int(text_level) if text_level is not None else None
            bb = _safe_bbox(item.get("bbox"))

            def _make_block(
                raw_label: str,
                text: str,
                coords: list[float],
                extra: dict[str, Any] | None = None,
                *,
                _pg: int = pg,
                _pw: float = pw,
                _ph: float = ph,
            ) -> RawBlock:
                nonlocal order_idx
                if _pw == 1.0 and _ph == 1.0 and max(coords) <= 1.0:
                    norm_box = BBox.from_xyxy(coords, CoordinateSpace.PAGE_NORMALIZED).clamped()
                    raw_box = None
                else:
                    raw_box = BBox.from_xyxy(coords, CoordinateSpace.PROVIDER)
                    norm_box = raw_box.normalize(_pw, _ph, clamp=True)
                bid = f"p{_pg}_b{order_idx}"
                blk = RawBlock(
                    block_id=bid,
                    page=_pg,
                    text=text,
                    raw_label=raw_label,
                    raw_order=order_idx,
                    bbox=norm_box,
                    raw_bbox=raw_box,
                    extra=extra or {},
                )
                order_idx += 1
                return blk

            if mtype == "image":
                img_extra: dict[str, Any] = {"mineru_type": mtype}
                if item.get("img_path"):
                    img_extra["img_path"] = str(item["img_path"])
                ir_blocks.append(_make_block("image", "", bb, img_extra))
                cap = _coerce_caption_text(item.get("img_caption"))
                if cap:
                    cap_y0 = min(ph, bb[3] + ph * 0.004)
                    cap_y1 = min(ph, cap_y0 + ph * 0.03)
                    ir_blocks.append(
                        _make_block(
                            "figure_title",
                            cap,
                            [bb[0], cap_y0, bb[2], max(cap_y0 + 1e-3, cap_y1)],
                            {"mineru_type": "image_caption", "synthetic_from": "img_caption"},
                        )
                    )
                foot = _coerce_caption_text(item.get("img_footnote"))
                if foot:
                    ir_blocks.append(
                        _make_block(
                            "footnote",
                            foot,
                            bb,
                            {"mineru_type": "image_footnote", "synthetic_from": "img_footnote"},
                        )
                    )
                continue

            if mtype == "table":
                t_cap = _coerce_caption_text(item.get("table_caption"))
                if t_cap:
                    cap_y1 = max(0.0, bb[1] - ph * 0.004)
                    cap_y0 = max(0.0, cap_y1 - ph * 0.03)
                    ir_blocks.append(
                        _make_block(
                            "table_title",
                            t_cap,
                            [bb[0], cap_y0, bb[2], max(cap_y0 + 1e-3, cap_y1)],
                            {"mineru_type": "table_caption", "synthetic_from": "table_caption"},
                        )
                    )
                tbl_body = str(item.get("table_body") or item.get("text") or "")
                tbl_extra: dict[str, Any] = {"mineru_type": mtype}
                if item.get("img_path"):
                    tbl_extra["img_path"] = str(item["img_path"])
                ir_blocks.append(_make_block("table", tbl_body, bb, tbl_extra))
                t_foot = _coerce_caption_text(item.get("table_footnote"))
                if t_foot:
                    ir_blocks.append(
                        _make_block(
                            "footnote",
                            t_foot,
                            bb,
                            {"mineru_type": "table_footnote", "synthetic_from": "table_footnote"},
                        )
                    )
                continue

            raw_label = map_mineru_label(
                mtype,
                text_level=text_level_int,
                page=pg,
                order_on_page=order_idx,
            )
            text = str(
                item.get("text")
                or item.get("table_body")
                or _coerce_caption_text(item.get("img_caption"))
                or _coerce_caption_text(item.get("table_caption"))
                or ""
            )
            extra: dict[str, Any] = {"mineru_type": mtype}
            if text_level_int is not None:
                extra["text_level"] = text_level_int
            if item.get("img_path"):
                extra["img_path"] = str(item["img_path"])
            ir_blocks.append(_make_block(raw_label, text, bb, extra))

        pages.append(RawPage(page=pg, width=pw, height=ph, blocks=tuple(ir_blocks), rotation=0))

    return RawDocument(
        doc_id=doc_id,
        provider_name="mineru",
        provider_version=provider_version,
        schema_version="2.0.0",
        raw_hash=compute_raw_hash(pages),
        pages=tuple(pages),
        metadata={"source_format": "mineru_content_list"},
    )


def _flatten_middle_blocks(raw_blocks: Sequence[Any]) -> list[Mapping[str, Any]]:
    """Flatten composite MinerU middle.json blocks (image/table/list sub-blocks) in reading order."""
    flat: list[Mapping[str, Any]] = []
    for blk in raw_blocks:
        if not isinstance(blk, Mapping):
            continue
        sub_blocks = blk.get("blocks")
        if isinstance(sub_blocks, Sequence) and not isinstance(sub_blocks, (str, bytes)) and sub_blocks:
            flat.extend(_flatten_middle_blocks(sub_blocks))
        else:
            flat.append(blk)
    return flat


def _normalize_middle_json(
    payload: Mapping[str, Any],
    *,
    doc_id: str,
    provider_version: str,
) -> RawDocument:
    pdf_info = payload.get("pdf_info") or ()
    pages: list[RawPage] = []

    for idx, page_info in enumerate(pdf_info):
        if not isinstance(page_info, Mapping):
            continue
        pg = int(page_info.get("page_idx", idx) or idx) + 1
        ps = page_info.get("page_size")
        if isinstance(ps, Sequence) and len(ps) >= 2 and float(ps[0]) > 0 and float(ps[1]) > 0:
            pw, ph = float(ps[0]), float(ps[1])
        else:
            pw, ph = 595.0, 842.0

        raw_list = page_info.get("para_blocks")
        if not isinstance(raw_list, Sequence) or not raw_list:
            raw_list = page_info.get("preproc_blocks") or ()
        discarded = page_info.get("discarded_blocks") or ()

        combined = _flatten_middle_blocks(list(raw_list) + list(discarded))
        ir_blocks: list[RawBlock] = []
        for order_idx, blk in enumerate(combined):
            mtype = str(blk.get("type") or "text").strip().lower()
            text_level = blk.get("level") if blk.get("level") is not None else blk.get("text_level")
            text_level_int = int(text_level) if text_level is not None else None
            raw_label = map_mineru_label(
                mtype,
                text_level=text_level_int,
                page=pg,
                order_on_page=order_idx,
            )
            bb = _safe_bbox(blk.get("bbox"))
            raw_box = BBox.from_xyxy(bb, CoordinateSpace.PROVIDER)
            norm_box = raw_box.normalize(pw, ph, clamp=True)
            text = _extract_lines_text(blk)
            extra: dict[str, Any] = {"mineru_type": mtype}
            if text_level_int is not None:
                extra["text_level"] = text_level_int
            if blk.get("index") is not None:
                extra["mineru_index"] = blk["index"]
            ir_blocks.append(
                RawBlock(
                    block_id=f"p{pg}_b{order_idx}",
                    page=pg,
                    text=text,
                    raw_label=raw_label,
                    raw_order=order_idx,
                    bbox=norm_box,
                    raw_bbox=raw_box,
                    extra=extra,
                )
            )

        pages.append(RawPage(page=pg, width=pw, height=ph, blocks=tuple(ir_blocks), rotation=0))

    version = str(payload.get("_version_name") or provider_version)
    return RawDocument(
        doc_id=doc_id,
        provider_name="mineru",
        provider_version=version,
        schema_version="2.0.0",
        raw_hash=compute_raw_hash(pages),
        pages=tuple(pages),
        metadata={"source_format": "mineru_middle_json"},
    )


def normalize_mineru_payload(
    raw_payload: Any,
    *,
    doc_id: str,
    provider_version: str = "2.0",
) -> RawDocument:
    """Normalize a MinerU ``content_list.json`` or ``middle.json`` payload into L1 RawDocument."""
    if isinstance(raw_payload, RawDocument):
        return raw_payload
    if _is_docvortex_middle(raw_payload) or _is_structured_content_json(raw_payload):
        return _normalize_docvortex_middle(raw_payload, doc_id=doc_id, provider_version=provider_version)
    if _is_middle_json(raw_payload):
        return _normalize_middle_json(raw_payload, doc_id=doc_id, provider_version=provider_version)
    if _is_content_list_json(raw_payload):
        items = (
            raw_payload["content_list"]
            if isinstance(raw_payload, Mapping)
            else raw_payload
        )
        return _normalize_content_list(items, doc_id=doc_id, provider_version=provider_version)
    raise MinerUProviderError(
        f"Unrecognized MinerU payload shape (expected content_list.json list or middle.json dict): {type(raw_payload)!r}"
    )


class MinerUProvider:
    """MinerU OCR provider supporting pre-parsed content_list/middle JSON and local MinerU CLI."""

    def __init__(
        self,
        *,
        provider_version: str = "2.0",
        execution_mode: ExecutionMode = ExecutionMode.PREPARSED_IMPORT,
        mineru_cmd: str = "mineru",
        tier: str = "standard",
        use_python_sdk: bool = True,
    ) -> None:
        self._version = provider_version
        self._mineru_cmd = mineru_cmd
        self._tier = tier
        self._use_python_sdk = use_python_sdk
        self._capabilities = ProviderCapabilities(
            provider_name="mineru",
            provider_version=f"{provider_version} ({tier})",
            execution_mode=execution_mode,
            coordinate_space=CoordinateSpace.PROVIDER,
            supports_tables=True,
            supports_formulas=True,
            supports_reading_order=True,
            max_batch_pages=0,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def supported_execution_modes(self) -> tuple[ExecutionMode, ...]:
        return (ExecutionMode.PREPARSED_IMPORT, ExecutionMode.SYNC_LOCAL)

    def normalize_to_raw_observation(
        self,
        raw_payload: Any,
        *,
        doc_id: str,
    ) -> RawDocument:
        return normalize_mineru_payload(
            raw_payload,
            doc_id=doc_id,
            provider_version=self._version,
        )

    def _find_mineru_json_in_dir(self, directory: Path) -> Path | None:
        for pattern in ("*_content_list.json", "content_list.json", "*_middle.json", "middle.json", "middle_json.json", "*.json"):
            matches = sorted(directory.rglob(pattern))
            if matches:
                return matches[0]
        return None

    @staticmethod
    def _serialize_sdk_value(value: Any) -> Any:
        if isinstance(value, Mapping):
            return value
        if hasattr(value, "to_dict"):
            return value.to_dict()
        if hasattr(value, "model_dump"):
            return value.model_dump()
        if hasattr(value, "__dataclass_fields__"):
            from dataclasses import asdict
            return asdict(value)
        return value

    @staticmethod
    def _local_mineru_env() -> dict[str, str]:
        """Do not inherit translation/OCR credentials into the MinerU child process."""
        env = dict(os.environ)
        for key in list(env):
            # Scrub credentials generically so no host or provider token leaks
            # into the local MinerU child process.
            if key.upper().endswith(("_API_KEY", "_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "_AK", "_SK")):
                env.pop(key, None)
        return env

    def _run_local_mineru(
        self, pdf_path: Path, *, doc_id: str, ocr_mode: str = "auto",
        page_range: str | None = None, cancel_event: Any = None,
    ) -> RawDocument:
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled("MinerU operation cancelled")
        if self._use_python_sdk:
            try:
                from mineru.parser import parse
            except (ImportError, AttributeError):
                parse = None
            if parse is not None:
                try:
                    if cancel_event is not None and cancel_event.is_set():
                        raise ProviderCancelled("MinerU operation cancelled")
                    result = parse(
                        str(pdf_path), tier=self._tier, ocr_mode=ocr_mode,
                        page_range=page_range,
                    )
                except (TypeError, ImportError, AttributeError):
                    result = None
                if result is not None:
                    middle = getattr(result, "middle_json", None)
                    if middle is None and isinstance(result, Mapping):
                        middle = result.get("middle_json")
                    if middle is not None:
                        middle = self._serialize_sdk_value(middle)
                        try:
                            return self.normalize_to_raw_observation(middle, doc_id=doc_id)
                        except MinerUProviderError:
                            pass
        exe = shutil.which(self._mineru_cmd) or shutil.which("magic-pdf")
        if exe is None:
            raise MinerUProviderError(
                f"Local MinerU executable ({self._mineru_cmd!r} / 'magic-pdf') not found on PATH. "
                "Install MinerU (`pip install 'mineru[core]'`) or choose PaddleOCR / MinerU 云端 API; "
                "alternatively pre-parse the PDF and pass content_list.json/middle.json."
            )
        with tempfile.TemporaryDirectory(prefix="pfocr_mineru_") as tmp_dir:
            out_dir = Path(tmp_dir)
            proc = subprocess.Popen(
                [exe, "-p", str(pdf_path), "-o", str(out_dir)],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=self._local_mineru_env(),
            )
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    proc.terminate()
                    try:
                        proc.communicate(timeout=2)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.communicate()
                    raise ProviderCancelled("MinerU operation cancelled")
                try:
                    _stdout, stderr = proc.communicate(timeout=0.1)
                    break
                except subprocess.TimeoutExpired:
                    continue
            if proc.returncode != 0:
                raise MinerUProviderError(
                    f"Local MinerU failed ({proc.returncode}): {(stderr or '')[:300]}. "
                    "Install/upgrade MinerU and verify its local model dependencies."
                )
            for archive in out_dir.rglob("*.zip"):
                try:
                    with zipfile.ZipFile(archive) as zf:
                        for member in zf.namelist():
                            if Path(member).is_absolute() or ".." in Path(member).parts:
                                continue
                            if member.endswith(".json"):
                                target = out_dir / "zip_extract" / member
                                target.parent.mkdir(parents=True, exist_ok=True)
                                target.write_bytes(zf.read(member))
                except (OSError, zipfile.BadZipFile):
                    continue
            json_path = self._find_mineru_json_in_dir(out_dir)
            if json_path is None:
                raise MinerUProviderError(
                    f"Local MinerU completed without emitting content_list.json or middle.json in {out_dir}"
                )
            payload = json.loads(json_path.read_text(encoding="utf-8"))
            return self.normalize_to_raw_observation(payload, doc_id=doc_id)

    def parse_document(
        self,
        source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        doc_id: str | None = None,
        **kwargs: Any,
    ) -> RawDocument:
        cancel_event = kwargs.get("cancel_event")
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled("MinerU operation cancelled")
        config = kwargs.get("provider_config") or {}
        self._tier = config.get("tier", self._tier)
        self._mineru_cmd = config.get("mineru_cmd", self._mineru_cmd)
        self._use_python_sdk = config.get("use_python_sdk", self._use_python_sdk)
        if isinstance(source, RawDocument):
            return source
        if isinstance(source, (Mapping, list, tuple)):
            return self.normalize_to_raw_observation(source, doc_id=doc_id or "in_memory")

        path = Path(source)
        if path.is_dir():
            resolved_id = doc_id or path.name
            found = self._find_mineru_json_in_dir(path)
            if found is None:
                raise MinerUProviderError(
                    f"No MinerU content_list.json, middle.json, or docvortex.middle JSON found in directory {path}"
                )
            payload = json.loads(found.read_text(encoding="utf-8"))
            return self.normalize_to_raw_observation(payload, doc_id=resolved_id)

        resolved_id = doc_id or (
            path.parent.name
            if path.name in ("content_list.json", "middle.json")
            else path.stem
        )
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            return self.normalize_to_raw_observation(payload, doc_id=resolved_id)
        if suffix == ".pdf":
            return self._run_local_mineru(
                path, doc_id=resolved_id, ocr_mode=kwargs.get("ocr_mode", "auto"),
                page_range=kwargs.get("page_range"), cancel_event=cancel_event,
            )

        raise MinerUProviderError(f"Unsupported MinerU input source: {source!r}")


assert isinstance(MinerUProvider(), OCRProvider)
