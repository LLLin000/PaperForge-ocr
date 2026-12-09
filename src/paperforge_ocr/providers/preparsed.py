"""PreParsed provider adapter for importing ocr_payload.json, blocks.raw.jsonl, or L1 JSON."""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import RawBlock, RawDocument, RawPage
from paperforge_ocr.ir.schema import from_dict
from paperforge_ocr.providers.base import (
    ExecutionMode,
    OCRProvider,
    ProviderCapabilities,
    compute_raw_hash,
)
from paperforge_ocr.providers.paddleocr import normalize_paddleocr_payload


def _is_paddleocr_payload(payload: Any) -> bool:
    if isinstance(payload, Mapping):
        return bool(
            "layoutParsingResults" in payload
            or "prunedResult" in payload
            or isinstance(payload.get("result"), Mapping)
            and "layoutParsingResults" in payload["result"]
            or isinstance(payload.get("data"), Mapping)
            and "layoutParsingResults" in payload["data"]
        )
    if isinstance(payload, Sequence) and not isinstance(payload, (str, bytes)) and payload:
        first = payload[0]
        return isinstance(first, Mapping) and _is_paddleocr_payload(first)
    return False


def _is_raw_document_payload(payload: Any) -> bool:
    return (
        isinstance(payload, Mapping)
        and "pages" in payload
        and "doc_id" in payload
        and "provider_name" in payload
    )


def _normalize_raw_jsonl_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    doc_id: str,
    provider_name: str,
    provider_version: str,
) -> RawDocument:
    by_page: dict[int, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        pg = int(row.get("page") or 1)
        by_page[pg].append(row)

    pages: list[RawPage] = []
    for pg in sorted(by_page):
        prows = by_page[pg]
        pw = 0.0
        ph = 0.0
        max_x = 0.0
        max_y = 0.0
        for r in prows:
            if float(r.get("page_width") or 0.0) > 0.0 and float(r.get("page_height") or 0.0) > 0.0:
                pw = float(r["page_width"])
                ph = float(r["page_height"])
                break
            bb = r.get("bbox") or r.get("block_bbox") or ()
            if len(bb) >= 4:
                max_x = max(max_x, float(bb[2]))
                max_y = max(max_y, float(bb[3]))
        if pw <= 0.0 or ph <= 0.0:
            if max_x <= 1.0 and max_y <= 1.0 and max_x > 0.0:
                pw, ph = 1.0, 1.0
            else:
                pw = max(1.0, max_x) if max_x > 1.0 else 1200.0
                ph = max(1.0, max_y) if max_y > 1.0 else 1600.0

        ir_blocks: list[RawBlock] = []
        for idx, r in enumerate(prows):
            raw_bid = r.get("block_id")
            bid = str(raw_bid) if (raw_bid is not None and str(raw_bid) != "") else f"p{pg}_b{idx}"
            bb = r.get("bbox") or r.get("block_bbox") or [0.0, 0.0, 0.0, 0.0]
            if len(bb) < 4:
                bb = [0.0, 0.0, 0.0, 0.0]
            if pw == 1.0 and ph == 1.0 and max(float(v) for v in bb[:4]) <= 1.0:
                norm_box = BBox.from_xyxy(bb, CoordinateSpace.PAGE_NORMALIZED).clamped()
                raw_box = None
            else:
                raw_box = BBox.from_xyxy(bb, CoordinateSpace.PROVIDER)
                norm_box = raw_box.normalize(pw, ph, clamp=True)

            raw_order_val = r.get("raw_order")
            raw_order = int(raw_order_val) if raw_order_val is not None else idx
            text = r.get("text")
            if text is None:
                text = r.get("block_content", "")
            if isinstance(text, list):
                text = ""
            conf = r.get("confidence")
            ir_blocks.append(
                RawBlock(
                    block_id=bid,
                    page=pg,
                    text=str(text or ""),
                    raw_label=str(r.get("raw_label") or r.get("block_label") or "unknown"),
                    raw_order=raw_order,
                    bbox=norm_box,
                    raw_bbox=raw_box,
                    confidence=float(conf) if conf is not None else None,
                )
            )
        pages.append(RawPage(page=pg, width=pw, height=ph, blocks=tuple(ir_blocks), rotation=0))

    return RawDocument(
        doc_id=doc_id,
        provider_name=provider_name,
        provider_version=provider_version,
        schema_version="2.0.0",
        raw_hash=compute_raw_hash(pages),
        pages=tuple(pages),
    )


class PreParsedProvider:
    """Import pre-parsed ocr_payload.json, blocks.raw.jsonl, or serialized L1 RawDocument."""

    def __init__(self, *, provider_version: str = "2.0.0") -> None:
        self._version = provider_version
        self._capabilities = ProviderCapabilities(
            provider_name="preparsed",
            provider_version=provider_version,
            execution_mode=ExecutionMode.PREPARSED_IMPORT,
            coordinate_space=CoordinateSpace.PROVIDER,
            supports_tables=True,
            supports_formulas=True,
            supports_reading_order=True,
            max_batch_pages=0,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    def normalize_to_raw_observation(
        self,
        raw_payload: Any,
        *,
        doc_id: str,
    ) -> RawDocument:
        if isinstance(raw_payload, RawDocument):
            return raw_payload
        if _is_raw_document_payload(raw_payload):
            doc = from_dict(RawDocument, raw_payload)
            if not doc.raw_hash:
                return RawDocument(
                    doc_id=doc.doc_id or doc_id,
                    provider_name=doc.provider_name,
                    provider_version=doc.provider_version,
                    schema_version=doc.schema_version,
                    raw_hash=compute_raw_hash(doc.pages),
                    pages=doc.pages,
                    metadata=doc.metadata,
                )
            return doc
        if _is_paddleocr_payload(raw_payload):
            return normalize_paddleocr_payload(
                raw_payload,
                doc_id=doc_id,
                provider_name="preparsed",
                provider_version=self._version,
            )
        if isinstance(raw_payload, Sequence) and not isinstance(raw_payload, (str, bytes)):
            return _normalize_raw_jsonl_rows(
                raw_payload,
                doc_id=doc_id,
                provider_name="preparsed",
                provider_version=self._version,
            )
        if isinstance(raw_payload, Mapping) and "blocks" in raw_payload:
            return _normalize_raw_jsonl_rows(
                raw_payload["blocks"],
                doc_id=doc_id,
                provider_name="preparsed",
                provider_version=self._version,
            )
        raise ValueError(f"Unrecognized pre-parsed payload shape: {type(raw_payload)!r}")

    def parse_document(
        self,
        source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        doc_id: str | None = None,
        **kwargs: Any,
    ) -> RawDocument:
        if isinstance(source, RawDocument):
            return source
        if isinstance(source, (Mapping, list, tuple)):
            return self.normalize_to_raw_observation(source, doc_id=doc_id or "in_memory")

        path = Path(source)
        resolved_id = doc_id or (path.parent.name if path.stem in ("ocr_payload", "blocks.raw") else path.stem)
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".jsonl":
            payload = [json.loads(line) for line in text.splitlines() if line.strip()]
        else:
            payload = json.loads(text)
        return self.normalize_to_raw_observation(payload, doc_id=resolved_id)


assert isinstance(PreParsedProvider(), OCRProvider)
