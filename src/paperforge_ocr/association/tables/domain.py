"""TableCorpus, TableCandidateIndex, and assemble_table_inventory."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from paperforge_ocr.association._helpers import match_role, resource_page
from paperforge_ocr.association.tables.scoring import (
    assign_deterministic_table_ids,
    extract_base_table_number,
    extract_table_marker,
    extract_table_number,
    is_continuation_caption,
    is_insufficient_table_caption_evidence,
    is_validation_first_table_candidate,
    is_weak_explicit_table_caption,
)


def collect_page_footnote_prior(structured_blocks: list[dict[str, Any]]) -> dict[int, float]:
    """Infer the minimum y-coordinate of page footnotes on other pages as a per-page prior."""
    by_page: dict[int, list[float]] = {}
    for block in structured_blocks:
        if not (
            str(block.get("role", "") or "") == "footnote"
            and str(block.get("raw_label", "") or "") == "vision_footnote"
        ):
            continue
        bbox = block.get("bbox") or [0, 0, 0, 0]
        if len(bbox) < 4:
            continue
        page = resource_page(block)
        if page:
            by_page.setdefault(page, []).append(float(bbox[1]))
    if not by_page:
        return {}
    all_tops_flat = [t for tops in by_page.values() for t in tops]
    global_min = min(all_tops_flat) if all_tops_flat else 0.0
    result: dict[int, float] = {}
    for page in by_page:
        other_tops = [t for p, tops2 in by_page.items() if p != page for t in tops2]
        result[page] = min(other_tops) if other_tops else global_min
    return result


_EXTENDED_DATA_TABLE_RE = re.compile(
    r"^\s*(?:extended\s+data\s+table|extended\s+table)\s+(?:S\.?\s*)?[A-Z0-9IVXLCDM]+\b",
    re.IGNORECASE,
)


def _is_extended_data_table_caption(block: dict[str, Any]) -> bool:
    """Rescue Extended Data Table captions upstream roles may have missed (RE_TBL_CAP lacks it)."""
    text = str(block.get("text", "") or "")
    if not _EXTENDED_DATA_TABLE_RE.match(text.strip()):
        return False
    role = match_role(block)
    raw_label = str(block.get("raw_label", "") or "").strip().lower()
    return role in {
        "table_caption",
        "table_caption_candidate",
        "figure_caption",
        "figure_caption_candidate",
        "figure_title",
    } or raw_label == "figure_title"


def classify_table_asset_family(block: dict[str, Any]) -> str:
    """Classify a candidate block as table_like, figure_like, or ambiguous.

    Ambiguous ``media_asset`` blocks stay visible to the table corpus; only
    strong native figure evidence hides a block from tables.
    """
    raw_label = str(block.get("raw_label", "") or "").strip().lower()
    role = match_role(block)
    explicit_role = str(block.get("role", "") or "").strip()
    if (
        raw_label in {"table", "table_image"}
        or role in {"table_html", "table_asset"}
        or block.get("asset_family_hint") == "table_like"
    ):
        return "table_like"
    if raw_label in {"chart", "figure"}:
        return "figure_like"
    if role == "media_asset" or explicit_role == "media_asset":
        return "ambiguous"
    if block.get("asset_family_hint") == "figure_like":
        return "figure_like"
    if raw_label in {"chart", "figure"} and role == "figure_asset":
        return "figure_like"
    if role == "figure_asset" and explicit_role == "figure_asset" and raw_label in {"image", "chart", "figure"}:
        # ponytail: figure_asset + generic image label is ambiguous, not figure_like; handled below
        return "ambiguous"
    return "ambiguous"


@dataclass
class TableCorpus:
    """Immutable table-relevant facts extracted from structured blocks."""

    blocks: list[dict[str, Any]]
    raw_captions: list[dict[str, Any]] = field(default_factory=list)
    raw_assets: list[dict[str, Any]] = field(default_factory=list)
    page_footnote_prior: dict[int, float] = field(default_factory=dict)
    page_max_y: dict[int, float] = field(default_factory=dict)

    @classmethod
    def from_blocks(cls, blocks: list[dict[str, Any]]) -> TableCorpus:
        raw_captions = [
            b
            for b in blocks
            if match_role(b) in {"table_caption", "table_caption_candidate"}
            or is_validation_first_table_candidate(b)
            or _is_extended_data_table_caption(b)
        ]
        raw_assets: list[dict[str, Any]] = []
        for block in blocks:
            role = match_role(block)
            if role not in ("table_asset", "table_html", "media_asset", "figure_asset"):
                continue
            family = classify_table_asset_family(block)
            if family == "figure_like":
                continue
            if family == "table_like":
                block["asset_family_hint"] = "table_like"
                block.setdefault("asset_family_confidence", 0.70)
            else:
                block.setdefault("asset_family_hint", "ambiguous")
            raw_assets.append(block)

        page_footnote_prior = collect_page_footnote_prior(blocks)
        page_max_y: dict[int, float] = {}
        for block in blocks:
            bbox = block.get("bbox") or [0, 0, 0, 0]
            if len(bbox) >= 4:
                page = resource_page(block) or 0
                page_max_y[page] = max(page_max_y.get(page, 0.0), float(bbox[3]))

        return cls(
            blocks=blocks,
            raw_captions=raw_captions,
            raw_assets=raw_assets,
            page_footnote_prior=page_footnote_prior,
            page_max_y=page_max_y,
        )


@dataclass
class TableCandidateIndex:
    """Indexed table captions and per-page table assets."""

    caption_records: list[dict[str, Any]]
    assets_by_page: dict[int, list[tuple[int, dict[str, Any]]]]

    @classmethod
    def from_corpus(cls, corpus: TableCorpus) -> TableCandidateIndex:
        captions = sorted(
            corpus.raw_captions,
            key=lambda block: (resource_page(block) or 0, str(block.get("block_id", ""))),
        )
        caption_records = []
        for caption in captions:
            text = str(caption.get("text", "") or "")
            marker = extract_table_marker(text)
            caption_records.append(
                {
                    "caption": caption,
                    "caption_block_id": str(caption.get("block_id", "")),
                    "caption_text": text,
                    "table_number": record_num if (record_num := extract_table_number(text)) is not None else marker["number"],
                    "formal_table_number": extract_base_table_number(text),
                    "table_namespace": marker["namespace"],
                    "is_continuation": is_continuation_caption(text),
                    "is_validation_first_candidate": is_validation_first_table_candidate(caption),
                    "is_weak_truncated": is_insufficient_table_caption_evidence(caption),
                    "is_weak_explicit_caption": is_weak_explicit_table_caption(caption),
                    "continuation_ids": [],
                    "status": "pending",
                    "candidate_assets": [],
                }
            )

        assets_by_page: dict[int, list[tuple[int, dict[str, Any]]]] = {}
        for idx, asset in enumerate(corpus.raw_assets):
            page = resource_page(asset) or 0
            assets_by_page.setdefault(page, []).append((idx, asset))

        return cls(caption_records=caption_records, assets_by_page=assets_by_page)


def assemble_table_inventory(
    state: Any, candidate_index: TableCandidateIndex
) -> dict[str, Any]:
    """Project settled pairing state into the canonical table inventory dict."""
    matched_caption_keys = {
        (resource_page(t) or 0, str(t.get("caption_block_id", "")))
        for t in state.matches
        if t.get("has_asset")
    }
    used_asset_keys: set[tuple[int, str]] = set()
    for t in state.matches:
        if not t.get("has_asset"):
            continue
        t_pg = resource_page(t) or 0
        if t.get("asset_block_id"):
            used_asset_keys.add((t_pg, str(t.get("asset_block_id", ""))))
        for seg in t.get("segments") or []:
            if isinstance(seg, dict) and seg.get("asset_block_id"):
                used_asset_keys.add(
                    (resource_page(seg) or t_pg, str(seg.get("asset_block_id", "")))
                )
    held_tables = [
        record["held_table"]
        for record in candidate_index.caption_records
        if record.get("status") == "held" and "held_table" in record
    ]
    unmatched_captions = [
        record["caption"]
        for record in candidate_index.caption_records
        if (resource_page(record["caption"]) or 0, record["caption_block_id"])
        not in matched_caption_keys
        and record.get("status") not in ("held", "merged_into_parent")
    ]
    unmatched_table_entries: list[dict[str, Any]] = []
    for record in candidate_index.caption_records:
        cap_key = (resource_page(record["caption"]) or 0, record["caption_block_id"])
        if cap_key in matched_caption_keys or record.get("status") in ("held", "merged_into_parent"):
            continue
        caption = record["caption"]
        unmatched_table_entries.append(
            {
                "caption_block_id": record["caption_block_id"],
                "page": resource_page(caption) or 0,
                "caption_text": record["caption_text"],
                "table_number": record["table_number"],
                "formal_table_number": record["formal_table_number"],
                "table_namespace": record.get("table_namespace") or "main",
                "asset_block_id": None,
                "asset_bbox": [],
                "assistive_text": "",
                "truth_source": "image",
                "has_asset": False,
                "segments": [],
                "note_block_ids": [],
                "note_texts": [],
                "note_bboxes": [],
                "note_band_bbox": [],
                "note_match_reason": "",
                "note_confidence": 0.0,
                "bridge_block_ids": [],
                "consumed_block_ids": [],
                "is_continuation": record["is_continuation"],
                "continuation_of": None,
                "match_score": {
                    "decision": "unmatched",
                    "evidence": [],
                    "matched_asset_id": "",
                    "score": 0.0,
                },
                "match_status": record.get("status", "unmatched_caption"),
                "candidate_assets": record["candidate_assets"],
                "render_bbox": None,
                "render_rotation_deg": 0,
            }
        )

    unmatched_assets = [
        asset
        for page_assets in candidate_index.assets_by_page.values()
        for _, asset in page_assets
        if (resource_page(asset) or 0, str(asset.get("block_id", ""))) not in used_asset_keys
    ]
    tables = assign_deterministic_table_ids(list(state.matches) + unmatched_table_entries, sort_tables=True)
    return {
        "tables": tables,
        "held_tables": held_tables,
        "unmatched_captions": unmatched_captions,
        "unmatched_assets": unmatched_assets,
        "official_table_count": len(
            [t for t in tables if t.get("has_asset") and not t.get("is_continuation")]
        ),
    }
