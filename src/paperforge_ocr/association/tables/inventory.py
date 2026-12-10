"""Active vnext table inventory builder and role writeback (zero legacy path)."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from paperforge_ocr.association._helpers import resource_page
from paperforge_ocr.association.pairing.framework import run_pairing_passes
from paperforge_ocr.association.pairing.state import OwnershipLedger, PairingState
from paperforge_ocr.association.tables.domain import (
    TableCandidateIndex,
    TableCorpus,
    assemble_table_inventory,
)
from paperforge_ocr.association.tables.passes import (
    TableAdjacentPagePass,
    TableFinalAccountingPass,
    TableNotesAttachmentPass,
    TableSamePagePass,
    TableWeakCaptionRecoveryPass,
)
from paperforge_ocr.ir.schema import to_dict


def build_table_inventory(
    structured_blocks: list[dict[str, Any]], *, arbiter: Any = None
) -> dict[str, Any]:
    """Build vnext table inventory via the 5-pass pipeline."""
    corpus = TableCorpus.from_blocks(structured_blocks)
    candidate_index = TableCandidateIndex.from_corpus(corpus)
    state = PairingState(
        corpus=corpus,
        candidate_index=candidate_index,
        ledger=OwnershipLedger(),
        arbiter=arbiter,
    )
    reports = run_pairing_passes(
        state,
        [
            TableWeakCaptionRecoveryPass,
            TableSamePagePass,
            TableAdjacentPagePass,
            TableNotesAttachmentPass,
            TableFinalAccountingPass,
        ],
    )
    inventory = assemble_table_inventory(state, candidate_index)
    inventory["pass_reports"] = [asdict(r) for r in reports]
    inventory["completeness"] = state.completeness
    inventory["ledger_snapshot"] = to_dict(state.ledger.to_ir_snapshot())
    return inventory


def write_back_table_roles(inventory: dict[str, Any], structured_blocks: list[dict[str, Any]]) -> None:
    """Update structured block roles/ownership for matched tables, all segments."""
    by_key: dict[tuple[int, str], dict[str, Any]] = {}
    for block in structured_blocks:
        pg = resource_page(block)
        if pg is not None:
            by_key[(int(pg), str(block.get("block_id", "")))] = block
    for table in inventory.get("tables", []):
        if not isinstance(table, dict) or not table.get("has_asset"):
            continue
        table_id = str(table.get("table_id") or table.get("asset_block_id") or "")
        keys: list[tuple[int, str]] = []
        seen: set[tuple[int, str]] = set()
        asset_bid = table.get("asset_block_id")
        segs = table.get("segments") or []
        raw_asset_page = table.get("asset_page")
        seg_page0 = segs[0].get("page") if segs and isinstance(segs[0], dict) else None
        primary_page = int(raw_asset_page) if raw_asset_page is not None else (
            int(seg_page0) if seg_page0 is not None else int(resource_page(table) or 0)
        )
        if asset_bid:
            key = (primary_page, str(asset_bid))
            keys.append(key)
            seen.add(key)
        for seg in segs:
            if not isinstance(seg, dict) or not seg.get("asset_block_id"):
                continue
            sp = seg.get("page") if seg.get("page") is not None else primary_page
            key = (int(sp), str(seg.get("asset_block_id", "")))
            if key not in seen:
                keys.append(key)
                seen.add(key)
        for pg, bid in keys:
            block = by_key.get((pg, bid))
            if block is None:
                continue
            if block.get("role") in {"media_asset", "table_asset", "figure_asset", "table_html"} or not block.get("role"):
                block["role"] = "table_html"
            if table_id:
                block["_object_owner_id"] = table_id
                block["_object_owner_family"] = "table"
                block["_object_owner_role"] = "asset"
                block["_object_association_reason"] = "matched_asset"


def write_table_inventory(dst: Path, inventory: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    tmp.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dst)
