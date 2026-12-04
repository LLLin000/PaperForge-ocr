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
    """Update structured block roles for matched tables from media_asset/table_asset to table_html."""
    for table in inventory.get("tables", []):
        asset_bid = table.get("asset_block_id")
        if not asset_bid:
            continue
        segs = table.get("segments") or []
        seg_page = segs[0].get("page") if segs and isinstance(segs[0], dict) else None
        raw_asset_page = table.get("asset_page")
        tpage = (
            int(raw_asset_page)
            if raw_asset_page is not None
            else (int(seg_page) if seg_page is not None else resource_page(table))
        )
        for block in structured_blocks:
            if block.get("block_id") == asset_bid and resource_page(block) == tpage:
                if block.get("role") in {"media_asset", "table_asset"}:
                    block["role"] = "table_html"
                break


def write_table_inventory(dst: Path, inventory: dict[str, Any]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(f"{dst.name}.tmp")
    tmp.write_text(json.dumps(inventory, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(dst)
