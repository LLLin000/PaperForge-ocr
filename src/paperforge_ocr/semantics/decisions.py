"""Audit-trail decision logging for role and ownership mutations."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import DecisionRecord

DECISION_STATUSES = frozenset(
    {
        "ACCEPT",
        "HOLD",
        "REJECT",
        "SOURCE_ONLY",
        "OBSERVATION_ONLY",
        "CONFLICT",
    }
)


def record_decision(
    block: dict[str, Any],
    *,
    stage: str,
    old_role: str | None,
    new_role: str | None,
    reason: str,
    confidence: float | None = None,
    evidence: list[str] | None = None,
) -> None:
    """Append a structured decision event to a block's `_decision_log`."""
    entry: dict[str, Any] = {
        "block_id": block.get("block_id", ""),
        "page": block.get("page", 0),
        "bbox": block.get("bbox") or block.get("block_bbox") or [0, 0, 0, 0],
        "stage": stage,
        "old_role": old_role,
        "new_role": new_role,
        "reason": reason,
        "confidence": confidence,
        "evidence": evidence or [],
    }
    block.setdefault("_decision_log", []).append(entry)


def collect_decisions(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Collect all `_decision_log` entries across blocks."""
    decisions: list[dict[str, Any]] = []
    for block in blocks:
        decisions.extend(block.get("_decision_log", []))
    return decisions


def strip_decision_logs(blocks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return shallow clones of blocks with `_decision_log` removed."""
    stripped: list[dict[str, Any]] = []
    for block in blocks:
        clone = dict(block)
        clone.pop("_decision_log", None)
        stripped.append(clone)
    return stripped


def summarize_decisions(decisions: list[dict[str, Any]]) -> dict[str, int]:
    """Compute summary counters over a decision log."""
    return {
        "role_mutation_count": len([d for d in decisions if d.get("old_role") != d.get("new_role")]),
        "role_rescue_count": len([d for d in decisions if "rescue" in str(d.get("stage", ""))]),
        "structured_insert_decision_count": len(
            [d for d in decisions if "structured_insert" in str(d.get("stage", ""))]
        ),
        "tail_promotion_count": len([d for d in decisions if "tail" in str(d.get("stage", ""))]),
        "candidate_resolution_count": len([d for d in decisions if "candidate" in str(d.get("stage", ""))]),
    }


def to_decision_records(blocks: list[dict[str, Any]]) -> tuple[DecisionRecord, ...]:
    """Project `_decision_log` entries across blocks into frozen L4 IR `DecisionRecord`s."""
    records: list[DecisionRecord] = []
    for entry in collect_decisions(blocks):
        raw_bb = entry.get("bbox")
        if isinstance(raw_bb, BBox):
            bb = raw_bb
        elif isinstance(raw_bb, (list, tuple)) and len(raw_bb) >= 4:
            x0, y0, x1, y1 = float(raw_bb[0]), float(raw_bb[1]), float(raw_bb[2]), float(raw_bb[3])
            space = (
                CoordinateSpace.PAGE_NORMALIZED
                if (0.0 <= x0 <= x1 <= 1.0 and 0.0 <= y0 <= y1 <= 1.0 and max(x1, y1) <= 1.0)
                else CoordinateSpace.PROVIDER
            )
            bb = BBox(x0, y0, max(x0, x1), max(y0, y1), space)
        else:
            bb = BBox(0.0, 0.0, 0.0, 0.0, CoordinateSpace.PROVIDER)
        records.append(
            DecisionRecord(
                block_id=str(entry.get("block_id") or ""),
                page=int(entry.get("page") or 0),
                bbox=bb,
                stage=str(entry.get("stage") or "unknown"),
                old_role=entry.get("old_role"),
                new_role=entry.get("new_role"),
                reason=str(entry.get("reason") or ""),
                confidence=entry.get("confidence"),
                evidence=tuple(str(e) for e in (entry.get("evidence") or ())),
            )
        )
    return tuple(records)


def write_decision_log(path: Path, decisions: list[dict[str, Any]]) -> None:
    """Persist decision records as JSONL."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in decisions), encoding="utf-8")
