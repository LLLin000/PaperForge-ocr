"""Hash-bound human validation sidecar for OCR quality assessments."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA_VERSION = "ocr_quality_feedback_v1"


def read_feedback(path: Path) -> dict[str, Any] | None:
    """Read feedback sidecar JSON; returns ``None`` if absent."""
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _validate_feedback(feedback: dict[str, Any]) -> None:
    for mark in feedback.get("marks", []):
        if not mark.get("result_hash"):
            raise ValueError("mark missing result_hash")
        if not mark.get("fulltext_hash"):
            raise ValueError("mark missing fulltext_hash")


def write_feedback(path: Path, feedback: dict[str, Any]) -> None:
    """Atomically write feedback JSON after validating hash bindings."""
    marks = feedback.get("marks", [])
    if not marks:
        raise ValueError("feedback must contain at least one mark")
    _validate_feedback(feedback)

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(f"{path.suffix}.tmp")
    tmp.write_text(json.dumps(feedback, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def append_mark(
    path: Path,
    mark: dict[str, Any],
    *,
    current_result_hash: str,
    current_fulltext_hash: str,
    doc_id: str = "",
) -> dict[str, Any]:
    """Append a human validation mark bound to the current result & fulltext hashes."""
    feedback = read_feedback(path)
    if feedback is None:
        feedback = {
            "schema_version": SCHEMA_VERSION,
            "doc_id": doc_id,
            "marks": [],
        }

    stored_mark = dict(mark)
    stored_mark["result_hash"] = current_result_hash
    stored_mark["fulltext_hash"] = current_fulltext_hash
    if "marked_at" not in stored_mark:
        stored_mark["marked_at"] = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")

    feedback.setdefault("marks", []).append(stored_mark)
    write_feedback(path, feedback)
    return feedback


def resolve_human_validation(
    feedback: dict[str, Any] | None,
    current_result_hash: str,
) -> dict[str, Any]:
    """Resolve current human validation status against ``current_result_hash``."""
    marks = (feedback or {}).get("marks") or []
    if not marks:
        return {
            "status": "unreviewed",
            "mark_count": 0,
            "latest_mark": None,
            "feedback_path": "",
        }

    latest_mark = marks[-1]
    if latest_mark.get("result_hash") != current_result_hash:
        status = "stale"
    elif latest_mark.get("overall") in ("correct", "usable_with_minor_issues"):
        status = "confirmed"
    else:
        status = "disputed"

    return {
        "status": status,
        "mark_count": len(marks),
        "latest_mark": latest_mark,
        "feedback_path": "",
    }
