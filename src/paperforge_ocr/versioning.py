"""Engine manifest, per-stage versioning, and 53-bit structural signal fingerprinting."""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

_MANIFEST_PATH = Path(__file__).resolve().parent / "engine_manifest.json"

HAS_SIGNAL_FINGERPRINT: int = 1 << 52

_ROMAN_CAPTION_PREFIX_RE = re.compile(
    r"^\s*(?:fig(?:ure|\.)?|table|tab\.?|supplementary\s+(?:fig(?:ure|\.)?|table|tab\.?))"
    r"\s+(?:S)?(?=[IVX]+(?:\b|[\.:]))[IVX]+\b",
    re.IGNORECASE,
)


@functools.lru_cache(maxsize=1)
def load_engine_manifest() -> dict[str, Any]:
    """Load the packaged ``engine_manifest.json`` SSOT."""
    data = json.loads(_MANIFEST_PATH.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("engine_manifest.json must be a JSON object")
    return data


def _build_signal_tables() -> tuple[dict[str, int], dict[str, int]]:
    manifest = load_engine_manifest()
    raw_bits = manifest.get("signal_bits") or {}
    bits = {str(k): int(v) for k, v in raw_bits.items()}
    masks = {k: (1 << v) for k, v in bits.items()}
    return bits, masks


SIGNAL_BITS, SIGNAL_MASKS = _build_signal_tables()


def get_stage_versions() -> dict[str, int]:
    """Return the current per-stage monotonic version map."""
    raw = load_engine_manifest().get("stage_versions") or {}
    return {str(k): int(v) for k, v in raw.items()}


def get_upgrade_rules() -> list[dict[str, Any]]:
    """Return declarative upgrade rules from ``engine_manifest.json``."""
    raw = load_engine_manifest().get("upgrade_rules") or []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _int_metric(mapping: Mapping[str, Any], key: str, default: int = 0) -> int:
    val = mapping.get(key, default)
    if val is None or isinstance(val, bool):
        return default
    try:
        return int(val)
    except (TypeError, ValueError):
        return default


def derive_signal_flags_from_health(health: Mapping[str, Any]) -> int:
    """Derive the 53-bit structural signal mask from ``ocr_health.json`` counters."""
    flags = HAS_SIGNAL_FINGERPRINT

    if (
        _int_metric(health, "caption_without_media_count") > 0
        or _int_metric(health, "media_without_caption_count") > 0
        or _int_metric(health, "unresolved_cluster_count") > 0
        or _int_metric(health, "figure_legend_completeness_gap_count") > 0
    ):
        flags |= SIGNAL_MASKS.get("HAS_UNMATCHED_FIG_LEGEND", 1 << 0)

    if _int_metric(health, "held_figure_count") > 0:
        flags |= SIGNAL_MASKS.get("HAS_HELD_FIGURE", 1 << 1)

    table_cap = _int_metric(health, "table_caption_count")
    formal_tbl = _int_metric(health, "formal_table_count")
    table_asset = _int_metric(health, "table_asset_count")
    if table_cap > formal_tbl or _int_metric(health, "empty_table_count") > 0:
        flags |= SIGNAL_MASKS.get("HAS_UNMATCHED_TABLE_CAPTION", 1 << 2)

    if _int_metric(health, "held_table_count") > 0:
        flags |= SIGNAL_MASKS.get("HAS_HELD_TABLE", 1 << 3)

    if (
        _int_metric(health, "ambiguous_table_match_count") > 0
        or _int_metric(health, "low_confidence_table_match_count") > 0
    ):
        flags |= SIGNAL_MASKS.get("HAS_LOW_CONF_TABLE", 1 << 4)

    if table_cap >= 2 or table_asset >= 2:
        flags |= SIGNAL_MASKS.get("HAS_MULTI_TABLE_PAGE", 1 << 5)

    if (
        _int_metric(health, "figure_legend_completeness_gap_count") > 0
        or _int_metric(health, "rendered_text_gap_count") > 0
    ):
        flags |= SIGNAL_MASKS.get("HAS_CAPTION_GAP", 1 << 7)

    if _int_metric(health, "layout_anomaly_count") > 0 or bool(health.get("degraded_mode_active")):
        flags |= SIGNAL_MASKS.get("HAS_LAYOUT_ANOMALY", 1 << 8)

    if not bool(health.get("abstract_found", True)) or _int_metric(health, "abstract_island_count") > 1:
        flags |= SIGNAL_MASKS.get("HAS_ABSTRACT_GAP", 1 << 9)

    return flags


def _has_roman_numeral_caption_text(text: str) -> bool:
    if not text:
        return False
    m = _ROMAN_CAPTION_PREFIX_RE.match(text)
    if not m:
        return False
    # Guard against lowercase English words like "Figure in" when IGNORECASE is on:
    # check that the captured Roman token itself is uppercase in the original string.
    matched = m.group(0)
    token = matched.rstrip(".: ").split()[-1]
    if token.startswith(("s", "S")) and len(token) > 1:
        token = token[1:]
    return bool(token) and token.isupper()


def compute_paper_signal_flags(
    health: Mapping[str, Any],
    *,
    structured_blocks: Sequence[Mapping[str, Any]] | None = None,
    figure_inventory: Mapping[str, Any] | None = None,
    table_inventory: Mapping[str, Any] | None = None,
) -> int:
    """Compute the full 53-bit structural signal bitmask for a document."""
    flags = derive_signal_flags_from_health(health)

    if structured_blocks:
        for blk in structured_blocks:
            role = str(blk.get("role") or blk.get("seed_role") or blk.get("role_candidate") or "")
            raw_label = str(blk.get("raw_label") or blk.get("block_label") or "")
            if (
                "caption" in role
                or "title" in raw_label
                or role in ("figure_legend", "table_caption", "figure_caption")
            ):
                txt = str(blk.get("text") or blk.get("block_content") or "")
                if _has_roman_numeral_caption_text(txt):
                    flags |= SIGNAL_MASKS.get("HAS_ROMAN_NUMERAL_OBJECT", 1 << 6)
                    break

    if figure_inventory:
        if figure_inventory.get("held_figures") or figure_inventory.get("held_matches"):
            flags |= SIGNAL_MASKS.get("HAS_HELD_FIGURE", 1 << 1)
        if figure_inventory.get("unresolved_clusters") or figure_inventory.get("orphan_captions"):
            flags |= SIGNAL_MASKS.get("HAS_UNMATCHED_FIG_LEGEND", 1 << 0)
        for fig in figure_inventory.get("figures") or ():
            if isinstance(fig, Mapping):
                cap = str(fig.get("caption_text") or fig.get("label") or "")
                if _has_roman_numeral_caption_text(cap):
                    flags |= SIGNAL_MASKS.get("HAS_ROMAN_NUMERAL_OBJECT", 1 << 6)
                    break

    if table_inventory:
        if table_inventory.get("held_tables"):
            flags |= SIGNAL_MASKS.get("HAS_HELD_TABLE", 1 << 3)
        if table_inventory.get("unmatched_captions"):
            flags |= SIGNAL_MASKS.get("HAS_UNMATCHED_TABLE_CAPTION", 1 << 2)
        for tbl in table_inventory.get("tables") or ():
            if isinstance(tbl, Mapping):
                cap = str(tbl.get("caption_text") or tbl.get("label") or "")
                if _has_roman_numeral_caption_text(cap):
                    flags |= SIGNAL_MASKS.get("HAS_ROMAN_NUMERAL_OBJECT", 1 << 6)
                    break

    return flags


__all__ = [
    "HAS_SIGNAL_FINGERPRINT",
    "SIGNAL_BITS",
    "SIGNAL_MASKS",
    "compute_paper_signal_flags",
    "derive_signal_flags_from_health",
    "get_stage_versions",
    "get_upgrade_rules",
    "load_engine_manifest",
]
