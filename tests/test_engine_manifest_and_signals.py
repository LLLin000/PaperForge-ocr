"""Tests for engine_manifest.json, stage_versions, and 53-bit signal fingerprinting."""

from __future__ import annotations

import json

import paperforge_ocr
from paperforge_ocr.quality.health import build_ocr_health
from paperforge_ocr.versioning import (
    HAS_SIGNAL_FINGERPRINT,
    SIGNAL_BITS,
    SIGNAL_MASKS,
    compute_paper_signal_flags,
    derive_signal_flags_from_health,
    get_stage_versions,
    get_upgrade_rules,
    load_engine_manifest,
)


def test_engine_manifest_schema_and_53bit_safety() -> None:
    manifest = load_engine_manifest()
    assert manifest["manifest_schema_version"] == 1
    assert manifest["engine_version"] == paperforge_ocr.__version__

    stages = get_stage_versions()
    assert stages["raw_ingest"] >= 1
    assert stages["semantics"] >= 1
    assert stages["figure_assoc"] >= 2
    assert stages["table_assoc"] >= 2
    assert stages["render"] >= 1

    assert SIGNAL_BITS["HAS_SIGNAL_FINGERPRINT"] == 52
    assert HAS_SIGNAL_FINGERPRINT == (1 << 52)
    for name, bit in SIGNAL_BITS.items():
        assert 0 <= bit <= 52, f"{name} bit {bit} must fit within 53-bit JS/SQLite safe integer"

    rules = get_upgrade_rules()
    assert len(rules) >= 2
    for rule in rules:
        assert rule["stage"] in stages
        assert int(rule["target_version"]) <= stages[rule["stage"]]
        assert rule["cost"] in ("derived_only", "cloud_ocr")
        for bit_name in rule["predicate_bits"]:
            assert bit_name in SIGNAL_BITS


def test_signal_flags_detect_table_and_roman_figure_cases_without_false_positives() -> None:
    # Clean paper: only sentinel bit set
    clean_flags = compute_paper_signal_flags(
        {
            "abstract_found": True,
            "abstract_island_count": 1,
            "table_caption_count": 1,
            "formal_table_count": 1,
            "table_asset_count": 1,
            "caption_without_media_count": 0,
            "media_without_caption_count": 0,
            "held_figure_count": 0,
            "held_table_count": 0,
            "layout_anomaly_count": 0,
            "degraded_mode_active": False,
        },
        structured_blocks=[
            {"role": "figure_caption", "text": "Figure 1. Overview of synthesis."},
            {"role": "body_paragraph", "text": "Figure in the supplementary file shows details."},
        ],
    )
    assert clean_flags == HAS_SIGNAL_FINGERPRINT

    # D3QUAEJW-style missing table + multi-table paper
    d3_flags = derive_signal_flags_from_health(
        {
            "table_caption_count": 2,
            "formal_table_count": 1,
            "table_asset_count": 1,
            "media_without_caption_count": 1,
        }
    )
    assert d3_flags & SIGNAL_MASKS["HAS_UNMATCHED_TABLE_CAPTION"]
    assert d3_flags & SIGNAL_MASKS["HAS_MULTI_TABLE_PAGE"]
    assert d3_flags & SIGNAL_MASKS["HAS_UNMATCHED_FIG_LEGEND"]

    # R8UMKBID-style Figure I Roman numeral + orphan caption
    r8_flags = compute_paper_signal_flags(
        {
            "caption_without_media_count": 1,
            "media_without_caption_count": 1,
        },
        structured_blocks=[
            {"role": "figure_caption", "text": "Figure I. Schematic illustration of AMP@PDA@AgNPs."},
        ],
    )
    assert r8_flags & SIGNAL_MASKS["HAS_UNMATCHED_FIG_LEGEND"]
    assert r8_flags & SIGNAL_MASKS["HAS_ROMAN_NUMERAL_OBJECT"]
    assert r8_flags < (1 << 53)


def test_build_ocr_health_emits_versioning_fields() -> None:
    report = build_ocr_health(
        page_count=2,
        raw_blocks_count=4,
        structured_blocks=[
            {"role": "abstract", "text": "Abstract text", "page": 1, "block_id": 1},
            {"role": "figure_caption", "text": "Figure I. Mechanism", "page": 1, "block_id": 2},
        ],
        figure_inventory={"figures": [], "held_figures": []},
        table_inventory={"tables": [], "held_tables": []},
        doc_structure={},
        rendered_markdown="# Abstract\n\nAbstract text\n",
        doc_id="TESTDOC",
    )
    assert report["ocr_engine_version"] == paperforge_ocr.__version__
    assert report["stage_versions"] == get_stage_versions()
    assert int(report["signal_flags"]) & HAS_SIGNAL_FINGERPRINT
    assert int(report["signal_flags"]) & SIGNAL_MASKS["HAS_ROMAN_NUMERAL_OBJECT"]
    # Verify JSON round-trip preserves exact integer
    roundtrip = json.loads(json.dumps(report))
    assert roundtrip["signal_flags"] == report["signal_flags"]
