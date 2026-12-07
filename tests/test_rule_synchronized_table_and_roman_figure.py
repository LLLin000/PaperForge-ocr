from __future__ import annotations

from paperforge_ocr.association.figures.scoring import (
    extract_figure_marker,
    extract_figure_number,
    is_formal_legend,
)
from paperforge_ocr.association.tables.inventory import build_table_inventory
from paperforge_ocr.evidence.blueprint import RE_FIG_CAP
from paperforge_ocr.semantics.seed_roles import has_figure_prefix


def test_layer0_to_layer2_roman_figure_numeral_consistency() -> None:
    cap = "Figure I Scheme of the synthesis antibacterial AMP@PDA@AgNPs."
    assert RE_FIG_CAP.match(cap)
    assert has_figure_prefix(cap)
    assert extract_figure_number(cap) == 1
    marker = extract_figure_marker(cap)
    assert marker["number"] == 1
    assert marker["namespace"] == "main"
    assert is_formal_legend(cap)

    assert extract_figure_number("Figure IV. Confocal microscopy results.") == 4

    prose = "Figure in the study shows significant biofilm inhibition."
    assert not RE_FIG_CAP.match(prose)
    assert not has_figure_prefix(prose)
    assert extract_figure_number(prose) is None


def test_table_page_aware_keys_and_family_proximity_scoring() -> None:
    blocks = [
        {
            "page": 4,
            "block_id": 2,
            "raw_label": "figure_title",
            "role": "table_caption",
            "text": "Table 1. MIC and MBC of derived peptides",
            "bbox": [108, 166, 599, 188],
            "page_height": 1584,
        },
        {
            "page": 4,
            "block_id": 3,
            "raw_label": "table",
            "role": "table_html",
            "text": "<table><tr><td>GHa</td><td>100</td></tr></table>",
            "bbox": [108, 198, 1081, 393],
            "page_height": 1584,
        },
        {
            "page": 5,
            "block_id": 2,
            "raw_label": "figure_title",
            "role": "table_caption",
            "text": "Table 2. Stability of derived peptides",
            "bbox": [104, 165, 485, 188],
            "page_height": 1584,
        },
        {
            "page": 5,
            "block_id": 3,
            "raw_label": "table",
            "role": "table_html",
            "text": "<table><tr><td>Temp</td><td>Cations</td></tr></table>",
            "bbox": [102, 196, 1080, 377],
            "page_height": 1584,
        },
        {
            "page": 5,
            "block_id": 6,
            "raw_label": "chart",
            "role": "figure_asset",
            "text": "",
            "bbox": [112, 449, 348, 639],
            "page_height": 1584,
        },
        {
            "page": 6,
            "block_id": 2,
            "raw_label": "figure_title",
            "role": "table_caption",
            "text": "Table 3. Unmatched table caption",
            "bbox": [100, 160, 500, 185],
            "page_height": 1584,
        },
    ]

    inv = build_table_inventory(blocks)
    assert inv["official_table_count"] == 2
    matched = [t for t in inv["tables"] if t.get("has_asset")]
    assert sorted(t["table_number"] for t in matched) == [1, 2]
    assert len(inv["unmatched_captions"]) == 1
    assert inv["unmatched_captions"][0]["page"] == 6
