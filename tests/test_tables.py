"""Phase 3 Tables Gate tests: 5-pass table inventory, vector/ML rescue, and normalized notes."""

from __future__ import annotations

from paperforge_ocr.association import build_table_inventory, write_back_table_roles


def test_table_inventory_5_passes_and_normalized_note_exclusion() -> None:
    blocks = [
        {
            "block_id": "t1_cap",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table_title",
            "role": "table_caption",
            "bbox": [100.0, 180.0, 1100.0, 225.0],
            "text": "Table 1. Baseline patient demographics and clinical characteristics.",
        },
        {
            "block_id": "t1_html",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table",
            "role": "table_html",
            "bbox": [100.0, 235.0, 1100.0, 580.0],
            "text": "<table><tr><th>Group</th><th>N</th></tr><tr><td>Control</td><td>24</td></tr></table>",
        },
        {
            "block_id": "t1_note",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "footnote",
            "bbox": [100.0, 590.0, 1100.0, 625.0],
            "text": "Values are mean ± SD. *P < 0.05 vs control.",
        },
        {
            "block_id": "p1_body",
            "page": 1,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "text",
            "role": "body_paragraph",
            "bbox": [100.0, 645.0, 1100.0, 820.0],
            "text": (
                "Baseline characteristics did not differ significantly between treatment cohorts at enrollment "
                "across age, sex distribution, body mass index, or symptom duration prior to surgery. "
                "Detailed subgroup analyses are described in the subsequent Results subsections."
            ),
        },
        # Adjacent-page table (asset at bottom of p2, caption at top of p3)
        {
            "block_id": "t2_asset",
            "page": 2,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table",
            "role": "table_asset",
            "bbox": [100.0, 1100.0, 1100.0, 1500.0],
            "text": "<table><tr><th>Score</th><th>12 mo</th></tr></table>",
        },
        {
            "block_id": "t2_cap",
            "page": 3,
            "page_width": 1200.0,
            "page_height": 1600.0,
            "raw_label": "table_title",
            "role": "table_caption",
            "bbox": [100.0, 60.0, 1100.0, 120.0],
            "text": "Table 2. Postoperative functional outcome scores.",
        },
    ]

    inv = build_table_inventory(blocks)
    pass_names = [r["pass_name"] for r in inv["pass_reports"]]
    assert pass_names == [
        "table_weak_caption_recovery",
        "table_same_page",
        "table_adjacent_page",
        "table_notes_attachment",
        "table_final_accounting",
    ]
    assert inv["ledger_snapshot"]["conflict_count"] == 0
    assert len(inv["tables"]) == 2

    t1 = next(t for t in inv["tables"] if t["table_number"] == 1)
    assert t1["asset_block_id"] == "t1_html"
    assert "t1_note" in t1.get("note_block_ids", [])
    assert "p1_body" not in t1.get("note_block_ids", [])

    t2 = next(t for t in inv["tables"] if t["table_number"] == 2)
    assert t2["asset_block_id"] == "t2_asset"

    write_back_table_roles(inv, blocks)
    by_id = {b["block_id"]: b for b in blocks}
    assert by_id["t2_asset"]["role"] == "table_html"
