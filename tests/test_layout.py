"""Phase 2 Layout Gate tests: fast XY-Cut++ ordering, container-atomic grouping, and diagnostics."""

from __future__ import annotations

import json
import time

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.ir import BBox, LayoutOrderCandidate, RawBlock
from paperforge_ocr.layout import (
    DIAG_BBOX_OVERLAP,
    DIAG_CROSS_COLUMN_JUMP,
    DIAG_MISSING_GEOMETRY,
    diagnose_document_layout,
    diagnose_page_layout,
    merge_box_content,
    order_document_blocks,
    order_page_blocks,
    quantize_row_key,
    split_merged_heading_blocks,
)
from paperforge_ocr.providers import PreParsedProvider


def test_order_page_blocks_dwqqk2yb_p2_and_speed() -> None:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    payload_path = fixtures / "ocr_real_papers" / "DWQQK2YB" / "ocr_payload.json"
    if not payload_path.is_file():
        pytest.skip("DWQQK2YB ocr_payload.json not available")

    raw_doc = PreParsedProvider().parse_document(payload_path, doc_id="DWQQK2YB")
    # Convert to dict blocks with pixel coordinates as consumed by layout/ordering
    dict_blocks: list[dict[str, object]] = []
    for rp in raw_doc.pages:
        for blk in rp.blocks:
            rb = blk.raw_bbox or blk.bbox.denormalize("provider", rp.width, rp.height)
            dict_blocks.append(
                {
                    "block_id": blk.block_id,
                    "page": blk.page,
                    "raw_label": blk.raw_label,
                    "role": "body_paragraph",
                    "text": blk.text,
                    "bbox": rb.to_list(),
                    "page_width": rp.width,
                    "page_height": rp.height,
                }
            )

    # DWQQK2YB p2 exact ordering check (legacy worker/layout/regions.py:73-74 misordered p2_b6 after p2_b7)
    p2_blocks = [b for b in dict_blocks if b["page"] == 2]
    assert len(p2_blocks) == 12
    # Shuffle p2_b6 and p2_b7 to verify ordering restores vertical order strictly
    shuffled_p2 = list(p2_blocks)
    shuffled_p2[6], shuffled_p2[7] = shuffled_p2[7], shuffled_p2[6]
    ordered_p2 = order_page_blocks(shuffled_p2, page_width=1224.0, page_height=1584.0)
    ordered_ids = [b["block_id"] for b in ordered_p2]
    assert ordered_ids.index("p2_b6") < ordered_ids.index("p2_b7")
    assert [bid for bid in ordered_ids if bid != "p2_b0"] == [f"p2_b{i}" for i in range(1, 12)]

    # Benchmark full document ordering speed (< 0.5 ms/page)
    t0 = time.perf_counter()
    ordered_all, candidates = order_document_blocks(dict_blocks)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    ms_per_page = elapsed_ms / max(1, len(raw_doc.pages))

    assert len(ordered_all) == len(dict_blocks)
    assert len(candidates) == len(raw_doc.pages)
    assert all(isinstance(c, LayoutOrderCandidate) for c in candidates)
    assert ms_per_page < 0.5, f"order_document_blocks too slow: {ms_per_page:.3f} ms/pg"


def test_two_column_spanning_and_atomic_containers() -> None:
    # Spanning title + 2-column blocks + callout container whose heading must come first
    blocks = [
        {"block_id": "right1", "page": 1, "role": "body_paragraph", "bbox": [0.55, 0.25, 0.92, 0.45], "text": "Right col"},
        {"block_id": "title", "page": 1, "role": "section_heading", "bbox": [0.08, 0.06, 0.92, 0.14], "text": "Title"},
        {"block_id": "left1", "page": 1, "role": "body_paragraph", "bbox": [0.08, 0.25, 0.45, 0.45], "text": "Left col"},
        {"block_id": "box_body", "page": 1, "role": "body_paragraph", "bbox": [0.08, 0.57, 0.45, 0.65], "text": "Box content", "_container_of": "box_parent"},
        {"block_id": "box_head", "page": 1, "role": "subsection_heading", "bbox": [0.08, 0.571, 0.45, 0.60], "text": "Box Heading", "_container_of": "box_parent"},
        {"block_id": "box_parent", "page": 1, "role": "structured_insert", "bbox": [0.08, 0.52, 0.45, 0.56], "text": "Box 1"},
    ]
    ordered = order_page_blocks(blocks, page_width=1.0, page_height=1.0)
    ids = [b["block_id"] for b in ordered]
    assert ids == ["title", "left1", "box_parent", "box_head", "box_body", "right1"]

    # quantize_row_key suppresses 1% baseline jitter
    assert quantize_row_key({"block_id": "a", "bbox": [0.5, 0.200, 0.8, 0.22]}, 1.0)[0] == quantize_row_key(
        {"block_id": "b", "bbox": [0.1, 0.203, 0.4, 0.22]}, 1.0
    )[0]

    # order_document_blocks detects 2 columns
    _, cands = order_document_blocks([RawBlock("a", 1, "L", "text", 0, BBox(0.08, 0.2, 0.45, 0.4)), RawBlock("b", 1, "R", "text", 1, BBox(0.55, 0.2, 0.92, 0.4))])
    assert cands[0].column_count == 2


def test_split_merged_headings_merge_box_content_and_diagnostics() -> None:
    merged = [
        {
            "block_id": "h1",
            "page": 1,
            "role": "section_heading",
            "text": "3. Composite biomaterials for repair 3.1. The materials nexus",
            "render_default": True,
        }
    ]
    split = split_merged_heading_blocks(merged)
    assert len(split) == 2
    assert split[0]["role"] == "section_heading"
    assert split[0]["text"] == "3. Composite biomaterials for repair"
    assert split[1]["block_id"] == "h1__split2"
    assert split[1]["role"] == "subsection_heading"
    assert split[1]["text"] == "3.1. The materials nexus"

    box_rows = [
        {
            "block_id": "bx_h",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "role": "structured_insert",
            "text": "Box 1 Key Concepts",
            "bbox": [80.0, 200.0, 460.0, 230.0],
        },
        {
            "block_id": "bx_b1",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "role": "body_paragraph",
            "text": "First bullet inside box.",
            "bbox": [85.0, 240.0, 455.0, 270.0],
        },
    ]
    merge_box_content(box_rows)
    assert "First bullet inside box." in box_rows[0]["_container_text"]
    assert box_rows[1]["render_default"] is False
    assert box_rows[1]["_container_of"] == "bx_h"

    # Diagnostics: read-only, detects missing geometry, overlap, and cross-column ping-pong
    diag_blocks = [
        {"block_id": "r1", "page": 1, "bbox": [0.55, 0.1, 0.90, 0.3]},
        {"block_id": "l1", "page": 1, "bbox": [0.08, 0.2, 0.45, 0.4]},
        {"block_id": "l2", "page": 1, "bbox": [0.10, 0.21, 0.44, 0.39]},
        {"block_id": "bad", "page": 1, "bbox": [0.0, 0.0, 0.0, 0.0]},
    ]
    snapshot = json.dumps(diag_blocks)
    diags = diagnose_page_layout(diag_blocks, page=1)
    kinds = {d.kind for d in diags}
    assert {DIAG_MISSING_GEOMETRY, DIAG_BBOX_OVERLAP, DIAG_CROSS_COLUMN_JUMP} <= kinds
    assert json.dumps(diag_blocks) == snapshot  # strictly read-only
    assert diagnose_document_layout(diag_blocks) == diags
