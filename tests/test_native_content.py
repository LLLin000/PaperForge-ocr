"""Unit tests for benchmarks/gold/native_content.py (synthetic, no PDF)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks" / "gold"))

from native_content import (  # noqa: E402
    _is_visible,
    assign_lines,
    extract_native_page,
    project_record,
)


def _line(uid: str, text: str, box: list[float]) -> dict:
    return {"unit_id": uid, "kind": "line", "text": text, "bbox": box}


def test_is_visible_rejects_off_page() -> None:
    assert _is_visible([10, -49, 300, -42], 612, 792) is False  # hidden header, y1 <= 0
    assert _is_visible([10, 800, 300, 810], 612, 792) is False  # below page
    assert _is_visible([-50, 10, -1, 20], 612, 792) is False  # left of page
    assert _is_visible([10, -5, 300, 20], 612, 792) is True  # partially visible


class _StubBox:
    def __init__(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.x0, self.y0, self.x1, self.y1 = x0, y0, x1, y1


class _StubLine:
    def __init__(self, text: str, box: list[float]) -> None:
        self.text = text
        self.source_bbox_pdf = _StubBox(*box)
        self.bbox = _StubBox(*[v / 612 if i % 2 == 0 else v / 792 for i, v in enumerate(box)])


class _StubDoc:
    def page_size(self, page_index: int) -> tuple[float, float]:
        return (612.0, 792.0)

    def extract_page_lines(self, page_index: int) -> tuple[_StubLine, ...]:
        return (
            _StubLine("Gels 2024, 10, x FOR PEER REVIEW 3 of 37", [20, -49, 400, -42]),
            _StubLine("visible body line", [50, 100, 400, 115]),
            _StubLine("partially off top", [50, -5, 400, 8]),
        )

    def extract_page_vectors_and_images(self, page_index: int) -> tuple[object, tuple]:
        layout = type("L", (), {"figure_frames": (), "table_bands": (), "rects": (), "h_rules": (), "v_rules": ()})()
        return (layout, ())


def test_extract_rejects_hidden_offpage_lines() -> None:
    native = extract_native_page(_StubDoc(), 0)
    texts = [u["text"] for u in native["lines"]]
    assert "visible body line" in texts
    assert "partially off top" in texts
    assert all("FOR PEER REVIEW" not in t for t in texts)
    assert all(u["bbox"][3] > u["bbox"][1] for u in native["lines"])


def test_assign_prefers_containing_block() -> None:
    lines = [_line("line:0000", "hello", [10, 10, 60, 20])]
    boxes = {"big": [0, 0, 100, 100], "small": [5, 5, 70, 25]}
    by, un = assign_lines(lines, boxes)
    assert not un
    assert by["small"] and not by["big"]


def test_assign_unassigned_when_no_overlap() -> None:
    lines = [_line("line:0000", "stray", [500, 500, 560, 520])]
    by, un = assign_lines(lines, {"0": [0, 0, 100, 50]})
    assert by["0"] == [] and len(un) == 1


def test_figure_asset_blocks_sharing_image_merge() -> None:
    rec = {
        "key": "K1",
        "page": 3,
        "stratum": "general_page",
        "block_ids": ["0", "1", "2"],
        "block_labels": {
            "0": {"role": "figure_asset", "status": "h2_adjudicated"},
            "1": {"role": "figure_asset", "status": "h2_adjudicated"},
            "2": {"role": "figure_caption", "status": "h2_adjudicated"},
        },
        "figures_consensus": [
            {"figure_idx": 1, "asset_ids": ["0", "1"], "caption_ids": ["2"], "inner_text_ids": []}
        ],
        "tables_consensus": [],
    }
    boxes = {"0": [100, 100, 250, 200], "1": [250, 100, 400, 200], "2": [100, 210, 400, 240]}
    native = {
        "page_width": 612.0,
        "page_height": 792.0,
        "lines": [_line("line:0000", "Figure 1: stuff", [110, 215, 300, 230])],
        "images": [{"unit_id": "img:obj1", "kind": "image", "text": "", "bbox": [100, 100, 400, 200]}],
        "vectors": [],
    }
    out = project_record(rec, boxes, native)
    assert out["schema_version"] == "4.0-native"
    fig_regions = [r for r in out["regions"] if r["role"] == "figure_asset"]
    assert len(fig_regions) == 1
    assert fig_regions[0]["old_block_ids"] == ["0", "1"]
    assert fig_regions[0]["bbox"] == [100.0, 100.0, 400.0, 200.0]
    assert fig_regions[0]["fallback"] is False
    rid = fig_regions[0]["region_id"]
    assert out["figures_consensus"][0]["asset_ids"] == [rid]
    assert out["mapping_quality"]["blocks_merged_figure"] == 2
    cap = [r for r in out["regions"] if r["role"] == "figure_caption"][0]
    assert cap["text"] == "Figure 1: stuff" and cap["fallback"] is False


def test_fallback_when_no_native_units() -> None:
    rec = {
        "key": "K1",
        "page": 1,
        "stratum": "general_page",
        "block_ids": ["0"],
        "block_labels": {"0": {"role": "body_or_formula", "status": "h2_adjudicated"}},
        "figures_consensus": [],
        "tables_consensus": [],
    }
    native = {"page_width": 612.0, "page_height": 792.0, "lines": [], "images": [], "vectors": []}
    out = project_record(rec, {"0": [10, 10, 100, 40]}, native)
    r = out["regions"][0]
    assert r["fallback"] is True and r["bbox"] == [10.0, 10.0, 100.0, 40.0]
    assert out["mapping_quality"]["blocks_fallback"] == 1
