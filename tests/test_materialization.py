"""Phase 3 Materialization Gate tests: PdfiumBackend cropping, inner_text bbox expansion, journal recovery."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.materialization import (
    PageRenderContext,
    _build_object_tasks,
    _recover_materialization_journal,
    extract_and_write_objects,
    render_table_object_markdown,
)
from paperforge_ocr.pdf import PdfiumBackend


def _get_paper_a_pdf() -> Path:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    pdf_path = fixtures / "papers" / "paper_a.pdf"
    if not pdf_path.is_file():
        pytest.skip("paper_a.pdf not available")
    return pdf_path


def test_page_render_context_byte_bounded_lru_and_no_fitz(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    pdf_path = _get_paper_a_pdf()
    # Small max_bytes so caching 2+ pages evicts oldest cleanly
    with PdfiumBackend().open(pdf_path) as doc:
        ctx = PageRenderContext(doc, max_entries=4, max_bytes=300_000, pdf_path=pdf_path)
        try:
            im1 = ctx.get_page_image(1, 200, 260)  # ~156 KB
            assert im1 is not None and im1.size == (200, 260)
            assert ctx.cache_bytes <= 300_000
            im2 = ctx.get_page_image(2, 200, 260)  # triggers eviction of page 1
            assert im2 is not None and im2.size == (200, 260)
            assert ctx.cache_bytes <= 300_000
        finally:
            ctx.close()


def test_build_object_tasks_expands_crop_bbox_for_inner_text_and_materializes(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    pdf_path = _get_paper_a_pdf()
    structured = [
        {
            "block_id": "yaxis",
            "page": 1,
            "role": "figure_inner_text",
            "_object_owner_id": "figure_001",
            "_object_owner_family": "figure",
            "_object_owner_role": "inner_text",
            "bbox": [60.0, 180.0, 110.0, 320.0],
        }
    ]
    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "figure_001",
                "figure_number": 1,
                "page": 1,
                "text": "Figure 1. Expanded crop figure.",
                "cluster_bbox": [120.0, 150.0, 500.0, 400.0],
                "matched_assets": [{"block_id": "img1", "page": 1, "bbox": [120.0, 150.0, 500.0, 400.0]}],
            }
        ],
        "unmatched_assets": [],
    }
    tbl_inv = {
        "tables": [
            {
                "table_id": "table_001",
                "table_number": 1,
                "page": 2,
                "has_asset": False,
                "caption_text": "Table 1. Extracted fallback table.",
                "assistive_text": "<table><tr><th>A</th><th>B</th></tr><tr><td>1</td><td>2</td></tr></table>",
            }
        ],
        "unmatched_assets": [],
    }

    tasks, collisions = _build_object_tasks(
        fig_inv,
        tbl_inv,
        page_dimensions_by_page={1: (612, 792), 2: (612, 792)},
        structured_blocks=structured,
    )
    assert not collisions
    fig_task = next(data for ttype, data in tasks if ttype == "figure")
    # Crop bbox expanded leftward from 120.0 to 60.0 to include owned inner_text
    assert fig_task["crop_bbox"] == [60.0, 150.0, 500.0, 400.0]

    paper_root = tmp_path / "paper_out"
    asset_root = paper_root / "assets"
    render_root = paper_root / "render"
    extract_and_write_objects(
        pdf_path,
        fig_inv,
        tbl_inv,
        asset_root,
        render_root,
        page_dimensions_by_page={1: (612, 792), 2: (612, 792)},
        structured_blocks=structured,
        use_disk_page_cache=False,
    )

    fig_jpg = asset_root / "figures" / "figure_001.jpg"
    fig_md = render_root / "figures" / "figure_001.md"
    tbl_md = render_root / "tables" / "table_001.md"
    prov_json = render_root / "materialization.provenance.json"

    assert fig_jpg.is_file() and fig_jpg.stat().st_size > 0
    with Image.open(fig_jpg) as cropped_img:
        assert cropped_img.width > 0 and cropped_img.height > 0

    fig_md_text = fig_md.read_text(encoding="utf-8")
    assert "![](assets/figures/figure_001.jpg)" in fig_md_text
    assert "[[" not in fig_md_text
    assert "../../" not in fig_md_text

    tbl_md_text = tbl_md.read_text(encoding="utf-8")
    assert "A | B" in tbl_md_text
    assert "1 | 2" in tbl_md_text

    prov = json.loads(prov_json.read_text(encoding="utf-8"))
    assert prov["summary"]["objects"] == 2


def test_transactional_journal_crash_recovery_and_table_markdown(tmp_path: Path) -> None:
    paper_root = tmp_path / "paper_crash"
    target_dir = paper_root / "assets" / "figures"
    backup_dir = paper_root / ".materialization-backup-abc" / "0"
    stage_dir = paper_root / ".materialization-stage-xyz"
    target_dir.mkdir(parents=True)
    backup_dir.mkdir(parents=True)
    stage_dir.mkdir(parents=True)

    (target_dir / "corrupt_partial.jpg").write_bytes(b"partial")
    (backup_dir / "good_prev.jpg").write_bytes(b"good-previous-bytes")
    journal_path = paper_root / ".materialization-journal.json"
    journal_path.write_text(
        json.dumps(
            {
                "status": "committing",
                "stage_root": str(stage_dir),
                "backup_root": str(paper_root / ".materialization-backup-abc"),
                "targets": [{"target": str(target_dir), "backup": str(backup_dir)}],
            }
        ),
        encoding="utf-8",
    )

    _recover_materialization_journal(paper_root)
    assert not journal_path.exists()
    assert not stage_dir.exists()
    assert (target_dir / "good_prev.jpg").read_bytes() == b"good-previous-bytes"
    assert not (target_dir / "corrupt_partial.jpg").exists()

    md = render_table_object_markdown(
        {
            "table_id": "table_003",
            "formal_table_number": 3,
            "was_cropped": False,
            "caption": "Summary",
            "assistive_text": "<table><tr><th>K</th><th>V</th></tr><tr><td>x</td><td>1</td></tr></table>",
        }
    )
    assert "# Table 3" in md
    assert "K | V" in md
    assert "x | 1" in md
    assert "[[" not in md
