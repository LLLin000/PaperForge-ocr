"""Phase 5 Track B tests for opt-in PaperForge V2 compatibility exporter & CLI export-v2."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.cli import main as cli_main
from paperforge_ocr.compat import V2_RESULT_HASH_ARTIFACTS, V2ExportResult, export_paperforge_v2
from paperforge_ocr.pdf import PdfiumBackend
from paperforge_ocr.runtime import EngineOptions, parse_document
from paperforge_ocr.storage import DocumentBundle


def _block_pymupdf(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)


def _snapshot_tree_hashes(root: Path) -> dict[str, str]:
    hashes: dict[str, str] = {}
    for fpath in sorted(root.rglob("*")):
        if fpath.is_file():
            rel = fpath.relative_to(root).as_posix()
            hashes[rel] = hashlib.sha256(fpath.read_bytes()).hexdigest()
    return hashes


def test_export_paperforge_v2_layout_and_bundle_immutability(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixtures_dir = get_reference_fixtures_dir()
    if fixtures_dir is None:
        pytest.skip("Reference fixtures repository not present in this environment")
    pdf_path = fixtures_dir / "papers" / "paper_a.pdf"
    if not pdf_path.is_file():
        pytest.skip(f"PDF fixture not found: {pdf_path}")

    _block_pymupdf(monkeypatch)
    backend = PdfiumBackend()
    with backend.open(pdf_path) as handle:
        pw, ph = handle.page_size(0)
        spans = handle.extract_page_spans(0)

    page_w = int(round(pw * 2))
    page_h = int(round(ph * 2))
    snippet = " ".join(s.text for s in spans[:6]).strip() or "Sample Radiology Paper"
    payload = {
        "blocks": [
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b1",
                "raw_label": "doc_title",
                "text": snippet,
                "bbox": [50, 40, page_w - 50, 120],
            },
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b2",
                "raw_label": "abstract",
                "text": "Abstract",
                "bbox": [50, 130, 300, 165],
            },
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b3",
                "raw_label": "text",
                "text": "Diagnostic accuracy of imaging triage was evaluated across sites.",
                "bbox": [50, 175, page_w - 50, 260],
            },
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b4",
                "raw_label": "image",
                "text": "",
                "bbox": [80, 290, 520, 560],
            },
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b5",
                "raw_label": "figure_title",
                "text": "Figure 1. Representative CT scan output.",
                "bbox": [80, 570, 520, 620],
            },
        ]
    }

    bundle_dir = tmp_path / "bundle_v2_src"
    res = parse_document(
        payload,
        bundle_dir,
        doc_id="PAPER_V2",
        pdf_path=pdf_path,
        options=EngineOptions(pdf_backend="pdfium", materialize_assets=True),
    )
    assert res.consistency.passed is True, res.consistency.errors

    # Core bundle fulltext must remain pure GFM (ZERO Obsidian embeds)
    bundle_gfm = (DocumentBundle(bundle_dir).exports_dir / "fulltext.md").read_text(encoding="utf-8")
    assert "![[" not in bundle_gfm

    bundle_snapshot_before = _snapshot_tree_hashes(bundle_dir)

    v2_dir = tmp_path / "v2_projection"
    v2_res = export_paperforge_v2(bundle_dir, v2_dir)
    assert isinstance(v2_res, V2ExportResult)
    assert v2_res.doc_id == "PAPER_V2"
    assert v2_res.bundle_result_hash == res.result_hash
    assert v2_res.figure_count >= 1
    assert v2_res.asset_count >= 1

    # Source DocumentBundle is strictly unmutated
    assert _snapshot_tree_hashes(bundle_dir) == bundle_snapshot_before

    # Verify required PaperForge V2 directory layout
    required_files = [
        "canonical/blocks.raw.jsonl",
        "structure/blocks.structured.jsonl",
        "structure/figure_inventory.json",
        "structure/table_inventory.json",
        "structure/reader_figures.json",
        "render/fulltext.md",
        "render/render-map.json",
        "health/ocr_health.json",
        "health/decision_log.jsonl",
        "index/role-index.json",
        "index/structure-tree.json",
        "index/result-hash.txt",
        "meta.json",
    ]
    for rel in required_files:
        assert (v2_dir / rel).is_file(), f"Missing V2 artifact: {rel}"

    # Verify Obsidian embeds live ONLY inside compat V2 projection
    v2_fulltext = (v2_dir / "render" / "fulltext.md").read_text(encoding="utf-8")
    assert "![[render/figures/" in v2_fulltext

    fig_md_files = list((v2_dir / "render" / "figures").glob("*.md"))
    assert len(fig_md_files) >= 1
    assert "../../assets/figures/" in fig_md_files[0].read_text(encoding="utf-8")
    assert list((v2_dir / "assets" / "figures").glob("*.jpg"))

    # Verify V2 result-hash matches concatenated SHA-256 over V2_RESULT_HASH_ARTIFACTS
    digest = hashlib.sha256()
    for rel in V2_RESULT_HASH_ARTIFACTS:
        digest.update((v2_dir / rel).read_bytes())
    expected_v2_hash = digest.hexdigest()
    assert v2_res.v2_result_hash == expected_v2_hash
    assert (v2_dir / "index" / "result-hash.txt").read_text(encoding="utf-8").strip() == expected_v2_hash

    meta = json.loads((v2_dir / "meta.json").read_text(encoding="utf-8"))
    assert meta["raw_version"] == "2.0.0"
    assert meta["bundle_result_hash"] == res.result_hash
    assert meta["v2_result_hash"] == expected_v2_hash


def test_cli_export_v2_real_fixture(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    fixtures_dir = get_reference_fixtures_dir()
    if fixtures_dir is None:
        pytest.skip("Reference fixtures repository not present in this environment")
    payload_path = fixtures_dir / "ocr_real_papers" / "VAMSAZMG" / "ocr_payload.json"
    if not payload_path.is_file():
        pytest.skip(f"Fixture not found: {payload_path}")

    bundle_dir = tmp_path / "vamsazmg_bundle"
    assert cli_main(["parse", str(payload_path), "--bundle", str(bundle_dir), "--doc-id", "VAMSAZMG", "--json"]) == 0
    capsys.readouterr()

    v2_dir = tmp_path / "vamsazmg_v2"
    assert cli_main(["export-v2", str(bundle_dir), "--output", str(v2_dir), "--json"]) == 0
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["doc_id"] == "VAMSAZMG"
    assert cli_out["v2_result_hash"] == (v2_dir / "index" / "result-hash.txt").read_text(encoding="utf-8").strip()
    assert (v2_dir / "meta.json").is_file()
    assert (v2_dir / "render" / "fulltext.md").is_file()
