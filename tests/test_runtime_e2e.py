"""Phase 4 E2E runtime, immutability (A2), single-pipeline parity (A3), and CLI tests."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.cli import main as cli_main
from paperforge_ocr.pdf import PdfiumBackend
from paperforge_ocr.runtime import BundleResult, EngineOptions, derive_document, parse_document
from paperforge_ocr.runtime.errors import BundleCorruptionError
from paperforge_ocr.storage import DocumentBundle


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _block_pymupdf(monkeypatch: pytest.MonkeyPatch) -> None:
    """Guarantee Pdfium-only execution by blocking PyMuPDF/fitz imports."""
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)


def _parity_snapshot(bundle_dir: Path) -> dict[str, bytes]:
    bundle = DocumentBundle(bundle_dir)
    return {
        "fulltext.md": (bundle.exports_dir / "fulltext.md").read_bytes(),
        "figure_inventory.json": (bundle.derived_dir / "figure_inventory.json").read_bytes(),
        "table_inventory.json": (bundle.derived_dir / "table_inventory.json").read_bytes(),
        "role-index.json": (bundle.exports_dir / "role-index.json").read_bytes(),
    }


def test_parse_and_two_rebuild_byte_parity_real_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fixtures_dir = get_reference_fixtures_dir()
    if fixtures_dir is None:
        pytest.skip("Reference fixtures repository not present in this environment")
    payload_path = fixtures_dir / "ocr_real_papers" / "VAMSAZMG" / "ocr_payload.json"
    if not payload_path.is_file():
        pytest.skip(f"Fixture not found: {payload_path}")

    _block_pymupdf(monkeypatch)
    bundle_dir = tmp_path / "VAMSAZMG"
    opts = EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium")

    res_parse = parse_document(payload_path, bundle_dir, doc_id="VAMSAZMG", options=opts)
    assert isinstance(res_parse, BundleResult)
    assert res_parse.consistency.passed is True, res_parse.consistency.errors

    raw_doc_path = DocumentBundle(bundle_dir).raw_document_path
    raw_bytes_0 = raw_doc_path.read_bytes()
    raw_sha_0 = _sha256_bytes(raw_bytes_0)
    snap_parse = _parity_snapshot(bundle_dir)

    # Zero Obsidian callout/wikilink leakage
    fulltext_str = snap_parse["fulltext.md"].decode("utf-8")
    for token in ("![[", "[!NOTE]", "[!info]"):
        assert token not in fulltext_str

    # Run derive_document twice from raw/ alone -> byte-identical artifacts & unchanged raw/
    res_rebuild_1 = derive_document(bundle_dir, options=opts)
    assert res_rebuild_1.consistency.passed is True, res_rebuild_1.consistency.errors
    assert raw_doc_path.read_bytes() == raw_bytes_0
    assert _sha256_bytes(raw_doc_path.read_bytes()) == raw_sha_0
    snap_rebuild_1 = _parity_snapshot(bundle_dir)

    res_rebuild_2 = derive_document(bundle_dir, options=opts)
    assert res_rebuild_2.consistency.passed is True, res_rebuild_2.consistency.errors
    assert raw_doc_path.read_bytes() == raw_bytes_0
    assert _sha256_bytes(raw_doc_path.read_bytes()) == raw_sha_0
    snap_rebuild_2 = _parity_snapshot(bundle_dir)

    assert res_parse.result_hash == res_rebuild_1.result_hash == res_rebuild_2.result_hash
    for name in snap_parse:
        assert snap_parse[name] == snap_rebuild_1[name], f"Parity diff between parse and rebuild_1 on {name}"
        assert snap_rebuild_1[name] == snap_rebuild_2[name], f"Parity diff between rebuild_1 and rebuild_2 on {name}"

    inspected = DocumentBundle(bundle_dir).inspect()
    assert inspected["raw_exists"] is True
    assert inspected["hash_valid"] is True
    assert inspected["result_hash"] == res_parse.result_hash


def test_pdf_backed_parse_and_rebuild_with_pdfium(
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
        pdf_pages = handle.page_count
        pw, ph = handle.page_size(0)
        spans = handle.extract_page_spans(0)

    assert len(spans) > 0
    # Build a PreParsedProvider payload anchored to real paper_a.pdf dimensions & spans
    snippet = " ".join(s.text for s in spans[:6]).strip() or "Sample text"
    page_w = int(round(pw * 2))
    page_h = int(round(ph * 2))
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
                "text": "We evaluate diagnostic accuracy on thoracic CT scans across institutions.",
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
                "text": "Figure 1. Sample radiographic finding from paper_a.",
                "bbox": [80, 570, 520, 620],
            },
        ]
    }

    bundle_dir = tmp_path / "paper_a_bundle"
    opts = EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium", materialize_assets=True)
    res1 = parse_document(payload, bundle_dir, doc_id="paper_a", pdf_path=pdf_path, options=opts)
    assert res1.consistency.passed is True, res1.consistency.errors

    # Verify PDF-backed asset crop was materialized and L2 evidence JSON persisted
    ev_path = DocumentBundle(bundle_dir).evidence_dir / "document_evidence.json"
    assert ev_path.is_file()
    ev_data = json.loads(ev_path.read_text(encoding="utf-8"))
    assert ev_data["doc_id"] == "paper_a"
    assert len(ev_data["pages"]) == pdf_pages
    assert "toc_entries" in ev_data["native_hints"]
    fig_assets = list((DocumentBundle(bundle_dir).assets_dir / "figures").glob("*.jpg"))
    assert len(fig_assets) >= 1 and fig_assets[0].stat().st_size > 0

    raw_bytes = DocumentBundle(bundle_dir).raw_document_path.read_bytes()
    res2 = derive_document(bundle_dir, pdf_path=pdf_path, options=opts)
    assert DocumentBundle(bundle_dir).raw_document_path.read_bytes() == raw_bytes
    assert res1.result_hash == res2.result_hash


def test_raw_immutability_rejects_mismatched_hash(tmp_path: Path) -> None:
    fixtures_dir = get_reference_fixtures_dir()
    if fixtures_dir is None:
        pytest.skip("Reference fixtures repository not present in this environment")
    payload_path = fixtures_dir / "ocr_real_papers" / "VAMSAZMG" / "ocr_payload.json"
    if not payload_path.is_file():
        pytest.skip(f"Fixture not found: {payload_path}")

    bundle_dir = tmp_path / "immutable_bundle"
    parse_document(payload_path, bundle_dir, doc_id="VAMSAZMG")

    # Attempting to overwrite raw/ with a different source payload MUST fail
    with pytest.raises(BundleCorruptionError):
        parse_document(
            {
                "blocks": [
                    {
                        "page": 1,
                        "page_width": 1000,
                        "page_height": 1400,
                        "block_id": "x1",
                        "raw_label": "text",
                        "text": "Tampered",
                        "bbox": [0, 0, 100, 100],
                    }
                ]
            },
            bundle_dir,
            doc_id="VAMSAZMG",
        )


def test_cli_end_to_end(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    # 1. doctor --json
    assert cli_main(["doctor", "--json"]) == 0
    doc_out: dict[str, Any] = json.loads(capsys.readouterr().out)
    assert doc_out["status"] == "ok"
    assert doc_out["models"]["ok"] is True

    # 2. providers --json
    assert cli_main(["providers", "--json"]) == 0
    prov_out: dict[str, Any] = json.loads(capsys.readouterr().out)
    names = {p["name"] for p in prov_out["providers"]}
    assert {"preparsed", "paddleocr"}.issubset(names)

    # 3. schema --out
    schema_out = tmp_path / "ir_schemas.json"
    assert cli_main(["schema", "--out", str(schema_out)]) == 0
    capsys.readouterr()
    schemas = json.loads(schema_out.read_text(encoding="utf-8"))
    for layer in ("RawDocument", "DocumentEvidence", "ResolvedDocument", "MarkdownExport"):
        assert layer in schemas

    fixtures_dir = get_reference_fixtures_dir()
    if fixtures_dir is None:
        return
    payload_path = fixtures_dir / "ocr_real_papers" / "VAMSAZMG" / "ocr_payload.json"
    if not payload_path.is_file():
        return

    cli_bundle = tmp_path / "cli_bundle"
    # 4. parse --json
    assert cli_main(["parse", str(payload_path), "--bundle", str(cli_bundle), "--json"]) == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["consistency_passed"] is True

    # 5. rebuild --json
    assert cli_main(["rebuild", str(cli_bundle), "--json"]) == 0
    rebuilt = json.loads(capsys.readouterr().out)
    assert rebuilt["result_hash"] == parsed["result_hash"]

    # 6. inspect --json
    assert cli_main(["inspect", str(cli_bundle), "--json"]) == 0
    inspected = json.loads(capsys.readouterr().out)
    assert inspected["raw_exists"] is True
    assert inspected["hash_valid"] is True
    assert inspected["result_hash"] == parsed["result_hash"]
