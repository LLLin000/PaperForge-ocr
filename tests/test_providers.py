"""Provider Gate tests: PreParsedProvider + PaddleOCRProvider on all 6 real ocr_payload.json fixtures."""

from __future__ import annotations

import json
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr.ir import CoordinateSpace, RawDocument, from_dict, to_dict
from paperforge_ocr.providers import (
    ExecutionMode,
    OCRProvider,
    PaddleOCRProvider,
    PaddleOCRProviderError,
    PreParsedProvider,
    list_providers,
    resolve_provider,
)

REAL_PAYLOAD_KEYS = (
    "37LK5T97",
    "5MAW65YD",
    "8CCATQE3",
    "DWQQK2YB",
    "PJBMGVTF",
    "VAMSAZMG",
)


def test_provider_registry_and_capabilities(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PADDLEOCR_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("PADDLEOCR_API_TOKEN", raising=False)
    registered = set(list_providers())
    assert {"paddleocr", "preparsed"} <= registered

    pad = resolve_provider("paddle")
    pre = resolve_provider("raw")
    assert isinstance(pad, OCRProvider)
    assert isinstance(pre, OCRProvider)
    assert pad.capabilities.execution_mode is ExecutionMode.ASYNC_REMOTE
    assert pre.capabilities.execution_mode is ExecutionMode.PREPARSED_IMPORT

    with pytest.raises(ValueError, match="Unknown OCR provider"):
        resolve_provider("unknown_provider")

    with pytest.raises(PaddleOCRProviderError, match="API token"):
        pad.parse_document("dummy.pdf")


@pytest.mark.parametrize("paper_key", REAL_PAYLOAD_KEYS)
def test_preparsed_and_paddleocr_normalize_real_payload_fixtures(paper_key: str) -> None:
    fixtures = get_reference_fixtures_dir()
    if fixtures is None:
        pytest.skip("reference fixtures directory not available")
    payload_path = fixtures / "ocr_real_papers" / paper_key / "ocr_payload.json"
    if not payload_path.is_file():
        pytest.skip(f"ocr_payload.json for {paper_key} not available")

    pre = PreParsedProvider()
    pad = PaddleOCRProvider()

    doc_pre_1 = pre.parse_document(payload_path, doc_id=paper_key)
    doc_pre_2 = pre.parse_document(payload_path, doc_id=paper_key)
    doc_pad = pad.parse_document(payload_path, doc_id=paper_key)

    for doc in (doc_pre_1, doc_pad):
        assert isinstance(doc, RawDocument)
        assert doc.doc_id == paper_key
        assert doc.schema_version == "2.0.0"
        assert len(doc.raw_hash) == 64
        assert len(doc.pages) >= 1
        assert len(doc.all_blocks) >= 1
        for blk in doc.all_blocks:
            assert blk.bbox.space is CoordinateSpace.PAGE_NORMALIZED
            assert 0.0 <= blk.bbox.x0 <= blk.bbox.x1 <= 1.0
            assert 0.0 <= blk.bbox.y0 <= blk.bbox.y1 <= 1.0

    # Deterministic raw_hash across repeated imports and between PreParsed vs PaddleOCR
    assert doc_pre_1.raw_hash == doc_pre_2.raw_hash == doc_pad.raw_hash

    # Immutability check on emitted RawDocument
    with pytest.raises(FrozenInstanceError):
        doc_pre_1.raw_hash = "tampered"  # type: ignore[misc]

    # JSON roundtrip preserves RawDocument and raw_hash
    rebuilt = from_dict(RawDocument, json.loads(json.dumps(to_dict(doc_pre_1))))
    assert rebuilt == doc_pre_1


def test_preparsed_imports_raw_jsonl_and_raw_document_json(tmp_path: Path) -> None:
    rows = [
        {
            "block_id": "p1_b0",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "doc_title",
            "raw_order": 0,
            "bbox": [100.0, 140.0, 900.0, 280.0],
            "text": "Sample Paper Title",
        },
        {
            "block_id": "p1_b1",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "raw_order": 1,
            "bbox": [100.0, 350.0, 900.0, 700.0],
            "text": "Body text.",
        },
    ]
    jsonl_path = tmp_path / "blocks.raw.jsonl"
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    pre = PreParsedProvider()
    doc_from_jsonl = pre.parse_document(jsonl_path, doc_id="sample-doc")
    assert doc_from_jsonl.doc_id == "sample-doc"
    assert len(doc_from_jsonl.pages) == 1
    assert len(doc_from_jsonl.all_blocks) == 2
    assert doc_from_jsonl.all_blocks[0].bbox.x0 == pytest.approx(0.1)

    raw_json_path = tmp_path / "raw_doc.json"
    raw_json_path.write_text(json.dumps(to_dict(doc_from_jsonl)), encoding="utf-8")
    doc_from_json = pre.parse_document(raw_json_path)
    assert doc_from_json == doc_from_jsonl


def test_provider_statuses_share_one_schema_and_never_expose_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from paperforge_ocr.providers import provider_status, provider_statuses

    monkeypatch.setenv("PADDLEOCR_ACCESS_TOKEN", "paddle-secret")
    monkeypatch.setenv("MINERU_ACCESS_KEY", "ak-secret")
    monkeypatch.setenv("MINERU_SECRET_KEY", "sk-secret")
    snapshots = {item["name"]: item for item in provider_statuses()}
    assert {"paddleocr", "mineru", "mineru-api", "preparsed"} <= set(snapshots)
    required = {
        "name",
        "aliases",
        "provider_name",
        "provider_version",
        "execution_mode",
        "coordinate_space",
        "supports_tables",
        "supports_formulas",
        "supports_reading_order",
        "max_batch_pages",
        "state",
        "ready",
        "reason",
        "credential_env",
        "help_url",
    }
    for item in snapshots.values():
        assert required <= set(item)
        assert item["state"] in {"ready", "auth_required", "dependency_missing"}
        assert item["ready"] is (item["state"] == "ready")
        payload = json.dumps(item)
        assert "paddle-secret" not in payload
        assert "ak-secret" not in payload
        assert "sk-secret" not in payload
    assert snapshots["paddleocr"]["ready"] is True
    assert snapshots["mineru-api"]["ready"] is True
    assert provider_status("paddle")["name"] == "paddleocr"
    assert provider_status("mineru-cloud")["name"] == "mineru-api"

    monkeypatch.delenv("PADDLEOCR_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("PADDLEOCR_API_TOKEN", raising=False)
    monkeypatch.delenv("MINERU_API_KEY", raising=False)
    monkeypatch.delenv("MINERU_TOKEN", raising=False)
    monkeypatch.delenv("MINERU_ACCESS_KEY", raising=False)
    monkeypatch.delenv("MINERU_SECRET_KEY", raising=False)
    monkeypatch.delenv("OPENXLAB_AK", raising=False)
    monkeypatch.delenv("OPENXLAB_SK", raising=False)
    assert provider_status("paddleocr")["state"] == "auth_required"
    assert provider_status("mineru-api")["state"] == "auth_required"
    assert provider_status("preparsed")["ready"] is True


def test_normalize_paddleocr_payload_rejects_malformed_pruned_result() -> None:
    from paperforge_ocr.providers.paddleocr import normalize_paddleocr_payload

    with pytest.raises(ValueError, match="Malformed PaddleOCR page 1"):
        normalize_paddleocr_payload(
            {"result": {"layoutParsingResults": [{"prunedResult": "CORRUPT_POSTPROCESS"}]}},
            doc_id="corrupt",
        )
