"""Phase 5 Track A tests for MinerUProvider (content_list.json + middle.json + E2E pipeline)."""

from __future__ import annotations

import json
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.ir.layers import RawDocument
from paperforge_ocr.providers import list_providers, resolve_provider
from paperforge_ocr.providers.mineru import MinerUProvider, map_mineru_label
from paperforge_ocr.runtime import EngineOptions, derive_document, parse_document


def _sample_content_list() -> list[dict[str, Any]]:
    return [
        {
            "type": "title",
            "text": "Multicenter Validation of Automated Chest CT Triage",
            "text_level": 1,
            "bbox": [80, 60, 920, 120],
            "page_idx": 0,
        },
        {
            "type": "text",
            "text": "Abstract",
            "bbox": [80, 140, 240, 175],
            "page_idx": 0,
        },
        {
            "type": "text",
            "text": "We retrospectively evaluated 1,240 consecutive thoracic CT examinations across three hospitals.",
            "bbox": [80, 185, 920, 270],
            "page_idx": 0,
        },
        {
            "type": "title",
            "text": "1. Introduction",
            "text_level": 2,
            "bbox": [80, 290, 420, 325],
            "page_idx": 0,
        },
        {
            "type": "text",
            "text": "Early detection of pulmonary embolism reduces mortality when triage delays are minimized.",
            "bbox": [80, 335, 920, 420],
            "page_idx": 0,
        },
        {
            "type": "image",
            "img_path": "images/fig1.jpg",
            "img_caption": ["Figure 1. Consolidated study cohort flow diagram."],
            "img_footnote": ["Adapted from STARD reporting standards."],
            "bbox": [120, 440, 880, 680],
            "page_idx": 0,
        },
        {
            "type": "table",
            "table_caption": ["Table 1. Patient baseline characteristics across cohorts."],
            "table_body": "<table><tr><th>Cohort</th><th>N</th></tr><tr><td>Internal</td><td>840</td></tr></table>",
            "table_footnote": ["Data are counts."],
            "bbox": [100, 100, 900, 340],
            "page_idx": 1,
        },
        {
            "type": "equation",
            "text": "F_1 = 2 * TP / (2 * TP + FP + FN)",
            "bbox": [200, 380, 800, 430],
            "page_idx": 1,
        },
        {
            "type": "header",
            "text": "Journal of Thoracic Imaging 2025",
            "bbox": [80, 20, 500, 45],
            "page_idx": 1,
        },
        {
            "type": "page_number",
            "text": "2",
            "bbox": [880, 950, 920, 975],
            "page_idx": 1,
        },
        {
            "type": "title",
            "text": "References",
            "text_level": 2,
            "bbox": [80, 500, 300, 535],
            "page_idx": 1,
        },
        {
            "type": "ref_text",
            "text": "1. Smith A et al. Radiology AI. 2024;6(2):e230112.",
            "bbox": [80, 550, 920, 595],
            "page_idx": 1,
        },
    ]


def _sample_middle_json() -> dict[str, Any]:
    return {
        "pdf_info": [
            {
                "page_idx": 0,
                "page_size": [612.0, 792.0],
                "para_blocks": [
                    {
                        "type": "title",
                        "text_level": 0,
                        "bbox": [60, 50, 550, 95],
                        "lines": [{"spans": [{"type": "text", "content": "Automated Pulmonary Nodule Scoring"}]}],
                    },
                    {
                        "type": "text",
                        "bbox": [60, 115, 550, 190],
                        "lines": [{"spans": [{"type": "text", "content": "Sensitivity reached 0.94 on external validation."}]}],
                    },
                    {
                        "type": "image",
                        "bbox": [80, 220, 520, 450],
                        "blocks": [
                            {"type": "image_body", "bbox": [90, 225, 510, 405], "lines": []},
                            {
                                "type": "image_caption",
                                "bbox": [90, 410, 510, 445],
                                "lines": [{"spans": [{"type": "text", "content": "Figure 1. ROC curves."}]}],
                            },
                        ],
                    },
                    {
                        "type": "table",
                        "bbox": [80, 480, 520, 680],
                        "blocks": [
                            {
                                "type": "table_caption",
                                "bbox": [85, 482, 515, 510],
                                "lines": [{"spans": [{"type": "text", "content": "Table 1. Summary metrics."}]}],
                            },
                            {
                                "type": "table_body",
                                "bbox": [85, 515, 515, 670],
                                "lines": [{"spans": [{"type": "table", "html": "<table><tr><td>AUC</td><td>0.94</td></tr></table>"}]}],
                            },
                        ],
                    },
                ],
                "discarded_blocks": [
                    {
                        "type": "footer",
                        "bbox": [60, 740, 550, 770],
                        "lines": [{"spans": [{"type": "text", "content": "Copyright 2025"}]}],
                    }
                ],
            }
        ]
    }


def test_mineru_cancelled_before_local_execution(tmp_path: Path) -> None:
    from paperforge_ocr.providers.base import ProviderCancelled

    event = threading.Event()
    event.set()
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"pdf")
    with pytest.raises(ProviderCancelled):
        MinerUProvider().parse_document(pdf, cancel_event=event)


def test_mineru_provider_registered_and_label_mapping() -> None:
    providers = set(list_providers())
    assert "mineru" in providers
    assert isinstance(resolve_provider("mineru"), MinerUProvider)
    assert isinstance(resolve_provider("magic-pdf"), MinerUProvider)

    assert map_mineru_label("title", text_level=1, page=1, order_on_page=0) == "doc_title"
    assert map_mineru_label("title", text_level=2, page=1, order_on_page=2) == "paragraph_title"
    assert map_mineru_label("image_caption") == "figure_title"
    assert map_mineru_label("table_caption") == "table_title"
    assert map_mineru_label("ref_text") == "reference_content"
    assert map_mineru_label("equation") == "display_formula"


def test_mineru_normalizes_content_list_and_middle_json_deterministically(tmp_path: Path) -> None:
    prov = MinerUProvider()
    cl_path = tmp_path / "sample_content_list.json"
    cl_path.write_text(json.dumps(_sample_content_list()), encoding="utf-8")

    raw_from_file = prov.parse_document(cl_path, doc_id="mineru_cl_doc")
    raw_from_mem = prov.parse_document(_sample_content_list(), doc_id="mineru_cl_doc")

    assert isinstance(raw_from_file, RawDocument)
    assert raw_from_file.provider_name == "mineru"
    assert len(raw_from_file.pages) == 2
    assert raw_from_file.raw_hash == raw_from_mem.raw_hash
    labels = {b.raw_label for b in raw_from_file.all_blocks}
    assert {"doc_title", "paragraph_title", "image", "figure_title", "table", "table_title", "display_formula", "reference_content"}.issubset(labels)

    mid_doc = prov.parse_document(_sample_middle_json(), doc_id="mineru_mid_doc")
    assert isinstance(mid_doc, RawDocument)
    assert len(mid_doc.pages) == 1
    assert (mid_doc.pages[0].width, mid_doc.pages[0].height) == (612.0, 792.0)
    mid_labels = [b.raw_label for b in mid_doc.all_blocks]
    assert "doc_title" in mid_labels
    assert "figure_title" in mid_labels
    assert "table_title" in mid_labels
    assert "footer" in mid_labels


def test_mineru_sdk_official_signature_and_typed_result(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    from dataclasses import dataclass

    payload = {
        "schema": "docvortex.middle",
        "pages": [{"page_idx": 0, "blocks": [{"type": "text", "text": "typed", "bbox": [1, 2, 4, 6]}]}],
    }

    @dataclass
    class Middle:
        value: dict[str, Any]

        def to_dict(self) -> dict[str, Any]:
            return self.value

    class ParseResult:
        middle_json = Middle(payload)

    calls: list[tuple[str, dict[str, object]]] = []

    def parse(path: str, *, tier: str, ocr_mode: str, page_range: str | None) -> ParseResult:
        calls.append((path, {"tier": tier, "ocr_mode": ocr_mode, "page_range": page_range}))
        return ParseResult()

    parser = types.ModuleType("mineru.parser")
    parser.parse = parse
    monkeypatch.setitem(sys.modules, "mineru", types.ModuleType("mineru"))
    monkeypatch.setitem(sys.modules, "mineru.parser", parser)
    pdf = tmp_path / "sdk.pdf"
    pdf.write_bytes(b"%PDF")
    doc = MinerUProvider(tier="vlm").parse_document(pdf, ocr_mode="auto", page_range="1-2")
    assert doc.pages[0].blocks[0].text == "typed"
    assert calls[0][1] == {"tier": "vlm", "ocr_mode": "auto", "page_range": "1-2"}


def test_mineru_python_sdk_and_cli_zip_paths(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import types
    import zipfile

    payload = {
        "schema": "docvortex.middle",
        "pages": [{"page_idx": 0, "blocks": [{"type": "text", "text": "sdk", "bbox": [1, 2, 4, 6]}]}],
    }
    mineru = types.ModuleType("mineru")
    parser = types.ModuleType("mineru.parser")
    parser.parse = lambda *args, **kwargs: {"middle_json": payload}
    render_module = types.ModuleType("mineru.render")
    render_module.RenderFormat = types.SimpleNamespace(CONTENT_LIST="content_list")
    render_module.render = lambda *args: None
    monkeypatch.setitem(sys.modules, "mineru", mineru)
    monkeypatch.setitem(sys.modules, "mineru.parser", parser)
    monkeypatch.setitem(sys.modules, "mineru.render", render_module)

    pdf = tmp_path / "sdk.pdf"
    pdf.write_bytes(b"%PDF")
    provider = MinerUProvider()
    assert provider.parse_document(pdf).pages[0].blocks[0].text == "sdk"

    monkeypatch.setattr("paperforge_ocr.providers.mineru.shutil.which", lambda _: "mineru")
    def fake_run(command: list[str], **kwargs: Any) -> Any:
        if command[-1] == "--version":
            return types.SimpleNamespace(stdout="MinerU 2.0", stderr="", returncode=0)
        return types.SimpleNamespace(stdout="", stderr="", returncode=0)
    monkeypatch.setattr("paperforge_ocr.providers.mineru.subprocess.run", fake_run)

    class FakeProcess:
        returncode = 0
        stderr = ""

        def communicate(self, **_kwargs: Any) -> tuple[str, str]:
            return "", ""

    def fake_popen(command: list[str], **_kwargs: Any) -> FakeProcess:
        out_dir = Path(command[command.index("-o") + 1])
        with zipfile.ZipFile(out_dir / "result.zip", "w") as archive:
            archive.writestr("middle.json", json.dumps(_sample_middle_json()))
        return FakeProcess()

    monkeypatch.setattr("paperforge_ocr.providers.mineru.subprocess.Popen", fake_popen)
    provider = MinerUProvider(use_python_sdk=False)
    assert provider.parse_document(pdf).pages[0].blocks


def test_mineru_full_pipeline_e2e_with_pymupdf_blocked(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(sys.modules, "fitz", None)
    monkeypatch.setitem(sys.modules, "pymupdf", None)

    cl_path = tmp_path / "paper_content_list.json"
    cl_path.write_text(json.dumps(_sample_content_list()), encoding="utf-8")

    bundle_dir = tmp_path / "mineru_bundle"
    opts = EngineOptions(arbiter_mode="hybrid", pdf_backend="pdfium")
    res1 = parse_document(cl_path, bundle_dir, doc_id="mineru_e2e", provider="mineru", options=opts)
    assert res1.consistency.passed is True, res1.consistency.errors

    fulltext = (bundle_dir / "exports" / "fulltext.md").read_text(encoding="utf-8")
    assert "Multicenter Validation of Automated Chest CT Triage" in fulltext
    assert "Figure 1." in fulltext
    assert "Table 1." in fulltext
    assert "![[" not in fulltext

    fig_inv = json.loads((bundle_dir / "derived" / "figure_inventory.json").read_text(encoding="utf-8"))
    tbl_inv = json.loads((bundle_dir / "derived" / "table_inventory.json").read_text(encoding="utf-8"))
    assert len(fig_inv.get("matched_figures") or []) >= 1
    assert len(tbl_inv.get("tables") or []) >= 1

    res2 = derive_document(bundle_dir, options=opts)
    assert res2.result_hash == res1.result_hash


def test_local_mineru_nonzero_exit_reports_stderr_without_type_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import io

    from paperforge_ocr.providers.mineru import MinerUProviderError

    pdf = tmp_path / "fail.pdf"
    pdf.write_bytes(b"%PDF")
    monkeypatch.setattr("paperforge_ocr.providers.mineru.shutil.which", lambda _: "mineru")

    class FailingProcess:
        returncode = 2
        stderr = io.StringIO("not-subscriptable-stream")

        def communicate(self, **_kwargs: Any) -> tuple[str, str]:
            return "", "boom: missing model weights"

    monkeypatch.setattr("paperforge_ocr.providers.mineru.subprocess.Popen", lambda *_a, **_kw: FailingProcess())
    provider = MinerUProvider(use_python_sdk=False)
    with pytest.raises(MinerUProviderError, match=r"Local MinerU failed \(2\): boom: missing model weights"):
        provider.parse_document(pdf)


def test_local_mineru_env_scrubs_credentials(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PADDLEOCR_ACCESS_TOKEN", "paddle-secret")
    monkeypatch.setenv("PAPERFORGE_TRANS_API_KEY", "trans-secret")
    monkeypatch.setenv("MINERU_API_KEY", "mineru-secret")
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    monkeypatch.setenv("CUSTOM_TOKEN", "custom-secret")
    monkeypatch.setenv("OPENXLAB_AK", "ak-secret")
    monkeypatch.setenv("CUSTOM_SK", "sk-secret")
    monkeypatch.setenv("PATH", "keep-path")
    env = MinerUProvider._local_mineru_env()
    assert env["PATH"] == "keep-path"
    for leaked in (
        "PADDLEOCR_ACCESS_TOKEN",
        "PAPERFORGE_TRANS_API_KEY",
        "MINERU_API_KEY",
        "OPENAI_API_KEY",
        "CUSTOM_TOKEN",
        "OPENXLAB_AK",
        "CUSTOM_SK",
    ):
        assert leaked not in env
