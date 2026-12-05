"""Tests for host-agnostic downstream bundle projection (`project_bundle` & `paperforge-ocr export`)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import pytest

from fixture_paths import get_reference_fixtures_dir
from paperforge_ocr import ProjectionResult, project_bundle
from paperforge_ocr.cli import main as cli_main
from paperforge_ocr.pdf import PdfiumBackend
from paperforge_ocr.runtime import BundleCorruptionError, EngineOptions, parse_document
from paperforge_ocr.storage import DocumentBundle

_FORBIDDEN_HOST_KEYS = frozenset(
    {
        "zotero_key",
        "paperforge_v2",
        "ocr_pipeline_version",
        "raw_version",
        "v2_result_hash",
    }
)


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


def _build_synthetic_bundle(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    *,
    name: str = "bundle_src",
    doc_id: str = "PROJ_TEST",
) -> tuple[Path, str]:
    _block_pymupdf(monkeypatch)
    fixtures_dir = get_reference_fixtures_dir()
    pdf_path = (fixtures_dir / "papers" / "paper_a.pdf") if fixtures_dir else None

    if pdf_path is not None and pdf_path.is_file():
        backend = PdfiumBackend()
        with backend.open(pdf_path) as handle:
            pw, ph = handle.page_size(0)
            spans = handle.extract_page_spans(0)
        page_w = int(round(pw * 2))
        page_h = int(round(ph * 2))
        snippet = " ".join(s.text for s in spans[:6]).strip() or "Sample Radiology Paper"
        materialize = True
    else:
        from PIL import Image

        synth_pdf = tmp_path / f"{name}_synth.pdf"
        Image.new("RGB", (600, 800), "white").save(synth_pdf, "PDF")
        pdf_path = synth_pdf
        page_w, page_h = 1200, 1600
        snippet = "Diagnostic Accuracy of Automated Imaging Triage"
        materialize = True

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
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b6",
                "raw_label": "table_title",
                "text": "Table 1. Summary performance metrics.",
                "bbox": [560, 290, page_w - 50, 340],
            },
            {
                "page": 1,
                "page_width": page_w,
                "page_height": page_h,
                "block_id": "b7",
                "raw_label": "table",
                "text": "<table><tr><th>Metric</th><th>Value</th></tr><tr><td>AUC</td><td>0.94</td></tr></table>",
                "bbox": [560, 350, page_w - 50, 560],
            },
        ]
    }

    bundle_dir = tmp_path / name
    res = parse_document(
        payload,
        bundle_dir,
        doc_id=doc_id,
        pdf_path=pdf_path,
        options=EngineOptions(pdf_backend="pdfium", materialize_assets=materialize),
    )
    assert res.consistency.passed is True, res.consistency.errors
    return bundle_dir, res.result_hash


def test_compat_package_and_export_v2_cli_removed() -> None:
    assert importlib.util.find_spec("paperforge_ocr.compat") is None
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["export-v2", "dummy_bundle", "--output", "dummy_out"])
    assert exc_info.value.code == 2


def test_project_bundle_gfm_and_obsidian_immutability_and_zero_host_keys(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bundle_dir, expected_hash = _build_synthetic_bundle(tmp_path, monkeypatch)

    # Core DocumentBundle fulltext must remain pure GFM (ZERO Obsidian embeds)
    bundle_gfm = (DocumentBundle(bundle_dir).exports_dir / "fulltext.md").read_text(encoding="utf-8")
    assert "![[" not in bundle_gfm

    bundle_snapshot_before = _snapshot_tree_hashes(bundle_dir)

    # 1) GFM projection with custom asset_prefix and root fulltext mirror
    gfm_dir = tmp_path / "proj_gfm"
    gfm_res = project_bundle(
        bundle_dir,
        gfm_dir,
        format="gfm",
        mirror_root_markdown=True,
        asset_prefix="media",
    )
    assert isinstance(gfm_res, ProjectionResult)
    assert gfm_res.doc_id == "PROJ_TEST"
    assert gfm_res.format == "gfm"
    assert gfm_res.bundle_result_hash == expected_hash
    assert gfm_res.figure_count >= 1
    assert gfm_res.table_count >= 1
    assert gfm_res.paths["root_fulltext"] == "fulltext.md"

    # Source DocumentBundle strictly unmutated
    assert _snapshot_tree_hashes(bundle_dir) == bundle_snapshot_before

    required_files = [
        "derived/blocks.structured.jsonl",
        "derived/figure_inventory.json",
        "derived/table_inventory.json",
        "derived/reader_figures.json",
        "render/fulltext.md",
        "fulltext.md",
        "render/render-map.json",
        "indexes/role-index.json",
        "indexes/structure-tree.json",
        "indexes/frontmatter.json",
        "quality/health.json",
        "quality/readiness.json",
        "quality/consistency.json",
        "export.manifest.json",
    ]
    for rel in required_files:
        assert (gfm_dir / rel).is_file(), f"Missing projected artifact: {rel}"

    gfm_fulltext = (gfm_dir / "render" / "fulltext.md").read_text(encoding="utf-8")
    assert "![[" not in gfm_fulltext
    assert (gfm_dir / "fulltext.md").read_text(encoding="utf-8") == gfm_fulltext
    if "assets/figures/" in bundle_gfm:
        assert "media/figures/" in gfm_fulltext

    fig_md_files = sorted((gfm_dir / "render" / "figures").glob("*.md"))
    assert fig_md_files
    assert "../../media/figures/" in fig_md_files[0].read_text(encoding="utf-8")

    tbl_md_files = sorted((gfm_dir / "render" / "tables").glob("*.md"))
    assert tbl_md_files

    manifest_raw = (gfm_dir / "export.manifest.json").read_text(encoding="utf-8")
    manifest = json.loads(manifest_raw)
    assert manifest["schema_version"] == "1.0.0"
    assert manifest["engine"] == "paperforge-ocr"
    assert manifest["format"] == "gfm"
    assert manifest["asset_prefix"] == "media"
    assert manifest["mirror_root_markdown"] is True
    assert manifest["bundle_result_hash"] == expected_hash
    for forbidden in _FORBIDDEN_HOST_KEYS:
        assert forbidden not in manifest
        assert forbidden not in manifest_raw

    # 2) Obsidian projection without root mirror
    obs_dir = tmp_path / "proj_obsidian"
    obs_res = project_bundle(bundle_dir, obs_dir, format="obsidian", mirror_root_markdown=False)
    assert obs_res.format == "obsidian"
    assert "root_fulltext" not in obs_res.paths
    assert not (obs_dir / "fulltext.md").exists()

    obs_fulltext = (obs_dir / "render" / "fulltext.md").read_text(encoding="utf-8")
    assert "![[render/figures/" in obs_fulltext
    assert "![[render/tables/" in obs_fulltext
    assert "zotero" not in obs_fulltext.lower()

    obs_fig_md = sorted((obs_dir / "render" / "figures").glob("*.md"))
    assert obs_fig_md
    assert "../../assets/figures/" in obs_fig_md[0].read_text(encoding="utf-8")

    # Source DocumentBundle still strictly unmutated
    assert _snapshot_tree_hashes(bundle_dir) == bundle_snapshot_before


def test_project_bundle_error_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    bundle_dir, _ = _build_synthetic_bundle(tmp_path, monkeypatch, name="err_bundle")
    with pytest.raises(ValueError, match="Unsupported projection format"):
        project_bundle(bundle_dir, tmp_path / "out_bad", format="rst")  # type: ignore[arg-type]

    empty_dir = tmp_path / "not_a_bundle"
    empty_dir.mkdir()
    with pytest.raises(BundleCorruptionError):
        project_bundle(empty_dir, tmp_path / "out_empty")


def test_cli_export_gfm_and_obsidian_synthetic_and_real_fixture(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    bundle_dir, expected_hash = _build_synthetic_bundle(tmp_path, monkeypatch, name="cli_bundle")
    out_gfm = tmp_path / "cli_gfm"
    assert (
        cli_main(
            [
                "export",
                str(bundle_dir),
                "-o",
                str(out_gfm),
                "--format",
                "gfm",
                "--mirror-root-markdown",
                "--json",
            ]
        )
        == 0
    )
    cli_out = json.loads(capsys.readouterr().out)
    assert cli_out["format"] == "gfm"
    assert cli_out["bundle_result_hash"] == expected_hash
    assert cli_out["paths"]["root_fulltext"] == "fulltext.md"
    assert (out_gfm / "fulltext.md").is_file()
    assert "![[" not in (out_gfm / "render" / "fulltext.md").read_text(encoding="utf-8")

    fixtures_dir = get_reference_fixtures_dir()
    if fixtures_dir is None:
        return
    payload_path = fixtures_dir / "ocr_real_papers" / "VAMSAZMG" / "ocr_payload.json"
    if not payload_path.is_file():
        return

    real_bundle = tmp_path / "vamsazmg_bundle"
    assert (
        cli_main(
            [
                "parse",
                str(payload_path),
                "--output",
                str(real_bundle),
                "--doc-id",
                "VAMSAZMG",
                "--json",
            ]
        )
        == 0
    )
    capsys.readouterr()

    out_obs = tmp_path / "vamsazmg_obsidian"
    assert (
        cli_main(
            [
                "export",
                str(real_bundle),
                "--output",
                str(out_obs),
                "--format",
                "obsidian",
                "--json",
            ]
        )
        == 0
    )
    obs_out = json.loads(capsys.readouterr().out)
    assert obs_out["doc_id"] == "VAMSAZMG"
    assert obs_out["format"] == "obsidian"
    assert (out_obs / "export.manifest.json").is_file()
    assert "![[render/figures/" in (out_obs / "render" / "fulltext.md").read_text(encoding="utf-8")
