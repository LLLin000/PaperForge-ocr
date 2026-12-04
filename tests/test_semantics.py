"""Phase 2 Semantics Gate tests: thin seed roles, non-destructive gate, decisions, and claim reassertion."""

from __future__ import annotations

import ast
from pathlib import Path

from paperforge_ocr.ir import DecisionRecord
from paperforge_ocr.semantics import (
    DocumentStructure,
    assign_seed_roles,
    build_document_abstract_span,
    collect_decisions,
    evaluate_structural_gate,
    has_nonpreproof_cover_page_one,
    has_preproof_cover_page_one,
    post_match_normalize,
    pre_match_normalize,
    record_decision,
    strip_decision_logs,
    summarize_decisions,
    to_decision_records,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SEMANTICS_DIR = REPO_ROOT / "src" / "paperforge_ocr" / "semantics"

_BANNED_LEGACY_MODULES = (
    "ocr_bio",
    "ocr_families",
    "ocr_profiles",
    "ocr_tail_settlement",
    "ocr_document",
    "ocr_render",
)


def test_semantics_has_zero_legacy_bloat_or_imports() -> None:
    for py_file in sorted(SEMANTICS_DIR.glob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    for banned in _BANNED_LEGACY_MODULES:
                        assert banned not in alias.name, f"{py_file.name}: imports {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                for banned in _BANNED_LEGACY_MODULES:
                    assert banned not in node.module, f"{py_file.name}: imports from {node.module}"
        assert "residual_author_bio_pass" not in src
        assert "prune_figure_inventory_after_bio" not in src
        assert "rescue_roles_with_document_context" not in src
        assert "resolve_verified_role" not in src


def test_assign_seed_roles_headings_merge_and_cover_detection() -> None:
    raw = [
        {
            "block_id": "p1_pre",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "header",
            "bbox": [300, 10, 700, 40],
            "text": "Journal Pre-proof",
        },
        {
            "block_id": "p1_h1a",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "bbox": [80, 300, 450, 330],
            "text": "1. Materials and",
        },
        {
            "block_id": "p1_h1b",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "paragraph_title",
            "bbox": [80, 335, 300, 360],
            "text": "Methods",
        },
        {
            "block_id": "p1_eq",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "display_formula",
            "bbox": [100, 400, 900, 450],
            "text": "$$E = mc^2$$",
        },
        {
            "block_id": "p1_eq_no",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "formula_number",
            "bbox": [910, 410, 950, 440],
            "text": "(1)",
        },
        {
            "block_id": "p1_tbl",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "table",
            "bbox": [80, 500, 900, 700],
            "text": "<table><tr><td>1</td></tr></table>",
        },
        {
            "block_id": "p1_fig_cap",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "bbox": [80, 900, 900, 950],
            "text": "Figure 1. Representative micro-CT scan.",
        },
        {
            "block_id": "p1_fig_mention",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "bbox": [80, 960, 900, 1020],
            "text": "Figure 1 shows the longitudinal cross-section of the scaffold.",
        },
        {
            "block_id": "p2_ref",
            "page": 2,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "reference_content",
            "bbox": [80, 200, 900, 250],
            "text": "1. Doe J. Biomaterials. 2024.",
        },
    ]
    seeded = assign_seed_roles(raw)
    by_id = {b["block_id"]: b for b in seeded}

    assert by_id["p1_pre"]["seed_role"] == "noise"
    assert has_preproof_cover_page_one(seeded)
    assert not has_nonpreproof_cover_page_one(seeded)
    assert by_id["p1_h1a"]["text"] == "1. Materials and Methods"
    assert by_id["p1_h1a"]["seed_role"] == "section_heading"
    assert by_id["p1_h1b"]["seed_role"] == "noise"
    assert by_id["p1_eq"]["seed_role"] == "display_formula"
    assert by_id["p1_eq_no"]["seed_role"] == "formula_number"
    assert by_id["p1_tbl"]["seed_role"] == "table_html"
    assert by_id["p1_fig_cap"]["seed_role"] == "figure_caption_candidate"
    assert by_id["p1_fig_mention"]["seed_role"] == "body_paragraph"
    assert by_id["p2_ref"]["seed_role"] == "reference_item"


def test_non_destructive_structural_gate_and_decisions() -> None:
    blocks = [
        {"block_id": "b0", "page": 1, "seed_role": "paper_title", "role": "paper_title", "text": "Title"},
        {"block_id": "b1", "page": 1, "seed_role": "abstract_heading", "role": "abstract_heading", "text": "Abstract"},
        {"block_id": "b2", "page": 1, "seed_role": "abstract_body", "role": "abstract_body", "text": "Background: we tested X."},
        {"block_id": "b3", "page": 1, "seed_role": "section_heading", "role": "section_heading", "text": "1. Introduction"},
        {"block_id": "b4", "page": 1, "seed_role": "body_paragraph", "role": "body_paragraph", "text": "Main prose."},
    ]
    span = build_document_abstract_span(blocks)
    assert span["status"] == "ACCEPT"
    assert span["body_block_ids"] == ["b2"]

    gate = evaluate_structural_gate(blocks, abstract_span=span)
    assert gate["status"] == "ACCEPT"
    # Non-destructive: never demotes unverified blocks to unknown_structural
    assert all(b["role"] != "unknown_structural" for b in blocks)

    record_decision(
        blocks[0],
        stage="seam1_role",
        old_role="unknown_structural",
        new_role="paper_title",
        reason="test_rescue",
        confidence=0.95,
        evidence=["top_block"],
    )
    decs = collect_decisions(blocks)
    assert len(decs) == 1
    summary = summarize_decisions(decs)
    assert summary["role_mutation_count"] == 1
    ir_records = to_decision_records(blocks)
    assert len(ir_records) == 1
    assert isinstance(ir_records[0], DecisionRecord)
    assert strip_decision_logs(blocks)[0].get("_decision_log") is None


def test_pre_and_post_match_normalize_claim_reassertion() -> None:
    class _StubArbiter:
        mode = "hybrid"

        def prepare_document(self, blocks: list[dict[str, object]]) -> object:
            from paperforge_ocr.evidence.blueprint import build_document_blueprint

            return build_document_blueprint(blocks)

        def arbitrate_roles(
            self,
            blocks: list[dict[str, object]],
            *,
            uncaged: bool = True,
            candidate_only: bool = False,
        ) -> list[dict[str, object]]:
            # Deliberately try to overwrite claimed figure asset & caption in post-match
            for b in blocks:
                if b["block_id"] in {"fig1_img", "fig1_cap"} and not candidate_only:
                    b["role"] = "body_paragraph"
            return []

    rows = [
        {
            "block_id": "fig1_img",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "image",
            "bbox": [100, 100, 900, 500],
            "text": "",
        },
        {
            "block_id": "fig1_cap",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "bbox": [100, 820, 900, 880],
            "text": "Figure 1. Claimed caption.",
        },
        {
            "block_id": "body1",
            "page": 1,
            "page_width": 1000.0,
            "page_height": 1400.0,
            "raw_label": "text",
            "bbox": [100, 620, 900, 720],
            "text": "Normal body paragraph.",
        },
    ]

    pre_rows, doc_struct = pre_match_normalize(rows, arbiter=_StubArbiter())
    assert isinstance(doc_struct, DocumentStructure)
    assert doc_struct.blueprint is not None
    # Before matching, role stays at seed_role (candidate until match commits it)
    assert pre_rows[1]["seed_role"] == "figure_caption_candidate"
    assert pre_rows[1]["role"] == pre_rows[1]["seed_role"]

    fig_inv = {
        "matched_figures": [
            {
                "figure_id": "fig_1",
                "page": 1,
                "legend_page": 1,
                "legend_block_id": "fig1_cap",
                "matched_assets": [{"block_id": "fig1_img", "page": 1}],
                "asset_block_ids": ["fig1_img"],
            }
        ]
    }
    post_rows, _ = post_match_normalize(
        pre_rows,
        fig_inv,
        None,
        document_structure=doc_struct,
        arbiter=_StubArbiter(),
    )
    by_id = {r["block_id"]: r for r in post_rows}
    # Ownership supremacy: claimed roles reasserted over arbiter override!
    assert by_id["fig1_img"]["role"] == "figure_asset"
    assert by_id["fig1_cap"]["role"] == "figure_caption"
    assert by_id["fig1_cap"]["_post_match_role_override"]["expected"] == "figure_caption"
    assert by_id["fig1_cap"]["render_default"] is True
