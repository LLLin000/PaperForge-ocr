"""Regression tests for real-world visual conversion bugs 1-3 surfaced by Gold Benchmark v2."""

from __future__ import annotations

from pathlib import Path

from paperforge_ocr.runtime import EngineOptions, parse_document


def test_side_by_side_figure_without_period_and_paren_panel_are_not_merged(tmp_path: Path) -> None:
    """Bug #1: 'Figure 4 In this...' (no period) + 'Figure 5 (A)...' must stay 2 separate figures."""
    pw, ph = 1200.0, 1600.0
    raw_blocks = [
        {"page": 1, "block_id": "1", "raw_label": "paragraph_title", "bbox": [70, 50, 500, 90], "page_width": pw, "page_height": ph, "text": "1. Introduction"},
        {"page": 1, "block_id": "2", "raw_label": "text", "bbox": [70, 100, 550, 220], "page_width": pw, "page_height": ph, "text": "Clinical background paragraph."},
        # Page 2: left column Figure 4 (no period after 4, starts with 'In') + right column Figure 5 (A)
        {"page": 2, "block_id": "2", "raw_label": "image", "bbox": [89, 113, 542, 637], "page_width": pw, "page_height": ph, "text": ""},
        {"page": 2, "block_id": "3", "raw_label": "figure_title", "bbox": [71, 655, 557, 701], "page_width": pw, "page_height": ph, "text": "Figure 4 In this photograph of a retrieved glenoid component, the central peg design is shown."},
        {"page": 2, "block_id": "4", "raw_label": "text", "bbox": [69, 728, 558, 1015], "page_width": pw, "page_height": ph, "text": "Histologic specimens taken at revision surgery demonstrated wear debris."},
        {"page": 2, "block_id": "8", "raw_label": "image", "bbox": [612, 113, 1069, 428], "page_width": pw, "page_height": ph, "text": ""},
        {"page": 2, "block_id": "9", "raw_label": "image", "bbox": [611, 440, 1070, 748], "page_width": pw, "page_height": ph, "text": ""},
        {"page": 2, "block_id": "10", "raw_label": "image", "bbox": [611, 759, 1069, 1061], "page_width": pw, "page_height": ph, "text": ""},
        {"page": 2, "block_id": "11", "raw_label": "figure_title", "bbox": [595, 1077, 1084, 1253], "page_width": pw, "page_height": ph, "text": "Figure 5 (A) Photomicrograph shows large and small shards. (B) Polarized light view."},
    ]
    res = parse_document(
        raw_blocks,
        tmp_path / "b1",
        doc_id="bug1_fig",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    figs = res.resolved_document.figures
    by_num = {f.figure_number: f for f in figs}
    assert 4 in by_num, f"Expected Figure 4 in matched figures, got {by_num.keys()}"
    assert 5 in by_num, f"Expected Figure 5 in matched figures, got {by_num.keys()}"
    assert set(by_num[4].asset_block_ids) == {"2"}
    assert set(by_num[5].asset_block_ids) == {"8", "9", "10"}


def test_page1_callout_headings_not_swallowed_as_paper_title(tmp_path: Path) -> None:
    """Bug #2: When doc_title exists on p1, 'Key Points' / 'Authors' paragraph_title must not become paper_title."""
    pw, ph = 1200.0, 1600.0
    raw_blocks = [
        {"page": 1, "block_id": "1", "raw_label": "doc_title", "bbox": [90, 110, 1050, 190], "page_width": pw, "page_height": ph, "text": "Association of Early Intervention With Long-Term Clinical Outcomes"},
        {"page": 1, "block_id": "2", "raw_label": "paragraph_title", "bbox": [90, 230, 260, 260], "page_width": pw, "page_height": ph, "text": "Key Points"},
        {"page": 1, "block_id": "3", "raw_label": "text", "bbox": [90, 270, 500, 420], "page_width": pw, "page_height": ph, "text": "Question: Does early intervention improve outcomes? Meaning: Yes, significantly."},
        {"page": 1, "block_id": "4", "raw_label": "paragraph_title", "bbox": [90, 220, 220, 245], "page_width": pw, "page_height": ph, "text": "Authors"},
        {"page": 1, "block_id": "5", "raw_label": "paragraph_title", "bbox": [580, 230, 780, 260], "page_width": pw, "page_height": ph, "text": "Introduction"},
        {"page": 1, "block_id": "6", "raw_label": "text", "bbox": [580, 270, 1080, 520], "page_width": pw, "page_height": ph, "text": "Early intervention has been studied across multiple cohorts."},
    ]
    res = parse_document(
        raw_blocks,
        tmp_path / "b2",
        doc_id="bug2_title",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    md = res.markdown_export.markdown if res.markdown_export else ""
    assert "Association of Early Intervention With Long-Term Clinical Outcomes" in md
    assert "Key Points" in md
    by_id = {b.block_id: b for b in res.resolved_document.blocks}
    assert by_id["2"].role.value != "frontmatter_noise"
    assert by_id["4"].role.value != "frontmatter_noise"


def test_sidebar_article_history_and_keywords_do_not_break_abstract(tmp_path: Path) -> None:
    """Bug #3: Left-column 'Article history' & 'Keywords' must not hijack or truncate '## Abstract'."""
    pw, ph = 1200.0, 1600.0
    raw_blocks = [
        {"page": 1, "block_id": "8", "raw_label": "doc_title", "bbox": [97, 313, 897, 484], "page_width": pw, "page_height": ph, "text": "Development and validation of an incidence risk prediction model"},
        {"page": 1, "block_id": "10", "raw_label": "text", "bbox": [98, 517, 1077, 610], "page_width": pw, "page_height": ph, "text": "Dong Chen, Meijun Wang, Xin Shang"},
        {"page": 1, "block_id": "12", "raw_label": "paragraph_title", "bbox": [99, 776, 280, 797], "page_width": pw, "page_height": ph, "text": "ARTICLE INFO"},
        {"page": 1, "block_id": "13", "raw_label": "text", "bbox": [99, 819, 370, 957], "page_width": pw, "page_height": ph, "text": "Article history:\nReceived 16 July 2021\nReceived in revised form 4 August 2021\nAccepted 20 August 2021"},
        {"page": 1, "block_id": "14", "raw_label": "text", "bbox": [99, 992, 295, 1107], "page_width": pw, "page_height": ph, "text": "Keywords:\nDiabetic foot ulcer\nClinical prediction model"},
        {"page": 1, "block_id": "15", "raw_label": "paragraph_title", "bbox": [428, 775, 566, 797], "page_width": pw, "page_height": ph, "text": "ABSTRACT"},
        {"page": 1, "block_id": "16", "raw_label": "abstract", "bbox": [428, 815, 1100, 1321], "page_width": pw, "page_height": ph, "text": "Objectives: To develop and validate a model for predicting early foot ulcer in diabetes."},
        {"page": 2, "block_id": "1", "raw_label": "paragraph_title", "bbox": [99, 100, 320, 130], "page_width": pw, "page_height": ph, "text": "1. Introduction"},
        {"page": 2, "block_id": "2", "raw_label": "text", "bbox": [99, 145, 550, 350], "page_width": pw, "page_height": ph, "text": "Diabetic foot ulcer is a major complication."},
    ]
    res = parse_document(
        raw_blocks,
        tmp_path / "b3",
        doc_id="bug3_abs",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    md = res.markdown_export.markdown if res.markdown_export else ""
    assert "## Abstract" in md
    abs_sec = md.split("## Abstract", 1)[1].split("## ", 1)[0]
    assert "Objectives: To develop and validate a model" in abs_sec
    assert "Article history:" not in abs_sec


def test_folded_details_metadata_and_non_page1_frontmatter(tmp_path: Path) -> None:
    """Frontmatter metadata on page 2+ (after cover page) must fold into top <details> block."""
    from paperforge_ocr.export import render_fulltext_markdown

    blocks = [
        {"page": 1, "block_id": "c1", "role": "frontmatter_noise", "text": "Journal Pre-proof", "render_default": False},
        {"page": 2, "block_id": "t1", "role": "paper_title", "text": "Delayed Frontmatter Study", "render_default": False},
        {"page": 2, "block_id": "a1", "role": "authors", "text": "Jane Doe, John Roe", "render_default": False},
        {"page": 2, "block_id": "k1", "role": "keywords", "text": "Keywords: Sepsis; Biomarkers", "render_default": False},
        {"page": 2, "block_id": "h1", "role": "section_heading", "text": "1. Introduction", "render_default": True},
        {"page": 2, "block_id": "b1", "role": "body_paragraph", "text": "Clinical study background.", "render_default": True},
    ]
    out = render_fulltext_markdown(structured_blocks=blocks, page_count=2, return_events=True)
    md = out.markdown
    assert "<details>" in md and "<summary>Document Metadata</summary>" in md
    assert "- **Authors:** Jane Doe, John Roe" in md
    assert "- **Keywords:** Sepsis; Biomarkers" in md
    # Must NOT leak again into page 2 body
    after_intro = md.split("## 1. Introduction", 1)[1]
    assert "Jane Doe" not in after_intro
    assert "Sepsis; Biomarkers" not in after_intro


def test_callout_box_visual_container_keeps_atomic_order_and_renders(tmp_path: Path) -> None:
    """Visual/callout boxes stay contiguous and render cleanly without swallowing prose."""
    from paperforge_ocr.layout import merge_box_content, order_page_blocks

    pw, ph = 1000.0, 1400.0
    vbb = [70.0, 190.0, 480.0, 430.0]
    blocks = [
        {"page": 3, "block_id": "r1", "role": "body_paragraph", "page_width": pw, "page_height": ph, "bbox": [530.0, 190.0, 930.0, 400.0], "text": "Right column prose paragraph."},
        {"page": 3, "block_id": "k_h", "role": "structured_insert", "page_width": pw, "page_height": ph, "bbox": [80.0, 200.0, 460.0, 230.0], "text": "Highlights", "_in_visual_container": True, "_container_bbox": vbb},
        {"page": 3, "block_id": "k_1", "role": "body_paragraph", "page_width": pw, "page_height": ph, "bbox": [85.0, 240.0, 465.0, 310.0], "text": "• First clinical takeaway bullet.", "_in_visual_container": True, "_container_bbox": vbb},
        {"page": 3, "block_id": "k_2", "role": "body_paragraph", "page_width": pw, "page_height": ph, "bbox": [85.0, 320.0, 465.0, 410.0], "text": "• Second clinical takeaway bullet.", "_in_visual_container": True, "_container_bbox": vbb},
    ]
    merge_box_content(blocks)
    assert "First clinical takeaway bullet." in blocks[1]["_container_text"]
    assert "Second clinical takeaway bullet." in blocks[1]["_container_text"]
    ordered = order_page_blocks(blocks, page_width=pw, page_height=ph)
    ids = [b["block_id"] for b in ordered]
    assert ids.index("k_h") < ids.index("r1")
    assert blocks[2]["_container_of"] == "k_h"
    assert blocks[3]["_container_of"] == "k_h"


def test_phase0_preparsed_zero_id_and_dual_check_masking() -> None:
    """Phase 0 invariants: block_id=0 stays '0', formula_number -> body_or_formula, disagreements masked."""
    import sys

    bench_dir = Path(__file__).resolve().parents[1] / "benchmarks"
    if str(bench_dir) not in sys.path:
        sys.path.insert(0, str(bench_dir))
    from gold.dual_check import evaluate_engine_against_gold, map_engine_role_to_gold

    from paperforge_ocr.providers.preparsed import _normalize_raw_jsonl_rows

    raw_doc = _normalize_raw_jsonl_rows(
        [
            {"page": 1, "block_id": 0, "raw_label": "doc_title", "bbox": [70, 50, 800, 100], "page_width": 1200, "page_height": 1600, "text": "Zero ID Title"},
            {"page": 2, "block_id": 0, "raw_label": "paragraph_title", "bbox": [70, 50, 500, 90], "page_width": 1200, "page_height": 1600, "text": "2. Methods"},
        ],
        doc_id="id0_unit",
        provider_name="preparsed",
        provider_version="1.0",
    )
    assert [b.block_id for b in raw_doc.all_blocks] == ["0", "0"]
    assert map_engine_role_to_gold("formula_number") == "body_or_formula"
    assert map_engine_role_to_gold("frontmatter_heading") == "frontmatter_meta"
    assert map_engine_role_to_gold("callout_box") == "callout_box"

    gold_records = [
        {
            "key": "k1",
            "page": 3,
            "evidence_tier": "V2-Consensus",
            "block_labels": {
                "1": {"status": "v2_consensus", "role": "figure_asset"},
                "2": {"status": "disagreement", "role": "uncertain"},
                "3": {"status": "v2_consensus", "role": "figure_caption"},
            },
            "figures_consensus": [],
            "figures_disagreements": [{"vlm_a": {"asset_ids": ["1"], "caption_ids": ["3"], "inner_text_ids": []}, "vlm_b": None}],
            "tables_consensus": [],
            "tables_disagreements": [{"vlm_a": {"asset_ids": ["4"], "caption_ids": ["5"]}, "vlm_b": None}],
        }
    ]
    results_by_key = {
        "k1": {
            "status": "ok",
            "blocks": [
                {"page": 3, "block_id": "1", "role": "figure_asset", "_object_owner_id": "fig_1", "_object_owner_role": "asset"},
                {"page": 3, "block_id": "2", "role": "figure_inner_text", "_object_owner_id": "fig_1", "_object_owner_role": "inner_text"},
                {"page": 3, "block_id": "3", "role": "figure_caption"},
            ],
            "figures": {
                "matched_figures": [
                    {"figure_id": "fig_1", "page": 3, "legend_block_id": "3", "matched_assets": [{"page": 3, "block_id": "1"}]}
                ]
            },
            "tables": {
                "tables": [
                    {"table_id": "tbl_1", "page": 3, "asset_block_id": "4", "caption_block_id": "5"}
                ]
            },
            "emitted_block_keys": [[3, "3"], [3, "5"]],
        }
    }
    ev = evaluate_engine_against_gold(gold_records=gold_records, results_by_key=results_by_key)
    vo = ev["visual_objects"]
    assert vo["caption_match"]["fp"] == 0
    assert vo["caption_match"]["masked_disagreement_preds"] == 1
    assert vo["inner_text"]["fp"] == 0
    assert vo["inner_text"]["masked_disagreement_preds"] == 1
    assert vo["table_pairing"]["fp"] == 0
    assert vo["table_pairing"]["masked_disagreement_preds"] == 1


def test_phase1_3p98zjja_kicker_and_words_to_text_clustering(tmp_path: Path) -> None:
    """Regressions from 3P98ZJJA: multi-doc_title rubric demotion & baseline/overlap PDF line clustering."""
    from paperforge_ocr.evidence.pdf_spans import _words_to_text
    from paperforge_ocr.ir.geometry import BBox, CoordinateSpace

    pw, ph = 1200.0, 1600.0
    res = parse_document(
        [
            {"page": 1, "block_id": 0, "raw_label": "doc_title", "bbox": [105, 115, 514, 178], "page_width": pw, "page_height": ph, "text": "Original Article"},
            {"page": 1, "block_id": 1, "raw_label": "doc_title", "bbox": [104, 226, 869, 393], "page_width": pw, "page_height": ph, "text": "Triple labrum tears repaired with soft anchor"},
            {"page": 1, "block_id": 2, "raw_label": "paragraph_title", "bbox": [103, 500, 300, 530], "page_width": pw, "page_height": ph, "text": "INTRODUCTION"},
            {"page": 1, "block_id": 3, "raw_label": "text", "bbox": [103, 550, 600, 620], "page_width": pw, "page_height": ph, "text": "Main body text."},
        ],
        tmp_path / "rubric_title",
        doc_id="rubric_title",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    roles = {(b.page, b.block_id): b.role.value for b in res.resolved_document.blocks}
    assert roles[(1, "0")] == "frontmatter_noise"
    md_text = (res.bundle_dir / "exports" / "fulltext.md").read_text(encoding="utf-8")
    assert md_text.lstrip().startswith("# Triple labrum tears repaired with soft anchor")

    # Different top edge (y0) for tall ascender ('While', 'many', 'find') vs x-height ('a', 'role') vs comma
    words = [
        (BBox(100.0, 100.0, 130.0, 110.0, CoordinateSpace.PDF_USER), "While"),
        (BBox(135.0, 103.5, 165.0, 110.0, CoordinateSpace.PDF_USER), "many"),
        (BBox(170.0, 100.0, 200.0, 110.0, CoordinateSpace.PDF_USER), "study"),
        (BBox(205.0, 103.5, 212.0, 110.0, CoordinateSpace.PDF_USER), "a"),
        (BBox(213.0, 108.0, 216.0, 111.0, CoordinateSpace.PDF_USER), ","),
        (BBox(220.0, 100.0, 245.0, 110.0, CoordinateSpace.PDF_USER), "role"),
        (BBox(100.0, 120.0, 140.0, 130.0, CoordinateSpace.PDF_USER), "Second"),
        (BBox(145.0, 123.5, 175.0, 130.0, CoordinateSpace.PDF_USER), "line"),
    ]
    txt = _words_to_text(words)
    assert txt == "While many study a , role\nSecond line"


def test_phase1_watermark_icons_heading_merge_and_l2_split(tmp_path: Path) -> None:
    """L2 physics watermark/icon/split & non-destructive heading merge."""
    from paperforge_ocr.evidence.blueprint import build_document_blueprint
    from paperforge_ocr.semantics.seed_roles import assign_seed_roles

    pw, ph = 1200.0, 1600.0
    res = parse_document(
        [
            {"page": 1, "block_id": "1", "raw_label": "doc_title", "bbox": [100, 120, 900, 190], "page_width": pw, "page_height": ph, "text": "Clinical Validation Study Title"},
            # Tiny non-figure icon on page 1 top
            {"page": 1, "block_id": "2", "raw_label": "image", "bbox": [1070, 350, 1110, 390], "page_width": pw, "page_height": ph, "text": ""},
            {"page": 1, "block_id": "3", "raw_label": "paragraph_title", "bbox": [100, 260, 400, 290], "page_width": pw, "page_height": ph, "text": "1. Introduction"},
            # Inline numbered multiline block without PDF -> fallback split
            {
                "page": 1,
                "block_id": "4",
                "raw_label": "text",
                "bbox": [100, 310, 580, 450],
                "page_width": pw,
                "page_height": ph,
                "text": "1.2 Study Design Overview\nPatients were enrolled prospectively across three hospitals.",
            },
            # Side-margin vertical aside watermark (fallback without spans)
            {
                "page": 1,
                "block_id": "5",
                "raw_label": "aside_text",
                "bbox": [25, 400, 55, 1100],
                "page_width": pw,
                "page_height": ph,
                "text": "Downloaded from https://example.org/pdf by guest",
            },
            # Mid-paper table with figure_title mislabeled caption & short figure inner label
            {"page": 2, "block_id": "6", "raw_label": "paragraph_title", "bbox": [80, 130, 150, 155], "page_width": pw, "page_height": ph, "text": "Table 2"},
            {"page": 2, "block_id": "7", "raw_label": "figure_title", "bbox": [82, 162, 460, 188], "page_width": pw, "page_height": ph, "text": "Level I Studies With PEMF"},
            {"page": 2, "block_id": "8", "raw_label": "table", "bbox": [80, 195, 700, 460], "page_width": pw, "page_height": ph, "text": "<table><tr><th>Study</th></tr><tr><td>A</td></tr></table>"},
            {"page": 2, "block_id": "9", "raw_label": "vision_footnote", "bbox": [82, 470, 350, 495], "page_width": pw, "page_height": ph, "text": "PEMF = pulsed electromagnetic field"},
            {"page": 2, "block_id": "10", "raw_label": "image", "bbox": [80, 600, 560, 980], "page_width": pw, "page_height": ph, "text": ""},
            {"page": 2, "block_id": "11", "raw_label": "figure_title", "bbox": [120, 920, 220, 950], "page_width": pw, "page_height": ph, "text": "Fig. 2-A"},
            {"page": 2, "block_id": "12", "raw_label": "figure_title", "bbox": [80, 1000, 560, 1040], "page_width": pw, "page_height": ph, "text": "Figure 2. Representative measurement."},
        ],
        tmp_path / "l2_sys",
        doc_id="l2_sys",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    import json

    srows = {
        (int(b["page"]), str(b["block_id"])): b
        for b in (
            json.loads(ln)
            for ln in (res.bundle_dir / "derived" / "blocks.structured.jsonl").read_text(encoding="utf-8").splitlines()
            if ln.strip()
        )
    }
    assert srows[(1, "2")]["role"] == "noise"
    assert srows[(1, "4")]["role"] in ("section_heading", "subsection_heading", "sub_subsection_heading")
    assert srows[(1, "4__body2")]["role"] == "body_paragraph"
    assert srows[(1, "5")]["role"] == "watermark"
    assert srows[(2, "7")]["role"] == "table_caption"
    assert srows[(2, "9")]["role"] not in ("authors", "affiliation", "frontmatter_noise", "frontmatter_support")
    assert srows[(2, "11")]["role"] == "figure_inner_text"

    # L2 physical font-transition split (no numbering needed when PDF span_metadata is present)
    l2_seeded = assign_seed_roles(
        [
            {
                "page": 1,
                "block_id": "s1",
                "raw_label": "text",
                "bbox": [100, 310, 580, 450],
                "page_width": pw,
                "page_height": ph,
                "text": "Study Design Overview\nPatients were enrolled prospectively across three hospitals.",
                "span_metadata": [
                    {"text": "Study Design Overview", "size": 10.5, "font": "TimesBold", "is_bold": True, "is_italic": False, "color": 0},
                    {"text": "Patients were enrolled prospectively across three hospitals.", "size": 10.0, "font": "TimesRoman", "is_bold": False, "is_italic": False, "color": 0},
                ],
            }
        ]
    )
    l2_map = {b["block_id"]: b for b in l2_seeded}
    assert l2_map["s1"]["role"] == "subsection_heading"
    assert len(l2_map["s1"]["span_metadata"]) == 1
    assert l2_map["s1__body2"]["role"] == "body_paragraph"
    assert len(l2_map["s1__body2"]["span_metadata"]) == 1

    # L2 physical rotated margin watermark via PdfCharSpan direction vector
    bp = build_document_blueprint(
        [
            {
                "page": 1,
                "block_id": "w1",
                "raw_label": "text",
                "role": "unknown_structural",
                "bbox": [25, 400, 55, 1100],
                "page_width": pw,
                "page_height": ph,
                "text": "Arbitrary Margin Stamp",
                "span_metadata": [
                    {"text": "Arbitrary Margin Stamp", "size": 7.0, "font": "Arial", "is_bold": False, "is_italic": False, "color": 0, "dir": [0.0, -1.0], "wmode": 0},
                ],
            }
        ]
    )
    assert (1, "w1") in bp.watermark_keys

    # Heading merge must not swallow explicit numbered subheading
    seeded = assign_seed_roles(
        [
            {"page": 16, "block_id": "4", "raw_label": "paragraph_title", "bbox": [170, 690, 380, 720], "page_width": pw, "page_height": ph, "text": "2.1.1 AIHIP Planning"},
            {"page": 16, "block_id": "5", "raw_label": "paragraph_title", "bbox": [180, 730, 460, 760], "page_width": pw, "page_height": ph, "text": "(1) Data Import and Segmentation"},
        ]
    )
    smap = {b["block_id"]: b for b in seeded}
    assert smap["4"]["text"] == "2.1.1 AIHIP Planning"
    assert smap["5"]["text"] == "(1) Data Import and Segmentation"
    assert smap["5"]["role"] == "subsection_heading"


def test_phase2a_frontmatter_heading_and_callout_box_markdown_export() -> None:
    """New ontology roles render cleanly: frontmatter_heading hidden, callout_box as clean GFM quote."""
    from paperforge_ocr.export.markdown import render_fulltext_markdown

    out = render_fulltext_markdown(
        [
            {"page": 1, "block_id": "1", "role": "paper_title", "zone": "frontmatter", "reading_order": 0, "text": "Main Title", "render_default": False},
            {"page": 1, "block_id": "2", "role": "frontmatter_heading", "zone": "frontmatter", "reading_order": 1, "text": "ARTICLE INFO", "render_default": False},
            {"page": 1, "block_id": "3", "role": "callout_box", "zone": "body", "reading_order": 2, "text": "Highlights\nKey finding one.", "render_default": True},
        ]
    )
    assert isinstance(out, str)
    assert "ARTICLE INFO" not in out
    assert "> **Highlights**\n> Key finding one." in out
    assert "> >" not in out
    assert "[!NOTE]" not in out


def test_body_prose_not_swallowed_by_frontmatter_support(tmp_path: Path) -> None:
    """English and CJK narrative BODY prose without prior IMRAD headings stays body_paragraph."""
    pw, ph = 1200.0, 1600.0
    res = parse_document(
        [
            {"page": 1, "block_id": 0, "raw_label": "doc_title", "bbox": [70, 60, 1100, 140], "page_width": pw, "page_height": ph, "text": "Clinical Outcomes of Arthroscopic Repair"},
            {"page": 1, "block_id": 1, "raw_label": "paragraph_title", "bbox": [70, 200, 240, 230], "page_width": pw, "page_height": ph, "text": "ARTICLE INFO"},
            {"page": 1, "block_id": 2, "raw_label": "abstract", "bbox": [70, 250, 1100, 380], "page_width": pw, "page_height": ph, "text": "Abstract: Clinical outcomes were evaluated across 42 patients."},
            {"page": 1, "block_id": 3, "raw_label": "text", "bbox": [70, 500, 560, 720], "page_width": pw, "page_height": ph, "text": "Knee articular cartilage injuries are commonly encountered by orthopaedic surgeons and require structured long-term follow-up across multicenter cohorts."},
            {"page": 1, "block_id": 4, "raw_label": "text", "bbox": [620, 500, 1120, 720], "page_width": pw, "page_height": ph, "text": "在高度依赖影像诊断的骨科领域，人工智能技术的应用前景亦得到了行业的广泛关注，其在辅助诊断、手术规划导航和患者管理等多个方面提供了重要支撑。"},
        ],
        tmp_path / "body_prose_guard",
        doc_id="body_prose_guard",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    roles = {(b.page, b.block_id): b.role.value for b in res.resolved_document.blocks}
    assert roles[(1, "3")] == "body_paragraph"
    assert roles[(1, "4")] == "body_paragraph"


def test_mid_body_bullets_not_hijacked_to_callout_box(tmp_path: Path) -> None:
    """Mid-body Methods bullet items stay body_paragraph while boxed or Highlights cards become callout_box."""
    pw, ph = 1200.0, 1600.0
    res = parse_document(
        [
            {"page": 1, "block_id": 0, "raw_label": "doc_title", "bbox": [70, 60, 1100, 130], "page_width": pw, "page_height": ph, "text": "Electromagnetic Tissue Repair"},
            {"page": 1, "block_id": 1, "raw_label": "paragraph_title", "bbox": [70, 210, 240, 240], "page_width": pw, "page_height": ph, "text": "Highlights"},
            {"page": 1, "block_id": 2, "raw_label": "text", "bbox": [70, 250, 900, 320], "page_width": pw, "page_height": ph, "text": "• Electromagnetic stimulation accelerates chondrogenic MSC differentiation across animal models."},
            {"page": 1, "block_id": 3, "raw_label": "paragraph_title", "bbox": [70, 420, 280, 450], "page_width": pw, "page_height": ph, "text": "1. Introduction"},
            {"page": 1, "block_id": 4, "raw_label": "text", "bbox": [70, 460, 900, 560], "page_width": pw, "page_height": ph, "text": "Articular defects remain clinically challenging across aging populations."},
            {"page": 4, "block_id": 5, "raw_label": "paragraph_title", "bbox": [70, 200, 280, 230], "page_width": pw, "page_height": ph, "text": "2.2 Measurements"},
            {"page": 4, "block_id": 6, "raw_label": "text", "bbox": [70, 250, 560, 310], "page_width": pw, "page_height": ph, "text": "- Edge b: the segment passing through the superior margin of the glenoid rim."},
            {"page": 4, "block_id": 7, "raw_label": "text", "bbox": [70, 320, 560, 380], "page_width": pw, "page_height": ph, "text": "- Edge c: the segment connecting the lateral aspect of the acromion to the center."},
        ],
        tmp_path / "callout_midbody_guard",
        doc_id="callout_midbody_guard",
        options=EngineOptions(arbiter_mode="hybrid", materialize_assets=False),
    )
    roles = {(b.page, b.block_id): b.role.value for b in res.resolved_document.blocks}
    assert roles[(1, "1")] == "callout_box"
    assert roles[(1, "2")] == "callout_box"
    assert roles[(4, "6")] == "body_paragraph"
    assert roles[(4, "7")] == "body_paragraph"


def test_has_text_separator_cuts_across_full_figure_caption_not_micro_label() -> None:
    """Stacked charts separated by a full figure_caption split, while tiny (a) panel labels do not."""
    from paperforge_ocr.association.figures.scoring import has_text_separator

    top_chart = {"page": 7, "block_id": "6", "bbox": [80, 100, 540, 420]}
    bot_chart = {"page": 7, "block_id": "8", "bbox": [80, 520, 540, 840]}
    full_cap = {
        "page": 7,
        "block_id": "7",
        "role": "figure_caption",
        "bbox": [80, 430, 540, 505],
        "text": "Figure 6. Graph showing proteoglycan synthesis in adult bovine articular chondrocytes.",
    }
    micro_label = {
        "page": 7,
        "block_id": "7m",
        "role": "figure_caption",
        "bbox": [80, 450, 160, 480],
        "text": "(a) Control group",
    }
    unnumbered_internal = {
        "page": 7,
        "block_id": "24",
        "role": "figure_caption",
        "bbox": [80, 440, 540, 495],
        "text": "Gene expression analysis of cartilage matrix remodeling in vitro",
    }
    assert has_text_separator(top_chart, bot_chart, [top_chart, full_cap, bot_chart]) is True
    assert has_text_separator(top_chart, bot_chart, [top_chart, micro_label, bot_chart]) is False
    assert has_text_separator(top_chart, bot_chart, [top_chart, unnumbered_internal, bot_chart]) is False


def test_split_lowercase_figure_caption_merges_in_domain() -> None:
    """Lowercase split continuation block right below a numbered caption merges into one legend."""
    from paperforge_ocr.association.figures.domain import FigureCandidateIndex, FigureCorpus

    blocks = [
        {"page": 3, "block_id": "2", "role": "figure_asset", "raw_label": "image", "bbox": [80, 100, 1120, 620], "page_width": 1200.0, "page_height": 1600.0, "text": ""},
        {"page": 3, "block_id": "3", "role": "figure_caption", "raw_label": "figure_title", "bbox": [80, 635, 1120, 685], "page_width": 1200.0, "page_height": 1600.0, "text": "Fig. 1 The IVD under a compressive load (F), highlighting the fluid drag force exerted"},
        {"page": 3, "block_id": "4", "role": "figure_caption", "raw_label": "figure_title", "bbox": [80, 688, 1120, 725], "page_width": 1200.0, "page_height": 1600.0, "text": "by each macromolecule is disrupted by the convection of ions across the tissue."},
    ]
    corpus = FigureCorpus.from_blocks(blocks, page_width=1200.0)
    idx = FigureCandidateIndex.from_corpus(corpus)
    assert len(idx.deduped_legends) == 1
    assert idx.deduped_legends[0]["block_id"] == "3"
    assert "by each macromolecule" in idx.deduped_legends[0]["text"]


def test_lshape_distinct_figure_captions_never_merge() -> None:
    """2x2 grid with Figure 1 top-left and Figure 2a/2b/2c keeps Figure 1 strictly separate."""
    from paperforge_ocr.association.figures.scoring import _cluster_semantic_page_assets

    pw, ph = 1200.0, 1600.0
    a1 = {"page": 2, "block_id": "a1", "role": "figure_asset", "bbox": [60, 80, 560, 480], "page_width": pw, "page_height": ph}
    a2 = {"page": 2, "block_id": "a2", "role": "figure_asset", "bbox": [620, 80, 1120, 480], "page_width": pw, "page_height": ph}
    a3 = {"page": 2, "block_id": "a3", "role": "figure_asset", "bbox": [60, 600, 560, 1000], "page_width": pw, "page_height": ph}
    a4 = {"page": 2, "block_id": "a4", "role": "figure_asset", "bbox": [620, 600, 1120, 1000], "page_width": pw, "page_height": ph}
    c1 = {"page": 2, "block_id": "c1", "role": "figure_caption", "bbox": [60, 495, 560, 560], "page_width": pw, "page_height": ph, "text": "Figure 1: Anchor inserted into bone hole and set by tugging sutures."}
    c2 = {"page": 2, "block_id": "c2", "role": "figure_caption", "bbox": [620, 495, 1120, 560], "page_width": pw, "page_height": ph, "text": "Figure 2a: Biceps tenodesis incorporating subscapularis tendon."}
    c3 = {"page": 2, "block_id": "c3", "role": "figure_caption", "bbox": [60, 1015, 560, 1080], "page_width": pw, "page_height": ph, "text": "Figure 2b: Completed tenodesis and prepared superior labrum."}
    c4 = {"page": 2, "block_id": "c4", "role": "figure_caption", "bbox": [620, 1015, 1120, 1080], "page_width": pw, "page_height": ph, "text": "Figure 2c: Superior labrum anchors placed and tied sequentially."}

    clusters = _cluster_semantic_page_assets([a1, a2, a3, a4], [a1, a2, a3, a4, c1, c2, c3, c4], pw, ph)
    cluster_id_sets = [frozenset(b["block_id"] for b in grp) for grp in clusters]
    assert frozenset({"a1"}) in cluster_id_sets
    for grp in cluster_id_sets:
        if "a1" in grp:
            assert grp == frozenset({"a1"})


