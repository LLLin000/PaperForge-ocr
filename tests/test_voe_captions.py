"""Tests for VOE Phase 2C unified CaptionEngine."""

from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.captions import (
    CaptionStyleProfile,
    assemble_page_captions,
    build_caption_style_profile,
    parse_caption_ref,
    score_style_consistency,
)
from paperforge_ocr.voe.schema import (
    AssetProposal,
    EvidenceBlock,
    PageEvidenceBundle,
    PageGeometry,
)


def _bbox(x0: float, y0: float, x1: float, y1: float) -> BBox:
    return BBox(x0, y0, x1, y1)


def _block(
    bid: str,
    box: BBox,
    text: str,
    *,
    role: str = "body_paragraph",
    raw_label: str = "",
    font_size: float | None = None,
    is_bold: bool = False,
    is_italic: bool = False,
) -> EvidenceBlock:
    return EvidenceBlock(
        block_id=bid, page=1, bbox=box, text=text,
        raw_label=raw_label, seed_role=role, current_role=role,
        font_size=font_size, is_bold=is_bold, is_italic=is_italic,
    )


def _bundle(*blocks: EvidenceBlock, page: int = 1) -> PageEvidenceBundle:
    return PageEvidenceBundle(
        page=page,
        geometry=PageGeometry(page=page, width_pt=612.0, height_pt=792.0, column_count_est=2),
        text_blocks=tuple(blocks),
    )


def _asset(bid: str = "a1", box: BBox | None = None) -> AssetProposal:
    return AssetProposal(proposal_id=bid, page=1, bbox=box or _bbox(0.1, 0.3, 0.9, 0.5))


_PROFILE = CaptionStyleProfile(
    modal_body_font_size=10.0, modal_caption_font_size=8.0,
    bold_prefix_rate=0.5, italic_rate=0.0,
)


# ---------------------------------------------------------------------------
# parse_caption_ref: families / namespaces / roman / continuation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "kind", "namespace", "number"),
    [
        ("Figure 2. Flow diagram of enrollment.", "figure", "main", 2),
        ("Fig. 3. Results graph.", "figure", "main", 3),
        ("Fig 3 Results graph.", "figure", "main", 3),
        ("Figs. 1 and 2. Panels.", "figure", "main", 1),
        ("图2 实验流程图", "figure", "main", 2),
        ("Supplementary Figure S1. Extra panel.", "figure", "supplementary", 1),
        ("Figure S2. Extra panel.", "figure", "supplementary", 2),
        ("Extended Data Fig. 1. Extended panel.", "figure", "extended_data", 1),
        ("Extended Data Figure 2. Extended panel.", "figure", "extended_data", 2),
        ("Appendix Figure A1. Appendix panel.", "figure", "appendix", 1),
        ("Figure IV. Roman panel.", "figure", "main", 4),
        ("Figure XX. Roman panel.", "figure", "main", 20),
        ("Table 2. Baseline characteristics.", "table", "main", 2),
        ("Tab. 1. Summary.", "table", "main", 1),
        ("Tbl. 3. Summary.", "table", "main", 3),
        ("表3 基线特征", "table", "main", 3),
        ("Supplementary Table S2. Extra.", "table", "supplementary", 2),
        ("Table S2. Extra.", "table", "supplementary", 2),
        ("Extended Data Table 1. Extra.", "table", "extended_data", 1),
        ("Table A1. Appendix.", "table", "appendix", 1),
        ("Table II. Roman.", "table", "main", 2),
        ("Scheme 1. Synthesis route.", "scheme", "main", 1),
        ("Sch. 2. Synthesis route.", "scheme", "main", 2),
        ("反应式 1 合成路线", "scheme", "main", 1),
        ("路线2 合成步骤", "scheme", "main", 2),
        ("Chart 1. Trend chart.", "chart", "main", 1),
        ("Chart S3. Trend chart.", "chart", "supplementary", 3),
        ("Plate II. Specimen plate.", "plate", "main", 2),
        ("图版 III 标本图版", "plate", "main", 3),
        ("Figure 2a. Panel a results.", "figure", "main", 2),
        ("Figure 2.1. Chapter numbered.", "figure", "main", 2),
    ],
)
def test_parse_valid(text: str, kind: str, namespace: str, number: int) -> None:
    ref = parse_caption_ref(text)
    assert ref is not None, text
    assert (ref.kind, ref.namespace, ref.number) == (kind, namespace, number)
    assert ref.raw_label_token.startswith(text.split()[0])


@pytest.mark.parametrize(
    "text",
    [
        "Figure 2 (continued) Flow diagram continues here.",
        "Figure 2 (cont.) Flow diagram continues here.",
        "Figure 2 continued Flow diagram continues here.",
        "Table 1 (continued) Baseline characteristics table.",
        "图 2 续 实验流程图",
    ],
)
def test_parse_continuation(text: str) -> None:
    ref = parse_caption_ref(text)
    assert ref is not None, text
    assert ref.is_continuation is True


@pytest.mark.parametrize(
    "text",
    [
        "Figure 2 shows that treatment improved survival in the cohort.",
        "Table 1 summarizes the baseline characteristics of patients.",
        "Fig. 3 was used to illustrate the primary endpoint.",
        "Figure 2 is the CONSORT flow diagram for this trial.",
        "Table 2 and Figure 3 are presented in the appendix.",
        "Figure 2 shows the survival curves.",
        "The results are shown in Figure 2.",
        "",
        "Some body paragraph without any formal caption head at all.",
    ],
)
def test_parse_rejects_body_citations(text: str) -> None:
    assert parse_caption_ref(text) is None


def test_parse_formal_head_lookalikes() -> None:
    # Formal heads whose description happens to start with a non-verb noun.
    assert parse_caption_ref("Figure 2 Flow diagram of enrollment and exclusions.") is not None
    assert parse_caption_ref("Table 1 Improvement in survival outcomes.") is not None
    assert parse_caption_ref("Figure 2: Kaplan-Meier survival curves.") is not None


# ---------------------------------------------------------------------------
# Style profile
# ---------------------------------------------------------------------------


def test_style_profile_and_score() -> None:
    body = [
        _block(f"b{i}", _bbox(0.08, 0.1 + i * 0.05, 0.44, 0.13 + i * 0.05),
               "Body paragraph text for the modal font computation.", font_size=10.0)
        for i in range(3)
    ]
    caps = [
        _block("c1", _bbox(0.08, 0.5, 0.44, 0.53), "Figure 1. Flow diagram.", font_size=8.0, is_bold=True),
        _block("c2", _bbox(0.08, 0.56, 0.44, 0.59), "Table 1. Baseline.", font_size=8.0),
    ]
    profile = build_caption_style_profile((_bundle(*body, *caps),))
    assert profile.modal_body_font_size == 10.0
    assert profile.modal_caption_font_size == 8.0
    assert profile.bold_prefix_rate == pytest.approx(0.5)

    matching = _block("m", _bbox(0.08, 0.6, 0.44, 0.63), "x", font_size=8.0, is_bold=True)
    far = _block("f", _bbox(0.08, 0.6, 0.44, 0.63), "x", font_size=20.0)
    s_match = score_style_consistency(matching, profile)
    s_far = score_style_consistency(far, profile)
    assert 0.0 <= s_far < s_match <= 1.0
    assert score_style_consistency(matching, CaptionStyleProfile()) >= 0.0


# ---------------------------------------------------------------------------
# assemble_page_captions: chrome, non-siloed intake
# ---------------------------------------------------------------------------


def test_repeating_chrome_excluded() -> None:
    chrome = _block(
        "chrome1", _bbox(0.08, 0.02, 0.92, 0.05), "Pain Research and Management",
        role="figure_caption", raw_label="figure_title",
    )
    bundle = _bundle(chrome)
    units = assemble_page_captions(
        bundle, (), _PROFILE, repeating_chrome_keys=frozenset({(1, "chrome1")}),
    )
    assert units == ()
    # Without the chrome key the same block is a (role-based) caption candidate.
    assert len(assemble_page_captions(bundle, (), _PROFILE)) == 1


@pytest.mark.parametrize("role", ["figure_caption", "footnote", "body_paragraph", "noise"])
def test_non_siloed_table_caption_rescue(role: str) -> None:
    cap = _block(
        "t2", _bbox(0.08, 0.55, 0.44, 0.58),
        "Table 2. Baseline characteristics of the study population.",
        role=role, raw_label="vision_footnote",
    )
    units = assemble_page_captions(_bundle(cap), (_asset(),), _PROFILE)
    assert len(units) == 1
    unit = units[0]
    assert unit.source_block_ids == ("t2",)
    assert unit.is_formal is True
    assert unit.slot_hint == "primary_caption"
    assert unit.caption_ref is not None
    assert (unit.caption_ref.kind, unit.caption_ref.number) == ("table", 2)


def test_adjacent_raw_label_rescue_and_footer_rejection() -> None:
    asset = _asset(box=_bbox(0.1, 0.3, 0.9, 0.5))
    good = _block(
        "fn1", _bbox(0.1, 0.51, 0.9, 0.54),
        "Schematic overview of the experimental workflow steps.",
        role="footnote", raw_label="vision_footnote",
    )
    bare = _block(
        "fn2", _bbox(0.1, 0.56, 0.9, 0.58), "◇ Other interventions",
        role="footnote", raw_label="vision_footnote",
    )
    footer = _block(
        "fn3", _bbox(0.1, 0.6, 0.9, 0.63),
        "© 2024 The Authors. DOI: 10.1000/journal.2024.001",
        role="footnote", raw_label="footnote",
    )
    units = assemble_page_captions(_bundle(good, bare, footer), (asset,), _PROFILE)
    assert [u.source_block_ids for u in units] == [("fn1",)]
    assert units[0].slot_hint == "secondary_description"
    assert units[0].is_formal is False


def test_unnumbered_caption_role_candidate() -> None:
    cap = _block(
        "u1", _bbox(0.08, 0.55, 0.44, 0.58),
        "Flow diagram of patient enrollment and follow-up.",
        role="figure_caption_candidate",
    )
    units = assemble_page_captions(_bundle(cap), (), _PROFILE)
    assert len(units) == 1
    assert units[0].caption_ref is None
    assert units[0].is_formal is False
    assert units[0].slot_hint == "primary_caption"


# ---------------------------------------------------------------------------
# Assembly patterns 1-3
# ---------------------------------------------------------------------------


def test_vertical_continuation_merge() -> None:
    head = _block(
        "h1", _bbox(0.08, 0.60, 0.44, 0.63),
        "Figure 1. Study flow diagram showing enrollment.",
        role="body_paragraph", font_size=8.0,
    )
    cont = _block(
        "c1", _bbox(0.08, 0.645, 0.44, 0.68),
        "and exclusion criteria were applied as described.",
        role="footnote", font_size=8.0,
    )
    units = assemble_page_captions(_bundle(head, cont), (), _PROFILE)
    assert len(units) == 1
    assert units[0].source_block_ids == ("h1", "c1")
    assert units[0].text.startswith("Figure 1.")
    assert "exclusion criteria" in units[0].text


def test_horizontal_two_column_merge() -> None:
    left = _block(
        "L", _bbox(0.08, 0.60, 0.44, 0.68),
        "Figure 2 Flow diagram of patient recruitment",
        role="figure_caption", font_size=8.0,
    )
    right = _block(
        "R", _bbox(0.52, 0.605, 0.92, 0.67),
        "and exclusion criteria applied during screening.",
        role="body_paragraph", font_size=8.0,
    )
    units = assemble_page_captions(_bundle(left, right), (), _PROFILE)
    assert len(units) == 1
    assert units[0].source_block_ids == ("L", "R")
    assert units[0].caption_ref is not None and units[0].caption_ref.number == 2


def test_split_top_label_and_bottom_description() -> None:
    label = _block(
        "lab", _bbox(0.1, 0.26, 0.5, 0.29), "Figure 5",
        role="figure_caption", font_size=9.0,
    )
    desc = _block(
        "desc", _bbox(0.1, 0.51, 0.9, 0.56),
        "Graph showing survival outcomes over time.",
        role="figure_caption_candidate", font_size=9.0,
    )
    asset = _asset(box=_bbox(0.1, 0.30, 0.9, 0.50))
    units = assemble_page_captions(_bundle(label, desc), (asset,), _PROFILE)
    assert len(units) == 2
    by_slot = {u.slot_hint: u for u in units}
    assert by_slot["primary_caption"].source_block_ids == ("lab",)
    assert by_slot["primary_caption"].is_formal is True
    assert by_slot["secondary_description"].source_block_ids == ("desc",)
    assert by_slot["secondary_description"].is_formal is False
    assert by_slot["secondary_description"].caption_ref is None


# ---------------------------------------------------------------------------
# Immutability & determinism
# ---------------------------------------------------------------------------


def test_immutability_and_determinism() -> None:
    head = _block(
        "h1", _bbox(0.08, 0.60, 0.44, 0.63), "Figure 1. Study flow diagram here.",
        role="figure_caption", font_size=8.0,
    )
    cont = _block(
        "c1", _bbox(0.08, 0.645, 0.44, 0.68), "(a) enrolled participants flow.",
        role="figure_caption_candidate", font_size=8.0,
    )
    bundle = _bundle(head, cont)
    before = repr(bundle)
    first = assemble_page_captions(bundle, (), _PROFILE)
    second = assemble_page_captions(bundle, (), _PROFILE)
    assert first == second
    assert repr(bundle) == before
    assert [u.caption_id for u in first] == ["cap_p1_0"]
    with pytest.raises(FrozenInstanceError):
        first[0].text = "mutated"
