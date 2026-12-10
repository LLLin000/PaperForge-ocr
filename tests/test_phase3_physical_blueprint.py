"""Phase 3A: physical-first body typography + structural_cues SSOT consistency."""

from __future__ import annotations

import pytest

from paperforge_ocr.evidence import blueprint as bp_mod
from paperforge_ocr.evidence.blueprint import RE_BODY_VERB_AFTER_FIG as BP_BODY_VERB
from paperforge_ocr.evidence.blueprint import RE_FIG_CAP as BP_FIG
from paperforge_ocr.evidence.blueprint import RE_TBL_CAP as BP_TBL
from paperforge_ocr.evidence.blueprint import build_document_blueprint
from paperforge_ocr.semantics import gates as gates_mod
from paperforge_ocr.semantics import seed_roles as seed_mod
from paperforge_ocr.semantics.structural_cues import (
    FRONTMATTER_EXCLUDED_PREFIXES,
    is_frontmatter_meta_text,
)
from paperforge_ocr.semantics.structural_cues import RE_BODY_VERB_AFTER_FIG as CUES_BODY_VERB
from paperforge_ocr.semantics.structural_cues import RE_EDITORIAL_HISTORY as CUES_EDITORIAL
from paperforge_ocr.semantics.structural_cues import RE_FIG_CAP as CUES_FIG
from paperforge_ocr.semantics.structural_cues import RE_FRONTMATTER_META as CUES_FRONTMATTER
from paperforge_ocr.semantics.structural_cues import RE_TBL_CAP as CUES_TBL

PW, PH = 1200.0, 1600.0


def _span(text: str, size: float, font: str = "Times-Roman") -> dict:
    return {"text": text, "size": size, "font": font, "color": 0, "is_bold": False, "is_italic": False}


def _prose(i: int) -> str:
    base = (
        f"This paragraph number {i} discusses the clinical outcomes observed across "
        "the enrolled cohort during the prospective follow-up period and reports "
        "the measured endpoints with appropriate statistical caution in detail. "
    )
    return base * 2


def _block(bid: str, role: str, text: str, size: float, y: int = 300, *, spans: bool = True) -> dict:
    b: dict = {
        "page": 1,
        "block_id": bid,
        "role": role,
        "raw_label": "text",
        "text": text,
        "bbox": [100.0, float(y), 700.0, float(y + 90)],
        "page_width": PW,
        "page_height": PH,
    }
    if spans:
        b["span_metadata"] = [_span(text, size)]
    return b


def test_physical_blueprint_recovers_body_despite_mislabelled_seed_roles() -> None:
    """(a) 80% of real 10pt body mislabelled; 14pt headings labelled body_paragraph.

    The seed-role median alone would say 14pt; char-weighted PDF spans must
    recover the true 10pt body size without consulting seed_role at all.
    """
    blocks: list[dict] = []
    for i in range(8):
        txt = _prose(i)
        blocks.append(_block(f"p{i}", "unknown_structural" if i % 2 == 0 else "other", txt, 10.0, y=200 + i * 120))
    for j in range(2):
        htxt = "A rather long section heading styled at fourteen points for emphasis here"
        assert len(htxt) >= 60
        blocks.append(_block(f"h{j}", "body_paragraph", htxt, 14.0, y=250 + j * 150))

    bp = build_document_blueprint(blocks)

    assert bp.body_style_source == "pdf_physical_spans"
    assert bp.body_font_size is not None
    assert bp.body_font_size == pytest.approx(10.0, abs=0.25)
    assert bp.body_font_size != pytest.approx(14.0, abs=0.25)


def test_spanless_fallback_to_seed_roles() -> None:
    """(b) No span_metadata anywhere: graceful seed_fallback, no error."""
    blocks: list[dict] = []
    for i in range(3):
        txt = _prose(i)
        b = _block(f"s{i}", "body_paragraph", txt, 11.0, y=200 + i * 120, spans=False)
        b["span_signature"] = {"font_size_median": 11.0, "font_family_norm": "times"}
        blocks.append(b)

    bp = build_document_blueprint(blocks)

    assert bp.body_style_source == "seed_fallback"
    assert bp.body_font_size == pytest.approx(11.0, abs=0.25)


def test_spanless_without_any_style_is_graceful() -> None:
    blocks = [_block("x0", "unknown_structural", _prose(0), 10.0, spans=False)]
    bp = build_document_blueprint(blocks)
    assert bp.body_style_source == "seed_fallback"
    assert bp.body_font_size is None


def test_structural_cues_are_single_objects_across_modules() -> None:
    """(c) blueprint / seed_roles / gates re-export the very same regex objects."""
    assert bp_mod.RE_FIG_CAP is CUES_FIG
    assert bp_mod.RE_TBL_CAP is CUES_TBL
    assert bp_mod.RE_BODY_VERB_AFTER_FIG is CUES_BODY_VERB
    assert seed_mod.RE_FIG_CAP is CUES_FIG
    assert seed_mod.RE_TBL_CAP is CUES_TBL
    assert seed_mod.RE_BODY_VERB_AFTER_FIG is CUES_BODY_VERB
    assert seed_mod.RE_EDITORIAL_HISTORY is CUES_EDITORIAL
    assert gates_mod.RE_FIG_CAP is CUES_FIG
    assert gates_mod.RE_TBL_CAP is CUES_TBL
    assert gates_mod.RE_BODY_VERB_AFTER_FIG is CUES_BODY_VERB
    assert gates_mod.RE_EDITORIAL_HISTORY is CUES_EDITORIAL
    assert gates_mod.FRONTMATTER_EXCLUDED_PREFIXES is FRONTMATTER_EXCLUDED_PREFIXES
    assert gates_mod._EXCLUDED_FRONTMATTER_PREFIXES is FRONTMATTER_EXCLUDED_PREFIXES


@pytest.mark.parametrize(
    ("text", "is_caption"),
    [
        ("Extended Data Table 1. Baseline characteristics of the cohort.", True),
        ("Figs. 2A, 2B. Panel results for the primary endpoint analysis.", True),
        ("Table IV. Summary of secondary outcomes in the study population.", True),
        ("Figure 3 shows the complex viscosity as a function of frequency.", False),
    ],
)
def test_shared_caption_cues_match_across_modules(text: str, is_caption: bool) -> None:
    formal = BP_FIG.match(text) or BP_TBL.match(text)
    body_verb = BP_BODY_VERB.match(text)
    assert bool(formal and not body_verb) is is_caption
    # seed_roles
    assert seed_mod.has_table_prefix(text) is bool(seed_mod.RE_TBL_CAP.match(text))
    assert seed_mod.has_figure_prefix(text) is bool(seed_mod.RE_FIG_CAP.match(text))
    # gates exposes the same patterns
    assert bool(gates_mod.RE_FIG_CAP.match(text)) is bool(BP_FIG.match(text))
    assert bool(gates_mod.RE_TBL_CAP.match(text)) is bool(BP_TBL.match(text))
    assert bool(gates_mod.RE_BODY_VERB_AFTER_FIG.match(text)) is bool(body_verb)


def test_shared_frontmatter_cues_match_across_modules() -> None:
    text = "Article history: Received 1 January 2024; Accepted 2 February 2024; Available online 3 March 2024"
    assert CUES_EDITORIAL.match(text)
    assert seed_mod.RE_EDITORIAL_HISTORY.match(text)
    assert seed_mod._EDITORIAL_HISTORY_RE.match(text)
    assert gates_mod.RE_EDITORIAL_HISTORY.match(text)
    assert CUES_FRONTMATTER.match(text)
    assert bp_mod.RE_FRONTMATTER_META.match(text)
    assert gates_mod.RE_FRONTMATTER_META.match(text)
    assert is_frontmatter_meta_text(text)
    assert text.lower().startswith(gates_mod._EXCLUDED_FRONTMATTER_PREFIXES)
    assert is_frontmatter_meta_text("doi: 10.1000/example.123")
    assert is_frontmatter_meta_text("Keywords: oncology; survival")
    assert is_frontmatter_meta_text("Journal pre-proof")
