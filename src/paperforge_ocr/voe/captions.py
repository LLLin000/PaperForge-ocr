"""Unified CaptionEngine (VOE Phase 2C): formal-ref parsing, style profile, assembly.

Strictly additive/shadow-ready: never mutates EvidenceBlocks, never owns them.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from math import hypot

from paperforge_ocr.ir.geometry import BBox
from paperforge_ocr.voe.schema import (
    AssetProposal,
    CaptionRef,
    CaptionUnit,
    EvidenceBlock,
    PageEvidenceBundle,
)

__all__ = [
    "CaptionStyleProfile",
    "assemble_page_captions",
    "build_caption_style_profile",
    "parse_caption_ref",
    "score_style_consistency",
]

# ---------------------------------------------------------------------------
# parse_caption_ref
# ---------------------------------------------------------------------------

_KIND_WORD = (
    r"图版|反应式|路线|plates?|charts?|schemes?|sch\.?|tables?|tab\.|tbl\.?|"
    r"figures?|figs?\.?|图|圖|ͼ|表"
)
_HEAD = re.compile(
    rf"""
    ^\s*
    (?:(?P<ns_word>supplementary|supporting|extended\s+data|additional\s+file|appendix)\s+)?
    (?P<kind>{_KIND_WORD})
    \s*
    (?:
        (?:(?P<prefix_a>[A-Za-z])\.?\s*)?
        (?P<arabic>\d+)(?:\.\d+)?(?:[-–—]\d+(?:\.\d+)?)?
        |
        (?P<roman>(?-i:[IVXLCDM]{{1,10}}))
        |
        (?P<prefix_r>[A-Za-z])\.?\s*(?P<roman_p>(?-i:[IVXLCDM]{{1,10}}))
    )
    (?P<alpha>[A-Za-z])?
    (?![A-Za-z0-9])
    """,
    re.VERBOSE | re.IGNORECASE,
)
_CONT = re.compile(
    r"\s*(?:\(\s*(?:cont(?:inued)?\.?|continued|续)\s*\)|（\s*续\s*）|"
    r"cont(?:inued)?\.?(?=\s|$|[:\-–—])|continued\b|续(?=\s|$|[:：.\-]))",
    re.IGNORECASE,
)
_BODY_VERBS = frozenset(
    "show shows showed shown illustrate illustrates demonstrated demonstrates "
    "depict depicts present presents compare compares summarize summarizes "
    "summarise summarises indicate indicates reveal reveals is are was were "
    "has have had contain contains provide provides give gives describe "
    "describes list lists used uses using".split()
)
_CN_BODY = ("显示", "表明", "展示")
_ROMAN_VALS = {"I": 1, "V": 5, "X": 10, "L": 50, "C": 100, "D": 500, "M": 1000}


def _roman_to_int(token: str) -> int | None:
    tok = token.upper()
    if not tok or any(c not in _ROMAN_VALS for c in tok):
        return None
    total, prev = 0, 0
    for ch in reversed(tok):
        v = _ROMAN_VALS[ch]
        total += -v if v < prev else v
        prev = max(prev, v)
    # canonical re-encode check (reject IIII, IL, ...)
    n, out = total, ""
    for val, sym in ((1000, "M"), (900, "CM"), (500, "D"), (400, "CD"),
                     (100, "C"), (90, "XC"), (50, "L"), (40, "XL"),
                     (10, "X"), (9, "IX"), (5, "V"), (4, "IV"), (1, "I")):
        while n >= val:
            out += sym
            n -= val
    return total if out == tok and 1 <= total <= 100 else None


def _kind_of(word: str) -> str:
    w = re.sub(r"\s+", "", word.lower().rstrip("."))
    if "图版" in w or "plate" in w:
        return "plate"
    if w.startswith("chart"):
        return "chart"
    if w in ("反应式", "路线") or w.startswith(("scheme", "sch")):
        return "scheme"
    if w in ("表",) or w.startswith(("table", "tab", "tbl")):
        return "table"
    return "figure"


def parse_caption_ref(text: str) -> CaptionRef | None:
    """Parse a formal caption head at the start of ``text`` (or line 2 for 注：...\\n图 N); None for body citations."""
    raw = str(text or "")
    m = _HEAD.match(raw)
    if not m and "\n" in raw:
        # Only fall back to line 2-3 when line 0 is a genuine note/panel prefix
        # (e.g. "注：（a）...\n图 2" or "(a) ...\nFigure 1"), never wrapped body prose.
        lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        first_ln = lines[0] if lines else ""
        is_note_prefix = bool(
            re.match(r"^(?:注|註|notes?|abbreviations?|\(?[a-zA-Z0-9]{1,2}\)|（[a-zA-Z0-9]{1,2}）)\s*[:：.\s]?", first_ln, re.I)
        )
        if is_note_prefix:
            for line_s in lines[1:3]:
                m2 = _HEAD.match(line_s)
                if m2 is not None:
                    raw = line_s
                    m = m2
                    break
    if not m:
        return None
    if m.group("arabic") is not None:
        number = int(m.group("arabic"))
    else:
        number = _roman_to_int(m.group("roman") or m.group("roman_p") or "")
        if number is None:
            return None
    end = m.end()
    is_cont = False
    cm = _CONT.match(raw, end)
    if cm:
        is_cont = True
        end = cm.end()
    # Body-verb / narrative-sentence guard: "Figure 2 shows ...", "Table 1
    # summarizes ...", "Fig. 3 was used ..." are citations, not caption heads.
    rest = raw[end:].lstrip()
    if rest and rest[0] not in ":.|—–-：。;；、":
        if rest.startswith(_CN_BODY):
            return None
        wm = re.match(r"[A-Za-z]+", rest)
        if wm:
            word = wm.group(0)
            plural_list = word == "and" and re.match(r"and\s+\d", rest) and re.sub(
                r"[^a-z]", "", (m.group("kind") or "").lower()
            ) in ("figs", "figures")
            if word.lower() in _BODY_VERBS:
                return None
            if word in ("in", "and") and not plural_list:
                return None
    ns_word = re.sub(r"\s+", " ", (m.group("ns_word") or "").lower()).strip()
    prefix = (m.group("prefix_a") or m.group("prefix_r") or "").upper()
    if "extended" in ns_word:
        namespace = "extended_data"
    elif ns_word in ("supplementary", "supporting", "additional file"):
        namespace = "supplementary"
    elif ns_word == "appendix":
        namespace = "appendix"
    elif prefix == "S":
        namespace = "supplementary"
    elif prefix:
        namespace = "appendix"
    else:
        namespace = "main"
    token = re.sub(r"\s+", " ", raw[:end]).strip()
    return CaptionRef(
        kind=_kind_of(m.group("kind") or ""),
        namespace=namespace,
        number=number,
        raw_label_token=token,
        is_continuation=is_cont,
    )


# ---------------------------------------------------------------------------
# CaptionStyleProfile
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class CaptionStyleProfile:
    modal_body_font_size: float | None = None
    modal_caption_font_size: float | None = None
    bold_prefix_rate: float = 0.0
    italic_rate: float = 0.0


def _modal(values: list[float]) -> float | None:
    if not values:
        return None
    counts = Counter(values)
    best = max(counts.values())
    return min(v for v, c in counts.items() if c == best)


def _role(b: EvidenceBlock) -> str:
    return (b.current_role or b.seed_role or "").strip().lower()


_CAPTION_ROLES = frozenset(
    {"figure_caption", "figure_caption_candidate", "table_caption", "table_caption_candidate"}
)
_BODY_ROLES = frozenset(
    {"body_paragraph", "paragraph", "body", "backmatter_body", "tail_candidate_body"}
)
_HEADING_EXCLUDE_ROLES = frozenset(
    {
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_heading",
        "paper_title",
        "title",
        "backmatter_heading",
        "backmatter_boundary_heading",
        "reference_heading",
    }
)


def build_caption_style_profile(
    bundles: Sequence[PageEvidenceBundle],
) -> CaptionStyleProfile:
    body_sizes: list[float] = []
    cap_sizes: list[float] = []
    formal: list[EvidenceBlock] = []
    for bundle in bundles:
        for b in _all_blocks(bundle):
            if b.is_visual or not str(b.text or "").strip():
                continue
            if _role(b) in _BODY_ROLES and b.font_size is not None:
                body_sizes.append(float(b.font_size))
            if parse_caption_ref(b.text) is not None:
                formal.append(b)
                if b.font_size is not None:
                    cap_sizes.append(float(b.font_size))
    if not formal:  # fall back to caption-role blocks for rates
        formal = [
            b for bundle in bundles for b in _all_blocks(bundle)
            if not b.is_visual and _role(b) in _CAPTION_ROLES and str(b.text or "").strip()
        ]
        cap_sizes = [float(b.font_size) for b in formal if b.font_size is not None]
    bold = sum(1 for b in formal if b.is_bold) / len(formal) if formal else 0.0
    ital = sum(1 for b in formal if b.is_italic) / len(formal) if formal else 0.0
    return CaptionStyleProfile(
        modal_body_font_size=_modal(body_sizes),
        modal_caption_font_size=_modal(cap_sizes),
        bold_prefix_rate=bold,
        italic_rate=ital,
    )


def score_style_consistency(block: EvidenceBlock, profile: CaptionStyleProfile) -> float:
    modal = profile.modal_caption_font_size
    if block.font_size is not None and modal is not None:
        diff = abs(float(block.font_size) - modal)
        font = 1.0 if diff <= 0.5 else max(0.0, 1.0 - diff / max(modal, diff, 1.0))
    else:
        font = 0.5
    bold = profile.bold_prefix_rate if block.is_bold else 1.0 - profile.bold_prefix_rate
    ital = profile.italic_rate if block.is_italic else 1.0 - profile.italic_rate
    return max(0.0, min(1.0, 0.5 * font + 0.25 * bold + 0.25 * ital))


# ---------------------------------------------------------------------------
# assemble_page_captions
# ---------------------------------------------------------------------------

_PANEL = re.compile(r"^\(?[A-Za-z]\)[\.\)]?\s|^\(?[a-z]\)")
_FOOTER = re.compile(
    r"©|copyright|all rights reserved|doi\s*:|10\.\d{4,9}/|^\s*\d+\s*$|"
    r"^\s*page\s+\d+\s*$",
    re.IGNORECASE,
)
_RAW_ADJACENT = frozenset({"figure_title", "table_title", "vision_footnote", "footnote"})


def _all_blocks(bundle: PageEvidenceBundle) -> tuple[EvidenceBlock, ...]:
    seen: dict[str, EvidenceBlock] = {}
    for b in (*bundle.text_blocks, *bundle.visual_blocks):
        seen.setdefault(b.block_id, b)
    return tuple(seen.values())


def _font_matches(a: float | None, b: float | None) -> bool:
    return a is not None and b is not None and abs(a - b) <= max(0.5, 0.05 * max(a, b))


_END_TERMINATED_RE = re.compile(
    r"(?:[.。?!]|(?:doi\s*:|https?://)\S+)\s*$",
    re.IGNORECASE,
)


def _is_body_prose_blocker(
    cand: EvidenceBlock, head: EvidenceBlock, profile: CaptionStyleProfile
) -> bool:
    """True when ``cand`` is main-body prose rather than a caption continuation."""
    rl = (cand.raw_label or "").strip().lower()
    if _role(cand) not in _BODY_ROLES or rl in ("figure_title", "table_title"):
        return False
    ct = str(cand.text or "").strip()
    if head.font_size is not None and cand.font_size is not None:
        if float(cand.font_size) > float(head.font_size) + 0.4:
            return True
    if (
        profile.modal_body_font_size is not None
        and profile.modal_caption_font_size is not None
        and profile.modal_body_font_size > profile.modal_caption_font_size + 0.4
        and _font_matches(cand.font_size, profile.modal_body_font_size)
        and not _font_matches(cand.font_size, profile.modal_caption_font_size)
    ):
        return True
    if len(ct) >= 450 and not _PANEL.match(ct) and not _font_matches(cand.font_size, head.font_size):
        return True
    return False


def _cue(block: EvidenceBlock, head: EvidenceBlock, profile: CaptionStyleProfile) -> bool:
    t = str(block.text or "").strip()
    if not t:
        return False
    if _is_body_prose_blocker(block, head, profile):
        return False
    if t[0].islower() or _PANEL.match(t):
        return True
    return _font_matches(block.font_size, head.font_size) or _font_matches(
        block.font_size, profile.modal_caption_font_size
    )

def _gap(a: BBox, b: BBox) -> float:
    dx = max(0.0, max(a.x0 - b.x1, b.x0 - a.x1))
    dy = max(0.0, max(a.y0 - b.y1, b.y0 - a.y1))
    return hypot(dx, dy) if dx and dy else max(dx, dy)


def _union(blocks: Sequence[EvidenceBlock]) -> BBox:
    first = blocks[0].bbox
    return BBox(
        min(b.bbox.x0 for b in blocks), min(b.bbox.y0 for b in blocks),
        max(b.bbox.x1 for b in blocks), max(b.bbox.y1 for b in blocks),
        space=first.space,
    )


def _hoverlap(a: BBox, b: BBox) -> float:
    inter = max(0.0, min(a.x1, b.x1) - max(a.x0, b.x0))
    denom = min(a.width, b.width)
    return inter / denom if denom > 0 else 0.0


def _caption_like(text: str) -> bool:
    t = text.strip()
    if len(t) < 20 or _FOOTER.search(t) or len(t.split()) <= 3:
        return False
    return True


def assemble_page_captions(
    bundle: PageEvidenceBundle,
    asset_proposals: Sequence[AssetProposal],
    style_profile: CaptionStyleProfile,
    *,
    repeating_chrome_keys: AbstractSet[tuple[int, str]] = frozenset(),
) -> tuple[CaptionUnit, ...]:
    _asset_block_ids = {str(bid) for a in asset_proposals for bid in a.source_block_ids}
    blocks = [
        b for b in _all_blocks(bundle)
        if not b.is_visual and str(b.text or "").strip()
        and str(b.block_id) not in _asset_block_ids
        and (bundle.page, b.block_id) not in repeating_chrome_keys
        and (int(b.page), b.block_id) not in repeating_chrome_keys
        and not (
            (_role(b) in _HEADING_EXCLUDE_ROLES or (b.seed_role or "").strip().lower() in _HEADING_EXCLUDE_ROLES)
            and _role(b) not in _CAPTION_ROLES
        )
    ]
    assets = [a for a in asset_proposals if int(a.page) == bundle.page]
    refs = {b.block_id: parse_caption_ref(b.text) for b in blocks}

    # --- non-siloed candidate intake ---
    reason: dict[str, str] = {}
    _PANEL_SUBTITLE_RE = re.compile(r"^(?:\([a-zA-Z0-9]{1,3}\)|[A-Z]\s+[A-Z][a-z]+)")
    _TABLE_FOOTNOTE_RE = re.compile(
        r"^(?:continuous\s+variables|values\s+are\s+(?:presented|expressed|shown)|data\s+are\s+(?:presented|expressed|shown)|abbreviations?\s*[:.]|note[s]?\s*[:.]|(?:[\*†‡§]|\$\s*\^?\{?[\*†‡§]\}\s*\$)\s*p\s*[<≤>≥=]|[A-Z][A-Za-z0-9+/\-]{1,10}(?:\s+[A-Z][A-Za-z0-9+/\-]{1,10})?\s+(?:indicates|denotes|represents|stands\s+for)\b)",
        re.I,
    )
    _BARE_SUBPANEL_REF_RE = re.compile(
        r"^\s*(?:fig(?:ure|\.)?|table|tab\.?)\s*\d+\s*[-–—]?\s*[A-Za-z]\s*\.?\s*$",
        re.I,
    )
    full_formal_nums: set[tuple[str, int]] = set()
    for b in blocks:
        r_b = refs[b.block_id]
        if r_b is not None and r_b.number is not None and len(str(b.text or "").strip()) >= 25 and not _BARE_SUBPANEL_REF_RE.match(str(b.text or "").strip()):
            full_formal_nums.add((r_b.kind, r_b.number))

    for b in blocks:
        bt = str(b.text or "").strip()
        r_b = refs[b.block_id]
        if r_b is not None:
            if _BARE_SUBPANEL_REF_RE.match(bt) and (
                r_b.number is not None and (r_b.kind, r_b.number) in full_formal_nums
            ):
                continue
            reason[b.block_id] = "ref"
        elif bt.startswith(("-", "◇", "◆", "○", "●", "■", "□", "•", "▪", "☑", "☐")) or any(
            ch in bt for ch in ("🔍", "🔗", "●", "■", "▲", "▼", "◆", "◇", "☑")
        ):
            continue
        elif len(bt) < 12 or _TABLE_FOOTNOTE_RE.match(bt):
            continue
        elif _role(b) == "figure_inner_text" and _PANEL_SUBTITLE_RE.match(bt):
            continue
        elif (b.raw_label or "").strip().lower() == "footnote" and bundle.page == 1 and re.search(
            r"university|hospital|college|department\s+of|institute\s+of|\bemail\b|@", bt, re.I
        ):
            continue
        elif _role(b) in _CAPTION_ROLES and (
            len(bt) >= 25 or _caption_like(bt)
        ):
            reason[b.block_id] = "role"
        elif (b.raw_label or "").strip().lower() in _RAW_ADJACENT and _caption_like(bt) \
                and len(bt) >= 25 \
                and any(_gap(b.bbox, a.bbox) <= 0.10 for a in assets):
            reason[b.block_id] = "adjacent"
    candidates = [b for b in blocks if b.block_id in reason]

    # --- Pattern 3 protection: short top label + bottom description stay split ---
    short_labels = [
        b for b in candidates
        if refs[b.block_id] is not None and len(str(b.text).strip()) <= 24
    ]
    protected: set[str] = set()
    for b in candidates:
        if refs[b.block_id] is not None or len(str(b.text).strip()) < 25:
            continue
        t = str(b.text).strip()
        for a in assets:
            if b.bbox.y0 >= a.bbox.y1 - 0.001 and _gap(b.bbox, a.bbox) <= 0.25 and any(
                lab.block_id != b.block_id and _gap(lab.bbox, a.bbox) <= 0.25
                for lab in short_labels
            ):
                protected.add(b.block_id)
                break
        if b.block_id not in protected and not t[0].islower() and not _PANEL.match(t):
            for lab in short_labels:  # fallback: label directly above, no asset given
                if 0 <= b.bbox.y0 - lab.bbox.y1 <= 0.20 and _hoverlap(lab.bbox, b.bbox) >= 0.45:
                    protected.add(b.block_id)
                    break

    used: set[str] = set()

    # Heads in reading order; horizontal (Pattern 2) before vertical (Pattern 1).
    heads = sorted(
        (b for b in candidates if refs[b.block_id] is not None),
        key=lambda b: (b.bbox.y0, b.bbox.x0, b.block_id),
    )
    units_blocks: list[tuple[EvidenceBlock, ...]] = []

    for head in heads:
        if head.block_id in used:
            continue
        members = [head]
        used.add(head.block_id)
        # Pattern 2: horizontal 2-column continuation
        if head.bbox.x1 <= 0.54:
            left_t = str(head.text).strip()
            terminated = bool(_END_TERMINATED_RE.search(left_t))
            has_wide_asset = (not assets) or any(
                (a.bbox.width >= 0.48 or (a.bbox.x0 < 0.48 and a.bbox.x1 > 0.52))
                and _gap(head.bbox, a.bbox) <= 0.16
                for a in assets
            )
            best: EvidenceBlock | None = None
            best_key: tuple[float, float, str] | None = None
            for r in blocks:
                if r.block_id in used or refs[r.block_id] is not None or r.block_id in protected:
                    continue
                if r.bbox.x0 < 0.46 or abs(r.bbox.y0 - head.bbox.y0) > 0.025:
                    continue
                r_is_body = _role(r) in _BODY_ROLES and (r.raw_label or "").strip().lower() not in (
                    "figure_title",
                    "table_title",
                )
                if r_is_body and (not has_wide_asset or _is_body_prose_blocker(r, head, style_profile)):
                    continue
                rt = str(r.text).strip()
                cue = (not terminated) or rt[0].islower() or bool(_PANEL.match(rt)) \
                    or _font_matches(r.font_size, head.font_size) \
                    or _font_matches(r.font_size, style_profile.modal_caption_font_size)
                if not cue:
                    continue
                if r.block_id not in reason and not _cue(r, head, style_profile):
                    continue
                wall = any(
                    o.block_id not in (head.block_id, r.block_id) and _role(o) in _BODY_ROLES
                    and o.bbox.x0 >= head.bbox.x1 - 0.001 and o.bbox.x1 <= r.bbox.x0 + 0.001
                    and min(o.bbox.y1, r.bbox.y1) - max(o.bbox.y0, head.bbox.y0) > 0
                    for o in blocks
                )
                if wall:
                    continue
                key = (abs(r.bbox.y0 - head.bbox.y0), r.bbox.x0, r.block_id)
                if best_key is None or key < best_key:
                    best, best_key = r, key
            if best is not None:
                members.append(best)
                used.add(best.block_id)
        units_blocks.append(tuple(members))

    # Pattern 1: vertical stacked continuation (chainable)
    grown: list[tuple[EvidenceBlock, ...]] = []
    for members in units_blocks:
        head = members[0]
        members = list(members)
        while True:
            box = _union(members)
            best = None
            best_key = None
            last_txt = str(members[-1].text or "").strip()
            last_terminated = bool(_END_TERMINATED_RE.search(last_txt))
            for r in blocks:
                if r.block_id in used or refs[r.block_id] is not None or r.block_id in protected:
                    continue
                v_gap = r.bbox.y0 - box.y1
                if not (0.0 <= v_gap <= 0.035) or _hoverlap(box, r.bbox) < 0.45:
                    continue
                rt = str(r.text or "").strip()
                if len(rt) < 10 and _PANEL_SUBTITLE_RE.match(rt):
                    continue
                if _is_body_prose_blocker(r, head, style_profile):
                    continue
                if last_terminated and _role(r) in _BODY_ROLES and (r.raw_label or "").strip().lower() not in ("figure_title", "table_title") and not _PANEL.match(rt) and not rt.lower().startswith(("abbreviations", "note:", "notes:")):
                    continue
                if not _cue(r, head, style_profile):
                    continue
                key = (v_gap, r.bbox.y0, r.bbox.x0, r.block_id)
                if best_key is None or key < best_key:
                    best, best_key = r, key
            if best is None:
                break
            members.append(best)
            used.add(best.block_id)
        grown.append(tuple(members))

    for b in candidates:  # remaining singles (incl. protected + unnumbered)
        if b.block_id not in used:
            grown.append((b,))
            used.add(b.block_id)

    def sort_key(unit_blocks: tuple[EvidenceBlock, ...]) -> tuple[float, float, str]:
        box = _union(unit_blocks)
        return (box.y0, box.x0, unit_blocks[0].block_id)

    grown.sort(key=sort_key)
    out: list[CaptionUnit] = []
    for idx, members in enumerate(grown):
        head = members[0]
        ref = refs[head.block_id]
        # Keep formal caption head strictly first; sort continuation tails cleanly.
        if ref is not None:
            ordered = (head, *members[1:])
        elif len(members) > 1 and _is_horizontal(members):
            ordered = tuple(sorted(members, key=lambda b: (b.bbox.y0, b.bbox.x0, b.block_id)))
        else:
            ordered = members
        if ref is not None:
            slot, formal = "primary_caption", True
        elif head.block_id in protected or reason.get(head.block_id) == "adjacent":
            slot, formal = "secondary_description", False
        else:
            slot, formal = "primary_caption", False
        score = sum(score_style_consistency(b, style_profile) for b in ordered) / len(ordered)
        out.append(CaptionUnit(
            caption_id=f"cap_p{bundle.page}_{idx}",
            page=bundle.page,
            bbox=_union(ordered),
            source_block_ids=tuple(b.block_id for b in ordered),
            text=" ".join(str(b.text).strip() for b in ordered),
            caption_ref=ref,
            slot_hint=slot,
            is_formal=formal,
            style_consistency=max(0.0, min(1.0, score)),
        ))
    return tuple(out)


def _is_horizontal(members: Sequence[EvidenceBlock]) -> bool:
    if len(members) < 2:
        return False
    a, b = members[0], members[1]
    return a.bbox.x1 <= 0.54 and b.bbox.x0 >= 0.46 and abs(a.bbox.y0 - b.bbox.y0) <= 0.025
