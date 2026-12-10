"""FigureCorpus and FigureCandidateIndex domain objects."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from paperforge_ocr.association._helpers import match_role, resolve_arbiter_method, resource_page
from paperforge_ocr.association.figures.scoring import (
    build_candidate_figure_groups_from_assets,
    build_composite_parent_figure_groups_visual_only,
    extract_base_figure_number,
    extract_figure_number,
    identify_bundle_source_legend_ids,
    is_figure_continuation_caption,
    is_formal_legend,
    is_previous_page_legend_locator,
    is_single_narrow_sidecar_caption,
    same_page_narrow_caption_column,
)

_SUBPANEL_MICRO_LABEL_PATTERN = re.compile(
    r"^\s*(?:Fig(?:ure)?\.?)\s*(\d+)\s*\.?\s*[a-z]\s*$",
    flags=re.IGNORECASE,
)

_SPLIT_CAPTION_PANEL_CONTINUATION_PATTERN = re.compile(
    r"^\s*(?:[A-Z]\s*(?:and|&|[-–—,])\s*[A-Z]\s*[,.:]|"
    r"\([a-zA-Z](?:\s*[-–—,]\s*[a-zA-Z])?\)\s+[A-Z])",
)

def _dominant_font_size(block: dict[str, Any]) -> float | None:
    counts: dict[float, int] = {}
    for sp in block.get("span_metadata") or []:
        if not isinstance(sp, dict):
            continue
        sz = sp.get("size", sp.get("font_size"))
        if sz is None:
            continue
        try:
            sz_f = float(sz)
        except (TypeError, ValueError):
            continue
        _sz_key = round(sz_f, 2)
        counts[_sz_key] = counts.get(_sz_key, 0) + max(len(str(sp.get("text") or "").strip()), 1)
    return max(counts, key=lambda k: counts[k]) if counts else None


def _has_bold_italic_style(block: dict[str, Any]) -> bool:
    for sp in block.get("span_metadata") or []:
        if not isinstance(sp, dict):
            continue
        if sp.get("is_bold") or sp.get("is_italic"):
            return True
        font = str(sp.get("font") or "").lower()
        if "bold" in font or "italic" in font or "oblique" in font:
            return True
    return False


@dataclass
class FigureCorpus:
    """Immutable facts extracted from structured blocks."""

    blocks: list[dict[str, Any]]
    page_width: float
    raw_legends: list[dict[str, Any]] = field(default_factory=list)
    raw_assets: list[dict[str, Any]] = field(default_factory=list)
    locator_candidates: list[dict[str, Any]] = field(default_factory=list)
    page_layouts: dict[int, Any] = field(default_factory=dict)

    @classmethod
    def from_blocks(cls, blocks: list[dict[str, Any]], page_width: float = 1200.0) -> FigureCorpus:
        raw_legends = [
            b for b in blocks if match_role(b) in {"figure_caption", "figure_caption_candidate"}
        ]
        raw_assets = [
            b for b in blocks if match_role(b) in {"figure_asset", "media_asset"}
        ]
        locator_candidates = [
            b for b in raw_legends if is_previous_page_legend_locator(b)
        ]
        return cls(
            blocks=list(blocks),
            page_width=page_width,
            raw_legends=raw_legends,
            raw_assets=raw_assets,
            locator_candidates=locator_candidates,
            page_layouts={},
        )


@dataclass
class FigureCandidateIndex:
    """Derived hypotheses and candidates built from a FigureCorpus."""

    formal_legends: list[dict[str, Any]]
    held_legends: list[dict[str, Any]]
    rejected_legends: list[dict[str, Any]]
    deduped_legends: list[dict[str, Any]]
    candidate_groups: list[dict[str, Any]]
    competing_caption_pages: set[int]
    sidecar_candidates: dict[int, list[dict[str, Any]]]
    bundle_source_legend_ids: set[str]
    locator_candidates: list[dict[str, Any]]
    composite_parent_candidates: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def from_corpus(
        cls, corpus: FigureCorpus, *, arbiter: Any = None
    ) -> FigureCandidateIndex:
        bp = None
        if arbiter is not None and getattr(arbiter, "mode", "off") == "hybrid":
            get_bp = resolve_arbiter_method(arbiter, "get_blueprint")
            if get_bp is not None:
                bp = get_bp()

        non_fig_icons = getattr(bp, "non_figure_icon_keys", None) if bp is not None else None
        if non_fig_icons:
            kept_assets = []
            for a in corpus.raw_assets:
                akey = (resource_page(a) or 0, str(a.get("block_id", "")))
                if akey in non_fig_icons:
                    a["_non_body_media"] = True
                    continue
                kept_assets.append(a)
            corpus.raw_assets = kept_assets

        is_masquerading = getattr(bp, "is_body_prose_masquerading_as_caption", None) if bp is not None else None
        formal_legends = [
            b
            for b in corpus.raw_legends
            if is_formal_legend(str(b.get("text", "")), b, corpus.page_width)
            and not (callable(is_masquerading) and is_masquerading(b))
        ]

        full_fig_nums_by_page: dict[int, set[int]] = {}
        for leg in formal_legends:
            txt = str(leg.get("text", "")).strip()
            pg = resource_page(leg) or 0
            if len(txt) >= 25 and not _SUBPANEL_MICRO_LABEL_PATTERN.match(txt):
                fnum = extract_figure_number(txt)
                if fnum is not None:
                    full_fig_nums_by_page.setdefault(pg, set()).add(fnum)

        filtered_formal: list[dict[str, Any]] = []
        for leg in formal_legends:
            txt = str(leg.get("text", "")).strip()
            pg = resource_page(leg) or 0
            m_micro = _SUBPANEL_MICRO_LABEL_PATTERN.match(txt)
            if m_micro and int(m_micro.group(1)) in full_fig_nums_by_page.get(pg, set()):
                leg["_subpanel_micro_label"] = True
                continue
            filtered_formal.append(leg)

        # Split caption continuation merge (e.g. "Fig. 3 ..." followed by "A and B, ..." or lowercase wrap)
        merged_continuations: set[int] = set()
        for idx, leg in enumerate(filtered_formal):
            txt = str(leg.get("text", "")).strip()
            if not txt or extract_figure_number(txt) is not None:
                continue
            is_panel_cont = bool(_SPLIT_CAPTION_PANEL_CONTINUATION_PATTERN.match(txt))
            is_cap_role = (
                str(leg.get("raw_label") or "").lower() == "figure_title"
                or match_role(leg) == "figure_caption"
            )
            if not is_panel_cont and not is_cap_role:
                continue
            pg = resource_page(leg) or 0
            bb = leg.get("bbox") or leg.get("block_bbox") or []
            if len(bb) < 4:
                continue
            ph = float(leg.get("page_height") or 1600.0)
            best_parent: dict[str, Any] | None = None
            best_gap = max(65.0, ph * 0.041) if ph > 10.0 else 0.041
            min_vgap = -max(8.0, ph * 0.005) if ph > 10.0 else -0.005
            for cand in filtered_formal:
                if cand is leg or (resource_page(cand) or 0) != pg:
                    continue
                if extract_figure_number(str(cand.get("text", ""))) is None:
                    continue
                if not is_panel_cont:
                    cand_txt = str(cand.get("text") or "").rstrip()
                    if not (txt[0].islower() or not cand_txt.endswith((".", "!", "?", "。", ")", "]"))):
                        continue
                cbb = cand.get("bbox") or cand.get("block_bbox") or []
                if len(cbb) < 4:
                    continue
                v_gap = float(bb[1]) - float(cbb[3])
                if not (min_vgap <= v_gap <= best_gap):
                    continue
                h_ov = max(0.0, min(float(bb[2]), float(cbb[2])) - max(float(bb[0]), float(cbb[0])))
                min_w = max(1e-6, min(float(bb[2] - bb[0]), float(cbb[2] - cbb[0])))
                if h_ov / min_w >= 0.45:
                    best_gap = v_gap
                    best_parent = cand
            if best_parent is not None:
                best_parent["text"] = f"{str(best_parent.get('text', '')).rstrip()}\n{txt}"
                best_parent.setdefault("_merged_caption_continuation_ids", []).append(leg.get("block_id"))
                leg["_split_caption_continuation_of"] = best_parent.get("block_id")
                merged_continuations.add(idx)

        formal_legends = [leg for idx, leg in enumerate(filtered_formal) if idx not in merged_continuations]

        # Split-caption continuation from non-formal blocks directly below a numbered caption.
        _body_fs_cache: dict[int, float | None] = {}

        def _page_body_fs(pg_no: int) -> float | None:
            if pg_no not in _body_fs_cache:
                sizes = sorted(
                    s
                    for b in corpus.blocks
                    if resource_page(b) == pg_no
                    and match_role(b) == "body_paragraph"
                    and (s := _dominant_font_size(b)) is not None
                )
                _body_fs_cache[pg_no] = sizes[len(sizes) // 2] if sizes else None
            return _body_fs_cache[pg_no]

        _merged_obj_ids: set[int] = set()
        for parent in list(formal_legends):
            if extract_figure_number(str(parent.get("text", ""))) is None:
                continue
            pg = resource_page(parent) or 0
            pbb = parent.get("bbox") or parent.get("block_bbox") or []
            if len(pbb) < 4:
                continue
            ph = float(parent.get("page_height") or 1600.0)
            max_gap = 0.025 * ph
            min_gap = -0.005 * ph
            fs_cap = _dominant_font_size(parent)
            body_fs = _page_body_fs(pg)
            cap_bold_italic = _has_bold_italic_style(parent)
            cur_bottom = float(pbb[3])
            cands = sorted(
                (
                    b
                    for b in corpus.blocks
                    if resource_page(b) == pg
                    and b is not parent
                    and not b.get("_split_caption_continuation_of")
                    and match_role(b)
                    in {"body_paragraph", "figure_caption", "figure_caption_candidate"}
                ),
                key=lambda b: float((b.get("bbox") or b.get("block_bbox") or [0, 0, 0, 0])[1]),
            )
            for cand in cands:
                ctxt = str(cand.get("text") or "").strip()
                if not ctxt or extract_figure_number(ctxt) is not None:
                    continue
                cbb = cand.get("bbox") or cand.get("block_bbox") or []
                if len(cbb) < 4:
                    continue
                v_gap = float(cbb[1]) - cur_bottom
                if v_gap > max_gap:
                    break
                if v_gap < min_gap:
                    continue
                h_ov = max(0.0, min(float(cbb[2]), float(pbb[2])) - max(float(cbb[0]), float(pbb[0])))
                min_w = max(1e-6, min(float(cbb[2] - cbb[0]), float(pbb[2] - pbb[0])))
                if h_ov / min_w < 0.55:
                    continue
                fs_next = _dominant_font_size(cand)
                font_match = (
                    fs_cap is not None
                    and fs_next is not None
                    and abs(fs_next - fs_cap) <= 0.6
                    and (cap_bold_italic or (body_fs is not None and fs_cap < body_fs))
                )
                if not (ctxt[0].islower() or font_match):
                    continue
                parent["text"] = f"{str(parent.get('text', '')).rstrip()}\n{ctxt}"
                parent.setdefault("_merged_caption_continuation_ids", []).append(cand.get("block_id"))
                cand["_split_caption_continuation_of"] = parent.get("block_id")
                _merged_obj_ids.add(id(cand))
                cur_bottom = float(cbb[3])
        if _merged_obj_ids:
            formal_legends = [leg for leg in formal_legends if id(leg) not in _merged_obj_ids]

        for leg in formal_legends:
            text = str(leg.get("text", ""))
            if is_figure_continuation_caption(text):
                leg["_figure_continuation"] = True
                leg["_continuation_base_number"] = extract_base_figure_number(text)
        rejected_legends = [b for b in corpus.raw_legends if b not in formal_legends]
        candidate_groups = build_candidate_figure_groups_from_assets(
            corpus.raw_assets,
            corpus.blocks,
            formal_legends,
            page_width=corpus.page_width,
            arbiter=arbiter,
        )
        competing_caption_pages = {
            pg
            for leg in formal_legends
            if (pg := resource_page(leg)) is not None
            and extract_figure_number(str(leg.get("text", ""))) is not None
        }

        sidecar_candidates: dict[int, list[dict[str, Any]]] = {}
        legends_by_page: dict[int, list[dict[str, Any]]] = {}
        for leg in formal_legends:
            legends_by_page.setdefault(resource_page(leg) or 0, []).append(leg)
        for sp, spl in legends_by_page.items():
            narrow_set = same_page_narrow_caption_column(spl, corpus.page_width)
            if len(narrow_set) >= 2:
                sidecar_candidates[sp] = narrow_set

        # Single-caption sidecar rescue: narrow caption row-coupled with an un-overlapped image
        for sp, spl in legends_by_page.items():
            if sp in sidecar_candidates:
                continue
            for leg in spl:
                if is_single_narrow_sidecar_caption(
                    leg, corpus.raw_assets, page_width=corpus.page_width
                ):
                    sidecar_candidates[sp] = [leg]
                    break

        bundle_source_legend_ids = identify_bundle_source_legend_ids(
            formal_legends, corpus.raw_assets
        )
        composite_parent_candidates = build_composite_parent_figure_groups_visual_only(
            candidate_groups,
            corpus.raw_assets,
            corpus.blocks,
            corpus.page_width,
        )
        return cls(
            formal_legends=formal_legends,
            held_legends=[],
            rejected_legends=rejected_legends,
            deduped_legends=formal_legends,
            candidate_groups=candidate_groups,
            competing_caption_pages=competing_caption_pages,
            sidecar_candidates=sidecar_candidates,
            bundle_source_legend_ids=bundle_source_legend_ids,
            locator_candidates=corpus.locator_candidates,
            composite_parent_candidates=composite_parent_candidates,
        )
