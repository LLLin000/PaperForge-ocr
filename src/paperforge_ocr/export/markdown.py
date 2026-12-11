"""Pure L5 GFM Markdown projection from L4 IR and inventories (Principle A5).

Strict purity guarantees:
- NEVER mutates input blocks, inventories, or metadata mappings.
- NEVER reorders blocks (trusts pre-ordered blocks from ``layout.ordering``).
- NEVER alters committed block roles, zones, or ownership claims.
- Emits clean standard GitHub-Flavored Markdown (GFM) with ZERO Obsidian
  ``![[...]]`` wikilinks and ZERO ``[!NOTE]`` / ``[!info]`` callouts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from html import unescape
from typing import Any

from paperforge_ocr.ir.layers import (
    MarkdownExport,
    ResolvedDocument,
    ResolvedFigure,
    ResolvedTable,
)
from paperforge_ocr.materialization.math_text import normalize_ocr_math_text
from paperforge_ocr.materialization.table_format import table_html_to_lines

_CONSUMED_FRONTMATTER_ROLES: frozenset[str] = frozenset(
    {
        "paper_title",
        "authors",
        "doi",
        "affiliation",
        "email",
        "correspondence",
        "keywords",
    }
)

_NON_RENDER_ROLES: frozenset[str] = frozenset(
    {
        "noise",
        "page_header",
        "page_footer",
        "watermark",
        "frontmatter_noise",
        "frontmatter_heading",
        "frontmatter_support",
        "non_body_insert",
        "author_bio_asset",
        "formula_number",
        "ocr_raw_error",
        "unknown_structural",
        "abstract_heading",
        "abstract_body",
        "footnote",
        "table_html",
        "table_caption_candidate",
        "figure_asset",
        "table_asset",
        "media_asset",
        "figure_inner_text",
    }
)

_HEADING_ROLE_DEPTHS: dict[str, int] = {
    "section_heading": 0,
    "subsection_heading": 1,
    "sub_subsection_heading": 2,
}

_RE_TABLE_TAG = re.compile(r"<table[^>]*>.*?</table>", re.DOTALL | re.IGNORECASE)
_RE_TR = re.compile(r"<tr[^>]*>(.*?)</tr>", re.DOTALL | re.IGNORECASE)
_RE_CELL = re.compile(r"<t([dh])[^>]*>(.*?)</t\1>", re.DOTALL | re.IGNORECASE)
_RE_HEADING_NUM_DEPTH = re.compile(r"^\s*(\d+(?:\.\d+)*)")


@dataclass(frozen=True, slots=True)
class RenderOutput:
    """Pure projection result including GFM Markdown and render-map audit events."""

    markdown: str
    heading_events: list[dict[str, Any]] = field(default_factory=list)
    emitted_block_events: list[dict[str, Any]] = field(default_factory=list)
    figure_refs: list[dict[str, Any]] = field(default_factory=list)
    table_refs: list[dict[str, Any]] = field(default_factory=list)
    asset_refs: tuple[str, ...] = ()
    block_count: int = 0

    def to_markdown_export(self, doc_id: str) -> MarkdownExport:
        """Convert to frozen L5 ``MarkdownExport`` IR."""
        return MarkdownExport(
            doc_id=doc_id,
            markdown=self.markdown,
            asset_refs=self.asset_refs,
            block_count=self.block_count,
        )


def _get(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _page_block_key(page: Any, block_id: Any) -> tuple[int | None, str] | None:
    if block_id is None or block_id == "":
        return None
    pg = int(page) if page is not None else None
    return (pg, str(block_id))


def _heading_number_depth(text: str) -> int:
    match = _RE_HEADING_NUM_DEPTH.match(text.strip())
    if not match:
        return 0
    return match.group(1).count(".") + 1


def _display_heading_text(block: Mapping[str, Any], text: str) -> str:
    marker_type = str(((block.get("marker_signature") or {}).get("type")) or "none")
    match = re.match(r"^(\d+)\s+(.+)$", text.strip())
    if marker_type == "heading_numbered" and match:
        return f"{match.group(1)}. {match.group(2)}"
    return text


def _html_table_to_gfm(html_text: str) -> list[str]:
    """Convert an HTML ``<table>`` snippet into clean GFM pipe-table lines."""
    rows_raw = _RE_TR.findall(html_text)
    parsed_rows: list[list[str]] = []
    for row in rows_raw:
        cells = [
            normalize_ocr_math_text(
                " ".join(unescape(re.sub(r"<[^>]+>", " ", body)).split())
            ).replace("|", "\\|")
            for _tag, body in _RE_CELL.findall(row)
        ]
        if any(cells):
            parsed_rows.append(cells)
    if not parsed_rows:
        return [normalize_ocr_math_text(ln) for ln in table_html_to_lines(html_text) if ln.strip()]

    max_cols = max(len(r) for r in parsed_rows)
    if max_cols <= 1:
        return [" ".join(r).strip() for r in parsed_rows if any(c.strip() for c in r)]

    normalized = [r + [""] * (max_cols - len(r)) for r in parsed_rows]
    lines = ["| " + " | ".join(normalized[0]) + " |", "| " + " | ".join("---" for _ in range(max_cols)) + " |"]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return lines


def _figure_label(fig: Mapping[str, Any]) -> str:
    display_label = fig.get("display_label")
    if display_label:
        return str(display_label)
    fig_num = fig.get("figure_number")
    if fig_num is not None:
        return f"Figure {fig_num}"
    fig_id = str(fig.get("figure_id") or "")
    if fig_id.startswith(("unresolved_cluster_", "cluster_")):
        return "Unresolved Figure Candidate"
    if fig_id.startswith("orphan_"):
        return "Orphan Media"
    m = re.search(r"\d+", fig_id)
    if m:
        return f"Figure {int(m.group())}"
    return "Figure"


def _table_label(tbl: Mapping[str, Any]) -> str:
    formal_num = tbl.get("formal_table_number") or tbl.get("table_number")
    if formal_num is not None:
        return f"Table {formal_num}"
    tbl_id = str(tbl.get("table_id") or "")
    m = re.search(r"\d+", tbl_id)
    if m:
        return f"Table {int(m.group())}"
    return "Table"


def render_figure_markdown(
    figure: Mapping[str, Any] | ResolvedFigure,
    *,
    asset_prefix: str = "assets/figures",
) -> str:
    """Render a single figure entity as clean GFM Markdown."""
    if isinstance(figure, ResolvedFigure):
        fig_dict: dict[str, Any] = {
            "figure_id": figure.figure_id,
            "figure_number": figure.figure_number,
            "page": figure.page,
            "caption": figure.caption_text,
            "image_path": figure.image_path,
        }
    else:
        fig_dict = dict(figure)

    fig_id = str(fig_dict.get("figure_id") or "figure")
    label = _figure_label(fig_dict)
    image_ref = str(
        fig_dict.get("image_ref")
        or fig_dict.get("image_relpath")
        or fig_dict.get("image_path")
        or f"{asset_prefix.rstrip('/')}/{fig_id}.jpg"
    )
    caption = str(fig_dict.get("caption") or fig_dict.get("caption_text") or fig_dict.get("text") or "").strip()
    was_cropped = bool(fig_dict.get("was_cropped", True))

    parts: list[str] = [f"### {label}", ""]
    if was_cropped and image_ref:
        parts.append(f"![{label}]({image_ref})")
        parts.append("")
    if caption:
        parts.append(normalize_ocr_math_text(caption))
        parts.append("")
    if fig_dict.get("page"):
        parts.append(f"*Page {fig_dict['page']}*")
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def render_table_markdown(
    table: Mapping[str, Any] | ResolvedTable,
    *,
    asset_prefix: str = "assets/tables",
) -> str:
    """Render a single table entity as clean GFM Markdown."""
    if isinstance(table, ResolvedTable):
        tbl_dict: dict[str, Any] = {
            "table_id": table.table_id,
            "table_number": table.table_number,
            "page": table.page,
            "caption": table.caption_text,
            "html_content": table.html_content,
            "has_asset": bool(table.asset_block_ids),
        }
    else:
        tbl_dict = dict(table)

    tbl_id = str(tbl_dict.get("table_id") or "table")
    label = _table_label(tbl_dict)
    image_ref = str(
        tbl_dict.get("image_ref")
        or tbl_dict.get("image_relpath")
        or tbl_dict.get("image_path")
        or f"{asset_prefix.rstrip('/')}/{tbl_id}.jpg"
    )
    caption = str(tbl_dict.get("caption") or tbl_dict.get("caption_text") or "").strip()
    html_body = str(tbl_dict.get("html_content") or tbl_dict.get("assistive_text") or "").strip()
    has_image = bool(tbl_dict.get("was_cropped") or tbl_dict.get("has_asset"))

    parts: list[str] = [f"### {label}", ""]
    if has_image and image_ref:
        parts.append(f"![{label}]({image_ref})")
        parts.append("")
    if caption:
        parts.append(normalize_ocr_math_text(caption))
        parts.append("")
    if html_body:
        if html_body.lower().startswith("<table"):
            gfm_lines = _html_table_to_gfm(html_body)
            if gfm_lines:
                parts.extend(gfm_lines)
                parts.append("")
        else:
            parts.append(normalize_ocr_math_text(html_body))
            parts.append("")
    note_texts = [normalize_ocr_math_text(str(t)) for t in (tbl_dict.get("note_texts") or ()) if t]
    if note_texts:
        for nt in note_texts:
            parts.append(f"> {nt}")
        parts.append("")
    if tbl_dict.get("page"):
        parts.append(f"*Page {tbl_dict['page']}*")
        parts.append("")
    return "\n".join(parts).strip() + "\n"


def build_render_map(
    heading_events: Sequence[Mapping[str, Any]] | RenderOutput,
    emitted_block_events: Sequence[Mapping[str, Any]] | None = None,
    *,
    figure_refs: Sequence[Mapping[str, Any]] | None = None,
    table_refs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build deterministic ``render-map.json`` payload from render events."""
    if isinstance(heading_events, RenderOutput):
        return {
            "schema_version": "1.0.0",
            "headings": [dict(h) for h in heading_events.heading_events],
            "emitted_blocks": [dict(b) for b in heading_events.emitted_block_events],
            "figures": [dict(f) for f in heading_events.figure_refs],
            "tables": [dict(t) for t in heading_events.table_refs],
        }
    return {
        "schema_version": "1.0.0",
        "headings": [dict(h) for h in heading_events],
        "emitted_blocks": [dict(b) for b in (emitted_block_events or ())],
        "figures": [dict(f) for f in (figure_refs or ())],
        "tables": [dict(t) for t in (table_refs or ())],
    }


def _resolved_doc_to_inputs(
    doc: ResolvedDocument,
) -> tuple[list[dict[str, Any]], dict[str, Any], dict[str, Any]]:
    blocks = [
        {
            "block_id": blk.block_id,
            "page": blk.page,
            "text": blk.text,
            "role": blk.role.value,
            "zone": blk.zone.value,
            "reading_order": blk.reading_order,
            "_object_owner_id": blk.owner_id,
            "_object_owner_family": blk.owner_family,
            "_object_association_reason": blk.association_reason,
            "_object_consumed": blk.consumed,
            "heading_level": blk.heading_level,
            "render_default": blk.role.value not in _NON_RENDER_ROLES,
        }
        for blk in doc.blocks
    ]
    figures = {
        "matched_figures": [
            {
                "figure_id": fig.figure_id,
                "figure_number": fig.figure_number,
                "page": fig.page,
                "legend_block_id": fig.legend_block_id,
                "asset_block_ids": list(fig.asset_block_ids),
                "inner_text_block_ids": list(fig.inner_text_block_ids),
                "text": fig.caption_text,
                "image_path": fig.image_path,
                "association_status": fig.status,
            }
            for fig in doc.figures
        ]
    }
    tables = {
        "tables": [
            {
                "table_id": tbl.table_id,
                "table_number": tbl.table_number,
                "page": tbl.page,
                "caption_block_id": tbl.caption_block_id,
                "asset_block_ids": list(tbl.asset_block_ids),
                "caption_text": tbl.caption_text,
                "assistive_text": tbl.html_content or "",
                "has_asset": bool(tbl.asset_block_ids),
            }
            for tbl in doc.tables
        ]
    }
    return blocks, figures, tables


def _collect_frontmatter_lines(
    blocks: Sequence[Mapping[str, Any]],
    resolved_metadata: Mapping[str, Any],
    frontmatter: Mapping[str, Any],
) -> tuple[str, list[str]]:
    def _meta_val(key: str) -> Any:
        raw = resolved_metadata.get(key)
        if isinstance(raw, Mapping):
            return raw.get("value", "")
        return raw if raw is not None else ""

    title = str(_meta_val("title") or frontmatter.get("title") or "").strip()
    authors_display = str(resolved_metadata.get("authors_display") or "").strip()
    if not authors_display:
        authors_val = _meta_val("authors")
        if isinstance(authors_val, Sequence) and not isinstance(authors_val, str):
            authors_display = ", ".join(str(a) for a in authors_val if a)
        elif authors_val:
            authors_display = str(authors_val)
        elif frontmatter.get("authors_text"):
            authors_display = str(frontmatter["authors_text"]).strip()

    journal = str(_meta_val("journal") or "").strip()
    year = _meta_val("year")
    doi = str(_meta_val("doi") or "").strip()
    if not doi:
        doi_cands = frontmatter.get("doi_candidates") or ()
        if doi_cands:
            doi = str(doi_cands[0]).strip()

    affiliations: list[str] = []
    emails: list[str] = []
    keywords: list[str] = []
    seen: set[str] = set()
    for blk in blocks:
        role = str(blk.get("role") or "")
        if role not in _CONSUMED_FRONTMATTER_ROLES:
            continue
        txt = normalize_ocr_math_text(str(blk.get("text") or "").strip())
        if not txt:
            continue
        key = txt.lower()
        if key in seen:
            continue
        seen.add(key)
        if role == "paper_title" and not title:
            title = txt
        elif role == "authors" and not authors_display:
            authors_display = txt
        elif role == "affiliation":
            affiliations.append(txt)
        elif role in {"email", "correspondence"}:
            emails.append(txt)
        elif role == "doi" and not doi:
            low = txt.lower()
            if low.startswith(("doi:", "doi ")) or ("/" in txt and "\n" not in txt):
                doi = txt
        elif role == "keywords":
            cleaned_kw = re.sub(r"^(?:keywords?|key\s+words?|index\s+terms?|关键词|关键字)\s*[:：]?\s*", "", txt, flags=re.I).strip()
            if cleaned_kw:
                keywords.append(cleaned_kw)

    meta_lines: list[str] = []
    if authors_display:
        meta_lines.append(f"- **Authors:** {authors_display}")
    if journal:
        meta_lines.append(f"- **Journal:** {journal}")
    if year:
        meta_lines.append(f"- **Year:** {year}")
    if doi:
        meta_lines.append(f"- **DOI:** {doi}")
    for kw in keywords:
        meta_lines.append(f"- **Keywords:** {kw}")
    for aff in affiliations:
        meta_lines.append(f"- **Affiliation:** {aff}")
    for email in emails:
        meta_lines.append(f"- **Email:** {email}")
    return title, meta_lines


def _determine_emitted_as(role: str) -> str:
    emitted_map = {
        "body_paragraph": "body",
        "abstract_body": "abstract",
        "backmatter_body": "backmatter",
        "tail_candidate_body": "body",
        "structured_insert": "structured_insert",
        "callout_box": "callout_box",
        "non_body_insert": "structured_insert",
        "backmatter_boundary_heading": "backmatter_heading",
        "backmatter_heading": "backmatter_heading",
        "reference_heading": "heading",
        "reference_item": "reference",
    }
    return emitted_map.get(role, "other")


def _build_consumed_lookup(
    figure_inventory: Mapping[str, Any],
    table_inventory: Mapping[str, Any],
    reader_payload: Mapping[str, Any],
    blocks: Sequence[Mapping[str, Any]],
) -> tuple[set[tuple[int | None, str]], set[str]]:
    consumed_keys: set[tuple[int | None, str]] = set()
    consumed_unkeyed: set[str] = set()

    valid_page_blocks: set[tuple[int, str]] = set()
    for b in blocks:
        bid = b.get("block_id")
        pg = b.get("page")
        if bid is not None and pg is not None:
            valid_page_blocks.add((int(pg), str(bid)))

    def _add_on_candidate_pages(cid: Any, candidate_pages: Sequence[Any]) -> None:
        if cid is None or cid == "":
            return
        cid_str = str(cid)
        ordered_pages: list[int] = []
        seen_pages: set[int] = set()
        for pg in candidate_pages:
            if pg is None:
                continue
            pg_int = int(pg)
            if pg_int not in seen_pages:
                seen_pages.add(pg_int)
                ordered_pages.append(pg_int)
        if not ordered_pages:
            consumed_unkeyed.add(cid_str)
            return
        for pg_int in ordered_pages:
            if (pg_int, cid_str) in valid_page_blocks:
                consumed_keys.add((pg_int, cid_str))
                return
        key = _page_block_key(ordered_pages[0], cid_str)
        if key:
            consumed_keys.add(key)

    for fig in figure_inventory.get("matched_figures") or ():
        if fig.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        lpg = fig.get("legend_page") or fig.get("page")
        lbid = fig.get("legend_block_id")
        known_legend_ids: set[str] = set()
        for _lb in (
            *([lbid] if lbid is not None and lbid != "" else ()),
            *(fig.get("legend_block_ids") or ()),
            *(fig.get("caption_block_ids") or ()),
        ):
            if _lb is None or _lb == "":
                continue
            known_legend_ids.add(str(_lb))
            key = _page_block_key(lpg, _lb)
            if key:
                consumed_keys.add(key)
        matched_asset_ids: set[str] = set()
        asset_pages: list[Any] = []
        for asset in fig.get("matched_assets") or ():
            if not isinstance(asset, Mapping):
                continue
            abid = asset.get("block_id")
            apg = asset.get("page") if asset.get("page") is not None else lpg
            if apg is not None:
                asset_pages.append(apg)
            if abid is not None and abid != "":
                matched_asset_ids.add(str(abid))
                key = _page_block_key(apg, abid)
                if key:
                    consumed_keys.add(key)
        fig_pages = [*asset_pages, fig.get("page"), lpg]
        for iid in fig.get("inner_text_block_ids") or ():
            _add_on_candidate_pages(iid, fig_pages)
        for cid in fig.get("consumed_block_ids") or ():
            if cid is None or cid == "":
                continue
            cid_str = str(cid)
            if cid_str in matched_asset_ids or cid_str in known_legend_ids:
                continue
            _add_on_candidate_pages(cid_str, fig_pages)

    for tbl in table_inventory.get("tables") or ():
        tpg = tbl.get("page")
        cap_bid = tbl.get("caption_block_id")
        known_caption_ids: set[str] = set()
        for _cb in (
            *([cap_bid] if cap_bid is not None and cap_bid != "" else ()),
            *(tbl.get("caption_block_ids") or ()),
        ):
            if _cb is None or _cb == "":
                continue
            known_caption_ids.add(str(_cb))
            key = _page_block_key(tpg, _cb)
            if key:
                consumed_keys.add(key)
        asset_bid = tbl.get("asset_block_id")
        asset_pg = tbl.get("asset_page")
        seg_pages: list[Any] = []
        known_asset_ids: set[str] = set()
        for seg in tbl.get("segments") or ():
            if not isinstance(seg, Mapping):
                continue
            spg = seg.get("page") if seg.get("page") is not None else tpg
            if spg is not None:
                seg_pages.append(spg)
            sbid = seg.get("asset_block_id")
            if sbid is not None and sbid != "":
                known_asset_ids.add(str(sbid))
                key = _page_block_key(spg, sbid)
                if key:
                    consumed_keys.add(key)
        if asset_bid is not None and asset_bid != "":
            eff_apg = asset_pg if asset_pg is not None else (seg_pages[0] if seg_pages else tpg)
            known_asset_ids.add(str(asset_bid))
            key = _page_block_key(eff_apg, asset_bid)
            if key:
                consumed_keys.add(key)
        note_pages = [asset_pg, *seg_pages, tpg]
        for nid in tbl.get("note_block_ids") or ():
            _add_on_candidate_pages(nid, note_pages)
        tbl_pages = [tpg, asset_pg, *seg_pages]
        for cid in tbl.get("consumed_block_ids") or ():
            if cid is None or cid == "":
                continue
            cid_str = str(cid)
            if cid_str in known_asset_ids or cid_str in known_caption_ids:
                continue
            _add_on_candidate_pages(cid_str, tbl_pages)

    for item in reader_payload.get("consumed_caption_block_ids") or ():
        if isinstance(item, Mapping):
            key = _page_block_key(item.get("page"), item.get("block_id"))
            if key:
                consumed_keys.add(key)
        elif item is not None and item != "":
            consumed_unkeyed.add(str(item))

    return consumed_keys, consumed_unkeyed


def render_fulltext_markdown(
    document: ResolvedDocument | Sequence[Mapping[str, Any]] | None = None,
    *,
    structured_blocks: Sequence[Mapping[str, Any]] | None = None,
    resolved_metadata: Mapping[str, Any] | None = None,
    figure_inventory: Mapping[str, Any] | None = None,
    table_inventory: Mapping[str, Any] | None = None,
    page_count: int | None = None,
    document_structure: Any = None,
    reader_payload: Mapping[str, Any] | None = None,
    frontmatter: Mapping[str, Any] | None = None,
    return_events: bool = False,
) -> str | RenderOutput:
    """Purely project L4 blocks & inventories to clean standard GFM Markdown.

    Preserves exact input block ordering and NEVER mutates any input block or
    inventory dict (Principle A5).
    """
    if isinstance(document, ResolvedDocument):
        doc_blocks, doc_figs, doc_tbls = _resolved_doc_to_inputs(document)
        blocks_in: Sequence[Mapping[str, Any]] = structured_blocks if structured_blocks is not None else doc_blocks
        fig_inv: Mapping[str, Any] = figure_inventory if figure_inventory is not None else doc_figs
        tbl_inv: Mapping[str, Any] = table_inventory if table_inventory is not None else doc_tbls
    elif document is not None:
        blocks_in = structured_blocks if structured_blocks is not None else document
        fig_inv = figure_inventory or {}
        tbl_inv = table_inventory or {}
    else:
        blocks_in = structured_blocks or ()
        fig_inv = figure_inventory or {}
        tbl_inv = table_inventory or {}

    meta_in = resolved_metadata or {}
    fm_in = frontmatter or {}
    reader_in = reader_payload or {}

    lines: list[str] = []
    heading_events: list[dict[str, Any]] = []
    emitted_block_events: list[dict[str, Any]] = []
    figure_refs: list[dict[str, Any]] = []
    table_refs: list[dict[str, Any]] = []
    asset_refs: list[str] = []
    emitted_order = 0

    def _record_block_event(
        blk: Mapping[str, Any],
        line_start: int,
        line_end: int,
        emitted_as: str,
    ) -> None:
        nonlocal emitted_order
        emitted_block_events.append(
            {
                "emitted_order": emitted_order,
                "line_start": line_start,
                "line_end": line_end,
                "page": blk.get("page"),
                "block_id": blk.get("block_id"),
                "role": str(blk.get("role") or ""),
                "emitted_as": emitted_as,
            }
        )
        emitted_order += 1

    # 1. Title & clean folded GFM frontmatter metadata block (NO [!info] callouts)
    title, meta_lines = _collect_frontmatter_lines(blocks_in, meta_in, fm_in)
    if title:
        lines.append(f"# {title}")
        lines.append("")
    if meta_lines:
        lines.append("<details>")
        lines.append("<summary>Document Metadata</summary>")
        lines.append("")
        lines.extend(meta_lines)
        lines.append("")
        lines.append("</details>")
        lines.append("")

    # 2. Abstract section (pure read-only projection)
    abstract_blocks: list[Mapping[str, Any]] = []
    abs_span = getattr(document_structure, "abstract_span", None) if document_structure is not None else None
    if isinstance(document_structure, Mapping):
        abs_span = document_structure.get("abstract_span")
    if isinstance(abs_span, Mapping):
        by_id: dict[Any, Mapping[str, Any]] = {}
        for b in blocks_in:
            bid = b.get("block_id")
            if bid is not None:
                by_id[bid] = b
                by_id[str(bid)] = b
                by_id[f"p{int(b.get('page') or 0)}:{bid}"] = b
        ids = [abs_span.get("heading_block_id"), *(abs_span.get("body_block_ids") or ())]
        abstract_blocks = [by_id[i] for i in ids if i and i in by_id]

    if not abstract_blocks:
        abstract_blocks = [
            b
            for b in blocks_in
            if str(b.get("role") or "") in {"abstract_heading", "abstract_body"}
            and b.get("render_default", True)
        ]

    abstract_keys = {
        k
        for b in abstract_blocks
        if (k := _page_block_key(b.get("page"), b.get("block_id"))) is not None
    }
    abstract_heading_id = abs_span.get("heading_block_id") if isinstance(abs_span, Mapping) else None

    if abstract_blocks:
        lines.append("## Abstract")
        lines.append("")
        for blk in abstract_blocks:
            bid = blk.get("block_id")
            pg = blk.get("page")
            blk_role = str(blk.get("role") or "")
            qual_id = f"p{int(pg or 0)}:{bid}" if bid is not None and pg is not None else None
            if blk_role == "abstract_heading" or (
                abstract_heading_id is not None and (bid == abstract_heading_id or qual_id == abstract_heading_id)
            ):
                continue
            if (
                not blk.get("render_default", True)
                or blk_role in (_NON_RENDER_ROLES - {"abstract_body"})
                or blk_role in _CONSUMED_FRONTMATTER_ROLES
            ):
                continue
            txt = str(blk.get("text") or "").strip()
            if not txt or txt.startswith(("\u2022", "- ")):
                continue
            start_ln = len(lines)
            for ln in normalize_ocr_math_text(txt).splitlines():
                if ln.strip():
                    lines.append(ln)
            lines.append("")
            _record_block_event(blk, start_ln, len(lines), "abstract")

    # 3. Build read-only figure & table lookup tables
    consumed_keys, consumed_unkeyed = _build_consumed_lookup(fig_inv, tbl_inv, reader_in, blocks_in)

    matched_figures: list[dict[str, Any]] = []
    figures_by_page: dict[int, list[dict[str, Any]]] = {}
    figure_by_legend_key: dict[tuple[int | None, str], dict[str, Any]] = {}
    for idx, fig in enumerate(fig_inv.get("matched_figures") or ()):
        if fig.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        if fig.get("settlement_type") == "cross_page_reservation" and not fig.get("matched_assets"):
            continue
        fig_id = str(fig.get("figure_id") or f"figure_{idx + 1:03d}")
        if fig_id.startswith("unmatched_legend_"):
            continue
        pg = int(fig.get("page") or 1)
        item = {
            "figure_id": fig_id,
            "figure_number": fig.get("figure_number"),
            "display_label": fig.get("display_label"),
            "page": pg,
            "caption": str(fig.get("text") or fig.get("caption_text") or fig.get("caption") or "").strip(),
            "image_ref": str(fig.get("image_path") or f"assets/figures/{fig_id}.jpg"),
            "was_cropped": bool(fig.get("matched_assets") or fig.get("cluster_bbox") or fig.get("image_path")),
        }
        matched_figures.append(item)
        figures_by_page.setdefault(pg, []).append(item)
        lkey = _page_block_key(fig.get("legend_page") or pg, fig.get("legend_block_id"))
        if lkey is not None:
            figure_by_legend_key[lkey] = item

    unresolved_by_page: dict[int, list[dict[str, Any]]] = {}
    for idx, cl in enumerate(fig_inv.get("unresolved_clusters") or ()):
        cid = str(cl.get("cluster_id") or f"unresolved_cluster_{idx + 1:03d}")
        pg = int(cl.get("page") or 1)
        unresolved_by_page.setdefault(pg, []).append(
            {
                "figure_id": cid,
                "display_label": "Unresolved Figure Candidate",
                "page": pg,
                "caption": "",
                "image_ref": f"assets/figures/{cid}.jpg",
                "was_cropped": True,
            }
        )

    tables_by_page: dict[int, list[dict[str, Any]]] = {}
    table_by_caption_key: dict[tuple[int | None, str], dict[str, Any]] = {}
    for idx, tbl in enumerate(tbl_inv.get("tables") or ()):
        tbl_id = str(tbl.get("table_id") or f"table_{idx + 1:03d}")
        pg = int(tbl.get("page") or 1)
        item = {
            "table_id": tbl_id,
            "table_number": tbl.get("formal_table_number") or tbl.get("table_number"),
            "page": pg,
            "caption": str(tbl.get("caption_text") or tbl.get("caption") or "").strip(),
            "html_content": str(tbl.get("assistive_text") or tbl.get("html_content") or "").strip(),
            "note_texts": list(tbl.get("note_texts") or ()),
            "has_asset": bool(tbl.get("has_asset")),
            "image_ref": f"assets/tables/{tbl_id}.jpg",
        }
        tables_by_page.setdefault(pg, []).append(item)
        ckey = _page_block_key(pg, tbl.get("caption_block_id"))
        if ckey is not None:
            table_by_caption_key[ckey] = item

    emitted_fig_ids: set[str] = set()
    emitted_tbl_ids: set[str] = set()

    def _emit_figure(fig_item: Mapping[str, Any]) -> None:
        fid = str(fig_item["figure_id"])
        if fid in emitted_fig_ids:
            return
        emitted_fig_ids.add(fid)
        label = _figure_label(fig_item)
        img_ref = str(fig_item["image_ref"])
        cap = str(fig_item.get("caption") or "").strip()
        if fig_item.get("was_cropped", True):
            lines.append(f"![{label}]({img_ref})")
            lines.append("")
            asset_refs.append(img_ref)
        if cap:
            lines.append(normalize_ocr_math_text(cap))
            lines.append("")
        figure_refs.append(
            {
                "figure_id": fid,
                "figure_number": fig_item.get("figure_number"),
                "page": fig_item.get("page"),
                "asset_ref": img_ref,
            }
        )

    def _emit_table(tbl_item: Mapping[str, Any]) -> None:
        tid = str(tbl_item["table_id"])
        if tid in emitted_tbl_ids:
            return
        emitted_tbl_ids.add(tid)
        label = _table_label(tbl_item)
        img_ref = str(tbl_item["image_ref"])
        cap = str(tbl_item.get("caption") or "").strip()
        html_body = str(tbl_item.get("html_content") or "").strip()
        if cap:
            lines.append(f"**{normalize_ocr_math_text(cap)}**")
            lines.append("")
        if tbl_item.get("has_asset"):
            lines.append(f"![{label}]({img_ref})")
            lines.append("")
            asset_refs.append(img_ref)
        if html_body:
            if html_body.lower().startswith("<table"):
                gfm_rows = _html_table_to_gfm(html_body)
                if gfm_rows:
                    lines.extend(gfm_rows)
                    lines.append("")
            else:
                lines.append(normalize_ocr_math_text(html_body))
                lines.append("")
        for nt in tbl_item.get("note_texts") or ():
            if nt:
                lines.append(f"> {normalize_ocr_math_text(str(nt))}")
        if tbl_item.get("note_texts"):
            lines.append("")
        table_refs.append(
            {
                "table_id": tid,
                "table_number": tbl_item.get("table_number"),
                "page": tbl_item.get("page"),
                "asset_ref": img_ref if tbl_item.get("has_asset") else None,
            }
        )

    def _emit_page_remaining_objects(pg: int) -> None:
        for fig_item in figures_by_page.get(pg, ()):
            _emit_figure(fig_item)
        for cl_item in unresolved_by_page.get(pg, ()):
            _emit_figure(cl_item)
        for tbl_item in tables_by_page.get(pg, ()):
            _emit_table(tbl_item)

    min_heading_depth = min(
        (
            _HEADING_ROLE_DEPTHS[str(b.get("role") or "")]
            for b in blocks_in
            if str(b.get("role") or "") in _HEADING_ROLE_DEPTHS
        ),
        default=0,
    )

    all_pages = sorted({int(b.get("page") or 0) for b in blocks_in if b.get("page") is not None})
    max_page = max(all_pages) if all_pages else 0
    effective_pages = page_count if page_count is not None else max_page
    current_page: int | None = None
    emitted_pages: set[int] = set()

    # 4. Pure sequential block projection (ZERO reordering, ZERO role mutation)
    for block in blocks_in:
        role = str(block.get("role") or "")
        block_page = block.get("page")
        pg_int = int(block_page) if block_page is not None else None
        block_id = block.get("block_id")
        bkey = _page_block_key(pg_int, block_id)

        if pg_int is not None and pg_int != current_page:
            if current_page is not None:
                _emit_page_remaining_objects(current_page)
                emitted_pages.add(current_page)
            start_pg = (current_page or 0) + 1
            for missing_pg in range(start_pg, pg_int):
                lines.append(f"<!-- page {missing_pg} -->")
                lines.append("")
                _emit_page_remaining_objects(missing_pg)
                emitted_pages.add(missing_pg)
            current_page = pg_int
            lines.append(f"<!-- page {pg_int} -->")
            lines.append("")
            emitted_pages.add(pg_int)

        # Inline object emission at caption position before checking consumed skip
        if role in {"figure_caption", "figure_caption_candidate"} and bkey is not None and bkey in figure_by_legend_key:
            start_ln = len(lines)
            _emit_figure(figure_by_legend_key[bkey])
            if len(lines) > start_ln:
                _record_block_event(block, start_ln, len(lines), "figure_caption")
            continue
        if role == "table_caption" and bkey is not None and bkey in table_by_caption_key:
            start_ln = len(lines)
            _emit_table(table_by_caption_key[bkey])
            if len(lines) > start_ln:
                _record_block_event(block, start_ln, len(lines), "table_caption")
            continue

        # Never emit inner_text or consumed blocks (Design Rule 3)
        if role == "figure_inner_text" or block.get("_object_consumed"):
            continue
        if role in _CONSUMED_FRONTMATTER_ROLES:
            continue
        if bkey is not None and bkey in consumed_keys:
            continue
        if block_id is not None and str(block_id) in consumed_unkeyed:
            continue
        if bkey is not None and bkey in abstract_keys:
            continue
        if role not in {"structured_insert", "callout_box"} and not block.get("render_default", True):
            if not (role == "figure_caption_candidate" and not block.get("_object_owner_id")):
                continue
        if role in _NON_RENDER_ROLES:
            continue

        raw_text = str(block.get("text") or "")
        text = normalize_ocr_math_text(raw_text)
        text = _RE_TABLE_TAG.sub("", text).strip()
        if not text:
            continue

        if role in {"backmatter_heading", "backmatter_boundary_heading", "reference_heading"}:
            if role == "reference_heading" and pg_int is not None:
                _emit_page_remaining_objects(pg_int)
            start_ln = len(lines)
            lines.append(f"## {text}")
            lines.append("")
            heading_events.append(
                {
                    "line_number": start_ln + 1,
                    "markdown_level": 2,
                    "title": text,
                    "page": pg_int,
                    "block_id": block_id,
                    "emitted_order": emitted_order,
                }
            )
            _record_block_event(block, start_ln, len(lines), _determine_emitted_as(role))
        elif role in _HEADING_ROLE_DEPTHS:
            display = _display_heading_text(block, text)
            depth = _HEADING_ROLE_DEPTHS[role]
            num_depth = _heading_number_depth(display)
            if num_depth > 0:
                depth = max(depth, min_heading_depth + num_depth - 1)
            level = min(6, 2 + max(0, depth - min_heading_depth))
            prefix = "#" * level
            start_ln = len(lines)
            lines.append(f"{prefix} {display}")
            lines.append("")
            heading_events.append(
                {
                    "line_number": start_ln + 1,
                    "markdown_level": level,
                    "title": display,
                    "page": pg_int,
                    "block_id": block_id,
                    "emitted_order": emitted_order,
                }
            )
            _record_block_event(block, start_ln, len(lines), "heading")
        elif role in {"structured_insert", "callout_box"}:
            src_txt = str(block.get("_container_text") or raw_text).strip()
            if role == "callout_box":
                if src_txt.lower().startswith("<table"):
                    cb_lines = [f"> {ln}" for ln in _html_table_to_gfm(src_txt)]
                else:
                    raw_lines = [normalize_ocr_math_text(ln) for ln in src_txt.splitlines() if ln.strip()]
                    if len(raw_lines) >= 2:
                        cb_lines = [f"> **{raw_lines[0]}**", *(f"> {ln}" for ln in raw_lines[1:])]
                    elif len(raw_lines) == 1:
                        cb_lines = [f"> {raw_lines[0]}"]
                    else:
                        cb_lines = []
                if cb_lines:
                    start_ln = len(lines)
                    lines.extend(cb_lines)
                    lines.append("")
                    _record_block_event(block, start_ln, len(lines), "callout_box")
            else:
                if src_txt.lower().startswith("<table"):
                    insert_lines = _html_table_to_gfm(src_txt)
                else:
                    raw_lines = [normalize_ocr_math_text(ln) for ln in src_txt.splitlines() if ln.strip()]
                    if len(raw_lines) >= 2:
                        insert_lines = [f"> **{raw_lines[0]}**", *(f"> {ln}" for ln in raw_lines[1:])]
                    elif len(raw_lines) == 1:
                        insert_lines = [f"> {raw_lines[0]}"]
                    else:
                        insert_lines = []
                if insert_lines:
                    start_ln = len(lines)
                    for ln in insert_lines:
                        lines.append(f"> {ln}")
                    lines.append("")
                    _record_block_event(block, start_ln, len(lines), "structured_insert")
        elif role == "table_caption":
            if pg_int is not None and tables_by_page.get(pg_int):
                next_tbl = next((t for t in tables_by_page[pg_int] if t["table_id"] not in emitted_tbl_ids), None)
                if next_tbl is not None:
                    _emit_table(next_tbl)
                    continue
            start_ln = len(lines)
            lines.append(f"**{text}**")
            lines.append("")
            _record_block_event(block, start_ln, len(lines), "other")
        else:
            start_ln = len(lines)
            lines.append(text)
            lines.append("")
            _record_block_event(block, start_ln, len(lines), _determine_emitted_as(role))

    if current_page is not None:
        _emit_page_remaining_objects(current_page)
        emitted_pages.add(current_page)

    for pg in range(1, effective_pages + 1):
        if pg in emitted_pages:
            continue
        if (
            figures_by_page.get(pg)
            or unresolved_by_page.get(pg)
            or tables_by_page.get(pg)
        ):
            lines.append(f"<!-- page {pg} -->")
            lines.append("")
            _emit_page_remaining_objects(pg)

    markdown = "\n".join(lines).strip() + "\n" if lines else ""
    if return_events:
        return RenderOutput(
            markdown=markdown,
            heading_events=heading_events,
            emitted_block_events=emitted_block_events,
            figure_refs=figure_refs,
            table_refs=table_refs,
            asset_refs=tuple(asset_refs),
            block_count=len(emitted_block_events),
        )
    return markdown
