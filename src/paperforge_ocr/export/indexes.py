"""Pure L5 document indexes: role index, structure tree, and lightweight frontmatter."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.layers import ResolvedDocument

_AUTHOR_SUPERSCRIPT_RE = re.compile(r"\$\s*\^\{[^}]*\}")

_BODY_ROLES = frozenset(
    {
        "body_paragraph",
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_body",
        "abstract_heading",
        "introduction_heading",
    }
)

_NON_BODY_PREAMBLE_ROLES = frozenset(
    {
        "paper_title",
        "authors",
        "affiliation",
        "frontmatter_noise",
        "frontmatter_support",
        "noise",
        "abstract_body",
        "abstract_heading",
        "reference_item",
        "reference_heading",
    }
)


def _blocks_from_input(
    blocks_or_doc: ResolvedDocument | Sequence[Mapping[str, Any]],
    *,
    doc_id: str = "",
) -> tuple[str, list[dict[str, Any]]]:
    if isinstance(blocks_or_doc, ResolvedDocument):
        resolved_doc_id = doc_id or blocks_or_doc.doc_id
        rows = [
            {
                "doc_id": resolved_doc_id,
                "page": b.page,
                "block_id": b.block_id,
                "role": b.role.value,
                "text": b.text,
            }
            for b in blocks_or_doc.blocks
        ]
        return resolved_doc_id, rows
    rows = [dict(b) for b in blocks_or_doc]
    inferred_id = doc_id or (str(rows[0].get("doc_id") or rows[0].get("paper_id") or "") if rows else "")
    return inferred_id, rows


def _name_likeness_score(text: str) -> int:
    if not text:
        return 0
    score = 0
    if text.count(",") >= 1:
        score += text.count(",")
    if re.search(r"[A-Z][a-z]+,\s+[A-Z]", text):
        score += 3
    if re.search(r"\band\b\s+[A-Z]", text):
        score += 2
    if re.search(r"[*†‡§¶#]", text):
        score += 1
    low = text.lower()
    if any(kw in low for kw in ("university", "department", "institute", "college", "school of")):
        score -= 5
    return score


def extract_frontmatter_candidates(
    source: ResolvedDocument | Sequence[Mapping[str, Any]] | Path,
) -> dict[str, Any]:
    """Lightweight Zotero-free projection of title, authors, affiliations, and DOIs."""
    if isinstance(source, Path):
        if not source.is_file():
            return {"title": None, "authors_text": None, "authors": [], "doi_candidates": []}
        loaded: list[dict[str, Any]] = []
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                loaded.append(obj)
        rows = loaded
    else:
        _, rows = _blocks_from_input(source)

    candidates: dict[str, Any] = {
        "title": None,
        "authors_text": None,
        "authors": [],
        "doi_candidates": [],
        "affiliation_blocks": [],
        "keywords": [],
        "frontmatter_headings": [],
    }

    for block in rows:
        role = str(block.get("role") or "")
        text = str(block.get("text") or "").strip()
        if not text:
            continue
        if role == "paper_title" and not candidates["title"]:
            candidates["title"] = text
        elif role == "authors":
            if block.get("_non_body_insert"):
                continue
            if candidates["authors_text"] is None or _name_likeness_score(text) > _name_likeness_score(
                candidates["authors_text"]
            ):
                candidates["authors_text"] = text
        elif role == "affiliation":
            candidates["affiliation_blocks"].append(text)
        elif role == "doi":
            candidates["doi_candidates"].append(text)
        elif role == "keywords":
            candidates["keywords"].append(text)
        elif role == "frontmatter_heading":
            candidates["frontmatter_headings"].append(text)

    if candidates["authors_text"]:
        cleaned = str(candidates["authors_text"]).replace("\n", " ")
        names: list[str] = []
        for part in re.split(r"[,;]", cleaned):
            name = _AUTHOR_SUPERSCRIPT_RE.sub("", part).strip()
            name = re.sub(r"\s+", " ", name)
            if name and len(name) > 2 and not re.match(r"^[\d\s]+$", name):
                names.append(name)
        candidates["authors"] = names

    return candidates


def build_role_index(
    structured_blocks: ResolvedDocument | Sequence[Mapping[str, Any]],
    resolved_metadata: Mapping[str, Any] | None = None,
    *,
    doc_id: str = "",
) -> dict[str, list[dict[str, Any]]]:
    """Group committed blocks into canonical role buckets (body, captions, tables, references)."""
    resolved_doc_id, rows = _blocks_from_input(structured_blocks, doc_id=doc_id)
    meta = resolved_metadata or {}

    body: list[dict[str, Any]] = []
    captions: list[dict[str, Any]] = []
    tables: list[dict[str, Any]] = []
    references: list[dict[str, Any]] = []
    all_blocks: list[dict[str, Any]] = []

    for block in rows:
        role = str(block.get("role") or "")
        entry = {
            "doc_id": block.get("doc_id") or block.get("paper_id") or resolved_doc_id,
            "page": int(block.get("page") or 0),
            "block_id": block.get("block_id", ""),
            "role": role,
            "text": str(block.get("text") or ""),
        }
        all_blocks.append(entry)
        if role in _BODY_ROLES:
            body.append(entry)
        elif role == "figure_caption":
            captions.append(entry)
        elif role == "table_caption":
            tables.append(entry)
        elif role in ("reference_item", "reference_heading"):
            references.append(entry)

    metadata_index: list[dict[str, Any]] = []
    for key in ("title", "authors", "doi", "journal", "year"):
        raw = meta.get(key)
        value = raw.get("value", "") if isinstance(raw, Mapping) else raw
        if not value and key == "title":
            value = meta.get("title") or ""
        if not value and key == "authors":
            value = meta.get("authors_text") or ""
        if value:
            metadata_index.append(
                {
                    "doc_id": resolved_doc_id,
                    "page": 0,
                    "block_id": f"meta_{key}",
                    "role": f"metadata_{key}",
                    "text": str(value),
                }
            )

    return {
        "body": body,
        "captions": captions,
        "tables": tables,
        "metadata": metadata_index,
        "references": references,
        "all_blocks": all_blocks,
    }


def _qualify_block_id(page: Any, block_id: Any) -> str | None:
    if block_id is None or block_id == "":
        return None
    bid_str = str(block_id)
    if bid_str.startswith("p") and ":" in bid_str and bid_str[1 : bid_str.index(":")].isdigit():
        return bid_str
    return f"p{page}:{bid_str}" if page is not None else None


def build_structure_tree(
    heading_events: Sequence[Mapping[str, Any]],
    emitted_block_events: Sequence[Mapping[str, Any]],
    structured_blocks: ResolvedDocument | Sequence[Mapping[str, Any]],
    *,
    doc_id: str = "",
) -> dict[str, Any]:
    """Build nested section hierarchy from heading events and emitted block events."""
    resolved_doc_id, rows = _blocks_from_input(structured_blocks, doc_id=doc_id)

    if not heading_events:
        block_ids = [
            q
            for q in (_qualify_block_id(b.get("page"), b.get("block_id")) for b in rows)
            if q is not None
        ]
        if block_ids:
            return {
                "doc_id": resolved_doc_id,
                "nodes": [
                    {
                        "node_id": "root",
                        "title": "",
                        "section_title": "",
                        "section_level": 0,
                        "level": 0,
                        "kind": "section",
                        "children": [],
                        "synthetic": True,
                        "own_block_ids": block_ids,
                        "subtree_block_ids": block_ids,
                    }
                ],
            }
        return {"doc_id": resolved_doc_id, "nodes": []}

    ordered_headings = sorted(heading_events, key=lambda h: int(h["emitted_order"]))
    root_nodes: list[dict[str, Any]] = []
    stack: list[dict[str, Any]] = []
    seen_node_ids: set[str] = set()

    for h in ordered_headings:
        base_id = f"sec:p{h['page']}:{h['block_id']}"
        node_id = base_id
        while node_id in seen_node_ids:
            node_id = f"{base_id}:order{h['emitted_order']}"
        seen_node_ids.add(node_id)

        node: dict[str, Any] = {
            "node_id": node_id,
            "kind": "section",
            "title": h["title"],
            "level": h["markdown_level"],
            "block_id": h["block_id"],
            "page": h["page"],
            "page_span": [h["page"], h["page"]],
            "own_block_ids": [],
            "subtree_block_ids": [],
            "children": [],
            "objects": [],
        }
        while stack and int(stack[-1]["level"]) >= int(h["markdown_level"]):
            stack.pop()
        if stack:
            stack[-1]["children"].append(node)
        else:
            root_nodes.append(node)
        stack.append(node)

    bounds_map: dict[str, tuple[int, float]] = {}
    for idx, h in enumerate(ordered_headings):
        next_sibling: float = float("inf")
        for h2 in ordered_headings[idx + 1 :]:
            if int(h2["markdown_level"]) <= int(h["markdown_level"]):
                next_sibling = float(h2["emitted_order"])
                break
        bounds_map[f"p{h['page']}:{h['block_id']}:{h['emitted_order']}"] = (
            int(h["emitted_order"]),
            next_sibling,
        )
        bounds_map.setdefault(
            f"p{h['page']}:{h['block_id']}",
            (int(h["emitted_order"]), next_sibling),
        )

    def _assign_intervals(node: dict[str, Any]) -> None:
        bounds = bounds_map.get(f"p{node['page']}:{node['block_id']}")
        if bounds is None:
            return
        start, end = bounds
        node["subtree_block_ids"] = [
            f"p{e['page']}:{e['block_id']}"
            for e in emitted_block_events
            if start <= int(e["emitted_order"]) < end
        ]
        for e in emitted_block_events:
            if start <= int(e["emitted_order"]) < end:
                pg = e.get("page")
                if pg is not None:
                    node["page_span"][0] = min(node["page_span"][0], pg)
                    node["page_span"][1] = max(node["page_span"][1], pg)
        for child in node["children"]:
            _assign_intervals(child)
        child_ids: set[str] = {f"p{node['page']}:{node['block_id']}"}
        for child in node["children"]:
            child_ids.update(child.get("subtree_block_ids", ()))
        node["own_block_ids"] = [bid for bid in node["subtree_block_ids"] if bid not in child_ids]

    for root in root_nodes:
        _assign_intervals(root)

    first_heading_order = int(ordered_headings[0]["emitted_order"])
    pre_body_events = [
        e
        for e in emitted_block_events
        if int(e["emitted_order"]) < first_heading_order
        and e.get("emitted_as") != "heading"
        and str(e.get("role") or "") not in _NON_BODY_PREAMBLE_ROLES
    ]
    if pre_body_events:
        first_event = pre_body_events[0]
        pre_ids = [f"p{e['page']}:{e['block_id']}" for e in pre_body_events]
        pre_pages = [int(e["page"]) for e in pre_body_events if e.get("page") is not None]
        anchor_pg = (
            int(first_event["page"])
            if first_event.get("page") is not None
            else (min(pre_pages) if pre_pages else 1)
        )
        first_pg = min(pre_pages) if pre_pages else anchor_pg
        last_pg = max(pre_pages) if pre_pages else first_pg
        root_nodes.insert(
            0,
            {
                "node_id": "sec:opening",
                "kind": "section",
                "title": "Opening",
                "level": 2,
                "block_id": first_event["block_id"],
                "page": anchor_pg,
                "page_span": [first_pg, last_pg],
                "synthetic": True,
                "own_block_ids": pre_ids,
                "subtree_block_ids": list(pre_ids),
                "children": [],
                "objects": [],
            },
        )

    return {"doc_id": resolved_doc_id, "nodes": root_nodes}
