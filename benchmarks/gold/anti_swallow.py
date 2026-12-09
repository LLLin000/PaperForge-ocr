"""Layer 1 Zero-API Anti-Swallow & Structural Integrity Gate + Arbiter Ablation.

Directly guards against silent structural drops before release:
  1. zero_swallowed_headings       - Headings must not be object-consumed or dropped.
  2. zero_cross_page_id_collision  - Object ownership on page P must not consume page Q != P.
  3. figure_caption_cardinality_guard - Distinct numbered captions on a page must not collapse.
  4. zero_silent_object_drop       - Numbered captions must not vanish without object or gap signal.
  5. page_body_retention_guard     - Non-chrome raw text on dense pages must not collapse in MD.
"""

from __future__ import annotations

import json
import re
import sys
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"

HEADING_ROLES = frozenset(
    {
        "section_heading",
        "subsection_heading",
        "sub_subsection_heading",
        "abstract_heading",
    }
)
PROSE_ROLES = HEADING_ROLES | frozenset(
    {
        "body_paragraph",
        "abstract_body",
        "backmatter_body",
        "reference_item",
    }
)
CHROME_LABELS = frozenset(
    {
        "header",
        "footer",
        "number",
        "aside_text",
        "footnote",
        "vision_footnote",
        "header_image",
        "footer_image",
        "formula_number",
    }
)
VISUAL_LABELS = frozenset({"image", "figure", "chart", "table"})

_RE_FIG_CAPTION = re.compile(
    r"^\s*(?:supplementary\s+|extended\s+data\s+)?fig(?:ure|\.)?\s*(?:([sS])[\s\-]*)?(\d+|[IVX]+)\b",
    re.IGNORECASE,
)
_RE_TBL_CAPTION = re.compile(
    r"^\s*(?:supplementary\s+)?(?:table|tbl\.?)\s*(?:([sS])[\s\-]*)?(\d+|[IVX]+)\b",
    re.IGNORECASE,
)


def _extract_caption_key(text: str, kind: str) -> str | None:
    pat = _RE_FIG_CAPTION if kind == "figure" else _RE_TBL_CAPTION
    m = pat.match(text or "")
    if not m:
        return None
    ns = "S" if m.group(1) else "M"
    return f"{ns}:{m.group(2).upper()}"


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            obj = json.loads(line)
            if isinstance(obj, dict):
                rows.append(obj)
    return rows


def audit_bundle_anti_swallow(
    bundle_dir: Path,
    *,
    paper_id: str = "",
    min_page_raw_chars: int = 300,
    min_page_retention_ratio: float = 0.25,
) -> dict[str, Any]:
    """Run all Layer 1 anti-swallow checks on a materialized PaperForge-ocr bundle."""
    root = bundle_dir / ".pfocr-bundle" if (bundle_dir / ".pfocr-bundle").is_dir() else bundle_dir
    blocks = _read_jsonl(root / "derived" / "blocks.structured.jsonl")
    if not blocks:
        blocks = _read_jsonl(bundle_dir / "structure" / "blocks.structured.jsonl")
    raw_blocks = _read_jsonl(bundle_dir / "canonical" / "blocks.raw.jsonl")
    if not raw_blocks:
        raw_blocks = _read_jsonl(root / "canonical" / "blocks.raw.jsonl")
    if not raw_blocks:
        raw_doc_p = root / "raw" / "raw_document.json"
        if raw_doc_p.is_file():
            raw_doc = json.loads(raw_doc_p.read_text(encoding="utf-8"))
            for pg in raw_doc.get("pages") or ():
                raw_blocks.extend(pg.get("blocks") or ())

    fig_inv_p = root / "derived" / "figure_inventory.json"
    if not fig_inv_p.is_file():
        fig_inv_p = bundle_dir / "structure" / "figure_inventory.json"
    tbl_inv_p = root / "derived" / "table_inventory.json"
    if not tbl_inv_p.is_file():
        tbl_inv_p = bundle_dir / "structure" / "table_inventory.json"
    rmap_p = root / "exports" / "render-map.json"
    if not rmap_p.is_file():
        rmap_p = bundle_dir / "render" / "render-map.json"
    fig_inv = json.loads(fig_inv_p.read_text(encoding="utf-8")) if fig_inv_p.is_file() else {}
    tbl_inv = json.loads(tbl_inv_p.read_text(encoding="utf-8")) if tbl_inv_p.is_file() else {}
    rmap = json.loads(rmap_p.read_text(encoding="utf-8")) if rmap_p.is_file() else {}

    emitted_keys = {
        (int(eb.get("page") or 0), str(eb.get("block_id") or ""))
        for eb in (rmap.get("emitted_blocks") or ())
        if isinstance(eb, Mapping) and eb.get("block_id") is not None
    }
    return audit_structured_payload_anti_swallow(
        blocks=blocks,
        raw_blocks=raw_blocks,
        fig_inv=fig_inv,
        tbl_inv=tbl_inv,
        emitted_keys=emitted_keys,
        paper_id=paper_id or bundle_dir.name,
        min_page_raw_chars=min_page_raw_chars,
        min_page_retention_ratio=min_page_retention_ratio,
    )


def audit_structured_payload_anti_swallow(
    *,
    blocks: Sequence[Mapping[str, Any]],
    raw_blocks: Sequence[Mapping[str, Any]] | None = None,
    fig_inv: Mapping[str, Any] | None = None,
    tbl_inv: Mapping[str, Any] | None = None,
    emitted_keys: set[tuple[int, str]],
    paper_id: str = "",
    min_page_raw_chars: int = 300,
    min_page_retention_ratio: float = 0.25,
) -> dict[str, Any]:
    """Run Layer 1 anti-swallow assertions on in-memory structured blocks & inventories."""
    fig_inv = fig_inv or {}
    tbl_inv = tbl_inv or {}

    # Map every object_id -> set of pages where that object actually owns assets/captions
    object_pages: dict[str, set[int]] = defaultdict(set)
    for fig in fig_inv.get("matched_figures") or ():
        if not isinstance(fig, Mapping):
            continue
        fid = str(fig.get("figure_id") or "")
        if not fid:
            continue
        if fig.get("page") is not None:
            object_pages[fid].add(int(fig.get("page") or 0))
        if fig.get("legend_page") is not None:
            object_pages[fid].add(int(fig.get("legend_page") or 0))
        for ma in fig.get("matched_assets") or ():
            if isinstance(ma, Mapping):
                object_pages[fid].add(int(ma.get("page") or fig.get("page") or 0))

    for tbl in tbl_inv.get("tables") or ():
        if not isinstance(tbl, Mapping):
            continue
        tid = str(tbl.get("table_id") or "")
        if not tid:
            continue
        if tbl.get("page") is not None:
            object_pages[tid].add(int(tbl.get("page") or 0))
        if tbl.get("asset_page") is not None:
            object_pages[tid].add(int(tbl.get("asset_page") or 0))
        for seg in tbl.get("segments") or ():
            if isinstance(seg, Mapping) and seg.get("page") is not None:
                object_pages[tid].add(int(seg.get("page") or 0))

    swallowed_headings: list[dict[str, Any]] = []
    cross_page_collisions: list[dict[str, Any]] = []
    page_fig_captions: dict[int, set[str]] = defaultdict(set)
    page_tbl_captions: dict[int, set[str]] = defaultdict(set)
    blocks_by_page: dict[int, list[Mapping[str, Any]]] = defaultdict(list)

    has_emitted_abstract_body = any(
        str(b.get("role") or "") == "abstract_body"
        and (int(b.get("page") or 0), str(b.get("block_id") or "")) in emitted_keys
        for b in blocks
    )

    for b in blocks:
        pg = int(b.get("page") or 0)
        bid = str(b.get("block_id") or "")
        role = str(b.get("role") or "")
        seed_role = str(b.get("seed_role") or "")
        text = str(b.get("text") or "")
        tlen = int(b.get("text_len") if b.get("text_len") is not None else len(text.strip()))
        blocks_by_page[pg].append(b)

        # 1. zero_swallowed_headings
        # `abstract_heading` is projected as synthetic `## Abstract` when abstract_body renders.
        exempt_frontmatter_roles = {
            "frontmatter_heading",
            "keywords",
            "frontmatter_support",
            "affiliation",
            "affiliations",
            "correspondence",
            "authors",
            "title",
        }
        is_body_heading = role in (HEADING_ROLES - {"abstract_heading"}) or (
            seed_role in (HEADING_ROLES - {"abstract_heading"})
            and role not in {"page_header", "page_footer", "noise", "watermark", "frontmatter_noise", "abstract_heading"}
            and not (role in exempt_frontmatter_roles and not bool(b.get("_object_consumed")))
        )
        is_abs_heading_swallowed = (
            role == "abstract_heading"
            and (bool(b.get("_object_consumed")) or not has_emitted_abstract_body)
        )
        if (is_body_heading and tlen > 0 and (bool(b.get("_object_consumed")) or (pg, bid) not in emitted_keys)) or is_abs_heading_swallowed:
            swallowed_headings.append(
                {
                    "page": pg,
                    "block_id": bid,
                    "role": role,
                    "seed_role": seed_role,
                    "object_consumed": bool(b.get("_object_consumed")),
                    "owner_id": b.get("_object_owner_id"),
                    "text_preview": text[:80],
                }
            )

        # 2. zero_cross_page_id_collision
        owner_id = str(b.get("_object_owner_id") or "")
        if bool(b.get("_object_consumed")) and owner_id and owner_id in object_pages:
            if pg not in object_pages[owner_id]:
                cross_page_collisions.append(
                    {
                        "page": pg,
                        "block_id": bid,
                        "role": role,
                        "owner_id": owner_id,
                        "owner_pages": sorted(object_pages[owner_id]),
                    }
                )

        # Track distinct numbered captions per page
        if role == "figure_caption":
            ck = _extract_caption_key(text, "figure")
            if ck:
                page_fig_captions[pg].add(ck)
        elif role == "table_caption":
            tk = _extract_caption_key(text, "table")
            if tk:
                page_tbl_captions[pg].add(tk)

    # 3. figure_caption_cardinality_guard
    # Compare distinct numbered figure captions on page P vs distinct matched figures owning legend/asset on page P
    page_matched_figs: dict[int, set[str]] = defaultdict(set)
    matched_fig_legend_keys: set[tuple[int, str]] = set()
    for fig in fig_inv.get("matched_figures") or ():
        if not isinstance(fig, Mapping):
            continue
        if fig.get("association_status") in {"RESERVED", "HOLD"}:
            continue
        fid = str(fig.get("figure_id") or "")
        lpg = int(fig.get("legend_page") or fig.get("page") or 0)
        if fig.get("legend_block_id") is not None:
            matched_fig_legend_keys.add((lpg, str(fig["legend_block_id"])))
        for lbid in fig.get("legend_block_ids") or ():
            matched_fig_legend_keys.add((lpg, str(lbid)))
        if fid:
            page_matched_figs[lpg].add(fid)
            for ma in fig.get("matched_assets") or ():
                if isinstance(ma, Mapping):
                    page_matched_figs[int(ma.get("page") or fig.get("page") or 0)].add(fid)

    caption_collapses: list[dict[str, Any]] = []
    unmatched_fig_cnt = int(fig_inv.get("unmatched_legends_count", len(fig_inv.get("unmatched_legends") or ())) or 0)
    for pg, cap_keys in sorted(page_fig_captions.items()):
        if len(cap_keys) >= 2:
            # Count distinct figures touching page `pg` plus unmatched legends accounted for
            fig_cnt = len(page_matched_figs.get(pg, set()))
            if fig_cnt > 0 and fig_cnt + unmatched_fig_cnt < len(cap_keys):
                caption_collapses.append(
                    {
                        "page": pg,
                        "distinct_caption_numbers": sorted(cap_keys),
                        "matched_figures_on_page": fig_cnt,
                        "unmatched_legends_total": unmatched_fig_cnt,
                    }
                )

    # 4. zero_silent_object_drop
    # Every numbered caption block on matched/unmatched inventories must either be linked to a matched object
    # or explicitly recorded in unmatched_legends / unmatched_captions (never silently erased from both).
    unmatched_legend_keys = {
        (int(u.get("page") or 0), str(u.get("block_id") or ""))
        for u in (fig_inv.get("unmatched_legends") or ())
        if isinstance(u, Mapping)
    }
    matched_tbl_cap_keys = {
        (int(t.get("page") or 0), str(t.get("caption_block_id") or ""))
        for t in (tbl_inv.get("tables") or ())
        if isinstance(t, Mapping) and t.get("caption_block_id") is not None
    }
    unmatched_tbl_cap_keys = {
        (int(u.get("page") or 0), str(u.get("block_id") or ""))
        for u in (tbl_inv.get("unmatched_captions") or ())
        if isinstance(u, Mapping)
    }
    # Support compact benchmark summaries that only keep counts
    has_detailed_unmatched_lists = ("unmatched_legends" in fig_inv) or ("unmatched_captions" in tbl_inv)
    silent_object_drops: list[dict[str, Any]] = []
    if has_detailed_unmatched_lists:
        for b in blocks:
            pg = int(b.get("page") or 0)
            bid = str(b.get("block_id") or "")
            role = str(b.get("role") or "")
            text = str(b.get("text") or "")
            if role == "figure_caption" and _extract_caption_key(text, "figure"):
                if (pg, bid) not in matched_fig_legend_keys and (pg, bid) not in unmatched_legend_keys:
                    silent_object_drops.append({"page": pg, "block_id": bid, "kind": "figure_caption", "text_preview": text[:80]})
            elif role == "table_caption" and _extract_caption_key(text, "table"):
                if (pg, bid) not in matched_tbl_cap_keys and (pg, bid) not in unmatched_tbl_cap_keys:
                    silent_object_drops.append({"page": pg, "block_id": bid, "kind": "table_caption", "text_preview": text[:80]})

    # 5. page_body_retention_guard
    raw_page_chars: dict[int, int] = defaultdict(int)
    if raw_blocks:
        for rb in raw_blocks:
            rl = str(rb.get("raw_label") or "").lower()
            if rl in CHROME_LABELS or rl in VISUAL_LABELS:
                continue
            pg = int(rb.get("page") or 0)
            raw_page_chars[pg] += len(str(rb.get("text") or "").strip())
    else:
        for b in blocks:
            rl = str(b.get("raw_label") or "").lower()
            if rl in CHROME_LABELS or rl in VISUAL_LABELS:
                continue
            pg = int(b.get("page") or 0)
            tlen = int(b.get("text_len") if b.get("text_len") is not None else len(str(b.get("text") or "").strip()))
            raw_page_chars[pg] += tlen

    consumed_meta_roles = frozenset(
        {
            "paper_title",
            "authors",
            "affiliation",
            "email",
            "correspondence",
            "doi",
            "keywords",
            "frontmatter_noise",
            "frontmatter_support",
        }
    )
    low_retention_pages: list[dict[str, Any]] = []
    for pg, rchars in sorted(raw_page_chars.items()):
        folded_meta_chars = sum(
            int(b.get("text_len") if b.get("text_len") is not None else len(str(b.get("text") or "").strip()))
            for b in blocks_by_page.get(pg, ())
            if str(b.get("role") or "") in consumed_meta_roles
        )
        effective_rchars = max(0, rchars - folded_meta_chars)
        if effective_rchars < min_page_raw_chars:
            continue
        emitted_chars = sum(
            int(b.get("text_len") if b.get("text_len") is not None else len(str(b.get("text") or "").strip()))
            for b in blocks_by_page.get(pg, ())
            if (pg, str(b.get("block_id") or "")) in emitted_keys
        )
        ratio = emitted_chars / max(1, effective_rchars)
        # Only flag if page actually had non-reference prose/heading candidates
        non_ref_prose = any(
            str(b.get("role") or "") in (PROSE_ROLES - {"reference_item"})
            for b in blocks_by_page.get(pg, ())
        )
        if non_ref_prose and ratio < min_page_retention_ratio:
            low_retention_pages.append(
                {
                    "page": pg,
                    "raw_non_chrome_chars": effective_rchars,
                    "emitted_chars": emitted_chars,
                    "retention_ratio": round(ratio, 4),
                }
            )

    assertions = {
        "zero_swallowed_headings": len(swallowed_headings) == 0,
        "zero_cross_page_id_collision": len(cross_page_collisions) == 0,
        "figure_caption_cardinality_guard": len(caption_collapses) == 0,
        "zero_silent_object_drop": len(silent_object_drops) == 0,
        "page_body_retention_guard": len(low_retention_pages) == 0,
    }
    return {
        "paper_id": paper_id,
        "passed": all(assertions.values()),
        "assertions": assertions,
        "failures": {
            "swallowed_headings": swallowed_headings,
            "cross_page_collisions": cross_page_collisions,
            "caption_collapses": caption_collapses,
            "silent_object_drops": silent_object_drops,
            "low_retention_pages": low_retention_pages,
        },
    }


def aggregate_anti_swallow_reports(reports: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    assertion_names = (
        "zero_swallowed_headings",
        "zero_cross_page_id_collision",
        "figure_caption_cardinality_guard",
        "zero_silent_object_drop",
        "page_body_retention_guard",
    )
    total = len(reports)
    pass_counts = {name: 0 for name in assertion_names}
    all_pass = 0
    failed_papers: list[dict[str, Any]] = []

    for rep in reports:
        a = rep.get("assertions") or {}
        if rep.get("passed"):
            all_pass += 1
        else:
            failed_papers.append(
                {
                    "paper_id": rep.get("paper_id"),
                    "failed_assertions": [k for k, v in a.items() if not v],
                    "failures": rep.get("failures") or {},
                }
            )
        for name in assertion_names:
            if a.get(name):
                pass_counts[name] += 1

    return {
        "evidence_tier": "I1",
        "papers_evaluated": total,
        "all_pass_count": all_pass,
        "all_pass_rate": round(all_pass / max(1, total), 4),
        "per_assertion": {
            name: {
                "passed": pass_counts[name],
                "total": total,
                "pass_rate": round(pass_counts[name] / max(1, total), 4),
            }
            for name in assertion_names
        },
        "failed_papers": failed_papers[:25],
    }


def run_arbiter_mode_ablation(
    items: Sequence[Mapping[str, Any]],
    *,
    modes: Sequence[str] = ("off", "geom_only", "hybrid"),
) -> dict[str, Any]:
    """Run ``parse_document`` across ``arbiter_mode`` variants on the same RawDocuments."""
    if str(SRC_ROOT) not in sys.path:
        sys.path.insert(0, str(SRC_ROOT))
    from paperforge_ocr.runtime import EngineOptions, parse_document

    mode_results: dict[str, Any] = {}
    with tempfile.TemporaryDirectory(prefix="pfocr_ablation_") as tmp_str:
        tmp_root = Path(tmp_str)
        for mode in modes:
            opts = EngineOptions(
                arbiter_mode=mode,  # type: ignore[arg-type]
                pdf_backend="pdfium",
                materialize_assets=False,
                export_markdown=True,
            )
            reports: list[dict[str, Any]] = []
            unknown_blocks = 0
            total_blocks = 0
            matched_figures = 0
            matched_tables = 0
            unmatched_legends = 0
            consistency_pass = 0

            for idx, item in enumerate(items):
                paper_id = str(item.get("paper_id") or f"doc_{idx:03d}")
                raw_rows = _read_jsonl(Path(item["raw_jsonl"]))
                pdf_p = Path(item["pdf_path"]) if item.get("pdf_path") else None
                bdir = tmp_root / mode / f"b_{idx:04d}"
                res = parse_document(
                    raw_rows,
                    bdir,
                    doc_id=paper_id,
                    pdf_path=pdf_p if (pdf_p and pdf_p.is_file()) else None,
                    options=opts,
                )
                rep = audit_bundle_anti_swallow(bdir, paper_id=paper_id)
                reports.append(rep)
                if res.consistency.passed:
                    consistency_pass += 1

                sblocks = _read_jsonl(bdir / "derived" / "blocks.structured.jsonl")
                total_blocks += len(sblocks)
                unknown_blocks += sum(1 for b in sblocks if b.get("role") == "unknown_structural")
                finv = json.loads((bdir / "derived" / "figure_inventory.json").read_text(encoding="utf-8"))
                tinv = json.loads((bdir / "derived" / "table_inventory.json").read_text(encoding="utf-8"))
                matched_figures += len(finv.get("matched_figures") or ())
                unmatched_legends += len(finv.get("unmatched_legends") or ())
                matched_tables += len(tinv.get("tables") or ())

            mode_results[mode] = {
                "papers_evaluated": len(items),
                "total_blocks": total_blocks,
                "unknown_structural_blocks": unknown_blocks,
                "unknown_structural_rate": round(unknown_blocks / max(1, total_blocks), 4),
                "matched_figures": matched_figures,
                "unmatched_legends": unmatched_legends,
                "matched_tables": matched_tables,
                "consistency_pass_count": consistency_pass,
                "anti_swallow": aggregate_anti_swallow_reports(reports),
            }

    return {
        "modes": list(modes),
        "results": mode_results,
    }
