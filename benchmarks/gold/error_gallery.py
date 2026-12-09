"""Static HTML Error Gallery & Dual-VLM Disagreement Reviewer.

Produces a self-contained HTML inspection page showing flagged PDF pages with
bounding-box overlays, VLM-A vs VLM-B disagreements, and swallowed-heading /
collapsed-figure diagnostics.
"""

from __future__ import annotations

import html
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


def _svg_boxes_for_manifest(
    manifest: Sequence[Mapping[str, Any]],
    *,
    block_labels: Mapping[str, Mapping[str, Any]] | None = None,
    highlight_ids: set[str] | None = None,
) -> str:
    rects: list[str] = []
    hi = highlight_ids or set()
    labels = block_labels or {}
    for m in manifest:
        bid = str(m.get("id") or "")
        bb = m.get("bbox_norm") or [0.0, 0.0, 0.0, 0.0]
        x = float(bb[0]) * 100.0
        y = float(bb[1]) * 100.0
        w = max(0.3, (float(bb[2]) - float(bb[0])) * 100.0)
        h = max(0.3, (float(bb[3]) - float(bb[1])) * 100.0)
        info = labels.get(bid) or {}
        status = str(info.get("status") or "")
        if bid in hi:
            stroke = "#ef4444"
            sw = "0.45"
        elif status == "disagreement":
            stroke = "#f59e0b"
            sw = "0.4"
        elif status == "v2_consensus":
            stroke = "#10b981"
            sw = "0.25"
        else:
            stroke = "#3b82f6"
            sw = "0.2"
        rects.append(
            f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" '
            f'fill="none" stroke="{stroke}" stroke-width="{sw}"/>'
            f'<text x="{x:.2f}" y="{max(1.5, y - 0.3):.2f}" font-size="1.6" fill="{stroke}">#{html.escape(bid)}</text>'
        )
    return "\n".join(rects)


def render_error_gallery_html(
    entries: Sequence[Mapping[str, Any]],
    *,
    title: str = "PaperForge-ocr Error Gallery & Dual-VLM Review",
    summary: Mapping[str, Any] | None = None,
) -> str:
    """Render a self-contained static HTML gallery from gallery entry dicts.

    Each entry may include:
      - ``key``, ``page``, ``severity``, ``tags`` (list[str])
      - ``clean_jpeg_b64`` (optional base64 JPEG)
      - ``manifest`` (optional block manifest with ``bbox_norm``)
      - ``block_labels`` (optional dual-VLM reconciliation map)
      - ``highlight_ids`` (optional list of problematic block IDs)
      - ``notes`` (optional diagnostic summary list)
    """
    cards: list[str] = []
    for idx, item in enumerate(entries, 1):
        key = html.escape(str(item.get("key") or "unknown"))
        pg = int(item.get("page") or 0)
        sev = html.escape(str(item.get("severity") or "P1"))
        tags = "".join(
            f'<span class="tag tag-{sev.lower()}">{html.escape(str(t))}</span>'
            for t in (item.get("tags") or ())
        )
        img_b64 = str(item.get("clean_jpeg_b64") or "")
        manifest = item.get("manifest") or ()
        block_labels = item.get("block_labels") or {}
        hi_ids = {str(x) for x in (item.get("highlight_ids") or ())}

        if img_b64:
            svg = _svg_boxes_for_manifest(manifest, block_labels=block_labels, highlight_ids=hi_ids)
            media_html = (
                '<div class="page-wrap">'
                f'<img src="data:image/jpeg;base64,{img_b64}" alt="{key} p{pg}"/>'
                f'<svg viewBox="0 0 100 100" preserveAspectRatio="none">{svg}</svg>'
                "</div>"
            )
        else:
            media_html = '<div class="no-img">No PDF image rendered (metadata-only mode)</div>'

        rows_html: list[str] = []
        disagreements = [
            (bid, info)
            for bid, info in block_labels.items()
            if info.get("status") == "disagreement" or bid in hi_ids
        ]
        for bid, info in disagreements[:25]:
            rows_html.append(
                "<tr>"
                f"<td><code>#{html.escape(str(bid))}</code></td>"
                f"<td>{html.escape(str(info.get('status') or 'alert'))}</td>"
                f"<td>{html.escape(str(info.get('vlm_a') or ''))}</td>"
                f"<td>{html.escape(str(info.get('vlm_b') or ''))}</td>"
                f"<td>{html.escape(str(info.get('engine_role') or ''))}</td>"
                "</tr>"
            )
        table_html = (
            "<table><thead><tr><th>Block</th><th>Status</th><th>VLM-A</th><th>VLM-B</th><th>Engine</th></tr></thead>"
            f"<tbody>{''.join(rows_html)}</tbody></table>"
            if rows_html
            else "<p class='muted'>No block-level disagreement table for this entry.</p>"
        )

        notes_html = "".join(
            f"<li><code>{html.escape(json.dumps(n, ensure_ascii=False))}</code></li>"
            for n in (item.get("notes") or ())[:10]
        )
        cards.append(
            f'<section class="card"><h2>#{idx} · {key} · Page {pg} · <span class="sev sev-{sev.lower()}">{sev}</span></h2>'
            f'<div class="tags">{tags}</div>'
            '<div class="grid">'
            f'<div class="col-img">{media_html}</div>'
            f'<div class="col-meta"><ul>{notes_html}</ul>{table_html}</div>'
            "</div></section>"
        )

    summary_json = html.escape(json.dumps(summary or {}, indent=2, ensure_ascii=False))
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<title>{html.escape(title)}</title>
<style>
  body {{ font-family: system-ui, -apple-system, sans-serif; margin: 24px; background: #0f172a; color: #e2e8f0; }}
  h1 {{ margin: 0 0 8px 0; font-size: 22px; }}
  .summary {{ background: #1e293b; padding: 12px 16px; border-radius: 8px; margin-bottom: 20px; font-size: 13px; overflow-x: auto; }}
  .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
  .card h2 {{ margin: 0 0 8px 0; font-size: 16px; }}
  .tags {{ margin-bottom: 12px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .tag {{ background: #334155; padding: 2px 8px; border-radius: 999px; font-size: 12px; }}
  .sev-p0 {{ color: #f87171; }} .sev-p1 {{ color: #fbbf24; }} .sev-p2 {{ color: #60a5fa; }}
  .grid {{ display: grid; grid-template-columns: 420px 1fr; gap: 16px; align-items: start; }}
  .page-wrap {{ position: relative; width: 100%; border: 1px solid #475569; }}
  .page-wrap img {{ display: block; width: 100%; height: auto; }}
  .page-wrap svg {{ position: absolute; inset: 0; width: 100%; height: 100%; pointer-events: none; }}
  .no-img {{ background: #0f172a; border: 1px dashed #475569; padding: 24px; text-align: center; color: #94a3b8; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; margin-top: 8px; }}
  th, td {{ border-bottom: 1px solid #334155; padding: 6px 8px; text-align: left; }}
  .muted {{ color: #94a3b8; font-size: 12px; }}
  code {{ background: #0f172a; padding: 1px 4px; border-radius: 4px; }}
</style>
</head>
<body>
<h1>{html.escape(title)}</h1>
<pre class="summary">{summary_json}</pre>
{''.join(cards) if cards else '<p class="muted">No failure or disagreement entries found.</p>'}
</body>
</html>
"""


def write_error_gallery(
    output_html: Path,
    entries: Sequence[Mapping[str, Any]],
    *,
    title: str = "PaperForge-ocr Error Gallery & Dual-VLM Review",
    summary: Mapping[str, Any] | None = None,
) -> Path:
    output_html.parent.mkdir(parents=True, exist_ok=True)
    html_text = render_error_gallery_html(entries, title=title, summary=summary)
    output_html.write_text(html_text, encoding="utf-8")
    return output_html
