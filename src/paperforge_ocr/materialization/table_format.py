"""Pure HTML-table-to-lines formatter for assistive table markdown rendering."""

from __future__ import annotations

import re
from html import unescape


def table_html_to_lines(text: str) -> list[str]:
    """Convert an HTML ``<table>`` fragment into pipe-delimited markdown lines."""
    rows = re.findall(r"<tr[^>]*>(.*?)</tr>", str(text or ""), flags=re.IGNORECASE | re.DOTALL)
    lines: list[str] = []
    for row in rows:
        cells = [
            unescape(re.sub(r"<[^>]+>", "", body)).strip()
            for _tag, body in re.findall(
                r"<t([dh])[^>]*>(.*?)</t\1>", row, flags=re.IGNORECASE | re.DOTALL
            )
        ]
        cells = [cell for cell in cells if cell]
        if not cells:
            continue
        lines.append(cells[0] if len(cells) == 1 else " | ".join(cells))
    return lines


_table_html_to_lines = table_html_to_lines
