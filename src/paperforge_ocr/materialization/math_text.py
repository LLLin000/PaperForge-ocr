"""Pure OCR math delimiter & prose boundary normalization for object markdown."""

from __future__ import annotations

import re

_RELOP_PATTERN = re.compile(r"(?:\\geq|\\leq|\\sim|\\approx|\\gg|\\ll|>|<)\s*$")
_GREEK_LETTER = re.compile(r"\\(?:[a-zA-Z]+)")
_MATH_OPERATOR_HINT = re.compile(r"[\\^_{}=<>±×÷∑∏∫√∞≈≠≤≥]")


def normalize_superscript_citations(text: str) -> str:
    text = re.sub(r"\$\^\{([^}]+)\}(?=[A-Za-z])", r"$^{\1}$ ", text)
    text = re.sub(r"\$\^\{\s+", r"$^{", text)
    text = re.sub(r"\s+\}\$", r"}$", text)
    return text


def _is_escaped(text: str, idx: int) -> bool:
    backslashes = 0
    j = idx - 1
    while j >= 0 and text[j] == "\\":
        backslashes += 1
        j -= 1
    return (backslashes % 2) == 1


def _find_closing_display(text: str, start: int) -> int | None:
    """Find matching closing ``$$`` starting from ``start`` (after opening ``$$``) within paragraph."""
    para_end = text.find("\n\n", start)
    limit = len(text) if para_end == -1 else para_end
    i = start
    while i + 1 < limit:
        if text[i] == "$" and text[i + 1] == "$" and not _is_escaped(text, i):
            return i
        i += 1
    return None


def _find_closing_inline(text: str, start: int) -> int | None:
    """Find closing single ``$`` for an inline span starting at ``start`` (after opening ``$``)."""
    para_end = text.find("\n\n", start)
    limit = len(text) if para_end == -1 else para_end
    i = start
    while i < limit:
        if text[i] == "$" and not _is_escaped(text, i):
            if i + 1 < limit and text[i + 1] == "$":
                # Inside an inline math span, ``$$`` can only be closing `$` + opening `$` if a later single `$` exists.
                i += 2
                continue
            return i
        i += 1
    return None


def _looks_like_currency_span(text: str, open_idx: int, close_idx: int) -> bool:
    inner = text[open_idx + 1 : close_idx]
    if not inner:
        return True
    if _MATH_OPERATOR_HINT.search(inner):
        return False
    stripped = inner.strip()
    if not stripped:
        return True
    # Currency pairs like "$10 and $20" have digit immediately after the second "$" or prose between amounts.
    if close_idx + 1 < len(text) and text[close_idx + 1].isdigit():
        return True
    if stripped[0].isdigit():
        if stripped.endswith((",", ";", ":", ".")):
            return True
        if " " in stripped and re.search(r"[A-Za-z]{2,}", stripped):
            return True
    return False


def normalize_inline_math_delimiters(text: str) -> str:
    """Separate adjacent inline ``$$`` into ``$ $`` and trim interior inline ``$ ... $`` whitespace."""
    if "$" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    in_inline = False

    while i < n:
        if text[i] == "$" and not _is_escaped(text, i):
            if i + 1 < n and text[i + 1] == "$":
                if in_inline:
                    # Closing `$` of current inline span + opening `$` of adjacent inline span.
                    if out and out[-1].endswith(" "):
                        out[-1] = out[-1].rstrip(" \t")
                    out.append("$ $")
                    i += 2
                    # Trim leading horizontal space inside the newly opened inline span.
                    while i < n and text[i] in (" ", "\t"):
                        i += 1
                    continue
                close_disp = _find_closing_display(text, i + 2)
                if close_disp is not None:
                    inner = text[i + 2 : close_disp].strip()
                    out.append(f"$${inner}$$")
                    i = close_disp + 2
                    continue
                out.append("$$")
                i += 2
                continue

            # Single `$`
            if in_inline:
                if out and out[-1].endswith((" ", "\t")):
                    out[-1] = out[-1].rstrip(" \t")
                out.append("$")
                in_inline = False
                i += 1
                continue

            close_inl = _find_closing_inline(text, i + 1)
            if close_inl is not None and not _looks_like_currency_span(text, i, close_inl):
                in_inline = True
                out.append("$")
                i += 1
                while i < close_inl and text[i] in (" ", "\t"):
                    i += 1
                continue

            out.append("$")
            i += 1
            continue

        if in_inline and text[i] == "\n" and i + 1 < n and text[i + 1] == "\n":
            in_inline = False

        if in_inline:
            # Consume up to next `$` or paragraph break so rstrip before closing `$` is clean.
            j = i
            while j < n and text[j] != "$":
                if text[j] == "\n" and j + 1 < n and text[j + 1] == "\n":
                    break
                j += 1
            out.append(text[i:j])
            i = j
        else:
            out.append(text[i])
            i += 1

    text = "".join(out)
    text = re.sub(r"\$\s*_\{\s*", r"$_{", text)
    text = re.sub(r"\s*\}\s*\$", r"}$", text)
    return text


def normalize_math_prose_boundaries(text: str) -> str:
    if "$" not in text:
        return text

    def _after_space(content: str, nxt: str) -> str:
        if nxt.isdigit() or _RELOP_PATTERN.search(content):
            return f"${content}$ {nxt}"
        if _GREEK_LETTER.fullmatch(content.strip()):
            return f"${content}${nxt}"
        if nxt.islower():
            return f"${content}$ {nxt}"
        return f"${content}${nxt}"

    result: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == "$" and not _is_escaped(text, i):
            if i + 1 < n and text[i + 1] == "$":
                close_disp = _find_closing_display(text, i + 2)
                if close_disp is not None:
                    result.append(text[i : close_disp + 2])
                    i = close_disp + 2
                    continue
                result.append("$$")
                i += 2
                continue
            close_inl = _find_closing_inline(text, i + 1)
            if close_inl is not None and not _looks_like_currency_span(text, i, close_inl):
                if i > 0 and text[i - 1].isalnum() and text[i - 1] not in "-–—":
                    result.append(" ")
                content = text[i + 1 : close_inl]
                if close_inl + 1 < n and text[close_inl + 1].isalnum():
                    result.append(_after_space(content, text[close_inl + 1]))
                    i = close_inl + 2
                else:
                    result.append(f"${content}$")
                    i = close_inl + 1
                continue
            result.append("$")
            i += 1
            continue
        result.append(text[i])
        i += 1

    return "".join(result)


def normalize_display_math(text: str) -> str:
    """Trim interior whitespace inside genuine ``$$...$$`` display math blocks."""
    if "$$" not in text:
        return text
    out: list[str] = []
    i = 0
    n = len(text)
    in_inline = False
    while i < n:
        if text[i] == "$" and not _is_escaped(text, i):
            if i + 1 < n and text[i + 1] == "$":
                if not in_inline:
                    close_disp = _find_closing_display(text, i + 2)
                    if close_disp is not None:
                        inner = text[i + 2 : close_disp].strip()
                        out.append(f"$${inner}$$")
                        i = close_disp + 2
                        continue
                out.append("$$")
                i += 2
                continue
            if in_inline:
                in_inline = False
            else:
                close_inl = _find_closing_inline(text, i + 1)
                if close_inl is not None and not _looks_like_currency_span(text, i, close_inl):
                    in_inline = True
            out.append("$")
            i += 1
            continue
        if in_inline and text[i] == "\n" and i + 1 < n and text[i + 1] == "\n":
            in_inline = False
        out.append(text[i])
        i += 1
    return "".join(out)


def normalize_ocr_math_text(text: str) -> str:
    text = normalize_inline_math_delimiters(text)
    text = normalize_display_math(text)
    text = normalize_superscript_citations(text)
    text = normalize_math_prose_boundaries(text)
    return text
