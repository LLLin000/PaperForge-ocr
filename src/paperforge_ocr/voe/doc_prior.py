"""Sub-Solver 3D: document-level numbering / continuation soft prior.

Runs BEFORE caption assignment (3B) and only ever emits *bounded soft*
deltas in ``[-0.12, +0.12]``: a missing ``Figure 3`` therefore never forces
a false match.  Pure Python, no external dependencies.

Key shapes (shared with 3B):

* ``continuation_links``: ``(continuation_page, continuation_caption_id)``
  -> ``(origin_page, origin_caption_id)`` for the *earliest* non-continuation
  caption with the same ``(kind, namespace, number)`` on a prior page.
* ``caption_prior_deltas``: keyed by ``(page, caption_id)``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from paperforge_ocr.voe.captions import parse_caption_ref
from paperforge_ocr.voe.schema import CaptionRef, CaptionUnit

__all__ = ["DocumentNumberingPrior", "compute_document_numbering_prior"]

_DELTA_IN_SEQUENCE = 0.06
_DELTA_BOGUS = -0.08
_BOUND = 0.12


@dataclass(frozen=True, slots=True)
class DocumentNumberingPrior:
    expected_numbers_by_kind_ns: Mapping[tuple[str, str], frozenset[int]]
    continuation_links: Mapping[tuple[int, str], tuple[int, str]]
    caption_prior_deltas: Mapping[tuple[int, str], float]  # strictly bounded in [-0.12, +0.12]


def _ref_of(caption: CaptionUnit) -> CaptionRef | None:
    if caption.caption_ref is not None and caption.caption_ref.number is not None:
        return caption.caption_ref
    if caption.is_formal:
        ref = parse_caption_ref(caption.text)
        if ref is not None and ref.number is not None:
            return ref
    return None


def _clamp(delta: float) -> float:
    return max(-_BOUND, min(_BOUND, float(delta)))


def compute_document_numbering_prior(
    captions_by_page: Mapping[int, Sequence[CaptionUnit]],
) -> DocumentNumberingPrior:
    """Collect the document numbering sequence and bounded soft deltas.

    A caption counts as numbered-formal when it carries a ``CaptionRef`` with
    a number (or parses as one while flagged formal).  Continuation captions
    link to the earliest same-number non-continuation caption on a strictly
    prior page; when no such origin exists, no link is fabricated.
    """
    # Flatten in document order: page ascending, then input order on the page.
    flat: list[tuple[int, CaptionUnit, CaptionRef]] = []
    for page in sorted(captions_by_page):
        for caption in captions_by_page[page]:
            ref = _ref_of(caption)
            if ref is not None:
                flat.append((int(page), caption, ref))

    # Expected numbers: the full 1..max sequence per (kind, namespace).
    max_by_key: dict[tuple[str, str], int] = {}
    for _, _, ref in flat:
        key = (ref.kind, ref.namespace)
        assert ref.number is not None
        max_by_key[key] = max(max_by_key.get(key, 0), ref.number)
    expected = {
        key: frozenset(range(1, mx + 1)) for key, mx in sorted(max_by_key.items())
    }

    # # Earliest non-continuation caption per (kind, ns, number).
    origin: dict[tuple[str, str, int], tuple[int, str]] = {}
    for page, caption, ref in flat:
        if ref.is_continuation:
            continue
        assert ref.number is not None
        origin.setdefault((ref.kind, ref.namespace, ref.number), (page, caption.caption_id))

    links: dict[tuple[int, str], tuple[int, str]] = {}
    for page, caption, ref in flat:
        if not ref.is_continuation:
            continue
        assert ref.number is not None
        cand = origin.get((ref.kind, ref.namespace, ref.number))
        if cand is not None and cand[0] < page:
            links[(page, caption.caption_id)] = cand

    deltas: dict[tuple[int, str], float] = {}
    seen: set[tuple[str, str, int]] = set()
    for page, caption, ref in flat:
        assert ref.number is not None
        key3 = (ref.kind, ref.namespace, ref.number)
        if ref.is_continuation:
            delta = _DELTA_IN_SEQUENCE if (page, caption.caption_id) in links else _DELTA_BOGUS
        elif key3 in seen:
            delta = _DELTA_BOGUS  # duplicate / out-of-sequence bogus number
        else:
            seen.add(key3)
            # In-sequence first occurrence (1..max by construction).
            delta = _DELTA_IN_SEQUENCE if 1 <= ref.number <= max_by_key[(ref.kind, ref.namespace)] else _DELTA_BOGUS
        deltas[(page, caption.caption_id)] = _clamp(delta)

    return DocumentNumberingPrior(
        expected_numbers_by_kind_ns=expected,
        continuation_links=links,
        caption_prior_deltas=deltas,
    )
