"""Unified zero-leakage split & exclusion firewall (Phase 0A).

Single canonical normalizers and audit helpers shared by corpus building,
training-page mining, and ML training so ``dev`` / ``sealed_holdout`` are
strictly journal-disjoint and no train record can leak into eval through
paper key, DOI, PDF hash, or journal identity.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterable, Mapping
from typing import Any

UNKNOWN_JOURNAL = "__unknown_journal__"

_DEV = "dev"
_SEALED = "sealed_holdout"
_DOI_URL_PREFIXES = ("https://doi.org/", "http://doi.org/", "https://dx.doi.org/", "http://dx.doi.org/", "doi:")
_RECORD_ALIASES: dict[str, tuple[str, ...]] = {
    "key": ("key", "paper_key", "zotero_key"),
    "doi": ("doi",),
    "pdf_sha256": ("pdf_sha256", "pdf_sha", "sha256"),
    "canonical_journal": ("canonical_journal", "journal"),
}


def canonicalize_journal(name: str | None) -> str:
    """Canonical journal identity: lowercase, articles dropped, punctuation collapsed.

    ``"The Lancet"`` and ``"Lancet, The"`` both map to ``"lancet"``.
    Missing/blank/unknown inputs map to :data:`UNKNOWN_JOURNAL`.
    """
    if name is None:
        return UNKNOWN_JOURNAL
    tokens = re.sub(r"[^a-z0-9]+", " ", str(name).lower()).split()
    # Drop a leading article ("The Lancet" -> "lancet", "A Journal" -> "journal").
    while tokens and tokens[0] in ("the", "a", "an"):
        tokens.pop(0)
    # Drop a trailing article from inverted forms ("Lancet, The" -> "lancet").
    while tokens and tokens[-1] in ("the", "a", "an"):
        tokens.pop()
    if not tokens:
        return UNKNOWN_JOURNAL
    joined = " ".join(tokens)
    if joined in ("unknown journal", "unknown", "__unknown_journal__", "unknown_journal"):
        return UNKNOWN_JOURNAL
    return joined


def canonicalize_doi(doi: str | None) -> str:
    """Lowercase stripped DOI without URL/`doi:` prefix; empty stays empty."""
    if not doi:
        return ""
    s = str(doi).strip().lower()
    for prefix in _DOI_URL_PREFIXES:
        if s.startswith(prefix):
            s = s[len(prefix) :].strip()
            break
    return s


def assign_split_by_journal_hash(
    journal: str | None,
    *,
    holdout_ratio: float = 0.5,
    salt: str = "pfocr_split_v2",
) -> str:
    """Deterministic journal-hashed ``"dev"``/``"sealed_holdout"`` assignment.

    Same canonical journal always lands in the same split, so papers from one
    journal can never straddle dev and sealed. ``UNKNOWN_JOURNAL`` is strictly
    non-shareable and is assigned exclusively to ``"sealed_holdout"``.
    """
    if not 0.0 <= holdout_ratio <= 1.0:
        raise ValueError(f"holdout_ratio must be in [0, 1], got {holdout_ratio!r}")
    canonical = canonicalize_journal(journal)
    if canonical == UNKNOWN_JOURNAL:
        return _SEALED
    digest = hashlib.sha256(f"{salt}:{canonical}".encode()).digest()
    unit = int.from_bytes(digest[:8], "big") / (1 << 64)
    return _SEALED if unit < holdout_ratio else _DEV


def journal_group_for_record(record: Any) -> str:
    """Group key for CV grouping: canonical journal, else per-paper fallback."""
    key, _doi, _sha, canonical = _record_fields(record)
    if canonical is not None and canonical != UNKNOWN_JOURNAL:
        return canonical
    return f"__unknown_paper__:{key}" if key else UNKNOWN_JOURNAL


def _record_fields(record: Any) -> tuple[str, str, str, str | None]:
    """Extract (key, doi, pdf_sha256, canonical_journal|None) from a record.

    ``canonical_journal`` is ``None`` only when the record carries no journal
    field at all; an explicitly blank/unknown journal maps to UNKNOWN_JOURNAL.
    """
    if isinstance(record, str):
        return record.strip(), "", "", None
    if not isinstance(record, Mapping):
        return "", "", "", None

    def pick(field: str) -> Any:
        for alias in _RECORD_ALIASES[field]:
            if alias in record:
                return record[alias]
        return None

    def has(field: str) -> bool:
        return any(alias in record for alias in _RECORD_ALIASES[field])

    key_raw = pick("key")
    key = str(key_raw).strip() if key_raw is not None else ""
    doi = canonicalize_doi(pick("doi")) if has("doi") else ""
    sha_raw = pick("pdf_sha256")
    sha = str(sha_raw).strip().lower() if sha_raw else ""
    canonical = canonicalize_journal(pick("canonical_journal")) if has("canonical_journal") else None
    return key, doi, sha, canonical


def audit_split_isolation(
    train_records: Iterable[Any],
    eval_records: Iterable[Any],
    *,
    treat_unknown_as_conflict: bool = True,
) -> dict[str, Any]:
    """Check train/eval overlap on key, DOI, PDF SHA-256, and canonical journal."""
    train = [_record_fields(r) for r in train_records]
    ev = [_record_fields(r) for r in eval_records]

    def values(rows: list[tuple[str, str, str, str | None]], idx: int) -> set[str]:
        return {str(r[idx]) for r in rows if r[idx]}

    def journals(rows: list[tuple[str, str, str, str | None]]) -> set[str]:
        out = {r[3] for r in rows if r[3] is not None}
        if not treat_unknown_as_conflict:
            out.discard(UNKNOWN_JOURNAL)
        return out

    overlaps = {
        "key": sorted(values(train, 0) & values(ev, 0)),
        "doi": sorted(values(train, 1) & values(ev, 1)),
        "pdf_sha256": sorted(values(train, 2) & values(ev, 2)),
        "canonical_journal": sorted(journals(train) & journals(ev)),
    }
    unknown_train = sum(1 for r in train if r[3] == UNKNOWN_JOURNAL)
    unknown_eval = sum(1 for r in ev if r[3] == UNKNOWN_JOURNAL)
    unknown_conflict = bool(treat_unknown_as_conflict and unknown_train and unknown_eval)
    is_clean = not any(overlaps.values()) and not unknown_conflict
    return {
        "key_overlap": overlaps["key"],
        "key_overlap_count": len(overlaps["key"]),
        "doi_overlap": overlaps["doi"],
        "doi_overlap_count": len(overlaps["doi"]),
        "pdf_sha256_overlap": overlaps["pdf_sha256"],
        "pdf_sha256_overlap_count": len(overlaps["pdf_sha256"]),
        "canonical_journal_overlap": overlaps["canonical_journal"],
        "canonical_journal_overlap_count": len(overlaps["canonical_journal"]),
        "unknown_journal_in_train_count": unknown_train,
        "unknown_journal_in_eval_count": unknown_eval,
        "unknown_journal_conflict": unknown_conflict,
        "treat_unknown_as_conflict": treat_unknown_as_conflict,
        "train_count": len(train),
        "eval_count": len(ev),
        "is_clean": is_clean,
        "passed": is_clean,
    }


def assert_zero_leakage(
    train_records: Iterable[Any],
    eval_records: Iterable[Any],
    *,
    treat_unknown_as_conflict: bool = True,
) -> dict[str, Any]:
    """Return the audit when clean; raise ``ValueError`` with counts/buckets only."""
    audit = audit_split_isolation(
        train_records, eval_records, treat_unknown_as_conflict=treat_unknown_as_conflict
    )
    if not audit["is_clean"]:
        raise ValueError(
            "Split leakage detected: "
            f"key_overlap={audit['key_overlap_count']}, "
            f"doi_overlap={audit['doi_overlap_count']}, "
            f"pdf_sha256_overlap={audit['pdf_sha256_overlap_count']}, "
            f"canonical_journal_overlap={audit['canonical_journal_overlap_count']}, "
            f"unknown_journal_conflict={audit['unknown_journal_conflict']}"
        )
    return audit


class SplitRegistry:
    """In-memory registry of train/eval records with firewall audits."""

    def __init__(
        self,
        train_records: Iterable[Any] = (),
        eval_records: Iterable[Any] = (),
        *,
        treat_unknown_as_conflict: bool = True,
    ) -> None:
        self._train: list[Any] = list(train_records)
        self._eval: list[Any] = list(eval_records)
        self.treat_unknown_as_conflict = treat_unknown_as_conflict

    def add_train(self, record: Any) -> None:
        self._train.append(record)

    def add_eval(self, record: Any) -> None:
        self._eval.append(record)

    @property
    def train_records(self) -> list[Any]:
        return list(self._train)

    @property
    def eval_records(self) -> list[Any]:
        return list(self._eval)

    def audit(self) -> dict[str, Any]:
        return audit_split_isolation(
            self._train, self._eval, treat_unknown_as_conflict=self.treat_unknown_as_conflict
        )

    def assert_zero_leakage(self) -> dict[str, Any]:
        return assert_zero_leakage(
            self._train, self._eval, treat_unknown_as_conflict=self.treat_unknown_as_conflict
        )
