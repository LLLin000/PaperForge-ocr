"""Focused tests for the Phase 0A split & exclusion firewall."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
BENCH_DIR = REPO_ROOT / "benchmarks"
ML_DIR = REPO_ROOT / "ml" / "training"
for _p in (str(BENCH_DIR), str(REPO_ROOT), str(ML_DIR), str(REPO_ROOT / "src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gold.corpus_builder import build_standard_visual_corpus  # noqa: E402
from gold.split_firewall import (  # noqa: E402
    UNKNOWN_JOURNAL,
    SplitRegistry,
    assert_zero_leakage,
    assign_split_by_journal_hash,
    audit_split_isolation,
    canonicalize_doi,
    canonicalize_journal,
    journal_group_for_record,
)


def test_canonical_journal_normalization() -> None:
    assert canonicalize_journal("The Lancet") == canonicalize_journal("Lancet, The")
    assert canonicalize_journal("The Lancet") == "lancet"
    assert canonicalize_journal("  THE   Lancet. ") == "lancet"
    assert canonicalize_journal("A Journal of X") == canonicalize_journal("Journal of X")
    assert canonicalize_journal("JAMA Cardiology") == "jama cardiology"


def test_canonical_journal_unknown_mapping() -> None:
    for raw in (None, "", "   ", "unknown_journal", "Unknown Journal", "__unknown_journal__"):
        assert canonicalize_journal(raw) == UNKNOWN_JOURNAL


def test_canonicalize_doi() -> None:
    assert canonicalize_doi("https://doi.org/10.1000/XYZ-1") == "10.1000/xyz-1"
    assert canonicalize_doi(" http://doi.org/10.1/ABC ") == "10.1/abc"
    assert canonicalize_doi("doi:10.1/ABC") == "10.1/abc"
    assert canonicalize_doi(None) == ""
    assert canonicalize_doi("") == ""


def test_journal_hash_split_is_deterministic_and_disjoint() -> None:
    # Same canonical journal (any surface form) can never straddle dev/sealed.
    for name in ("The Lancet", "Lancet", "Lancet, The"):
        assert assign_split_by_journal_hash(name) == assign_split_by_journal_hash("the lancet")
    splits = {assign_split_by_journal_hash(f"Journal {i}") for i in range(60)}
    assert splits == {"dev", "sealed_holdout"}
    assert assign_split_by_journal_hash("Journal 3", holdout_ratio=0.0) == "dev"
    assert assign_split_by_journal_hash("Journal 3", holdout_ratio=1.0) == "sealed_holdout"
    with pytest.raises(ValueError, match="holdout_ratio"):
        assign_split_by_journal_hash("Journal 3", holdout_ratio=1.5)


def test_unknown_journal_is_never_dev_and_never_exempt() -> None:
    assert assign_split_by_journal_hash(None) == "sealed_holdout"  # type: ignore[arg-type]
    assert assign_split_by_journal_hash("") == "sealed_holdout"
    assert assign_split_by_journal_hash(UNKNOWN_JOURNAL) == "sealed_holdout"
    train = [{"key": "T1", "journal": None}]
    ev = [{"key": "E1", "journal": "unknown_journal"}]
    audit = audit_split_isolation(train, ev)
    assert audit["unknown_journal_conflict"] is True
    assert audit["canonical_journal_overlap_count"] == 1
    assert audit["is_clean"] is False


def test_unknown_not_conflict_when_flag_disabled() -> None:
    train = [{"key": "T1", "journal": ""}]
    ev = [{"key": "E1", "journal": "unknown_journal"}]
    audit = audit_split_isolation(train, ev, treat_unknown_as_conflict=False)
    assert audit["canonical_journal_overlap_count"] == 0
    assert audit["unknown_journal_in_train_count"] == 1
    assert audit["unknown_journal_in_eval_count"] == 1
    assert audit["is_clean"] is True


def test_audit_catches_key_doi_journal_and_sha_overlaps() -> None:
    train = [{"key": "K1", "doi": "10.1/ABC", "pdf_sha256": "AA11", "journal": "The Lancet"}]
    ev = [{"key": "K1", "doi": "https://doi.org/10.1/abc", "pdf_sha256": "aa11", "journal": "Lancet, The"}]
    audit = audit_split_isolation(train, ev)
    assert audit["key_overlap_count"] == 1
    assert audit["doi_overlap_count"] == 1
    assert audit["pdf_sha256_overlap_count"] == 1
    assert audit["canonical_journal_overlap_count"] == 1
    assert audit["is_clean"] is False


def test_assert_zero_leakage_raises_with_counts_only() -> None:
    train = [{"key": "SECRETKEY-1", "journal": "The Lancet"}]
    ev = [{"key": "SECRETKEY-1", "journal": "Lancet, The"}]
    with pytest.raises(ValueError) as excinfo:
        assert_zero_leakage(train, ev)
    msg = str(excinfo.value)
    assert "key_overlap=1" in msg
    assert "canonical_journal_overlap=1" in msg
    assert "SECRETKEY-1" not in msg
    clean = assert_zero_leakage([{"key": "A", "journal": "JAMA"}], [{"key": "B", "journal": "BMJ"}])
    assert clean["is_clean"] is True


def test_split_registry_and_journal_group() -> None:
    reg = SplitRegistry([{"key": "A", "journal": "The Lancet"}], [{"key": "B", "journal": "BMJ"}])
    assert reg.audit()["is_clean"] is True
    reg.add_eval({"key": "C", "journal": "Lancet, The"})
    assert reg.audit()["is_clean"] is False
    assert journal_group_for_record({"key": "P1", "journal": "The Lancet"}) == "lancet"
    assert journal_group_for_record({"key": "P1", "journal": None}) == "__unknown_paper__:P1"


def test_train_meta_callout_journal_group_isolation() -> None:
    import train_meta_callout_head as trainer

    # Two papers from one journal share a CV group regardless of surface form.
    assert trainer._journal_group("P1", "The Lancet") == trainer._journal_group("P2", "Lancet, The")
    # Unknown-journal papers fall back to per-paper groups so they never merge silently.
    assert trainer._journal_group("P1", None) != trainer._journal_group("P2", "")
    assert trainer._journal_group("P1", None) == "__unknown_paper__:P1"
    # E1 journal resolution: dict journal wins, else DB journal, else UNKNOWN.
    key, journal = trainer._e1_key_journal({"key": "K1", "journal": "The Lancet"}, {})
    assert (key, journal) == ("K1", "lancet")
    key, journal = trainer._e1_key_journal({"key": "K2"}, {"K2": "bmj"})
    assert (key, journal) == ("K2", "bmj")
    key, journal = trainer._e1_key_journal("K3", {})
    assert (key, journal) == ("K3", UNKNOWN_JOURNAL)
    # Sealed-journal membership is strict (canonical, no unknown exemption).
    sealed = {trainer._normalize_journal("Lancet, The"), trainer._normalize_journal(None)}
    assert trainer._normalize_journal("The Lancet") in sealed
    assert trainer._normalize_journal("") in sealed


def test_corpus_builder_records_leakage_audit_and_omission_warnings(tmp_path: Path) -> None:
    vault = tmp_path / "vault"
    vault.mkdir()
    corpus = build_standard_visual_corpus(
        vault_ocr_dir=vault,
        zotero_storage_dir=None,
        db_path=None,
    )
    audit = corpus["leakage_audit"]
    assert audit["passed"] is True
    assert audit["dev_vs_sealed"]["is_clean"] is True
    assert audit["exclusion_inputs"]["e1_split_json_provided"] is False
    assert audit["exclusion_inputs"]["som_labels_jsonl_provided"] is False
    assert len(audit["exclusion_inputs"]["warnings"]) == 2
