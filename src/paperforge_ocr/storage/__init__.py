"""Phase 4 transactional DocumentBundle storage and stage fingerprinting."""

from paperforge_ocr.storage.bundle import (
    BUNDLE_SCHEMA_VERSION,
    RESULT_HASH_ARTIFACTS,
    DocumentBundle,
    compute_engine_config_hash,
    compute_pdf_fingerprint,
    compute_result_hash,
    compute_stage_fingerprints,
    dump_canonical_json,
    dump_canonical_jsonl,
    dump_compact_json,
    recover_bundle_journal,
    write_text_atomic,
)

__all__ = [
    "BUNDLE_SCHEMA_VERSION",
    "DocumentBundle",
    "RESULT_HASH_ARTIFACTS",
    "compute_engine_config_hash",
    "compute_pdf_fingerprint",
    "compute_result_hash",
    "compute_stage_fingerprints",
    "dump_canonical_json",
    "dump_canonical_jsonl",
    "dump_compact_json",
    "recover_bundle_journal",
    "write_text_atomic",
]
