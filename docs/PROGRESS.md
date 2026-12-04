# PaperForge-ocr Progress Log

## 2026-12-04 — Phase 0: Repository Bootstrap (Verified & Complete)
- Initialized standalone `D:\L\AI\PaperForge-ocr` repository with `Apache-2.0` license.
- Configured `pyproject.toml` (`pypdfium2>=5.0`, `numpy>=1.26`, `onnxruntime>=1.18`, `pillow>=10.0`; optional `[pymupdf]`, `[dev]`, `[ml]` extras).
- Added `.gitignore`, concise `README.md`, `.github/workflows/ci.yml`, `src/paperforge_ocr/__init__.py`, and frozen baseline metrics in `docs/baseline_metrics.json`.
## 2026-12-04 — Phase 1 / W1-2: PdfiumBackend + Evidence + Providers (Verified & Complete)
- Implemented `src/paperforge_ocr/pdf/` (`PdfBackend`, `PdfDocumentHandle`, pure `PdfiumBackend` using `pypdfium2` + `pypdfium2.raw` with TeX matrix font scaling, `FPDFText_GetTextObject` pointer caching, recursive `FPDF_PAGEOBJ_FORM` CTM walk, `FPDFBitmap_BGR` raster/crop, and `FPDFBookmark`/`FPDF_GetNamedDest`; plus optional lazy `PyMuPDFBackend`).
- Implemented `src/paperforge_ocr/evidence/` (`pdf_spans.py` with single-open `PdfBackend` reuse and duplicate `extract_pdf_lines_normalized` removed; `blueprint.py` with `BlueprintAnalysis`, `DocumentBlueprint`, `decode_macro_zones`, `detect_split_paragraph_continuations`, `infer_authoritative_heading_level`, `xy_cut_plus_order`).
- Implemented `src/paperforge_ocr/providers/` (`ExecutionMode`, `ProviderCapabilities`, `OCRProvider`, registry, decoupled `PaddleOCRProvider`, and `PreParsedProvider` with deterministic `raw_hash`).
- Verified by `@verifier`: 47/47 pytest passed in 22.15s (`test_geometry.py`, `test_ir.py`, `test_pdf_backend.py`, `test_evidence.py`, `test_providers.py`, `test_architecture_guards.py`), `ruff check src tests` clean, 38/38 pages exact Pdfium vs PyMuPDF parity (0.0000 pt font-size delta).
- Ready for Phase 2 (`layout-ml`) and Phase 3 (`objects-mat`) parallel tracks.

## 2026-12-04 — Phase 1 / W1-1: 5-Layer Frozen IR & 4 Coordinate Spaces (Verified & Complete)
- Implemented `src/paperforge_ocr/ir/geometry.py` (`CoordinateSpace`, `CoordinateSpaceError`, immutable `BBox` with explicit space enforcement, normalize/denormalize, IoU/intersection/union, flip_y, and rotation helpers).
- Implemented `src/paperforge_ocr/ir/layers.py` (`@dataclass(frozen=True, slots=True)` across L1 Observation, L2 Evidence, L3 Candidate, L4 Decision, and L5 Projection with zero mutable dict/list passthrough).
- Implemented `src/paperforge_ocr/ir/schema.py` (`to_dict`, `from_dict`, `export_ir_schemas()` Draft 2020-12 schemas for 27 IR models).

## 2026-12-04 — Phase 2: ML-First Semantics & Fast Layout Engine (Verified & Complete)
- Implemented `src/paperforge_ocr/layout/` (`ordering.py` built on `xy_cut_plus_order` at `0.041–0.213 ms/pg` + container-atomic heading-first grouping, `split_merged_heading_blocks`, `merge_box_content`; `diagnostics.py` read-only layout conflict checks; legacy `worker/layout/*` dropped).
- Implemented `src/paperforge_ocr/semantics/` (`seed_roles.py`, non-destructive `gates.py`, `decisions.py`, `normalize.py` with zero `ocr_bio`/`ocr_families`/`ocr_profiles`/`ocr_tail_settlement`/`ocr_document`).
- Implemented `src/paperforge_ocr/arbiter/hybrid.py` (routed 100% through `PdfBackend`/`PdfiumBackend`, clean `DocumentBlueprint` on seed blocks, ML-First `uncaged=True` `seam1_role` arbitration with Pass 1A deterministic guardrails, and all 5 ONNX+NumPy batch scorers).
- Verified AB eval (`benchmarks/ab_phase2_eval.py`): `6FGDBFQN` improved `51/64 -> 59/64`; `ml_norm = 1.716–5.644 ms/pg`.

## 2026-12-04 — Phase 3: Figure/Table Association, Ownership & Materialization (Verified & Complete)
- Implemented `src/paperforge_ocr/association/` (`_helpers.py`, `pairing/`, `figures/`, `tables/`, `stage.py`, `writeback.py`) dropping 100% of `build_figure_inventory_legacy`, `build_table_inventory_legacy`, biomedical `axis_words`, `"37-like"` hacks, and `ocr_bio` calls.
- Fixed production Bug #1 (`CrossPageCompletenessPass` + `_finalize_figure_identities` now run before `FinalAccountingPass`) and Bug #2 (`LegendBundlePass`, `GroupSequentialPass`, and `ClassicSequentialPass` enforce `ledger.can_claim_group(...)`), plus adjacent-page `asset_page` handling in `write_back_table_roles`.
- Implemented `src/paperforge_ocr/materialization/` (`objects.py`, `table_format.py`, `math_text.py`) using `PdfBackend` (`PdfiumBackend` default), deterministic `inner_text` crop bbox expansion, and `.staging/` + `.materialization-journal.json` crash recovery with zero Obsidian `![[...]]` or `../../` paths.
- Verified by `@verifier`: **74/74 pytest passed in 27.22s**, `ruff check src tests benchmarks` clean (0 errors). Ready for Phase 4 (`runtime-export`).

## 2026-12-04 — Phase 4: Pure Exporter, Quality Audit, Transactional Bundle & Single Runtime (Verified & Complete)
- Implemented `src/paperforge_ocr/export/` (`markdown.py`, `indexes.py`): pure GFM Markdown projection (`render_fulltext_markdown`, `render_figure_markdown`, `render_table_markdown`, `build_render_map`), `build_role_index`, `build_structure_tree`, and Zotero-free `extract_frontmatter_candidates` with zero input mutation and zero Obsidian wikilinks/callouts.
- Implemented `src/paperforge_ocr/quality/` (`health.py`, `readiness.py`, `feedback.py`, `audit.py`): `build_ocr_health`, 6-indicator `evaluate_readiness`, hash-bound `feedback.py` sidecar, and IR-native `audit_bundle_consistency` (`ConsistencyReport`).
- Implemented `src/paperforge_ocr/storage/bundle.py`: transactional `DocumentBundle` with immutable once-only `raw/`, deterministic `compute_result_hash` + `compute_stage_fingerprints`, and crash-safe `write_derived_atomic`.
- Implemented `src/paperforge_ocr/runtime/` (`errors.py`, `pipeline.py`), `src/paperforge_ocr/cli.py`, and top-level `src/paperforge_ocr/__init__.py` (`parse_document`, unified `derive_document`, `EngineOptions`, `DocumentBundle`, CLI `parse`/`rebuild`/`inspect`/`doctor`/`providers`/`schema`).
- Verified by `@verifier`: **84/84 pytest passed in 35.49s**, `ruff check src tests benchmarks` clean, byte-identical `parse_document` vs `derive_document` parity (`two_entry_parity == 0`) with `fitz`/`pymupdf` blocked.

## 2026-12-04 — Phase 5: Multi-Provider, V2 Compatibility, De-Polluted ML Eval & 20-Paper Shadow Diff (Verified & Complete)
- **Track 5A (Multi-Provider + Public Docs)**: Implemented `src/paperforge_ocr/providers/mineru.py` (`MinerUProvider` normalizing both `content_list.json` and `middle.json` into L1 `RawDocument`) + registered `"mineru"` in `providers/__init__.py` with zero changes outside `providers/`; added `docs/architecture.md`, `docs/ir-schema.md`, and `docs/host-integration.md`.
- **Track 5B (V2 Compatibility Exporter)**: Implemented `src/paperforge_ocr/compat/paperforge_v2.py` (`export_paperforge_v2`) and `paperforge-ocr export-v2` CLI subcommand as a read-only downstream projector from `DocumentBundle`.
- **Track 5C (`ml/` Standalone + `seam1_role` Eval)**: Migrated `ml/` imports cleanly to `paperforge_ocr` and recorded unseen-journal `seam1_role` evaluation in `docs/ml_retrain_eval.json` (shipped `0.9532` Macro-F1 vs zeroed-`_RE_BIO` `0.9529` vs retrained de-polluted 51-dim `0.9642`).
- **Real-World Shadow Diff Hardening**: Fixed `figure_inner_text` claiming & `unresolved_clusters` ownership (`association/figures/inventory.py`, `association/writeback.py`, `quality/audit.py`), Roman-numeral `Table [IVXLCDM]+` prefixes (`semantics/seed_roles.py`), UTF-16 lone-surrogate filtering (`pdf/pdfium.py`), and Windows directory/file rename retries (`storage/bundle.py`, `materialization/objects.py`).
- **Verified by `@verifier`**: **89/89 pytest passed in 39.40s**, `ruff check src tests benchmarks ml` clean, and **20/20** real-world papers in `benchmarks/shadow_diff_eval.py` (`PdfiumBackend` only, `fitz` blocked) passed with `0` crashes and `0` consistency errors (P50 `1824.08 ms/pg`, P95 `2441.74 ms/pg`).
