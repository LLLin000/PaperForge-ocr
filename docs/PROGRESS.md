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

## 2026-12-05 — Benchmark Suite & De-Polluted Bundle Verification (Verified & Complete)
- Upgraded arbiter bundle to `2026.12.05-v2-depolluted` (`535f3a2`): removed remaining `_RE_BIO` features (`seam1_role` 51+32=83 dims `0.9642` Macro-F1; `asset_real_fig` 14 geom dims `0.9718/0.9730` F1) while preserving `inner_text` baseline weights (`0.7979` geom / `0.7910` vis).
- Added parameterized, zero-leakage two-track benchmark suite: `benchmarks/eval_migration_vs_legacy.py` (Track A: Legacy v1 vs Standalone v2), `benchmarks/eval_raw_ocr_lift.py` (Track B: Raw OCR Only vs +PaperForge-ocr v2), and `benchmarks/run_full_benchmark.py`, with sanitized results in `docs/benchmark_results.json` and `docs/BENCHMARK_REPORT.md`.
- **Track A (Legacy v1 vs Standalone v2, `PdfiumBackend`-only with `fitz` blocked)**:
  - **E1 Eval** (30 unseen-journal papers, 10,606 non-unknown blocks, `journal_overlap=0`): v1 `0.9976` vs v2 `0.9746` Macro-F1 against v1-era silver labels; direct v1↔v2 class agreement **`96.95%`** (`90.75%` exact role agreement across 10,656 blocks).
  - **SoM Eval** (100 unseen-journal complex pages, VLM GT): `inner_text` Containment F1 **`0.4422 → 0.6794`** (`+0.2372`), Multi-Panel `0.7891 → 0.7702`, Caption Pairing `0.7774 → 0.7610`, Complete Figure `0.6603 → 0.6381`, Table Pairing `0.4865 → 0.4865`, False Body-Swallow `18.36% → 18.97%` (strictly E1-disjoint 97-page subset: `inner_text` `0.4581 → 0.6708`).
  - **Blind-100** (100 untouched PDFs, 288 keys excluded): **`100/100`** crash-free, **`96/100`** `audit_bundle_consistency` pass, **`20/20` (`100%`)** double-rebuild byte-determinism, `unknown_structural` `135 → 107` (57 improved / 36 tied / 7 regressed), body-char median ratio `1.0369`; uncontended `workers=1` P50 **`1497.78` ms/page** / Peak RSS **`252.9` MB** vs v1 `212.49` ms/page / `361.1` MB.
- **Track B (Raw OCR Only vs +PaperForge-ocr v2)**:
  - **B1 (E1 Eval)**: 6-class Role Macro-F1 **`0.7451 → 0.9746`** (**`+0.2295`**; `table_caption` `0.0000 → 0.9730`, `figure_caption` `0.7086 → 0.9858`).
  - **B2 (Noise Suppression)**: **`100.00%`** elimination of E1/Blind-100 chrome/debris vs Raw-Label-Filtered (`0` leaks); SoM GT `inner_text` body leakage reduced **`68.94% → 19.70%`** (`71.43%` block elimination) while retaining **`98.27%`** of GT body/formula characters.
  - **B3 (SoM Visual Reconstruction)**: vs Raw OCR / Nearest-Below Heuristic — Multi-Panel `0.0000 / 0.6939 → 0.7702`, `inner_text` `0.0000 / 0.0000 → 0.6794`, Caption Pairing `0.0000 / 0.6052 → 0.7610`, Complete Figure `0.0274 / 0.4682 → 0.6381`, Table Pairing `0.0000 / 0.6341 → 0.4865`.
  - **B5 (olmOCR-style Assertions, Blind-100)**: **`95/100`** all-8 pass (`100/100` `zero_unowned_inner_text_leak`, `chrome_suppression_in_markdown`, `reference_zone_integrity`, `raw_immutability_preserved`, `markdown_embed_integrity`; `99/100` `zero_duplicate_figure_ids`; `96/100` `zero_double_owned_assets` & `bundle_consistency_pass`).
  - Documented 3 surfaced `src/paperforge_ocr/` findings in `docs/BENCHMARK_REPORT.md` (`xy_cut_plus_order` 2-col interleaving `R→L` jumps `4.23 → 25.96`, 4 Blind-100 figure-vs-table ownership conflicts, `_sync_render_index_defaults` omitting `figure_inner_text`).
- **Verified by `@bench-verifier`**: `ruff check src tests benchmarks ml` clean, **89/89 pytest passed**, zero personal paths/private keys in committed benchmark artifacts, and independent live re-run of `benchmarks/eval_raw_ocr_lift.py` on E1 + SoM matched `docs/benchmark_results.json` identically.

## 2026-12-05 — Layout, 4-State Zones, Uncaged ML & Dual-Ownership Hardening (Verified & Complete)
- **Multi-Column Reading Order (`layout/ordering.py`, `evidence/blueprint.py`, `runtime/pipeline.py`)**: Excluded chrome/noise blocks (`page_header`, `page_footer`, `noise`, `frontmatter_noise`, `watermark`, `formula_number`, `figure_inner_text`, raw `header`/`footer`/`number`) before XY-Cut++, enabled centered narrow headings to split horizontal bands, added tight academic gutter (`>=0.004*pw`) + `PageVectorLayout.v_rules` + center projection fallback, and ran `merge_box_content` before `order_document_blocks`.
- **4-State Macro Zones & Cover/Manuscript Handling (`pdf/backend.py`, `evidence/blueprint.py`, `semantics/seed_roles.py`, `semantics/gates.py`, `semantics/normalize.py`, `arbiter/hybrid.py`, `export/markdown.py`)**:
  - Simplified `decode_macro_zones` to 4 states (`FRONTMATTER`, `ABSTRACT`, `BODY`, `REFERENCES`) with clean `REFERENCES -> BODY` exit (`-1.2`), captured PDF TOC `References` into `ref_anchor_page`, guarded `pg <= 2` numbered affiliations from seeding `reference_item`, and added `figure_inner_text` to `non_render` in `_sync_render_index_defaults`.
  - Prevented `Journal Pre-proof` / `Accepted Manuscript` banners from stealing `paper_title`, shifted `has_cover_p1` windows by `+1`, mapped left-margin numeric `aside_text` line numbers to `noise`, uncaged Seam 1 `FRONTMATTER` boilerplate demotion (`conf >= 0.90`), and guarded `build_document_abstract_span` + `render_fulltext_markdown` against `frontmatter_noise` (`render_default=False`).
- **Dual-Ownership Resolution, Continuation & Uncaged Seam 4 (`association/stage.py`, `association/writeback.py`, `association/figures/*`)**:
  - Updated `write_back_figure_roles` (`role_candidate`) and `resolve_media_asset_conflicts` to strip arbitrated assets cleanly across all inventories/ledgers (**zero** figure+table dual-ownership), scoped `ContinuationCaptionPass` away from distinct numbered neighbor pages, extended `inner_text` writeback across all asset pages, and uncaged Seam 4 (`score_assets_real_figure_batch`, `area < 0.08`, `p_real < 0.20`) across all pages with adjacent unnumbered portrait-caption demotion.
- **Benchmark Instrumentation & Targeted Regression Tests (`tests/test_hardening_regressions.py`, `benchmarks/*`)**:
  - Fixed spanning `S` block column-state reset in `benchmarks/eval_raw_ocr_lift.py` (`_order_metrics_for_seq`), added `v2_postprocess_only` (`materialize_assets=False`) vs `v2_full_with_crop` (`materialize_assets=True`) sequential latency split in `benchmarks/eval_migration_vs_legacy.py`, and added 5 regression tests in `tests/test_hardening_regressions.py`.
- **Verified by `@bench-reverifier`**:
  - `ruff check src tests benchmarks ml`: **0 errors**; `pytest -v`: **94/94 passed** (`35.53s`).
  - **Before (`c18d11f`) → After (Hardened) Full Benchmark (`PdfiumBackend`-only, `fitz` blocked)**:
    - Blind-100 `R→L` backward jumps / 100 trans: `25.96 (283)` → **`0.55 (3)`**; E1 Eval `R→L` jumps: `12.79 (44)` → **`0.00 (0)`**.
    - Blind-100 `audit_bundle_consistency`: `96/100` → **`100/100 (100.00%)`**; `zero_double_owned_assets`: `96/100` → **`100/100`**; `chrome_suppression_in_markdown`: **`100/100`** (`0` E1/Blind-100 chrome leaks); olmOCR 8-assertion all-pass: `95/100` → **`99/100 (99.00%)`**.
    - Sequential (`workers=1`, 20 papers): `v2_postprocess_only` P50 **`1197.74` ms/pg** (Peak RSS **`208.8` MB**), `v2_full_with_crop` P50 `1497.78` → **`1239.41` ms/pg** (`254.8` MB) vs v1 `194.70` ms/pg (`362.2` MB).
    - E1 Role Macro-F1: `0.9746` → **`0.9768`**; SoM `table_pairing` F1: `0.4865` → **`0.6341`** (`+0.1476`), `same_figure` `0.7652`, `inner_text` `0.6729`, `caption_match` `0.7522`, `complete_figure` `0.6381`.
    - 80-paper zone/archetype audit: overall zone accuracy `0.9641` → **`0.9679`**, `FRONTMATTER` F1 `0.4494` → **`0.5995`**; 20-paper `author_bio` audit: bio-caption false positives reduced **`6 → 2`** (`0` portraits leaked into `matched_figures`).

## 2026-12-05 — Single-Open PDF Caching, Hot-Loop Vectorization & L2 Evidence Cache (Verified & Complete)
- **Single-Pass PDF Extraction & Bounded Per-Page Caching (`pdf/pdfium.py`, `evidence/pdf_spans.py`, `evidence/__init__.py`)**:
  - Replaced redundant per-char `BBox`/`PdfCharSpan` allocations in `PdfiumDocumentHandle._extract_raw_chars` with lightweight primitive tuples, hoisted `ctypes.byref` buffers, `ctypes.addressof(tobj.contents)` pointer caching, and inline `rot == 0` / horizontal-matrix fast paths.
  - Added bounded LRU caches on `PdfiumDocumentHandle` (`_raw_chars_cache` cap 4; `_spans_cache`, `_lines_cache`, `_words_cache`, `_vectors_cache` cap 128; `_native_hints_cache`) cleared on `close()`, plus `pdf_lines_from_evidences` and `prewarm_words_pages` to eliminate duplicate PDF scans across `extract_document_evidence`, `backfill_span_metadata_from_pdf`, `backfill_missing_text_from_pdf`, and blueprint line extraction.
  - Added raw float AABB early-exit in `_span_hits_bbox` / `_bbox_overlap_ratio` and lazy span indexing in `backfill_span_metadata_from_pdf`.
- **ONNX/NPZ Singleton & Direct Crop Materialization (`arbiter/hybrid.py`, `materialization/objects.py`)**:
  - Keyed `_BUNDLE_CACHE` by `(models_dir, allow_onnx, manifest/npz/onnx mtime_ns+size)` with double-checked `_BUNDLE_LOAD_LOCK` across calls, shared preloaded `pdf_hints` and `vector_layouts`, and precomputed normalized page/asset boxes per batch.
  - Routed single-crop pages (`use_disk_page_cache=False`, `page_crop_counts <= 1`) directly to `crop_region_rgb(dpi=144.0)` instead of full-page `render_page_rgb`.
- **Immutable L2 Evidence Cache & In-Memory Raw Pass-Through (`runtime/pipeline.py`, `storage/bundle.py`, `storage/__init__.py`)**:
  - Passed in-memory `_raw_doc` from `parse_document` to `derive_document`, added `dump_compact_json` for `evidence/*.json`, and added `evidence/evidence_cache.json` keyed by `cache_version + raw_hash + pdf_fingerprint + pdf_backend + pdf_backend_version` so warm `derive_document()` rebuilds skip PDF scanning cleanly and invalidate automatically on `pdf_fingerprint` or `raw_hash` changes.
- **Performance Regression Tests & Full Re-Benchmark (`tests/test_performance_contracts.py`, `benchmarks/*`, `docs/BENCHMARK_REPORT.md`, `docs/benchmark_results.json`)**:
  - Added `tests/test_performance_contracts.py` verifying single-open PDF handle reuse & bounded LRU caches, ONNX `InferenceSession` + NPZ singleton caching, and byte-identical L2 evidence cache rebuild + `pdf_fingerprint`/`raw_hash`/corrupt-cache invalidation.
  - Added `v2_rebuild_cached` measurement to `benchmarks/eval_migration_vs_legacy.py` and Section `0.1` Before-vs-After table to `benchmarks/run_full_benchmark.py`.
  - **Verified (`PdfiumBackend`-only, `fitz`/`pymupdf` blocked)**:
    - `ruff check src tests benchmarks ml`: **0 errors**; `pytest -v`: **97/97 passed** (`test_architecture_guards.py` 5/5).
    - **Before (`da632d0`) → After Speedup (20p sequential `workers=1`)**:
      - Cold `v2_postprocess_only`: `1197.74 / 1254.61` → **`215.76 / 239.47 ms/pg`** (**5.55x / 5.24x faster**, Peak RSS `208.8 → 210.2 MB`; faster Mean/P95 than Legacy v1 PyMuPDF `254.19 / 678.84`).
      - Warm `v2_rebuild_cached`: `1197.74 / 1254.61` → **`106.12 / 119.41 ms/pg`** (**11.29x / 10.51x faster**, Peak RSS `210.2 MB`).
      - Cold `v2_full_with_crop`: `1239.41 / 1304.57` → **`262.96 / 290.00 ms/pg`** (**4.71x / 4.50x faster**, Peak RSS `254.8 → 215.2 MB`).
      - Blind-100 Full Pool (`v2`): `1358.38 / 1379.18` → **`308.15 / 344.85 ms/pg`** (**4.41x / 4.00x faster**, Peak RSS `283.0 → 256.9 MB`).
    - **Zero Accuracy / Consistency Regression**: Blind-100 `audit_bundle_consistency` **`100/100`**, `zero_double_owned_assets` **`100/100`**, `chrome_suppression_in_markdown` **`100/100`**, olmOCR all-8 **`99/100`**, `R→L` jumps **`0.55`** (Blind-100) / **`0.00`** (E1), E1 Role Macro-F1 **`0.9768`**, SoM `table_pairing` **`0.6341`** / `complete_figure` **`0.6381`** / `inner_text` **`0.6729`**.

## 2026-12-05 — Pre-Release Hardening & Host-Agnostic Cleanup (Verified & Complete)
- **Host-Agnostic Projection & Zero Host Coupling (`export/project.py`, `export/__init__.py`, `__init__.py`, `cli.py`, `docs/host-integration.md`)**:
  - Removed `src/paperforge_ocr/compat/` (`paperforge_v2.py`) and CLI `export-v2`; replaced with generic `project_bundle(bundle_dir, output_dir, *, format="gfm"|"obsidian", mirror_root_markdown=False, asset_prefix="assets") -> ProjectionResult` and `paperforge-ocr export` with zero `zotero_key`, `paperforge_v2`, or `ocr_pipeline_version` hardcoding.
- **Packaging, Zero-Dep HTTP Fallback & CLI Flag Consistency (`pyproject.toml`, `providers/paddleocr.py`, `quality/readiness.py`, `cli.py`)**:
  - Bounded `onnxruntime>=1.18; python_version < '3.15'`, added optional `[paddleocr]` (`requests>=2.31`) and `[yaml]` (`pyyaml>=6.0`) extras, added stdlib `urllib.request` `_UrllibSession` fallback in `PaddleOCRTransport`, added clear `pip install paperforge-ocr[yaml]` error in `load_readiness_policy`, and unified `--output`/`-o` across `parse`, `export`, and `schema`.
- **Association, Structure Tree, Math & Materialization Fixes (`association/`, `evidence/blueprint.py`, `export/`, `materialization/`, `quality/audit.py`)**:
  - Added deterministic `table_id` (`table_001`..`table_NNN`, `table_sNNN`, `table_edNNN`, `table_aNNN`) + numerical ordering + non-empty `_object_owner_id` writeback + clean skip of `source_asset_unavailable` standalone table markdown files.
  - Fixed `build_structure_tree` `sec:opening` `(page, block_id)` pairing to match `pre_body_events[0]` instead of creating dangling cross-page references.
  - Claimed panel labels adjacent to matched tables onto the table (`_object_owner_role="panel_label"`) and demoted remaining unclaimable seed-tagged panel labels cleanly while keeping `audit_bundle_consistency` strict on real `figure_inner_text` leaks.
  - Supported `"Figure 7. Cont."` continuations and lowercase `Figure 4a/4b` sub-figures while rejecting inline prose (`"Figure 3a,b show..."`).
  - Fixed adjacent inline math delimiters (`($386 \pm 160$$\mu$m)` -> `($386 \pm 160$ $\mu$m)`), `$ ^{3} $` trimming (including inside HTML `<table>` cells via `_html_table_to_gfm` and `render_table_object_markdown`), genuine `$$...$$` display math preservation, and currency safety.
- **Verified by `@polish-verifier`**:
  - Replaced `tests/test_compat_v2.py` with `tests/test_export_project.py`, updated `tests/test_architecture_guards.py` (zero host tokens), and added `tests/test_pre_release_fixes.py`: `ruff check src tests benchmarks ml` **0 errors**; `pytest -v`: **107/107 passed** (`32.21s`).
  - **21/21 real papers** (`PdfiumBackend`, `fitz` blocked) passed `audit_bundle_consistency` (`error_count == 0`), including `24A2QUAH` (`table_001`..`table_009` + clean inline & table math), `7ZZN6PUW` (`sec:opening=4:p4_b4`), `29RE4EMX`, `27MFWJWJ`, `4ZCBXS4P`, 14 stress `unowned_inner_text` candidates, `JD8T7YHD` (`Figure 7. Cont.` / `Figure 3a,b show` rejected), and `3P98ZJJA` (`figure_004a`..`figure_004d`).
  - **Clean wheel + isolated-venv smoke test**: built `paperforge_ocr-0.1.0-py3-none-any.whl` (`1,965,273` B, `84` entries, `0` leaked files), imported all `74` submodules without `pymupdf`/`requests`/`pyyaml`/`paperforge`/`PYTHONPATH`, and passed `doctor`, `providers`, `schema --output`, `parse --output`, `rebuild`, `inspect`, `export --format gfm --output`, `export --format obsidian --output`, and optional-dep fallbacks (`EXIT 0`).

## 2026-12-05 — Plural `Figs.` Fix & Deterministic Release Packaging (Verified & Complete)
- **Plural `Figs.` Prefix Fix (`association/figures/scoring.py`, `tests/test_pre_release_fixes.py`)**:
  - Updated `_FIGURE_NUMBER_PATTERN` (`Fig\.?` -> `Figs?\.?`) so plural captions such as `"Figs. 2-A through 2-D..."` parse cleanly as `figure_number=2`, `figure_namespace="main"` (`figure_002`) instead of consuming `"s"` as supplementary prefix `S` (`figure_s002`), while preserving `"Fig. S2"` as `figure_s002`.
- **Deterministic Wheel Builder & Release Automation (`scripts/build_release_wheel.py`, `.github/workflows/release.yml`, `docs/PACKAGING-AND-RELEASE.md`)**:
  - Added `scripts/build_release_wheel.py --outdir <dir> [--json]` using `SOURCE_DATE_EPOCH` from `git log -1 --format=%ct`, `python -m build --wheel --no-isolation`, zip hygiene + SHA-256 verification of `arbiter/models/{manifest.json,mobilenetv3_small_s16.onnx,ocr_arbiter_heads.npz}`, `checksums.txt` generation, and clean JSON metadata output.
  - Added `.github/workflows/release.yml` (`push` `v*` tags + `workflow_dispatch` with optional `publish_pypi`) covering `ruff`, `pytest -v`, deterministic wheel build, isolated-venv `doctor --json` / `providers --json` smoke check, GitHub Release asset upload, and optional OIDC PyPI publishing.
  - Documented local dev, deterministic wheel builds, and companion-wheel host bundling in `docs/PACKAGING-AND-RELEASE.md`.
