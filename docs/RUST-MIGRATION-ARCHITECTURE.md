# PaperForge-ocr Rust Migration Architecture & Blueprint (`paperforge-ocr-rs`)

> **Status**: Proposed Technical Blueprint (v1.0)
> **Scope**: Migrate `PaperForge-ocr`'s **inference, PDF evidence extraction, 5-layer IR post-processing, object association, materialization, and projection runtime** (`src/paperforge_ocr/`, 42,460 Python LOC across 96 modules) to a standalone Apache-2.0 Rust binary/library (`paperforge-ocr-rs`).
> **Retained in Python**: `ml/` training/distillation/export pipelines and `benchmarks/` (187-paper dual-track E1+SoM+Blind-100 + 300-paper stress + 20/20 byte-determinism golden suites) remain in Python as the permanent regression oracle and model authoring workbench.

---

## 1. Executive Summary & Architectural Goals

`PaperForge-ocr` already runs its entire arbitration and post-processing stack **CPU-only** with a 1.96 MB model bundle (`mobilenetv3_small_s16.onnx` + `ocr_arbiter_heads.npz`, 9.7 ms/page median ONNX CPU latency). Current Python runtime latency (`215.76 ms/pg` cold postprocess, `106.12 ms/pg` cached rebuild, `262.96 ms/pg` full with crop, `210–257 MB` peak RSS) is dominated by Python interpreter dispatch, GIL serialization across pages, NumPy/JSON dict boxing/unboxing, and per-block `pypdfium2` ctypes FFI overhead — not by ML compute.

Moving the runtime to `paperforge-ocr-rs` preserves all architectural principles (**A1–A8**), the **5-layer frozen IR (L1–L5)**, **4 explicit `CoordinateSpace`s**, the **SDK Protocol 0.1.0 CLI/JSON/JSONL contract**, and **Apache-2.0 license purity** (zero AGPL PyMuPDF in core), while delivering:

| Dimension | Current Python (`v0.1.6`, `PdfiumBackend`) | Target Rust (`paperforge-ocr-rs`) | Improvement Factor |
|---|---:|---:|---:|
| Cold postprocess (`materialize=false`, P50) | `215.76 ms/pg` (Mean `239.47`) | **`< 50 ms/pg`** (stretch `25–35 ms/pg`) | **4.3–8.6x** |
| Cached L2 rebuild (`materialize=false`, P50) | `106.12 ms/pg` (Mean `119.41`) | **`< 10 ms/pg`** (stretch `4–8 ms/pg`) | **10.6–26x** |
| Full pipeline w/ asset crop (P50) | `262.96 ms/pg` (Blind-100 `308.15`) | **`< 80 ms/pg`** | **3.3–3.9x** |
| Peak RSS (uncontended 20p / Blind-100) | `210.25 MB` / `256.95 MB` | **`< 90 MB`** (hard ceiling) | **2.3–2.9x** |
| Process cold-start (`--version`, `doctor`) | ~250–600 ms (Python + NumPy/ORT import) | **`< 15 ms`** | **17–40x** |
| Rebuild byte-determinism | `20/20` (`100%`) | **`20/20` (`100%`, SHA-256 identical)** | Parity |
| Distribution footprint | Python 3.11+ venv + wheels (~180–300 MB) | Single native binary + `pdfium` lib (~25–45 MB) + 1.96 MB model bundle | **~5x smaller** |

### Non-Goals

- **No ML training in Rust**: PyTorch/LightGBM/scikit-learn training, feature ablation, and model bundle export stay in `ml/`.
- **No benchmark rewrite in Rust**: `benchmarks/` (`eval_migration_vs_legacy.py`, `eval_raw_ocr_lift.py`, `run_visual_benchmark.py`, `bench_diff.py`, `release_gate.py`) invokes the compiled `paperforge-ocr-rs` CLI binary through the same `DocumentBundle` contract to guarantee an independent, uncorrupted oracle.
- **No host coupling (Principle A7)**: `paperforge-ocr-rs` never depends on host vault databases, Zotero schemas, or daemon internals.
- **No default local CPU OCR**: As established in `docs/NATIVE_LAYOUT_FEASIBILITY.md`, local PP-OCRv4 CPU recognition takes 40–57 s/page and is not a replacement for remote providers or native text extraction. `paperforge-ocr-rs` keeps remote/preparsed providers plus the planned `auto` page-routed native-text fast path.

---

## 2. High-Level Architecture & Data Flow

```mermaid
flowchart TD
    subgraph Providers["Edge Adapters (paperforge-ocr-providers)"]
        P1["preparsed / ocr_payload / blocks.raw.jsonl"]
        P2["paddleocr HTTP/TLS (ureq/reqwest)"]
        P3["mineru local / mineru_api v4"]
        P4["native (planned auto page router)"]
    end

    subgraph L1["L1 Observation (Immutable)"]
        RAW["RawDocument / RawPage / RawBlock\n(raw/raw_document.json)"]
    end

    subgraph L2["L2 Evidence (rayon per-page + pdfium-render)"]
        PDF["PdfiumBackend (per-thread isolated handle\nor single-open serialized FPDF*)"]
        SPANS["PdfCharSpan / PdfLineEvidence\nPageVectorLayout / PdfNativeHints"]
        IMAGES["PdfImageObj / FloatRegions\n(evidence/evidence_cache.bin or .json)"]
    end

    subgraph L3["L3 Candidate (Deterministic CPU)"]
        SEED["seed_roles + structural_cues + merge_box_content"]
        XY["xy_cut_plus_order (<0.05 ms/pg)"]
        VIT["decode_macro_zones (4-state Viterbi, <0.05 ms/doc)"]
        BP["DocumentBlueprint"]
    end

    subgraph L4["L4 Decision (ort + flat GBDT/MLP + VOE v2)"]
        ORT["ort MobileNetV3-Small ONNX\n[1,3,512,384] -> [1,96,16,12]"]
        HEADS["Zero-copy NPZ/.pfarb Heads\n(MLP + LGBM + PCA + TF-IDF SVD + MC Stacker)"]
        ASSOC["VOE v2 Engine (Stage 0->1->2->3A->3D->3B->3C->4)\n+ optional legacy 18-pass behind feature flag"]
        WB["post_match_normalize + commit_voe_graph\n+ apply_object_writebacks (Seam 4)"]
        MAT["materialization (inner_text bbox expansion\n+ zero-copy BGR->PNG/JPEG crop)"]
    end

    subgraph L5["L5 Projection (Read-only, Deterministic)"]
        EXP["GFM / Obsidian Markdown + render-map\n+ role-index + structure-tree + frontmatter"]
        QUAL["HealthSummary + Readiness (6-ind)\n+ ConsistencyReport (IR Audit)"]
        BUNDLE["DocumentBundle Atomic Swap + Journal\n+ result-hash.txt (NUL-delimited SHA-256)"]
    end

    Providers --> RAW
    RAW --> L2
    PDF --> SPANS
    PDF --> IMAGES
    RAW --> SEED
    SPANS --> SEED
    SEED --> XY --> BP
    BP --> VIT --> BP
    BP --> HEADS
    IMAGES --> ORT --> HEADS
    HEADS --> ASSOC --> WB --> MAT
    WB --> EXP
    WB --> QUAL
    MAT --> EXP
    EXP --> BUNDLE
    QUAL --> BUNDLE
```

---

## 3. Exact Python-to-Rust Module Mapping (All 5 Frozen IR Layers)

The target Rust codebase splits cleanly into a cohesive workspace-compatible crate hierarchy (`crates/paperforge-ocr-*` or `paperforge-ocr-rs/crates/*`), maintaining strict one-way layer dependencies enforced at compile time by Cargo rather than AST guard tests.

### 3.1 Cross-Cutting Infrastructure & Core Contracts

| Python Module (`src/paperforge_ocr/`) | LOC | Rust Crate / Module | Responsibility & Key Translation Notes |
|---|---:|---|---|
| `ir/geometry.py` | 321 | `paperforge-ocr-ir::geometry` | Newtype-checked `CoordinateSpace` enum (`Provider`, `PdfUser`, `PageNormalized`, `Raster`) + `BBox` (`Copy`, `#[repr(C)]`, 4×`f64` + tag). Consider optional phantom-typed `TypedBBox<S>` internally and runtime-checked `BBox` at serde boundaries so mismatched space ops return `Err(CoordinateSpaceError)` (or fail at compile time). |
| `ir/layers.py` | 768 | `paperforge-ocr-ir::layers` | Immutable Rust structs (all 28 IR models across L1–L5) using `Arc<str>` / `Box<[T]>` / `BTreeMap` (sorted keys by construction for canonical serialization). `BlockRole`, `MacroZone` as `#[non_exhaustive]` `Copy` enums with exact `serde(rename_all = "snake_case")` string parity. |
| `ir/schema.py` | 281 | `paperforge-ocr-ir::schema` | Replace runtime reflection with `schemars` Draft 2020-12 derives (optional `schema` feature so runtime binary stays lean). `paperforge-ocr schema --out` emits identical JSON Schema keys for all 27 IR contract models. |
| `runtime/errors.py` | 42 | `paperforge-ocr-core::errors` | `thiserror` typed hierarchy mapping 1:1 to SDK Protocol 0.1.0 error codes (`invalid_input`, `not_found`, `permission_denied`, `auth_missing`, `provider_error`, `rate_limited`, `timeout`, `network_error`, `verification_failed`, `cancelled`, `internal`). |
| `versioning.py` + `engine_manifest.json` | 189 | `paperforge-ocr-core::versioning` | Embed `engine_manifest.json` via `include_str!`; compile-time stage versions (`raw_ingest=1`, `semantics=3`, `figure_assoc=4`, `table_assoc=4`, `render=1`), 11 signal bits (`HAS_UNMATCHED_FIG_LEGEND`..`HAS_SIGNAL_FINGERPRINT`), and upgrade rule predicates. |
| `storage/bundle.py` | 451 | `paperforge-ocr-storage::bundle` | Transactional `DocumentBundle`: immutable `raw/`, staging dir, crash-recovery `.bundle-journal.json`, Windows AV/indexer backoff rename (`replace_with_retry`), canonical JSON/JSONL writer, and exact `result-hash.txt` SHA-256 (see §6.3). |
| `providers/{base,status,preparsed,paddleocr,mineru,mineru_api}.py` | 2,437 | `paperforge-ocr-providers` | `OcrProvider: Send + Sync` trait; unified `ProviderStatus` snapshot schema (`ready`, `auth_required`, `dependency_missing`, `credential_env` names only — zero secret values); `--cancel-stdin` `AtomicBool` watcher thread returning exit `130` + `{"event":"cancelled"}`. HTTP via `ureq` (pure-Rust `rustls`, matching `PaperForge-embed`). |
| `cli.py` | 437 | `paperforge-ocr-cli` (`bin/paperforge-ocr`) | `clap` v4 derive parser implementing exact subcommands: `--version`, `parse`, `rebuild`, `inspect`, `doctor`, `providers`, `schema`, `export`. Machine-only stdout under `--json`/`--progress`; diagnostics strictly on stderr. |

### 3.2 L1 Observation Layer (Immutable Provider Input)

| Python Module | LOC | Rust Module | Translation Notes |
|---|---:|---|---|
| `providers/base.py` (`compute_raw_hash`) | 142 | `paperforge-ocr-ir::raw` | `RawDocument`, `RawPage`, `RawBlock` with `schema_version = "2.0.0"`. Canonical SHA-256 `raw_hash` computed with deterministic `BTreeMap` key ordering. |
| `providers/preparsed.py` | 218 | `paperforge-ocr-providers::preparsed` | Streaming `serde_json` parser for `ocr_payload.json`, `blocks.raw.jsonl`, `raw_document.json`. Zero full-file string duplication via `BufReader`. |
| `providers/paddleocr.py` | 614 | `paperforge-ocr-providers::paddleocr` | Async polling + retry/backoff + URL extraction + payload normalization. Reads credentials exclusively from env vars or `--provider-config-file` (zero argv secrets). |
| `providers/mineru.py` + `mineru_api.py` | 1,344 | `paperforge-ocr-providers::mineru` | Local CLI/zip bundle + MinerU v4 API adapter emitting normalized `RawDocument` in `PAGE_NORMALIZED` space. |

### 3.3 L2 Evidence Layer (`pdfium-render` + Spans + Vectors + Images)

| Python Module | LOC | Rust Module | Translation Notes |
|---|---:|---|---|
| `pdf/backend.py` | 450 | `paperforge-ocr-evidence::pdf::backend` | `PdfBackend: Send + Sync` & `PdfDocumentHandle` traits. `strip_font_subset_prefix`, `sanitize_native_hints`, `distill_page_vector_layout`. Zero AGPL `fitz`/`pymupdf` dependency (strictly Apache-2.0 / BSD-3-Clause core). |
| `pdf/pdfium.py` | 1,320 | `paperforge-ocr-evidence::pdf::pdfium` | `pdfium-render` (+ direct raw FFI where `pdfium-render` omits TeX matrix helpers). **Must preserve all 3 empirically validated optimizations**: (1) TeX font-size matrix scaling `FPDFText_GetFontSize * hypot(mat.c, mat.d)` (`0.0000 pt` median delta vs PyMuPDF), (2) `FPDFText_GetTextObject` pointer-keyed style cache `(font, flags, weight, fill_color)`, (3) recursive `FPDF_PAGEOBJ_FORM` CTM composition for vector rules/table bands & repeating margin image digests. Render directly to `FPDFBitmap_BGR` (`rev_byteorder=true`) for zero-copy tensor/crop intake. |
| `pdf/pymupdf.py` | 285 | *Not migrated (optional legacy)* | Remains Python-only under `[pymupdf]` extra for cross-backend oracle diffing in `benchmarks/`. |
| `evidence/pdf_spans.py` | 1,346 | `paperforge-ocr-evidence::spans` | `extract_page_evidence`, `extract_document_evidence`, `backfill_span_metadata_from_pdf`, `backfill_missing_text_from_pdf`. Spatial indexing via flat sorted-by-`y0` sweep or `rstar` R-tree instead of O(N×M) Python loops. |
| `evidence/blueprint.py` (native hints & style helpers) | ~600 | `paperforge-ocr-evidence::hints` | `parse_pdf_native_hints_raw`, `extract_pdf_native_hints`, `count_h_rules_in_box`, `overlaps_table_band`, `has_separator_between`, `extract_pdf_style`, `_physical_span_observations`. |
| `evidence/float_regions.py` | 512 | `paperforge-ocr-evidence::float_regions` | `propose_float_regions`, `compute_pair_float_features` (consumes `PageVectorLayout` + `PdfImageObj` + block geometry). |
| *Cache serialization* | (in `pipeline.py`) | `paperforge-ocr-evidence::cache` | Support reading/writing legacy `evidence/evidence_cache.json` for Python parity during R0–R3, plus compact binary `evidence_cache.bin` (or `rkyv`/`bincode` v2 with `cache_key` version header) to cut cached rebuild deserialize time from ~50 ms to `< 1 ms`. |

> **PDFium thread-safety note**: PDFium's C library is **not thread-safe** for concurrent calls into the same library instance across threads (`FPDF_*` uses global FreeType/renderer state). In Rust, isolate PDFium behind either:
> - a dedicated single PDFium worker thread fed via bounded `crossbeam-channel` for page extraction/rendering while `rayon` executes CPU-bound layout/VOE/feature/GBDT/export work in parallel, **or**
> - per-worker-process parallelism for multi-document batch ingestion.
> Do **not** call `Pdfium::new()` concurrently across `rayon` threads inside a single process without verifying platform build flags (`FPDF_InitLibraryWithConfig` mutex guard).

### 3.4 L3 Candidate Layer (`xy_cut_plus` + 4-State Viterbi + Seed Roles)

| Python Module | LOC | Rust Module | Translation Notes |
|---|---:|---|---|
| `semantics/structural_cues.py` | 241 | `paperforge-ocr-semantics::cues` | Precompiled `once_cell`/`std::sync::LazyLock` `regex::Regex` (or `fancy-regex` only if lookarounds exist — verify and rewrite lookarounds to DFA regex where possible for linear-time guarantees). `roman_to_int`, `has_figure_prefix`, `has_table_prefix`, `is_body_verb_caption`. |
| `semantics/seed_roles.py` | 878 | `paperforge-ocr-semantics::seed_roles` | `assign_seed_roles`, `is_preproof_marker`, `merge_adjacent_headings`, `merge_box_content`. Emits `RoleAssignment` without premature role hardening (preserves V3 invariant: matching sees `role_candidate -> role -> seed_role`). |
| `semantics/gates.py` | 408 | `paperforge-ocr-semantics::gates` | `build_document_abstract_span`, `evaluate_structural_gate` (non-destructive structural gates). |
| `semantics/decisions.py` | 117 | `paperforge-ocr-semantics::decisions` | Typed `DecisionRecord` ring/vec + `decisions.jsonl` writer (no dynamic dict bags). |
| `layout/ordering.py` | 491 | `paperforge-ocr-layout::ordering` | `quantize_row_key`, `order_page_blocks`, `order_document_blocks`, `split_merged_heading_blocks` (container-atomic grouping). |
| `evidence/blueprint.py` (`xy_cut_plus_order`) | ~270 | `paperforge-ocr-layout::xy_cut` | Exact hierarchical-mask XY-Cut++ port with identical scaled thresholds: `min_x_gap = pw * 0.012` (min `4.0` if `pw > 20.0`), `tight_x_gap = pw * 0.004` (min `1.5`), `min_y_gap = ph * 0.008` (min `3.0`). Chrome partition (`top_chrome` / `bot_chrome` by `0.5 * (y0 + y1) < ph * 0.5`). Parallel per page via `rayon` (`< 0.05 ms/pg`). |
| `evidence/blueprint.py` (`decode_macro_zones`) | ~95 | `paperforge-ocr-layout::viterbi` | Exact 1D Viterbi over 4 states `[FRONTMATTER, ABSTRACT, BODY, REFERENCES]` with identical `init_bias = [0.6, 0.0, -0.3, -4.0]`, exact 4×4 `_MACRO_TRANSITION_LOGP` matrix (`f64`), cover-page-1 detection (`detect_cover_page_one`), and `ref_start_page` priors. Fixed stack array `[f64; 4]` DP step — **zero heap allocation per block** (`< 0.05 ms/doc`). |
| `evidence/blueprint.py` (`build_document_blueprint`) | ~715 | `paperforge-ocr-layout::blueprint` | `DocumentBlueprint`, `detect_split_paragraph_continuations`, `infer_authoritative_heading_level`. |
| `layout/diagnostics.py` | 136 | `paperforge-ocr-layout::diagnostics` | Read-only `diagnose_page_layout` / `diagnose_document_layout`. |

### 3.5 L4 Decision Layer (`ort` MobileNetV3-Small + NPZ Heads + Association + Materialization)

#### A. Hybrid ML Arbiter (`arbiter/hybrid.py`, 3,083 LOC → `paperforge-ocr-arbiter`)

Exact frozen model bundle (`bundle_version = "2026.12.11-v7-voe-unified"`, total `1,961.6 KB`):

| File | Size (bytes) | SHA-256 | Role |
|---|---:|---|---|
| `mobilenetv3_small_s16.onnx` | `1,137,523` | `7f2884c50281511216a8f3b83707e8c2520661943977cc6237e8d0c423e292ca` | Vision backbone: `image: [1, 3, 512, 384] f32` (RGB `/255.0`, ImageNet mean `[0.485, 0.456, 0.406]`, std `[0.229, 0.224, 0.225]`) → `feat: [1, 96, 16, 12] f32` |
| `ocr_arbiter_heads.npz` | `871,143` | `b73b4b5ef960c4aa4fbddd50f9d9698ed92b20211ea1b740148596973ad5ed45` | 119 arrays across 9 tabular/hybrid heads (all verified `numpy_parity_max_diff = 0.0`) |

All 119 NPZ keys map cleanly to zero-copy structs loaded via `ndarray-npy` (reading `.npz` zip directly with `zip` crate) — **zero model retraining or conversion required**, preserving 100% bit-identical SHA-256 verification against `manifest.json`:

| Head Name | Kind | Feature Dim (Geom / Vis) | Exact NPZ Tensor Shapes |
|---|---|---|---|
| `seam1_role` | 3-layer MLP (ReLU + softmax, 6 classes) | `51 struct + 32 SVD = 83` | `w0 (83,64)`, `w1 (64,32)`, `w2 (32,6)`, `mean/scale (83)`, `seam1_idf (2000)`, `seam1_svd_components (32,2000)`, `seam1_vocab_terms (2000)` |
| `seam1_meta_callout` | 3-layer MLP (5 classes) + Logistic MC Stacker | `93 struct + 24 SVD = 117` | `w0 (117,64)`, `w1 (64,32)`, `w2 (32,5)`, `seam1_mc_idf (1200)`, `seam1_mc_svd_components (24,1200)`, `seam1_mc_stack_coef (5,20)`, `intercept (5)` |
| `same_figure` | Dual LightGBM (150 trees each) + PCA | `66 geom / 88 vis` | `pca_components (20,192)`, `pca_mean (192)`, `roots (150)`, `geom nodes (4346)`, `vis nodes (4348)` |
| `inner_text` | Dual LightGBM (150 trees each) + PCA | `50 geom / 72 vis` | `pca_components (20,192)`, `pca_mean (192)`, `roots (150)`, `geom nodes (4350)`, `vis nodes (4350)` |
| `caption_match` | Dual LightGBM (150 trees each) + PCA | `50 geom / 72 vis` | `pca_components (20,192)`, `pca_mean (192)`, `roots (150)`, `geom nodes (4350)`, `vis nodes (4350)` |
| `table_caption_match` | Dual LightGBM (150 trees each) + PCA | `50 geom / 72 vis` | `pca_components (20,192)`, `pca_mean (192)`, `roots (150)`, `geom nodes (3822)`, `vis nodes (3592)` + `geom_init/vis_init` |
| `asset_real_fig` | Dual LightGBM (90 trees each) + PCA | `14 geom / 30 vis` | `pca_components (16,96)`, `pca_mean (96)`, `roots (90)`, `geom nodes (1814)`, `vis nodes (1818)` |
| `asset_is_table` | Dual LightGBM (80 trees each) + PCA | `14 geom / 30 vis` | `pca_components (16,96)`, `pca_mean (96)`, `roots (80)`, `geom nodes (1422)`, `vis nodes (1490)` |

Key Rust kernels in `paperforge-ocr-arbiter`:
- `roi_align_mean`: exact 2×2 bilinear sampling at `rel = (0.25, 0.75)` over `[96, 16, 12]` `f32` slices (pure stack accumulator `[f32; 96]`, zero allocations).
- `lgbm_eval`: flat AoS/SoA tree arrays (`feat: i16`, `left: i32`, `right: i32`, `thr: f64`, `val: f64`). Branching in `f64` guarantees bit-exact threshold split parity (`x <= thr`) with NumPy `_numpy_lgbm_predict_proba`.
- `mlp_eval`: small fixed-width GEMV (`83x64`, `64x32`, `32x6`) unrolled / auto-vectorized by LLVM with zero BLAS overhead.
- `tfidf_svd`: `ahash`/`fxhash` `vocab_index` lookup + unigram/bigram `(1 + ln(cnt)) * idf` + L2 normalize + dot into `svd_components`.
- `mode` degradation chain: `Hybrid -> GeomOnly -> Off` (`RuleFallback`), reported explicitly in `HealthSummary` (Principle A6).
- **`_CagedArbiterProxy`**: thin wrapper enforcing `uncaged = false` when `EngineOptions.uncaged_seam1 == false`.
- Feature extraction sub-modules split cleanly from the 3,083-line monolith: `features/seam1_role.rs`, `features/meta_callout.rs`, `features/asset_geom.rs`, `features/pair_geom.rs`, `features/same_figure.rs`.

#### B. Object Association (`association/` + `voe/`, 15,826 LOC → `paperforge-ocr-assoc`)

Note: `EngineOptions.association_engine` **defaults to `"voe_v2"`** (`src/paperforge_ocr/runtime/pipeline.py:199`), with `"legacy"` retained as a selectable fallback. Migrate `voe_v2` first as the primary engine, and gate `legacy` behind a Cargo feature (`legacy-assoc`) or fallback subprocess during transition so we never duplicate dead complexity unnecessarily.

| Python Package / Module | LOC | Rust Module | Responsibility |
|---|---:|---|---|
| `voe/schema.py` | 673 | `paperforge-ocr-assoc::voe::schema` | 23 typed structs (`PageGeometry`, `EvidenceBlock`, `PdfImageObj`, `PdfPathObj`, `CaptionUnit`, `ObjectProfile`, `CaptionEdgeScore`, `VisualObjectGraph`, etc.). |
| `voe/provider.py` | 428 | `paperforge-ocr-assoc::voe::provider` | `PipelineEvidenceProvider` → `PageEvidenceBundle`. |
| `voe/proposals.py` | 460 | `paperforge-ocr-assoc::voe::proposals` | `build_asset_proposals`, `build_text_candidates`. |
| `voe/captions.py` + `voe/doc_prior.py` | 716 | `paperforge-ocr-assoc::voe::{captions,doc_prior}` | `CaptionStyleProfile`, `parse_caption_ref`, `score_style_consistency`, `assemble_page_captions`, `DocumentNumberingPrior`. |
| `voe/grouping.py` | 693 | `paperforge-ocr-assoc::voe::grouping` | Disjoint-set union (`UnionFind` flat `Vec<u32>`), `recognize_composite_forest_plots`, `recognize_table_structures`, `recognize_multipanel_plates`, `recognize_scheme_diagrams`. |
| `voe/scoring.py` | 482 | `paperforge-ocr-assoc::voe::scoring` | `score_asset_profiles`, `score_asset_pair_edges`. |
| `voe/assignment.py` | 781 | `paperforge-ocr-assoc::voe::assignment` | `assign_page_captions`, `assign_cross_page_captions`, `assign_child_texts`. |
| `voe/commit.py` | 1,079 | `paperforge-ocr-assoc::voe::commit` | `build_visual_object_graph`, `serialize_graph_to_legacy_inventories`, `commit_voe_graph_to_blocks`. |
| `voe/engine.py` | 403 | `paperforge-ocr-assoc::voe::engine` | Exact orchestration order: `Stage 0 -> 1 -> 2 -> 3A -> 3D -> 3B -> 3C -> 4` (replace Python `inspect.signature` `_call_by_names` dynamic dispatch with explicit Rust traits — zero runtime reflection!). |
| `association/pairing/{types,state,solver,framework}.py` | 711 | `paperforge-ocr-assoc::pairing` | `OwnershipLedger`, `PairingState`, `solve_correlation_clustering`, `solve_optimal_bipartite_assignment`, `plan_cross_page_completeness_matches`. |
| `association/writeback.py` | 1,517 | `paperforge-ocr-assoc::writeback` | **Seam 4 ownership writeback**: stamps `_object_owner_id`, `_object_association_reason`, and `associated_text_block_ids` **strictly before** writing `figure_inventory.json`. |
| `association/figures/reader.py` | 510 | `paperforge-ocr-assoc::reader` | `synthesize_reader_figures` → `reader_figures.json`. |
| `semantics/normalize.py` | 265 | `paperforge-ocr-assoc::normalize` | `pre_match_normalize` / `post_match_normalize` (deferring role commit until after matching). |
| `association/{stage.py, figures/*, tables/*}` (legacy 18-pass) | ~7,200 | *Feature-gated `legacy-assoc` (Phase R4 / optional)* | Retained in Python fallback during R0–R3; port only if any consumer still explicitly sets `association_engine="legacy"`. |

#### C. Materialization & Cropping (`materialization/`, 1,992 LOC → `paperforge-ocr-materialize`)

| Python Module | LOC | Rust Module | Translation Notes |
|---|---:|---|---|
| `materialization/objects.py` | 1,721 | `paperforge-ocr-materialize::objects` | Bounded LRU `PageRenderContext`, 3-tier PDF cropping, **`inner_text` bbox expansion** (merges side-adjacent & contained `figure_inner_text` into the cropped figure image — never emits a text list under figures!), crash-safe journal, collision guards, `materialization.provenance.json`. |
| `materialization/math_text.py` | 243 | `paperforge-ocr-materialize::math_text` | `normalize_superscript_citations`, `normalize_inline_math_delimiters`, `normalize_math_prose_boundaries`, `normalize_display_math`. |
| `materialization/table_format.py` | 28 | `paperforge-ocr-materialize::table_format` | `table_html_to_lines`. |

### 3.6 L5 Projection, Quality & Runtime Orchestration

| Python Module | LOC | Rust Module | Translation Notes |
|---|---:|---|---|
| `export/markdown.py` | 1,068 | `paperforge-ocr-export::markdown` | Pure read-only GFM renderer (`render_figure_markdown`, `render_table_markdown`, `build_render_map`, `render_fulltext_markdown`). Pre-sized `String::with_capacity` avoids quadratic concatenation. |
| `export/indexes.py` | 374 | `paperforge-ocr-export::indexes` | `extract_frontmatter_candidates`, `build_role_index`, `build_structure_tree`. |
| `export/project.py` | 320 | `paperforge-ocr-export::project` | Standalone `project_bundle` (`--format gfm\|obsidian`, `--mirror-root-markdown`, `--asset-prefix`). Read-only over finalized `DocumentBundle`. |
| `quality/health.py` | 475 | `paperforge-ocr-quality::health` | `audit_rendered_text_coverage`, `build_span_coverage_health`, `build_ocr_raw_integrity_health`, `build_ocr_health`. |
| `quality/readiness.py` | 536 | `paperforge-ocr-quality::readiness` | 6-indicator readiness evaluation + optional YAML policy loader (`serde_yaml` behind optional `yaml` feature). |
| `quality/audit.py` | 349 | `paperforge-ocr-quality::audit` | `audit_bundle_consistency` → `quality/consistency.json`. Exit code `2` when consistency fails (SDK maps to `verification_failed`). |
| `quality/feedback.py` | 97 | `paperforge-ocr-quality::feedback` | Hash-bound `quality/feedback.json` reader/writer. |
| `runtime/pipeline.py` | 1,078 | `paperforge-ocr-runtime::pipeline` | Single unified `parse_document()` / `derive_document()` orchestration (Principle A3). Guarantees exact stage ordering: L1 ingest → L2 extract/cache → seed_roles/ordering → arbiter/pre_match_normalize → VOE v2/legacy assoc → post_match_normalize/commit/writeback (Seam 4) → materialization → L5 export/quality → atomic bundle commit + `result-hash.txt`. |

---

## 4. Crate Dependencies & Shared Workspace Integration

### 4.1 Workspace & Ecosystem Topology

`PaperForge-sdk` uses a Cargo Workspace (`resolver = "2"`) with `crates/paperforge-protocol` (v0.2.0, pure `serde` + `serde_json` DTOs) as the shared ABI across all PaperForge Rust engines (`fetch`, `ocr`, `trans`, `embed`, `ground`, `zotero`, `daemon`):

```text
PaperForge-sdk/ (Workspace v0.2.0)
  └── crates/paperforge-protocol/    # PURE serde + serde_json (ZERO heavy deps!)
      ├── Artifact, ErrorInfo, RunResult, ToolRequest, Event, ToolCapability
      ├── PROTOCOL_VERSION = "0.1.0", STATUS_*, EVENT_STATE_*
      └── Shared DTOs: DocumentIR, BibItem, GroundingAnchor, AnnotationSidecar, RetrievalUnit

PaperForge-embed/ (Standalone Rust repo, Apache-2.0)
  ├── Shared model cache: ~/.paperforge/models/ (or PAPERFORGE_MODELS_DIR)
  └── Optional `onnx` feature backed by `ort`

PaperForge-ocr/ (Rust runtime added in parallel alongside src/paperforge_ocr/)
  └── crates/ (or rust/)
      ├── paperforge-ocr-ir          # L1–L5 frozen IR + BBox + CoordinateSpace (+ optional schemars)
      ├── paperforge-ocr-core        # Errors, versioning, engine_manifest.json, canonical JSON/hash
      ├── paperforge-ocr-storage     # DocumentBundle, journal recovery, result-hash.txt
      ├── paperforge-ocr-evidence    # pdfium-render wrapper, spans, vectors, float_regions, cache
      ├── paperforge-ocr-layout      # xy_cut_plus, 4-state Viterbi, Blueprint, ordering
      ├── paperforge-ocr-semantics   # cues, seed_roles, gates, DecisionRecord
      ├── paperforge-ocr-arbiter     # ort MobileNetV3-Small + zero-copy NPZ MLP/LGBM/PCA/SVD
      ├── paperforge-ocr-assoc       # VOE v2 engine + pairing solver + Seam 4 writeback + reader
      ├── paperforge-ocr-materialize # PageRenderContext LRU, crops, inner_text expansion, math_text
      ├── paperforge-ocr-export      # GFM/Obsidian renderer, indexes, project_bundle
      ├── paperforge-ocr-quality     # Health, readiness, consistency audit, feedback
      ├── paperforge-ocr-providers   # PreParsed, PaddleOCR, MinerU, MinerU API, (future) Auto/Native
      ├── paperforge-ocr-runtime     # parse_document() / derive_document() unified pipeline
      └── paperforge-ocr-cli         # `paperforge-ocr` binary (SDK Protocol 0.1.0 compliant)
```

> **Boundary rule**: `paperforge-ocr-ir` depends optionally on `paperforge-protocol` (with a thin conversion layer `From<ResolvedDocument> for paperforge_protocol::DocumentIR`) so downstream tools (`paperforge-embed`, `paperforge-ground`, `paperforge-daemon`) consume a single canonical envelope without pulling `pdfium-render` or `ort`. `paperforge-ocr` keeps its standalone repository identity and Apache-2.0 license.

### 4.2 Lean Cargo Dependency Matrix

All core dependencies are **Apache-2.0 / MIT / BSD-3-Clause** — zero GPL/AGPL crates.

| Concern | Crate (pinned line) | License | Rationale / Feature Flags |
|---|---|---|---|
| Protocol DTOs | `paperforge-protocol` (`0.2.0`) | Apache-2.0 | Pure `serde` + `serde_json` shared across SDK/embed/ocr/daemon |
| Serialization | `serde` (`1`), `serde_json` (`1`, `preserve_order` **off**) | MIT/Apache-2.0 | Default `BTreeMap` backing guarantees sorted-key canonical JSON |
| Schema export | `schemars` (`0.8`, optional `schema` feature) | MIT | Draft 2020-12 JSON Schema generation without bloating runtime |
| PDF backend | `pdfium-render` (`0.8`, dynamic `libpdfium`) | MIT/Apache-2.0 | Apache-2.0/BSD-3-Clause; dynamic load from runtime bundle avoids static bloat |
| ML inference | `ort` (`2.0.0-rc.*`, `load-dynamic` or default CPU EP) | MIT/Apache-2.0 | **Shared `ort` version & dynamic lib strategy with `PaperForge-embed`** |
| NPZ / tensors | `zip` (`2`, `default-features = false`, `deflate`) + `ndarray` (`0.16`) + `ndarray-npy` (`0.9`) | MIT/Apache-2.0 | Reads shipped `ocr_arbiter_heads.npz` directly with zero model re-export |
| Hashing | `sha2` (`0.10`), `hex` (`0.4`) | MIT/Apache-2.0 | `raw_hash`, `result-hash.txt`, PDF fingerprint, model bundle verification |
| Parallelism | `rayon` (`1.10`) | MIT/Apache-2.0 | Per-page layout, feature extraction, LGBM batch scoring, image encoding |
| Image crop/encode | `image` (`0.25`, `png`, `jpeg` only) + `fast_image_resize` (`5`) | MIT/Apache-2.0 | SIMD resize to `384x512` for MobileNetV3; direct RGB crop encoding |
| Text / regex | `regex` (`1.11`), `unicode-normalization` (`0.1`), `aho-corasick` (`1.1`) | MIT/Apache-2.0 | Linear-time DFA regexes, NFKC normalization, fast prefix/cue scanning |
| Fast maps | `rustc-hash` (`2`) | MIT/Apache-2.0 | Internal hot-path caches (`vocab_index`, pointer style cache); never serialized |
| HTTP providers | `ureq` (`2.12`, `rustls` / `json`, optional `remote-providers`) | MIT/Apache-2.0 | Zero-OpenSSL TLS, matches `PaperForge-embed` |
| CLI & errors | `clap` (`4.5`, `derive`), `thiserror` (`2`) | MIT/Apache-2.0 | Fast compile, zero-boilerplate structured errors |
| Spatial index | `rstar` (`0.12`) | MIT/Apache-2.0 | Optional R-tree for dense page span/block containment queries |
| Evidence cache | `bincode` (`2`) or `serde_json` | MIT | Optional fast binary L2 cache with strict schema version header |
| YAML policy | `serde_yaml_ng` (`0.10`, optional `yaml` feature) | MIT | Readiness policy file parity |

### 4.3 Shared Model Store & `ort` Runtime Strategy (Shared with `PaperForge-embed`)

To eliminate duplicate ONNX Runtime binaries and duplicate model downloads across `PaperForge-ocr`, `PaperForge-embed`, and `PaperForge-daemon`:

1. **Unified model root resolution order** (identical to `PaperForge-embed`):
   1. Explicit CLI flag (`--models-dir <dir>`)
   2. Environment variable `PAPERFORGE_MODELS_DIR` (OCR subdir: `$PAPERFORGE_MODELS_DIR/ocr/<bundle_version>/`)
   3. User cache root `~/.paperforge/models/ocr/<bundle_version>/`
   4. Binary-adjacent bundle `<exe_dir>/models/` (portable/offline fallback)
2. **Shared ONNX Runtime dynamic library (`onnxruntime.dll` / `libonnxruntime.so` / `libonnxruntime.dylib`)**:
   - Both `PaperForge-ocr` and `PaperForge-embed` pin the **same `ort` major/minor release** and compile with `load-dynamic` (configurable via `ORT_DYLIB_PATH`, falling back to `~/.paperforge/runtime/ort/<ort_version>/`).
   - Saves **~18–35 MB per tool** on disk (single shared `onnxruntime` binary) and guarantees zero ABI conflicts if both crates are ever linked inside a single host binary.
   - `Session` thread pool configuration matches Python's cap: `intra_op_num_threads = clamp(num_cpus / 2, 1, 4)`, `inter_op_num_threads = 1`, `CPUExecutionProvider`.
3. **Zero-drift integrity verification**:
   - On first load per process, verify byte size and SHA-256 of `mobilenetv3_small_s16.onnx` and `ocr_arbiter_heads.npz` against `manifest.json` using streaming `sha2::Sha256` (no full duplicate buffer in RAM).
   - Mismatch or missing ONNX file **never crashes**: degrades cleanly `Hybrid -> GeomOnly -> Off` and records the exact degradation string in `HealthSummary` (`quality/health.json`).
   - Optionally expose `paperforge-ocr doctor --json` reporting `models.source_dir`, `ort_dylib_path`, `ort_version`, and SHA-256 verification status.
4. **Daemon integration (`crates/paperforge-daemon`)**:
   - Because `crates/paperforge-daemon/src/sdk_bridge.rs` already prefers a sibling `paperforge-ocr.exe` / `paperforge-ocr` binary over `<py_exe> -m paperforge_ocr` (via `paperforge-sdk`), dropping the compiled `paperforge-ocr-rs` binary beside the runtime activates it **with zero daemon code changes** and zero Python cold-start overhead.

---

## 5. Memory, Storage & Performance Engineering

### 5.1 Eliminating Python & PyMuPDF Bottlenecks

| Bottleneck in Python (`v0.1.6`) | Root Cause | Rust Elimination Strategy |
|---|---|---|
| Python interpreter + GIL | ~100–180 ms/pg spent in dict lookups, dataclass `__post_init__`, attribute hashing, and GIL contention | Monomorphized structs (`Copy`/`#[repr(C)]`), `rustc_hash::FxHashMap` on internal hot paths, zero runtime reflection (`inspect.signature` removed), lock-free `rayon` parallelism |
| PyMuPDF (`fitz`) / AGPL coupling | Heavy AGPL dependency & redundant C-wrapper copies | Core uses `pdfium-render` exclusively (Apache-2.0/BSD-3-Clause) with raw C pointer style caching & recursive Form XObject CTM walk |
| Heap churn in IR & JSON | `MappingProxyType` wrappers, nested Python dicts cloned at every seam | Ownership-transferred `Vec<Block>` mutations inside a single pipeline pass, frozen only on `ResolvedDocument` export; streaming `serde_json::to_writer` straight to `BufWriter` |
| Image buffer copying | `PIL.Image` → `np.asarray` → `.transpose(2,0,1)` → `f32` copy → `/255.0` → `(x-mean)/std` allocates 4–5 full page buffers | **Single fused kernel**: read PDFium `BGR` bitmap slice (`&[u8]`) → SIMD resize (`fast_image_resize`) → fuse BGR→RGB + `u8→f32` + `/255.0` + ImageNet norm straight into the preallocated `[1, 3, 512, 384]` `ort` input buffer (**zero intermediate allocations**) |
| Per-page sequential execution | Python loop runs pages 1..N serially on 1 core | Dedicated single PDFium worker thread (bounded channel, max 2–4 in-flight pages) overlapping I/O/raster with `rayon` parallel feature extraction, `xy_cut_plus`, VOE proposal scoring, and PNG crop encoding |
| Large L2 cache JSON parse | `evidence_cache.json` stores verbose text-encoded floats for lines/vectors/images | Compact binary `evidence_cache.bin` (with strict magic+version+`cache_key` header) cutting cached L2 load time from ~40–60 ms to `< 1 ms` and disk size by ~3–4x |

### 5.2 Budgeted Memory Profile (`< 90 MB` Peak RSS Target)

| Component | Bounded Working Set | Lifecycle / Reclamation |
|---|---:|---|
| Rust binary + `libpdfium` + `libonnxruntime` mapped text/RSS | `~28–38 MB` | OS demand-paged shared libraries |
| `ort` `MobileNetV3-Small` session + weights | `~8–12 MB` | Loaded once lazily per process (`OnceLock`) |
| `ocr_arbiter_heads.npz` parsed flat arrays (LGBM/MLP/PCA/SVD) | `~3–5 MB` | Loaded once; contiguous `f32`/`f64`/`i32`/`i16` Vecs |
| Preallocated ONNX input tensor `[1, 3, 512, 384] f32` | `2.3 MB` | Reused across every page (thread-local / mutex pool) |
| Feature map LRU (`[96, 16, 12] f32` = `73.7 KB/page`) | `≤ 2.4 MB` (`MAX_CACHED_PAGES = 32`) | Evicted FIFO/LRU immediately on cap |
| PDFium raster/crop page LRU (`150 DPI` RGB ~`7–9 MB/page`) | `≤ 18 MB` (bounded `cap = 2` pages!) | Never retains full-document rasters in RAM |
| Document IR (`RawDocument` + `Evidence` + `ResolvedDocument`) | `~2–8 MB` (typical 10–30p paper) | Dropped immediately after atomic bundle commit |
| **Total Expected Peak RSS** | **`~65–85 MB`** | **Well under `< 90 MB` ceiling** (vs `210–257 MB` Python) |

### 5.3 Storage Budget & Lifecycle

- **No redundant page render caches on disk**: PDF page bitmaps stay strictly in memory inside the bounded 2-page LRU (`materialization/`). Only final cropped figure/table/orphan images are persisted in `assets/`.
- **Single-file model bundle**: Reuse the exact shipped `1.96 MB` bundle (`mobilenetv3_small_s16.onnx` + `ocr_arbiter_heads.npz`) from `~/.paperforge/models/ocr/` — zero duplicated formats.
- **Transactional swap with bounded temp footprint**: Staging writes into `.stage-<uuid>/` sibling directory and swaps atomically via `.bundle-journal.json`; crashed staging dirs are reclaimed automatically on next `recover_bundle_journal()`.
- **Optional `evidence_cache.bin` reclamation**: Keyed by `sha256(raw_hash + pdf_fingerprint + engine_config_hash + model_version)`; older cache versions are overwritten in place on rebuild.

### 5.4 Performance Targets & Measurement Protocol

Targets are evaluated on the **exact same uncontended sequential benchmark slice** (`workers=1`, same hardware class as `docs/BENCHMARK_REPORT.md`):

| Mode | Python Baseline (P50 / Mean / P95) | Rust Target (P50 / P95) | Hard Gate |
|---|---|---|---|
| Cold postprocess (`materialize=false`, 20p) | `215.76 / 239.47 / 398.51 ms/pg` | **`30–45 / < 80 ms/pg`** | **`< 50 ms/pg` P50** |
| Cached L2 rebuild (`materialize=false`, 20p) | `106.12 / 119.41 / 205.49 ms/pg` | **`4–9 / < 20 ms/pg`** | **`< 10 ms/pg` P50** |
| Cold full w/ crops (`materialize=true`, 20p) | `262.96 / 290.00 / 500.95 ms/pg` | **`55–80 / < 150 ms/pg`** | **`< 100 ms/pg` P50** |
| Blind-100 pool (`materialize=true`, 100p) | `308.15 / 344.85 / 595.97 ms/pg` | **`60–90 / < 180 ms/pg`** | **`< 110 ms/pg` P50** |
| Peak RSS (uncontended & Blind-100) | `210.25–256.95 MB` | **`65–85 MB`** | **`< 90 MB` Peak RSS** |

---

## 6. Byte-Identical Determinism Specification (20/20 Golden Parity)

Achieving `20/20` byte-identical `result-hash.txt` across repeated runs (and maximizing parity against Python during strangler-fig diffing) requires explicit discipline:

### 6.1 Deterministic Sorting & Reductions

- **Zero `HashMap` iteration in outputs**: Every serialized map uses `BTreeMap`. Internal `FxHashMap` is permitted strictly for read-only lookups (`vocab_index`) or pointer caches whose values are sorted by canonical key `(page, block_id)` before leaving the module.
- **Deterministic tie-breaking**: Every `sort_by` specifies a full total order (e.g., `(score_bits, page, y0, x0, block_id)`); never rely on unstable `sort_unstable` without a unique tie-breaker.
- **Parallel reduction order**: `rayon` parallelizes *across* pages into a pre-indexed `Vec<PageOutput>` (`par_iter().enumerate()`), then merges sequentially in ascending page order `1..=N`. Parallel reductions over floats inside a single score are forbidden (avoid non-associative FP reordering).

### 6.2 Floating-Point Formatting & Canonical JSON

- Use `f64` inside `BBox`, LGBM threshold comparisons (`x <= thr`), and Viterbi DP log-probs to match Python/NumPy `float64` bit-for-bit.
- Use `ryu` (via `serde_json`) for shortest-round-trip float output, and lock canonical formatting matching Python's `dump_canonical_json`:
  - UTF-8, LF line endings (`\n`), trailing newline (`\n`).
  - Sorted keys recursively (`sort_keys=True`), 2-space indent, `ensure_ascii=False`.
  - Sets serialized as sorted arrays.
  - Note for cross-language diffing: during Phase R1–R3, the parity comparator compares parsed JSON numerically (`abs_tol = 1e-6`) *and* verifies **self-determinism** (`derive_document` run #1 vs run #2 in Rust must be **100% byte-identical, 0 byte diff** on `result-hash.txt`).

### 6.3 Exact `result-hash.txt` Contract

Preserve the exact algorithm from `src/paperforge_ocr/storage/bundle.py:21-29, 142-162`:

```rust
pub const RESULT_HASH_ARTIFACTS: &[&str] = &[
    "derived/blocks.structured.jsonl",
    "derived/figure_inventory.json",
    "derived/table_inventory.json",
    "exports/fulltext.md",
    "exports/render-map.json",
    "exports/role-index.json",
    "exports/structure-tree.json",
];
// SHA-256 over sequence: rel_path.as_bytes() || b"\0" || file_bytes || b"\0"
// Lowercase hex digest, identical to Python hashlib.sha256().hexdigest()
```

---

## 7. Strangler-Fig Incremental Migration Plan (Phase R0–R4)

Every phase ships an executable, testable artifact behind an explicit parity gate. **Zero capability is removed and zero existing Python behavior is broken at any point.** Python stays the authoritative production engine until **R4** clears every golden gate.

```mermaid
flowchart LR
    R0["Phase R0\nWorkspace, IR, Storage\n& CLI Skeleton"] --> R1["Phase R1\nL2 Evidence (pdfium-render)\n+ L3 Ordering/Viterbi"]
    R1 --> R2["Phase R2\nL4 Arbiter (ort + NPZ)\n+ Parity Harness"]
    R2 --> R3["Phase R3\nL4 VOE v2 + Seam 4\n+ Materialize + L5 Export"]
    R3 --> R4["Phase R4\nFull Dual-Track + 300-Paper\nStress + SDK Cutover"]
```

### Phase R0 — Foundation, IR Contracts & CLI Skeleton (Est. 1–2 weeks)
- **Deliverables**:
  - Rust workspace skeleton + `paperforge-ocr-ir`, `paperforge-ocr-core`, `paperforge-ocr-storage`, `paperforge-ocr-cli` (`--version`, `schema`, `doctor`).
  - `paperforge-protocol` v0.2.0 conversion DTOs (`From<ResolvedDocument> for DocumentIR`).
  - Shared model-dir resolution (`~/.paperforge/models/ocr/<bundle_version>/`) + SHA-256 verification of shipped `manifest.json`.
  - Golden fixture generator script (Python, read-only) capturing serialized L1→L2→L3→L4→L5 intermediate snapshots on synthetic + dev papers.
- **Exit Gate**:
  - `cargo clippy --workspace --all-targets -- -D warnings` clean; `cargo test --workspace` green.
  - `paperforge-ocr-rs doctor --json` matches Python schema and verifies both model SHA-256 hashes identically.
  - `result-hash.txt` test vector matches Python `compute_result_hash` byte-for-byte.
  - IR round-trip tests pass for all 27 JSON Schema models exported by Python.

### Phase R1 — L2 Evidence (`pdfium-render`) & L3 Candidate (`xy_cut_plus` + Viterbi) (Est. 2–3 weeks)
- **Deliverables**:
  - `paperforge-ocr-evidence`: single-threaded PDFium worker wrapping `pdfium-render` + raw C optimizations (TeX font-size scaling, `FPDFText_GetTextObject` cache, recursive `FPDF_PAGEOBJ_FORM` CTM walk, `FPDFBitmap_BGR` rasterization), spans backfill, `PageVectorLayout`, `PdfNativeHints`, `float_regions`, and dual cache read/write (`evidence_cache.json` + `.bin`).
  - `paperforge-ocr-semantics`: `structural_cues`, `seed_roles`, `gates`, `DecisionRecord`.
  - `paperforge-ocr-layout`: `xy_cut_plus_order`, 4-state `decode_macro_zones` Viterbi, `DocumentBlueprint`, `order_document_blocks`.
- **Exit Gate (Stage-Level Parity vs Python)**:
  - TeX font-size median delta vs Python `PdfiumBackend` == **`0.0000 pt`** across the 38-page font parity fixture.
  - `xy_cut_plus_order` block-sequence agreement == **`100%`** on E1 + synthetic multi-column fixtures (`R→L` backward jumps `<= 0.55 / 100 trans`).
  - `decode_macro_zones` 4-state zone agreement == **`100%`** on E1 + dev fixtures.
  - L2 evidence extraction + L3 ordering latency **`< 12 ms/pg`** P50 (cold, uncontended).

### Phase R2 — L4 Hybrid Arbiter (`ort` MobileNetV3-Small + Zero-Copy NPZ Heads) (Est. 2–3 weeks)
- **Deliverables**:
  - `paperforge-ocr-arbiter`: `ort` dynamic session loader (shared with `PaperForge-embed` version line), fused BGR→RGB→normalize tensor builder, `roi_align_mean`, zero-copy `.npz` loader (all 119 keys), exact `lgbm_eval`, `mlp_eval`, `tfidf_svd`, `apply_mc_neighborhood_stacker`, all 5 feature extractor modules, and degradation chain (`Hybrid -> GeomOnly -> Off`).
  - Shadow-parity mode: load identical L2/L3 JSON snapshots from Python, emit raw head probabilities (`seam1_role`, `seam1_meta_callout`, `same_figure`, `inner_text`, `caption_match`, `table_caption_match`, `asset_real_fig`, `asset_is_table`).
- **Exit Gate (Numerical Parity vs Python/NumPy)**:
  - Every head's max absolute probability delta vs NumPy across E1 + dev fixtures:
    - MLP / Stacker / TF-IDF SVD: **`max |Δp| <= 1e-5`** (`f32` rounding bound)
    - LightGBM heads (identical `f64` split threshold): **`max |Δp| <= 1e-6`** (0 tree-branch divergence)
    - MobileNetV3-Small ONNX feature map (same model + same RGB crop): **`max |Δf| <= 1e-4`**
  - E1 Role Macro-F1 (using Rust arbiter over Python L2/L3) **`>= 0.9768`**; `Chrome Suppression == 100%`.

### Phase R3 — L4 VOE v2 Association, Seam 4 Writeback, Materialization & L5 Export (Est. 3–4 weeks)
- **Deliverables**:
  - `paperforge-ocr-assoc`: full VOE v2 engine (`Stage 0 -> 1 -> 2 -> 3A -> 3D -> 3B -> 3C -> 4`), `OwnershipLedger`, pairing solver, `commit_voe_graph_to_blocks`, Seam 4 `apply_object_writebacks` (strictly before inventory write!), `synthesize_reader_figures`.
  - `paperforge-ocr-materialize`: bounded 2-page LRU `PageRenderContext`, 3-tier PDF cropping, `inner_text` bbox expansion (zero text listing below figures), `math_text`, `table_format`, crash-safe journal.
  - `paperforge-ocr-export` & `paperforge-ocr-quality`: GFM/Obsidian renderer, `render-map`, `role-index`, `structure-tree`, `frontmatter`, `project_bundle`, `HealthSummary`, 6-indicator `readiness`, `audit_bundle_consistency`.
  - `paperforge-ocr-providers`: `preparsed`, `paddleocr`, `mineru`, `mineru_api` + `--cancel-stdin` (`exit 130`).
  - `paperforge-ocr-runtime`: unified `parse_document()` / `derive_document()` pipeline with atomic `DocumentBundle` swap + `result-hash.txt`.
- **Exit Gate (End-to-End Parity on Dev & Shadow)**:
  - All 56 test suites' behavioral equivalents ported as Rust unit/integration tests (especially `test_voe_*`, `test_writeback`, `test_architecture_guards`, `test_cli_contract`, `test_performance_contracts`).
  - `paperforge-ocr-rs` passes `benchmarks/eval_migration_vs_legacy.py` and `benchmarks/eval_raw_ocr_lift.py` on **dev split** with zero P0 anti-swallow failures and `100%` consistency audit pass rate.
  - Side-by-side **shadow mode** enabled via env flag `PAPERFORGE_OCR_RUNTIME=rust` (default remains `python`).

### Phase R4 — Golden Benchmark Sign-Off, 300-Paper Stress & Default Cutover (Est. 1–2 weeks)
- **Deliverables**:
  - Full dual-track benchmark run (E1 30p + SoM 100p + Blind-100) + Native-PDF Manual Gold (`sealed_holdout` evaluated once as final locked gate!) + 300-paper stability stress run.
  - Release packaging (`paperforge-ocr` native wheels/tarballs/zip + `checksums.txt` + shared `onnxruntime` & `pdfium` loader), CI cross-compile (Windows x64, macOS arm64/x64, Linux x64 glibc), and `PaperForge-sdk` contract verification (`cargo test --workspace`).
  - Flip default binary in host runtime bundle (`sdk_bridge.rs` already prefers sibling `paperforge-ocr(.exe)` binary automatically!). Keep Python wheel installable as emergency rollback (`PAPERFORGE_OCR_RUNTIME=python`) for one minor release cycle.

---

## 8. Hard Golden-Parity Acceptance Gates (Mandatory for R4 Cutover)

No cutover is permitted unless **all** gates pass simultaneously against the Python oracle (`benchmarks/bench_diff.py --fail-on-regression`):

| Category | Metric | Source / Suite | Acceptance Gate | Baseline (`v0.1.6` Python) |
|---|---|---|---|---:|
| **Role Classification** | E1 Eval Role Macro-F1 (v2 vs v1-silver) | Track A / B1 (30 unseen-journal papers) | **`>= 0.9768`** | `0.9768` |
| **Noise / Chrome** | Chrome Suppression (header/footer/inner-text leakage) | Track B2 (E1 30p + Blind-100) | **`== 100.00%`** (`0` leaked blocks/chars) | `100.00%` |
| **Visual Reconstruction** | SoM `complete_figure` Exact-Match F1 | Track A2 (SoM 100 pages) | **`>= 0.6381`** | `0.6381` |
| **Table Reconstruction** | SoM `table_pairing` F1 | Track A2 (SoM 100 pages) | **`>= 0.6341`** | `0.6341` |
| **Multi-Panel & Caption** | SoM `same_figure` / `inner_text` / `caption_match` F1 | Track A2 (SoM 100 pages) | Non-regressing (`Δ >= -0.005` each) | `0.7652 / 0.6729 / 0.7522` |
| **Reading Order** | Blind-100 `R->L` backward jumps / 100 trans | Track B4 (Blind-100) | **`<= 0.55`** (`E1 == 0.00`) | `0.55` |
| **Deterministic Structure** | `audit_bundle_consistency` pass rate | Blind-100 | **`100/100` (`100.00%`)** | `100/100` |
| **olmOCR Assertions** | All-8 binary structural assertions pass rate | Track B5 (Blind-100) | **`>= 99/100` (`99.00%`)** | `99/100` |
| **Native-PDF Manual Gold** | Role Macro-F1 / Heading R / Chrome Suppression | `VISUAL_BENCHMARK_REPORT.md` (100p / 639p) | Non-regressing vs active Python variant (`>= 0.7709`, H-R `>= 0.982`, Chrome `>= 0.9932`) | `0.7709` (`v1.6`) / `0.7963` (`v1.8`) |
| **Stress Stability** | 300-paper corpus crash-free rate | Stress suite (300 real PDFs) | **`300/300` (`0` crashes, `0` panics, `0` OOM)** | — |
| **Byte Determinism** | `derive_document` ×2 SHA-256 `result-hash.txt` | Golden determinism suite | **`20/20` (`100.00%` byte-identical)** | `20/20` |
| **Latency (Cold)** | Seq `postprocess_only` P50 (`materialize=false`) | Uncontended 20p slice | **`< 50 ms/pg`** | `215.76 ms/pg` |
| **Latency (Cached)** | Seq `rebuild_cached` P50 (`L2` cache hit) | Uncontended 20p slice | **`< 10 ms/pg`** | `106.12 ms/pg` |
| **Memory** | Peak RSS (uncontended & Blind-100) | Process HWM | **`< 90 MB`** | `210.25–256.95 MB` |
| **SDK Contract** | `PaperForge-sdk` integration suite (`ocr.*`) | `cargo test --workspace` | **`100%` pass** (stdout JSON/JSONL + exit `0/1/2/130`) | Pass |
| **License & Hygiene** | Zero AGPL crates, zero host imports, zero secrets | `cargo deny` + CI guard | **`0` violations** | Pass |

---

## 9. Risk Register & Mitigations

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| **PDFium global thread unsafety** causing subtle heap corruption under `rayon` | High if unguarded | Critical | Dedicated single PDFium worker thread communicating via bounded `crossbeam-channel`; zero concurrent `FPDF_*` calls in-process. Stress-tested on 300-paper run with AddressSanitizer/Valgrind in Linux CI. |
| **Regex lookaround incompatibility** (`regex` crate lacks lookbehind/backreferences) | Medium | Medium | Audit all patterns in `structural_cues.py`, `seed_roles.py`, `voe/captions.py`, and `arbiter/hybrid.py` in R1; rewrite simple lookarounds as explicit two-stage Rust checks (DFA linear time) or isolate rare cases behind `fancy-regex`. |
| **Subtle float drift causing LightGBM split flips** (affecting F1 or `result-hash.txt`) | Medium | High | Keep feature scaling & tree comparisons strictly in `f64` matching NumPy `_numpy_lgbm_predict_proba`; run Phase R2 per-head numerical parity gate (`max |Δp| <= 1e-6`) before wiring VOE. |
| **`pdfium-render` missing low-level TeX matrix / Form XObject CTM APIs** | Medium | High | Expose thin safe wrapper around `pdfium-render`'s `PdfiumLibraryBindings` raw `FPDF*` pointers for the exact 3 proven optimizations (`FPDFText_GetFontSize * hypot(c, d)`, `FPDFText_GetTextObject` cache, recursive `FPDF_PAGEOBJ_FORM`). |
| **Packaging `libpdfium` + `libonnxruntime` dynamic libraries across OSes** | Medium | Medium | Reuse `PaperForge-embed`'s `~/.paperforge/runtime/` shared dynamic loader strategy with explicit SHA-256 verification and `doctor --json` diagnostics; degrade ONNX gracefully to `geom_only` if dylib is absent. |
| **Long-tail Python regex/association edge cases (`legacy` 18-pass)** | Low | Medium | Default to `voe_v2` (matching current `EngineOptions`); keep Python `paperforge-ocr` callable as rollback and gate `legacy` fallback separately instead of blocking R4 on 7,200 LOC of deprecated passes. |
| **Overfitting during Rust port fixes** | Low | High | Strictly keep `sealed_holdout` and `Blind-100` untouched during R1–R3 debugging; inspect discrepancies solely on synthetic fixtures & `dev` split. |

---

## 10. Verification & CI Integration Checklist

- [ ] `cargo fmt --all -- --check`
- [ ] `cargo clippy --workspace --all-targets -- -D warnings`
- [ ] `cargo test --workspace` (unit + integration + IR schema round-trip + determinism)
- [ ] `cargo deny check licenses advisories` (Apache-2.0 / MIT / BSD-3-Clause allowlist; zero AGPL)
- [ ] Python oracle gates unchanged & green: `ruff check src tests benchmarks ml`, `pytest -q`, `tests/test_architecture_guards.py`
- [ ] `paperforge-ocr-rs` passes `benchmarks/eval_migration_vs_legacy.py`, `benchmarks/eval_raw_ocr_lift.py`, `benchmarks/bench_diff.py --fail-on-regression`, `benchmarks/release_gate.py`, and `benchmarks/run_visual_benchmark.py` (with `sealed_holdout` gated once at R4)
- [ ] `PaperForge-sdk` contract tests pass against the compiled `paperforge-ocr-rs` binary (`ocr.parse`, `ocr.derive`, `ocr.providers`, `ocr.doctor`, exit codes `0`/`1`/`2`/`130`, `--cancel-stdin`)
- [ ] `docs/SDK.md` and `docs/PACKAGING-AND-RELEASE.md` updated upon R4 cutover (without breaking Protocol `0.1.0`)
