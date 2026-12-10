# VOE Architecture RFC v1.0 — Unified Visual Object Engine for PaperForge-ocr

> **Status**: Draft v1.0 (Awaiting Freeze Sign-off before Phase 1 Implementation)
> **Branch**: `feat/voe-v2-architecture` (branched from `main` @ `7e78348`, post-`v0.1.4` merge)
> **Scope**: Next-generation visual object understanding, cross-evidence association, and atomic ownership engine for `PaperForge-ocr`.
> **Runtime Constraints**: Pure Python + ONNX Runtime + NumPy + `pypdfium2` (Apache-2.0, CPU-only, zero PyMuPDF, zero host imports, zero runtime LLM/VLM calls).

---

## 0. Phase 0 Empirical Loss Attribution (Why Refactor, and Where Recall Actually Drops)

Before proposing any code changes, we ran an exact apples-to-apples stage-by-stage loss attribution funnel (`benchmarks/voe_phase0_loss_attribution.py`) on the **SoM-100 unseen-journal `eval` split** (`57` papers / `100` pages, `0` overlap with `sealed_holdout`, output persisted at `ml/outputs/voe_phase0_loss_attribution.json`).

### 0.1 Exact Stage-by-Stage Recall Funnel (Same Task, Same Pairs, Same 100 Pages)

| Task (Unit) | Gold Pairs | Oracle ML Alone (`p >= 0.50` on all Gold) | Stage 1: Proposal Pool | Stage 2: Filter / Gate Pass | Stage 3: Cluster / Scorer | Final Output Matched | Primary Root Cause of Recall Loss |
|---|---:|---:|---:|---:|---:|---:|---|
| **`same_figure`** `(asset_a, asset_b)` | `2,340` | **`95.30%`** (`2,230`) | **`70.73%`** (`1,655`) | `47.82%` direct (`1,119`) | `66.20%` (`1,549`, rescued by UF transitivity) | **`62.31%`** (`1,458`) | **-29.3% never entered asset pool** (`396` labeled `figure_title/figure_inner_text`, `214` `image/media_asset` filtered out by `filter_figure_assets`); `527` `cross_col_veto` + `360` distance cap; `91` lost post-clustering in 13 passes/conflicts |
| **`caption_match`** `(cap, asset)` | `521` | **`64.49%`** (`336`) | **`76.58%`** (`399`) | `71.79%` formal (`374`) | `60.65%` ML-in-pool (`316`) | **`66.22%`** (`345`) | **Dual bottleneck**: (1) **-28.2% lost in proposal/formal gating** (`48` `footnote`, `25` rejected non-formal, `16` `media_asset`, `16` `figure_inner_text`, `12` `noise`, `8` `body_paragraph`); (2) **ML scorer itself only hits `64.5%` oracle recall** on raw pairs (weak edge/float/caption-semantics features) |
| **`table_pairing`** `(cap, asset)` | `28` | N/A (legacy table match is geometric) | **`60.71%`** (`17`) | `60.71%` (`17`) | `60.71%` (`17`) | **`57.14%`** (`16`) | **Almost 100% Stage 1 Pool Siloing**: **`11/28` (`39.3%`) never entered `TableCorpus`** (`6` captions mis-siloed as `figure_caption`, `2` as `footnote`, `3` assets as `vision_footnote`, `2` `chart` excluded as `figure_like`). Once in pool: `16/17` (`94.1%`) succeed |
| **`inner_text`** `(text, asset)` | `2,049` | **`86.14%`** (`1,765`) | `73.74%` parent matched (`1,511`) | `52.22%` bbox contained (`1,070`) | `70.18%` ML on matched (`1,438`) | **`62.91%`** (`1,289`) | **-26.3% parent asset unmatched (`538`)** + **-10.8% (`222`) outside bbox containment** (`72` `figure_caption`, `69` `figure_caption_candidate`, `24` `frontmatter_support`, `23` `noise`, `15` `footnote`) |

> **Key Empirical Takeaway**:
> 1. **Stage 1 Pool Siloing & Premature Role Filtering** is the single largest recall destroyer across **all four** tasks (`-29.3%` same-figure, `-28.2%` caption-match, `-39.3%` table-pairing, `-26.3%` inner-text cascade). Hard-splitting Figure vs Table vs Caption vs Footnote *before* association makes recovery impossible downstream.
> 2. **Unlike `same_figure` (`95.3%` oracle) and `inner_text` (`86.1%` oracle), `caption_match` ML itself (`64.5%` oracle) is under-powered** — upgrading caption representation and pair features is mandatory, not optional.
> 3. **Legacy codebase fragmentation**: `src/paperforge_ocr/association/` spans **13,556 lines / 28 files** with 13 Figure passes, 5 Table passes, 3 separate caption parsers, 2 competing `OwnershipLedger`s, post-hoc conflict resolution, and 3 mutually-overwriting writebacks (`rejected_legends` never synced back to block roles, causing header/legend leaks and silent caption drops).

### 0.2 Measured CPU Baseline (Windows 11, x64, 57 papers / 100 SoM-eval pages)

| Pipeline Stage | p50 (ms/page) | p95 (ms/page) | Mean (ms/page) |
|---|---:|---:|---:|
| `l2_pdf_evidence` (PDF spans + vectors + hints) | `0.02` | `46.07` | `5.25` |
| `seam1_roles_and_order` (seed + XY-Cut++ + Seam-1 ML) | `4.39` | `8.99` | `4.91` |
| `association_and_writeback` (legacy 18 passes + MobileNetV3 + writeback) | `7.14` | `14.67` | `8.19` |
| **`total_post_ocr`** | **`12.83`** | **`77.94`** | **`19.97`** |

---

## 1. Core Architectural Principle

> **Treat OCR output + PDF native primitives not as isolated text boxes to classify greedily, but as spatial, visual, and semantic *evidence* supporting a unified *VisualObject Graph* — understand the whole object first, its internal structure second, and final block ownership last.**

Design invariants:
1. **Unified object, relation, and ownership model — NOT forced uniformity of specialized structure algorithms.** Specialized structure recognizers (Table grid/cell, Forest plot composite, Microscopy multi-panel plate, Chemical Scheme) plug into shared proposals, ML scoring, and ownership without spawning competing ledgers.
2. **Provider-agnostic core (`EvidenceProvider` protocol).** VOE consumes normalized `EvidenceBundle` objects and never inspects vendor-specific OCR fields (`PaddleOCR`, `MinerU`, `Marker`, or pure PDF-native extractors are interchangeable upstream).
3. **Python-first, Apache-2.0, CPU-fast.** No Rust rewrite during architectural migration; reuse existing ONNX `MobileNetV3-Small` + NumPy LightGBM + `pypdfium2`. Profile first; optimize hot loops only after VOE stabilizes.
4. **No arbitrary LOC target.** Success is measured by clean module boundaries, single ownership truth, zero silent content drops, full decision provenance, and benchmark gains — not hitting an arbitrary line count.
5. **Strangler-Fig migration with shadow mode and per-document fallback.** Legacy passes are NEVER deleted until VOE strictly outperforms legacy on all acceptance gates.

---

## 2. Four-Layer Data & Ontology Model

VOE strictly separates **immutable evidence**, **reversible proposals**, **probabilistic associations**, and **committed semantic objects**.

```mermaid
flowchart TB
    L0["Stage 0 · Evidence Normalization (Immutable)<br/>EvidenceProvider → OCRBlock | PDFImage | PDFPath | PDFTextSpan | PageGeometry | VisualFeatureMap"]
    L1["Stage 1 · Proposal Generation (Reversible, Non-Destructive)<br/>AssetProposal (unified pool) | FloatRegionProposal (soft) | CaptionUnit (multi-segment) | TextCandidate"]
    L2["Stage 2 · Factorized ML Scoring (Uncaged, Calibrated)<br/>ObjectProfile (4-axis) | SameObjectEdge | CaptionMatchEdge | ChildAttachEdge"]
    L3["Stage 3 · Constrained Global Inference (3 Specialized Sub-Solvers + Soft Doc Prior)<br/>3A. Bounded Deterministic Asset Grouping<br/>3B. Min-Cost / Bipartite Caption Assignment (dummy unmatched + many-to-one)<br/>3C. Child Text Assignment (inner_text / legend / table_note / abbrev)<br/>3D. Document-Level Numbering & Continuation Soft Prior"]
    L4["Stage 4 · VisualObject Graph & Atomic Commit (Single Truth)<br/>VisualObject Tree + Provenance Evidence Graph + Single OwnershipLedger + Legacy Serializer"]
    L0 --> L1 --> L2 --> L3 --> L4
```

### 2.1 Stage 0 — `EvidenceProvider` & Immutable Evidence Layer

```python
class EvidenceProvider(Protocol):
    """OCR-engine-agnostic normalized page evidence contract."""
    def get_text_blocks(self, page: int) -> Sequence[EvidenceBlock]: ...
    def get_visual_blocks(self, page: int) -> Sequence[EvidenceBlock]: ...
    def get_pdf_images(self, page: int) -> Sequence[PdfImageObj]: ...
    def get_pdf_paths(self, page: int) -> Sequence[PdfPathObj]: ...
    def get_page_vector_layout(self, page: int) -> PageVectorLayout | None: ...
    def get_page_geometry(self, page: int) -> PageGeometry: ...
    def get_visual_feature_map(self, page: int) -> np.ndarray | None: ...
```

- **PDF Native Upgrade (`pdf/pdfium.py`)**: extend the existing recursive `FPDF_PAGEOBJ_FORM` walker to emit `PdfImageObj(bbox, width_px, height_px, page, digest)` alongside existing `PATH`/`h_rules`/`v_rules`/`rects`.
- **Immutability**: `EvidenceLayer` is read-only; no proposal or solver mutates raw evidence records.

### 2.2 Stage 1 — Reversible Proposal Layer (Killing Stage 1 Siloing)

All proposals are **non-destructive candidates**; no block is permanently excluded before Stage 3.

1. **Unified `AssetProposal` Pool**:
   - Every visual block (`image`, `chart`, `figure`, `table`, `table_image`), plus unmatched PDF-native `PdfImageObj` / bordered graphic regions not covered by OCR, enters **one** shared pool.
   - `filter_figure_assets` hard drops and `TableCorpus` `figure_like` hard exclusions are **removed**; instead, each `AssetProposal` carries soft descriptors (`raw_label_prior`, `has_table_html`, `h_rule_count`, `in_table_band`, `pdf_image_coverage`, `area_ratio`, `ink_ratio`).
2. **`FloatRegionProposal` (Soft Spatial Evidence — NEVER a Hard Veto)**:
   - Combines **3 evidence sources** (addressing the critique against naive body-complement rectangles):
     1. PDF native `PdfImageObj` + `PdfPathObj` clusters (real visual ink/graphics),
     2. OCR/PDF text geometry + document modal body-style model (`BlueprintAnalysis`),
     3. Whitespace bands & XY-Cut++ partition boundaries.
   - Emits scored soft proposals:
     ```python
     @dataclass(frozen=True)
     class FloatRegionProposal:
         region_id: str
         page: int
         bbox: BBox
         image_coverage: float
         vector_coverage: float
         text_density: float
         whitespace_score: float
         column_context: str  # "left" | "right" | "spanning" | "full"
     ```
   - Used **exclusively as soft ML features** (e.g., `same_float_region_score`, `float_region_iou`, `caption_adjacent_to_float_region`). `same_float_region == False` **NEVER** hard-vetoes a pair.
3. **Unified `CaptionUnit` Engine (`CaptionParser` + `CaptionAssembler`)**:
   - Single parser replacing 3 duplicated regex modules; supports all academic prefixes: `Figure/Fig/Figs`, `Table/Tab/Tbl`, `Scheme`, `Chart`, `Plate`, `Extended Data Fig/Table`, `Supplementary Fig/Table`, `图/表`, Roman numerals, continuation markers `(continued|cont.)`.
   - **Document-wide `CaptionStyleProfile`** (from `BlueprintAnalysis` + confirmed formal captions): modal caption font size, family, bold/italic prefix pattern, line spacing — discriminates true unnumbered captions (`SP8GYE3L`) from mislabeled running headers (`Pain Research and Management`, `K. RO ET AL.`) or legend keys (`◇ Other interventions`).
   - **Non-siloed candidate pool**: includes `figure_caption`, `figure_caption_candidate`, `table_caption`, `table_caption_candidate`, `vision_footnote` / `footnote` near visual regions, and `body_paragraph` / `paragraph_title` matching caption syntax or `CaptionStyleProfile`.
   - **Three continuation assembly patterns** (ordered via `xy_cut_plus_order`):
     1. Vertical stacked continuations,
     2. **Horizontal 2-column side-by-side continuations** (same top-band `y0`, no body wall between, grammatical/font continuity → fixes `IRS5EFHQ p3`),
     3. **Split top-label + bottom-description** (e.g., short `Figure 5` above asset + unnumbered `Graph showing...` below asset → kept as linkable `CaptionUnit`s for Stage 3B many-to-one assignment, fixing `SP8GYE3L`).

### 2.3 Stage 2 — Factorized ML Scoring (Four-Axis Object Profile + Uncaged Edges)

Instead of collapsing orthogonal concepts into a single flat `{figure, table, composite, decorative}` enum, every candidate object/asset carries a **4-axis `ObjectProfile`**:

| Axis | Values | Purpose |
|---|---|---|
| `semantic_kind` | `figure` \| `table` \| `scheme` \| `chart` \| `plate` \| `unknown` | Document-level semantic identity (anchored jointly by caption + visual/structural evidence) |
| `representation` | `raster` \| `vector` \| `text_native` \| `html_table` \| `mixed` | Physical modality (guides rendering & table/figure extraction) |
| `composition` | `single` \| `multi_panel` \| `embedded_table` \| `embedded_figure` | Internal structural hierarchy (e.g., forest plot = `semantic_kind=figure, representation=mixed, composition=embedded_table`) |
| `role` | `scientific` \| `decorative` \| `chrome_header` \| `watermark` | Content vs noise separation |

Four lightweight CPU/ONNX/NumPy scoring heads (reusing shared `MobileNetV3-Small s16` page feature map, `<15 ms/page` batch inference):
1. **`ObjectProfileHead`** (upgrades `asset_real_fig` + `asset_is_table` into multi-head predictions over the 4 orthogonal axes; ingests PDF `h_rules`, `table_bands`, `PdfImageObj`, `FloatRegionProposal`, MobileNetV3 RoI).
2. **`SameObjectHead`** (upgrades `same_figure`, already `95.3%` oracle recall; adds `FloatRegionProposal` co-membership, 2D row/col grid alignment, and cross-modality `image↔table` forest-plot pair features).
3. **`CaptionMatchHead`** (**highest-leverage ML upgrade** per Phase 0 `64.5%` oracle recall; unifies figure & table & scheme & unnumbered caption matching with: exact edge-to-edge min distance, direction relative to caption kind, `FloatRegionProposal` adjacency, `CaptionStyleProfile` match, union-box + closest-panel geometry, caption prefix↔`semantic_kind` compatibility, and intervening body-wall penalty).
4. **`ChildTextAttachHead`** (unifies `inner_text`, `figure_legend_key`, and `table_note`/`abbreviation` attachment; operates over ALL non-body/borderline text within an expanded halo of each formed object, NOT just strict bbox containment).

### 2.4 Stage 3 — Constrained Global Inference (3 Distinct Bounded Sub-Solvers + Soft Doc Prior)

Explicitly **does NOT** attempt NP-hard exact Correlation Clustering. Splits inference into 3 well-posed, deterministic, bounded-time sub-problems plus a soft document-level pass:

1. **Sub-Solver 3A — Bounded Deterministic Asset Grouping (`O(n^2 log n)`, `<1 ms/page`)**:
   - Inputs: all `scientific` `AssetProposal`s on the page + `SameObjectHead` pairwise probabilities + hard physical barriers (intervening high-confidence body prose paragraph or full-span vector rule separating distinct captions).
   - Algorithm: deterministic average-linkage / greedy-modularity agglomerative clustering with **2D grid-completion pass** (if panels form an aligned `R×C` lattice inside a shared `FloatRegionProposal` with no intervening prose/caption, weak diagonal edges do not split rows — fixing 2×2 SEM grids like `VVKIB2EM` Fig 10/14/17) and **composite adhesion** (adjacent `table` + `chart` sharing y-band & caption/float region merge as `composition=embedded_table` — handling forest plots natively).
   - Plug-in **Specialized Structure Recognizers** run cleanly at this boundary as modular enrichers:
     - `TableStructureRecognizer` (row/col lines, HTML grid integrity, continuation header matching),
     - `CompositeForestPlotRecognizer` (table-left + chart-right or single-table figure detection),
     - `MultiPanelPlateRecognizer` (sub-panel `(a)/(b)/(c)` lattice & label alignment),
     - `SchemeDiagramRecognizer` (reaction/flowchart vector+text clusters under `Scheme`/`Chart`).
2. **Sub-Solver 3B — Joint Caption Assignment (`Min-Cost Flow / Hungarian with Dummy Unmatched`, `<0.5 ms/page`)**:
   - Nodes: all `CaptionUnit`s (Figure / Table / Scheme / Chart / Plate / Unnumbered) on the left; all grouped `ObjectCluster`s + explicit `UNMATCHED` dummy sinks on the right.
   - Edge weight = calibrated `CaptionMatchHead` log-odds + semantic-kind compatibility + edge-distance/reading-order prior + soft document-numbering prior (3D).
   - **Many-to-one caption support**: a second pass (or capacity-2 edge restricted to `{1 formal_head_label + 1 unnumbered_description}` on opposite sides of the same cluster) allows top `Figure N` + bottom description (`SP8GYE3L`) to attach cleanly to one `VisualObject`.
   - **Single-table Figure naturally emerges**: when a page has `FIGURE 3` and a `table_html` cluster with no competing `Table N` caption, joint assignment pairs `FIGURE 3 ↔ table cluster` (`semantic_kind=figure, composition=embedded_table`), eliminating silent double-drops (`BVMXNWF6` Fig 3/8).
3. **Sub-Solver 3C — Child Text Assignment (`Deterministic Best-Owner Allocation`, `<0.5 ms/page`)**:
   - Candidates: all unclaimed short/non-prose text blocks (`figure_caption_candidate`, `vision_footnote`, `footnote`, rejected `figure_title` like `◇ Other interventions`, table abbreviations like `GAG = ...`, axis labels) within halo of any `VisualObject`.
   - Each text block selects its highest-scoring parent `VisualObject` above threshold (or remains unattached prose/noise). Guarantees **one primary owner per block** with zero double-ownership.
4. **Sub-Solver 3D — Document-Level Numbering & Continuation (Soft Prior, NEVER Forced)**:
   - Computes cross-page numbering expectations (`Figure 1..N`, `Table 1..M`, `Scheme 1..K`, `Figure S1..`, `Table 1 (cont.)`) and cross-page continuation linking (`Table 1 Cont.`).
   - Acts strictly as a **bounded score bonus/penalty** (`±Δ` capped so missing `Figure 3` in a paper NEVER forces a false match onto an unrelated graphic!).

### 2.5 Stage 4 — VisualObject Graph, Provenance & Atomic Single-Truth Commit

Every output object carries both its **hierarchical tree** and its **auditable provenance graph**:

```python
@dataclass
class VisualObject:
    object_id: str
    semantic_kind: Literal["figure", "table", "scheme", "chart", "plate"]
    representation: Literal["raster", "vector", "text_native", "html_table", "mixed"]
    composition: Literal["single", "multi_panel", "embedded_table", "embedded_figure"]
    role: Literal["scientific", "decorative", "chrome_header", "watermark"]
    number_ref: CaptionRef | None
    page_span: tuple[int, int]
    primary_assets: list[AssetRef]
    embedded_objects: list[VisualObject]       # embedded tables or sub-figures
    captions: list[CaptionUnit]                # ordered primary + continuation/secondary
    annotations: list[ChildTextRef]            # inner_text, legend_keys, table_notes, abbrevs
    confidence: float
    status: Literal["matched", "unmatched_asset", "unmatched_caption", "held"]
    provenance: ObjectProvenance               # scores, winning/rejected candidates, PDF/ML evidence
```

**Atomic Commit Invariants (Enforced by Deterministic Assertions)**:
1. **Single `OwnershipLedger`**: Every source block ends in **exactly one** terminal state:
   - Owned by exactly one `VisualObject` with explicit slot (`primary_asset` | `embedded_object` | `caption` | `inner_text` | `note`), OR
   - Verified document chrome/noise (`bp.repeating_chrome_keys` — **including** mislabeled `figure_caption`/`table_caption` like `Pain Research and Management` and `K. RO ET AL.` — or decorative icon), OR
   - Emitted body/heading/prose/unclaimed-caption text.
2. **Zero Silent Content Drops**:
   - Unclaimed `figure_caption_candidate` / `table_caption_candidate` / `unmatched_caption` blocks are **always** preserved in rendered output (never dropped to `emitted=False`).
   - Non-repeating long prose blocks (`>= 80` chars, body syntax) mislabeled `footer` (e.g., `CATYKTHR p5 #8`) are never blindly killed as `noise`.
   - Rejected non-prose pseudo-captions (`Pain Research and Management`, `◇ Other interventions`) are explicitly demoted (`noise` or parent `inner_text`) — never leaked raw into Markdown body.
3. **Backward-Compatible Serializer**:
   - Projects `VisualObjectGraph` into existing `figure_inventory.json`, `table_inventory.json`, `blocks.structured.jsonl`, and `fulltext.md` contracts so downstream PaperForge host consumers and existing tests experience zero breaking changes.

---

## 3. Phased Migration Plan (Strangler Fig + Shadow Mode)

| Phase | Deliverables | Production Impact | Exit Gate |
|---|---|---|---|
| **Phase 0 (Done)** | `benchmarks/voe_phase0_loss_attribution.py` + `ml/outputs/voe_phase0_loss_attribution.json` + this RFC | None (read-only analysis) | Exact funnel + CPU timing recorded; RFC v1.0 frozen |
| **Phase 1 — Physical Evidence & Contracts** | 1. `pdf/pdfium.py`: extract `PdfImageObj` bboxes<br>2. `evidence/float_regions.py`: soft `FloatRegionProposal` (PDF images+paths + text geometry + whitespace)<br>3. `voe/schema.py`: `EvidenceProvider`, `VisualObject`, `ObjectProfile`, `ObjectProvenance`<br>4. Immediate P0 content-safety fixes (repeating chrome covering `figure_caption`, long `footer` prose guard, zero silent drop on `figure_caption_candidate`) | Additive evidence + 3 P0 safety fixes; legacy association untouched | `pytest` 100% pass; `ruff` clean; PDF image extraction overhead measured separately (`ms/page`); evidence immutability tests green |
| **Phase 2 — Unified Proposal & `CaptionEngine`** | 1. `voe/proposals.py`: unified `AssetProposal` + `TextCandidate` builders (no figure/table siloing)<br>2. `voe/captions.py`: unified `CaptionParser` (`Fig/Table/Scheme/Chart/Plate/中文/Roman`) + `CaptionStyleProfile` + vertical/2-column/split-top-bottom `CaptionAssembler` | Runs in parallel/shadow; legacy still drives output | Phase 0 funnel Stage 1 Proposal Recall verified on SoM-100 eval (`same_figure` pool `70.7% -> 92%+`, `caption_match` pool `76.6% -> 92%+`, `table_pairing` pool `60.7% -> 90%+`) |
| **Phase 3 — VOE Scoring & 3-Part Inference** | 1. Retrain & export `v7` arbiter bundle on **paper-level disjoint** train splits (`dev`/`E1-train`/`SoM-train`, **zero `sealed_holdout` access**): upgraded `CaptionMatchHead`, 4-axis `ObjectProfileHead`, `SameObjectHead` + `FloatRegionProposal`, `ChildTextAttachHead`, plus cleaned bilingual `meta_callout` head<br>2. `voe/grouping.py` (3A + plug-in recognizers), `voe/assignment.py` (3B min-cost + 3C child text + 3D soft doc prior)<br>3. `EngineOptions(association_engine="legacy" | "voe_v2")` + Shadow Diff runner | Shadow Run + A/B benchmark comparison | `voe_v2` beats `legacy` across SoM-100, dev Visual-36, and Blind-100; association CPU p95 `< 100 ms/page`; deterministic replay verified |
| **Phase 4 — Unified Ownership & Cutover** | 1. `voe/commit.py`: single `OwnershipLedger` + atomic tree/provenance commit + legacy inventory/Markdown serializer<br>2. Default `association_engine="voe_v2"` with per-doc fallback switch<br>3. **One-shot final audit on frozen `sealed_holdout`** | Default engine switches to `voe_v2` | All acceptance gates in §4 pass on `sealed_holdout`, SoM-100, Blind-100, and 14-page visual gallery |
| **Phase 5 — Legacy Retirement** | Delete obsolete 18 passes (`figures/passes/*`, `tables/passes.py`), redundant `resolve_media_asset_conflicts`, duplicate caption parsers, and compatibility shims | Clean single-engine repo (`v0.2.0`) | Full test suite + architecture guards + release wheel smoke green |

---

## 4. Acceptance Gates (Strict Verification Contract)

All splits are strictly **paper-level disjoint** (no paper has pages in both train and eval). `sealed_holdout` (`36` papers / `72` pages) is **never inspected or tuned against** and is executed **only once** at Phase 4 freeze verification.

| Gate | Requirement | Measurement |
|---|---|---|
| **Figure & Table E2E** | Statistically meaningful F1 lift on `complete_figure`, `same_figure`, `caption_match`, `table_pairing` vs `main` (`7e78348`) with zero precision collapse | SoM-100 eval + Visual-72 (`dev` during dev, `sealed_holdout` once at Phase 4) |
| **Composite & Special Layouts** | Verified pass on forest plots (`BVMXNWF6` Fig 4–10 + single-table Fig 3/8), 2×2 grids (`VVKIB2EM` Fig 10/14/17), `Scheme 1/2`, 2-col split captions (`IRS5EFHQ`), top+bottom dual captions (`SP8GYE3L`) | Regression test suite + regenerated HTML visual diagnostic gallery |
| **Content Preservation** | `0` silent content drops (`Anti-Swallow 72/72`, `Blind-100` body retention & zero unowned inner-text leaks, `CATYKTHR p5 #8` & `SP8GYE3L` captions preserved, `Pain Research and Management` / `K. RO ET AL.` suppressed) | Layer 1 Anti-Swallow Gate + Track B assertions |
| **Single Ownership Invariant** | Every source block has `<= 1` primary owner and an explicit terminal state; `0` unresolved ownership conflicts; full provenance recorded | Deterministic invariant tests on every parsed bundle |
| **Determinism** | Byte-identical `result_hash` across repeated `parse_document` / `derive_document` runs | Double-run determinism gate |
| **CPU Performance** | Association stage (Stage 1–4 + ML scoring) **`< 100 ms/page` p95** on reference x64 CPU; PDF native image/vector extraction measured and reported **separately** (p50 & p95) | `voe_phase0_loss_attribution.py` timing harness |
| **Backward Compatibility** | Existing `figure_inventory.json`, `table_inventory.json`, `fulltext.md`, and `tests/test_architecture_guards.py` pass with zero regressions | `pytest` + `ruff` + wheel build smoke |
