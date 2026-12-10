# PaperForge-ocr Architecture

`PaperForge-ocr` is a standalone, Apache-2.0 academic document parsing, PDF evidence extraction, fast layout ordering, hybrid ML role/object arbitration, and figure/table association engine.

## Architectural Principles (A1–A8)

| ID | Principle | Guarantee |
|---|---|---|
| **A1** | **Provider-agnostic core** | Core layout, arbitration, association, and export stages consume only normalized `L1–L4` IR; vendor wire protocols live strictly inside `paperforge_ocr.providers`. |
| **A2** | **Immutable raw observation** | `raw/raw_document.json` is written once at ingestion and never mutated across rebuilds; PDF spans, vectors, and hints live in `L2 Evidence`. |
| **A3** | **Single derivation pipeline** | Initial parsing (`parse_document`) and offline rebuild (`derive_document`) execute the exact same pipeline with deterministic outputs and identical `result_hash`. |
| **A4** | **Separation of candidate, arbitration, and decision** | Candidate scoring never mutates committed structure prematurely; decisions are recorded in `DecisionRecord` / `decision_log.jsonl`. |
| **A5** | **Pure export projection** | `paperforge_ocr.export` is read-only over committed `L4` blocks and inventories—no block reordering, no role mutation, no host-specific syntax. |
| **A6** | **Explicit degradation reporting** | Missing PDF evidence or ML model fallback (`hybrid -> geom_only -> rule_fallback`) is surfaced explicitly in `HealthSummary` (`quality/`). |
| **A7** | **Zero host dependencies** | `paperforge_ocr` never imports PaperForge host modules, Zotero, SQLite vault registries, or Obsidian vault paths. |
| **A8** | **ML-first with deterministic guardrails** | Geometry/layout is driven by `xy_cut_plus_order`, semantic roles by uncaged `HybridOCRArbiter` (`seam1_role` + visual/geometric GBDTs), and deterministic rules act strictly as high-confidence invariants (e.g., `Figure N` / `Table N` prefixes, `table_html`, `display_formula`, repeating chrome). |

## Package Topology

```text
src/paperforge_ocr/
├── ir/               # 5-layer frozen IR (L1–L5), 4 CoordinateSpaces, JSON Schema export
├── pdf/              # PdfBackend protocol, default PdfiumBackend (pypdfium2), optional lazy PyMuPDFBackend
├── providers/        # OCRProvider protocol + registry (paddleocr, mineru, preparsed)
├── evidence/         # Single-open PDF spans, text backfill, Layer-0 DocumentBlueprint, xy_cut_plus_order
├── layout/           # Fast XY-Cut++ page ordering + container-atomic grouping + read-only diagnostics
├── semantics/        # Thin seed_roles, non-destructive structural gates, DecisionLog, claim reassertion
├── arbiter/          # ONNX MobileNetV3 + NumPy GBDT/MLP hybrid arbiter (see arbiter/models/manifest.json)
├── association/      # OwnershipLedger, branch-and-bound pairing solver, figure/table passes, Seam 4 writeback
├── materialization/  # PageRenderContext LRU, 3-tier PDF cropping, inner_text expansion, crash-safe journal
├── export/           # Pure GFM Markdown renderer, role-index, structure-tree, frontmatter, host-agnostic project_bundle
├── quality/          # HealthSummary, 6-indicator readiness gate, hash-bound feedback, IR consistency audit
├── storage/          # Transactional DocumentBundle with immutable raw/ and atomic derived swap
├── runtime/          # Unified parse_document() / derive_document() pipeline and typed error taxonomy
├── versioning.py     # Stage-version manifest and selective rebuild signals (`engine_manifest.json`)
└── cli.py            # `paperforge-ocr` CLI (parse, rebuild, inspect, doctor, providers, schema, export)
```

## ML-First Pipeline Flow

```mermaid
flowchart TD
    P["OCRProvider (paddleocr / mineru / preparsed)"] --> L1["L1 RawDocument (immutable raw/)"]
    PDF["PdfBackend (PdfiumBackend)"] --> L2["L2 Evidence (spans, PageVectorLayout, PdfNativeHints, DocumentBlueprint)"]
    L1 --> ORD["layout/ordering (xy_cut_plus_order + container grouping)"]
    L2 --> ORD
    ORD --> S1["semantics/seed_roles + arbiter/hybrid (uncaged seam1_role + Pass 1A invariants)"]
    S1 --> ASSOC["association/ (Figure & Table passes + Pairing Solver + OwnershipLedger)"]
    ASSOC --> WB["post_match_normalize + commit_object_roles + apply_object_writebacks (Seam 4)"]
    WB --> MAT["materialization/ (inner_text bbox expansion + PdfiumBackend crops)"]
    MAT --> EXP["export/ (GFM Markdown + indexes) & quality/ (health + readiness + IR audit)"]
    EXP --> BUNDLE["storage/DocumentBundle (atomic commit + result-hash.txt)"]
```

## Why `PdfiumBackend` (`pypdfium2`) Is the Default

- **License compliance**: `pypdfium2` (Apache-2.0 / BSD-3-Clause) avoids AGPL coupling in the core dependency graph; `PyMuPDF` (`[pymupdf]` extra) is strictly optional and imported lazily only inside `paperforge_ocr.pdf.pymupdf`.
- **Empirical parity & speed**: Using `pypdfium2.raw` C bindings with three targeted optimizations:
  1. **TeX font-size matrix scaling**: `FPDFText_GetFontSize * hypot(mat.c, mat.d)` resolves TeX `/F1 1 Tf` + `Tm` scaling (`0.0000 pt` median delta vs PyMuPDF across 38 benchmark pages).
  2. **`FPDFText_GetTextObject` pointer caching**: caches `(font, flags, weight, fill_color)` per `FPDF_PAGEOBJECT` pointer.
  3. **Recursive `FPDF_PAGEOBJ_FORM` CTM walk**: composes nested Form XObject matrices to extract exact vector rules/table bands and repeating margin image digests, paired with `FPDFBitmap_BGR` (`rev_byteorder=True`) rasterization and exact pixel-dimension clip crops.
