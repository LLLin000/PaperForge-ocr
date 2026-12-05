# Host Integration Contract

`PaperForge-ocr` is a standalone, host-agnostic OCR parsing, layout arbitration, object association, and Markdown projection engine under **Principle A7**. It has **zero** dependencies on or assumptions about any host application (PaperForge, Zotero, Obsidian, or SQLite vault registries).

## Boundary Contract

### Inputs (Host -> `PaperForge-ocr`)

- `source`: Path to a local PDF (for remote/local OCR providers) or a pre-parsed payload (`ocr_payload.json`, `blocks.raw.jsonl`, MinerU `content_list.json` / `middle.json`).
- `bundle_dir`: Target `DocumentBundle` directory owned by `PaperForge-ocr`.
- `pdf_path` (optional): Local PDF path for `L2` font-span/vector/hint evidence extraction and figure/table image materialization.
- `provider`: Registered provider name (`"preparsed"`, `"paddleocr"`, `"mineru"`).
- `options`: `EngineOptions(arbiter_mode, uncaged_seam1, pdf_backend, materialize_assets, export_markdown)`.

### Outputs (`PaperForge-ocr` -> Host `DocumentBundle`)

`parse_document()` and `derive_document()` commit an atomic, self-contained `DocumentBundle`:

```text
<bundle_dir>/
├── raw/
│   ├── raw_document.json        # Immutable L1 RawDocument (written once)
│   └── raw_meta.json
├── evidence/
│   └── blueprint.json           # L2 DocumentBlueprint & PdfNativeHints
├── derived/
│   ├── blocks.structured.jsonl  # Committed L4 block states
│   ├── figure_inventory.json    # Committed figure matches & ledger completeness
│   ├── table_inventory.json     # Committed table matches (deterministic table_id)
│   ├── reader_figures.json      # ReaderFigureProjection summaries
│   ├── resolved_document.json   # Complete L4 ResolvedDocument IR
│   └── decisions.jsonl          # DecisionRecord audit trail
├── assets/
│   ├── figures/                 # Cropped figure images
│   ├── tables/                  # Cropped table images
│   └── orphans/                 # Cropped orphan media images
├── exports/
│   ├── fulltext.md              # Pure GFM Markdown (no Obsidian wikilinks/callouts)
│   ├── figures/                 # Per-figure GFM Markdown
│   ├── tables/                  # Per-table GFM Markdown
│   ├── materialization.provenance.json
│   ├── render-map.json
│   ├── role-index.json
│   ├── structure-tree.json
│   └── frontmatter.json         # Lightweight title/authors/DOI projection
├── quality/
│   ├── health.json              # HealthSummary (with explicit ML/PDF degradations)
│   ├── readiness.json           # 6-indicator readiness evaluation
│   ├── consistency.json         # IR-native ConsistencyReport
│   └── feedback.json            # Optional hash-bound human validation sidecar
├── bundle.manifest.json         # Stage fingerprints + bundle metadata
└── result-hash.txt              # Deterministic SHA-256 over derived/export artifacts
```

## Generic Downstream Projection (`project_bundle` / `paperforge-ocr export`)

To project a committed `DocumentBundle` into a standalone deliverable directory with configurable Markdown link format (`gfm` or `obsidian`), root Markdown mirroring, and asset path prefixes:

```python
from paperforge_ocr import (
    BundleResult,
    DocumentBundle,
    EngineOptions,
    ProjectionResult,
    derive_document,
    parse_document,
    project_bundle,
)

bundle_result: BundleResult = parse_document(source_path, bundle_dir, pdf_path=pdf_path)
projection: ProjectionResult = project_bundle(
    bundle_dir,
    output_dir,
    format="gfm",                 # or "obsidian"
    mirror_root_markdown=True,    # also emits <output_dir>/fulltext.md
    asset_prefix="assets",        # customizable GFM asset link prefix
)
```

Or via CLI:

```bash
paperforge-ocr export <bundle_dir> --output <out_dir> [--format gfm|obsidian] [--mirror-root-markdown] [--asset-prefix assets] --json
```

`project_bundle()` reads strictly from a finalized `DocumentBundle` without modifying `bundle_dir` or re-running derivation.

## Host Adapter Responsibility

Any host-specific directory contract, metadata schema, identifier mapping (e.g., Zotero keys, vault paths, host pipeline version stamps, or legacy hash manifests) belongs **strictly on the host side** (for example, in a host adapter module that imports `parse_document`, `derive_document`, `BundleResult`, `DocumentBundle`, and `project_bundle`). `PaperForge-ocr` never hardcodes host identifiers, host directory layouts, or host version strings.
