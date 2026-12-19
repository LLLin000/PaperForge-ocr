# PaperForge-ocr Benchmark v3 Design

Status: **implemented as v4/v5 manual native-PDF benchmark (2026-12-20)**. Current public report: [`docs/VISUAL_BENCHMARK_REPORT.md`](VISUAL_BENCHMARK_REPORT.md). Implemented corpus: **100 papers / 639 pages**, **13,506 manual block labels → 13,065 PDF-native regions**, split **dev 50 papers / 321 pages vs sealed_holdout 50 / 318 pages** (0 known-journal overlap; 7 old `unknown_journal` placeholder papers excluded from overlap check), **22.5% blind double-annotation** (144 pages; audit agreement 99.13% / 96.41% / 97.25%, κ 0.9893 / 0.9555 / 0.9662), and paired **1.6 vs 1.8** evaluation with content CER/WER, formula/table proxies and reference-based reading order. Not yet covered: manual reading-order gold, table HTML/TEDS, formula LaTeX CDM, dedicated all-pages cross-page continuation subset. The old `visual_conversion_standard_v2` score is now archived as a historical Dual-VLM consensus regression suite, not a final benchmark standard.

## 1. Why the previous benchmark was not credible enough

Previous `visual_conversion_standard_v2` (now archived as a historical Dual-VLM consensus regression suite):

- 72 papers / 144 target pages (2 pages per paper), 65 journals (old v2; now archived).
- Gold produced by dual VLM consensus (Gemini Flash Lite + Qwen3-VL-32B) on top of the
  **1.6 raw OCR block segmentation**, with 85.7% consensus and ~400 disagreement blocks.
- 1.8 changes block segmentation, so only 53.4% of target-page block IDs match 1.6
  by ID+text. Scoring 1.8 against 1.6 block IDs is not valid; geometric re-alignment is
  only a temporary diagnostic and still depends on the 1.6 model segmentation.
- Page coverage is too shallow: 2 pages/paper does not test cross-page paragraphs,
  continued tables, full-document reading order, or end/backmatter behavior.
- No measurement of annotation reliability independent of the model under test.

## 2. What established document benchmarks do

### DocLayNet (KDD 2022)

- 80,863 manually annotated PDF pages, 11 layout classes, 6 document domains.
- 7,059 double- and 1,591 triple-annotated pages for inter-annotator agreement (IAA).
- 40 annotators trained with a detailed guideline, practice pages, and exams; 32 in
  production; continuous quality control.
- Annotators only see the page and PDF text-cell overlay, not each other's work.
- Splits are by **full document**; page-wise splitting gave a false ~10% mAP gain.
- Model predictions (~72-77 mAP) are compared against the human IAA ceiling (~82-83 mAP).
- Lesson: detailed guidelines, independent redundant annotation, document-level split,
  and reporting a human ceiling are mandatory for layout gold.

References:
- https://arxiv.org/abs/2206.01062
- https://github.com/DS4SD/DocLayNet

### OmniDocBench (CVPR 2025)

- 981 PDF pages from 9 document types (academic papers, textbooks, slides, notes,
  newspapers, financial reports, exams, magazines, books).
- 19 layout categories, 15 page/block attribute labels, reading-order annotations,
  affiliation annotations (captions/titles/cross-page), and content annotations
  (text, LaTeX formulas, HTML/LaTeX tables).
- Annotation process: model pre-annotation (LayoutLMv3 + PaddleOCR/UniMERNet/GPT-4o),
  annotator correction, expert quality inspection, and CDM re-render check for formulas.
- Evaluation pipeline: extraction, adjacent-search paragraph merge/split matching,
  explicit ignore rules, then text normalized edit distance, table TEDS, formula CDM,
  and reading-order normalized edit distance.
- Reports page-type, layout-type, special-issue (scan/watermark/color/rotation), and
  language breakdowns; ignores headers/footers/footnotes and caption placement in
  reading-order scoring.
- Lesson: evaluate the whole page/product, match segmentations tolerantly, measure
  content beyond plain text, and publish stratified attribute breakdowns.

References:
- https://arxiv.org/abs/2412.07626
- https://github.com/opendatalab/OmniDocBench

### olmOCR-Bench (AllenAI)

- Unit-test style: each page has simple, unambiguous, machine-checkable facts
  (text presence/absence, relative reading order, table cell relationships, formula
  symbol order/Katex rendering).
- Deliberately avoids edit-distance-only scoring where different valid outputs exist.
- 7 document types; manual review of generated checks; page-level PDFs; Unicode and
  quote/hyphen normalization.
- Lesson: add deterministic pass/fail gates for severe failures (swallowed headings,
  leaked headers/footers, broken tables/formulas) in addition to graded metrics.

References:
- https://github.com/allenai/olmocr/blob/main/olmocr/bench/README.md

### READoc (ACL Findings 2025)

- 2,233 real documents (1,009 arXiv + 1,224 GitHub) for PDF -> Markdown structured
  extraction; standardization/segmentation/scoring suite.
- Lesson: end-to-end output evaluation needs canonical format normalization and
  semantic-unit scoring; layout-only metrics alone are insufficient, and academic
  arXiv alone misses layout diversity.

Reference:
- https://arxiv.org/abs/2409.05137

## 3. Benchmark v3 specification

Name: `paperforge_ocr_benchmark_v3` (frozen, versioned gold).

### 3.1 Corpus and sampling

- Source pool: Literature-hub vault (949 papers with canonical raw + 953 PDFs in
  Zotero storage, 466 journals, 13,845 pages). Exclude train/SoM datasets, duplicate
  DOIs/PDFs, encrypted/corrupt PDFs, and papers whose PDF page count disagrees with
  the vault.
- Sampling unit: paper, stratified by:
  - layout attributes: single/two/three-column, multi-panel figures, complex/rotated/
    cross-page tables, display formulas, callout boxes, frontmatter/abstract,
    references/backmatter;
  - publisher/journal, year, language (English + any Chinese/multilingual available);
  - visual conditions: scanned/blurred page, colored background, watermark, rotated/
    landscape, mixed page size.
- Target sample: **>= 100 papers**, **>= 60 unique journals**, **>= 500-600 pages**
  (5-6 stratified pages per paper + all pages of a 15-20 paper cross-page subset).
  Include a fixed `dev` and unseen-journal `sealed_holdout` split assigned by journal
  fingerprint; all pages of a paper stay in one split; sealed holdout is only used
  at the final release gate.
- Page sampling per paper: deterministic stratified selection of first/frontmatter,
  body/two-column, figure-rich, table-rich, formula-rich, reference/backmatter and
  random pages; ensure every stratum has enough examples for per-class CIs. Also
  preserve a cross-page subset with all pages for continuation tests.

### 3.2 Gold schema (independent of any model)

Gold is created from the PDF page render + PDF text layer, not from model output
blocks. Each gold page contains:

- page attributes: source type, column layout, language, scan quality, icon/watermark,
  rotation, page number;
- regions: `bbox`, `role`, `reading_order`, optional `group/owner`, `parent_region`,
  `cross_page_continuation`, `accepted_alternatives` (for genuinely plausible
  interpretations);
- content: normalized text, table HTML + cell spans, formula LaTeX, inline formula
  spans; captions/asset/object relations and multi-panel groupings;
- human confidence/ambiguity flags.

Role taxonomy must be explicitly mapped to the engine roles
(`paper_title`, `frontmatter_meta`, `heading`, `figure_asset`, `figure_inner_text`,
`figure_caption`, `table_asset`, `table_caption`, `body_or_formula`, `reference`,
`chrome_noise`, `callout_box`, `other`) with written edge-case rules adapted from
DocLayNet/OmniDocBench (multi-panel figure grouping, exactly-one caption per asset,
formula number handling, callout vs frontmatter, list-item policy, emphasized
paragraph starts, footnotes, cross-page sections).

### 3.3 Annotation protocol

1. **Guidelines + calibration**: write a concrete rulebook with examples and
   adversarial edge cases; run a 20-30 page calibration set; measure agreement and
   fix ambiguous rules before production.
2. **Pre-annotation**: model-assisted suggestions are allowed for box proposals, but
   annotators must see the original rendered page and must not see the under-test
   PaddleOCR 1.6/1.8 output (no anchoring). Suggestions are corrected from scratch.
3. **Double annotation**: 100% of a stratified 15-20% subset independently annotated
   by a second annotator; all disagreements adjudicated by a third reviewer. Remaining
   pages get one annotation plus 10-20% random audit.
4. **IAA / human ceiling**: report pairwise mAP@[.5:.95] for boxes, Cohen's κ /
   Krippendorff's α for roles, relation/reading-order agreement; use the human ceiling
   as the upper bound and keep it in the report.
5. **Quality gates**: schema validation, every gold region covered exactly once,
   renderability check for formulas/tables, review of all failed checks, versioned
   gold checksum.

### 3.4 Model-to-gold matching

Gold and predictions are independent, so matching must not use IDs:

- For layout detection: match predicted regions to gold regions geometrically
  (one-to-one maximum-weight bipartite match, IoU thresholds mAP@[.5:.95], report
  AP50/AP75).
- For role classification: on matched regions compare mapped role; unmatched gold =
  false negative, unmatched prediction = false positive; report macro-F1, per-class
  P/R/F1, confusion matrix.
- For text/paragraph segmentation: allow merge/split tolerance with adjacent-search
  matching like OmniDocBench, and also report strict block-level edit distance so
  segmentation changes are visible.
- For reading order: sequence-based normalized edit distance and inversion rate,
  with OmniDocBench-style ignore rules (headers/footers/captions/footnotes) plus a
  full-order secondary score.
- For visual objects: figure/table grouping F1, inner-text containment F1, caption
  pairing F1, complete-object exact-match F1, cross-page continuation F1.

### 3.5 Metrics (report separately, no single hidden score)

- Layout: mAP@0.5, mAP@[.5:.95], per-role AP; role macro-F1 and per-class P/R/F1.
- Retention/anti-swallow: heading/body survival recall, false/broad swallow rate,
  cross-page ID collision, silent object drop, figure/table cardinality guard.
- Chrome/noise: independent chrome suppression precision/recall, ghost/duplicate
  suppression.
- Text: normalized edit distance / CER/WER on aligned text; exact match for short
  headings/captions.
- Tables: TEDS, TEDS-structure, cell-level F1 (HTML required; merged cells included).
- Formulas: CDM, normalized edit distance, KaTeX/render pass rate.
- Visual relations: object grouping/caption/inner-text/complete-match/cross-page F1.
- Reading order: normalized edit distance + inversions.
- Engineering: crash-free, consistency pass, latency, memory; separate from accuracy.
- Every metric reported with paper-level cluster bootstrap 95% CI, per stratum,
  per split, and absolute numerator/denominator. Optional composite only if its
  formula is fixed in advance; never average away a severe regression.

### 3.6 Deterministic unit-test suite (olmOCR-Bench style)

In addition to graded metrics, freeze page-level pass/fail checks:
- required text/heading presence; forbidden header/footer/watermark text absence;
- reading-order pair assertions for multi-column pages;
- table cell neighbor/rowspan/colspan assertions;
- formula render-equivalence assertions;
- figure/table caption pairing and cross-page continuation assertions.
Run both graded metrics and unit tests; a release must pass a minimum unit-test rate
on sealed holdout, not just improve a soft average.

### 3.7 Version comparison protocol (1.6 vs 1.8 and future providers)

- Same PDF set, same engine commit, same config, same gold; freeze PaddleOCR model
  names and API settings.
- Run both provider versions end-to-end; if provider output is nondeterministic, run
  N>=3 repeats and report mean/variance or cache the exact raw artifacts used.
- Attribute differences to (a) raw provider output and (b) PaperForge post-processing
  by scoring both raw-normalized and final engine outputs.
- Paired bootstrap / McNemar on the same pages; report delta + CI + per-stratum
  failures; sealed holdout only after locking changes.
- Publish full failure examples and exact artifact checksums.

## 4. Phased implementation

1. **Design freeze**: schema, guidelines, matching package, validation, IAA script.
2. **Pilot**: 20-30 pages across all strata; two independent annotations; fix rules;
   verify expected human agreement ceiling.
3. **Production gold**: >= 500-600 pages across >= 100 papers / >= 60 journals; double
   annotation subset adjudicated; freeze `paperforge_ocr_benchmark_v3`.
4. **Evaluation**: add evaluator + unit-test suite; run 1.6 vs 1.8; publish report
   with CIs, strata, failures, and artifacts.
5. **Release gate**: sealed-holdout geometry/role/text/table/formula/unit-test gates;
   existing `v2` report is archived as diagnostic only.

The 142-page v2 target set can be reused only as a seed for paper diversity and split
design. Its block-ID gold must not be reused as the final accuracy benchmark.
