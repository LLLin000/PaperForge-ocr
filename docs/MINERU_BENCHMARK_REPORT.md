# MinerU API Benchmark Report (Native-PDF Manual Gold v4)

- Date: 2026-12-20
- Variant: MinerU API (`standard` tier, VLM, Tasks v1) → `RawDocument` → PaperForge-ocr post-processing
- Gold: native-PDF manual labels v4, 100 papers / 639 pages; 97 papers / 624 pages completed
- Script: `benchmarks/gold/mineru_benchmark.py` (reuses `MinerUApiProvider` and `parse_document`; no second MinerU implementation)
- Raw/full report: `target/mineru_bench_v2/mineru_eval_report.json` / `.md`

## Results

| Metric | MinerU API | PaddleOCR-VL-1.8 (same gold) |
|---|---:|---:|
| Papers completed | 97 / 100 | 100 / 100 |
| Role Macro-F1 | 0.7487 | 0.7963 |
| Heading recall | 0.9559 | 0.9877 |
| Body survival recall | 0.9403 | 0.8506 |
| Figure asset F1 | 0.8581 | 0.8605 |
| Figure caption F1 | 0.9142 | 0.9367 |
| Figure inner text F1 | 0.4931 | 0.9083 |
| Table asset F1 | 0.8625 | 0.8201 |
| Table caption F1 | 0.8726 | 0.8897 |
| Callout box F1 | 0.2373 | 0.4037 |
| Frontmatter meta F1 | 0.7372 | 0.7614 |
| Content coverage | 0.9521 | 0.9989 |
| CER micro / macro | 0.1681 / 0.2212 | 0.2461 / 0.2378 |
| WER micro / macro | 0.2051 / 0.2739 | 0.2971 / 0.2960 |
| Reading-order mean tau | 0.9705 | 0.9619 |

Split detail (97 papers):

- `dev`: Macro-F1 `0.7545`, heading `0.9605`, body `0.9582` (321 pages)
- `sealed_holdout`: Macro-F1 `0.7424`, heading `0.9521`, body `0.9242` (318 gold pages)

## Run notes

- The first run reported Macro-F1 `0.5095`; that run was invalid because MinerU 4.4's `docvortex.middle` nests `chart_caption`/`image_caption`/`table_caption` inside composite blocks and uses `paragraph_title` type. The old normalizer collapsed those blocks into `text`/`image` and dropped captions. Fixed in `src/paperforge_ocr/providers/mineru.py` and covered by a regression test in `tests/test_mineru_v4_api.py`; this report reruns the full benchmark with the fix.
- The three unfinished papers (`J5EGBT9H`, `LA7RHR2Y`, `NQ9TVH4Y`) all failed at MinerU Tasks API with `MinerU API task failed: failed` on retry; they are Chinese PDFs. They remain in the error set rather than being silently dropped.
- Remaining gaps vs PaddleOCR are concentrated in `figure_inner_text` (MinerU emits far fewer inner-text blocks), `callout_box`, `frontmatter_meta`, and missing regions/three missing papers; MinerU has better body recall, table asset F1, reading-order tau, and CER/WER on matched text. The comparison is not fully like-for-like because MinerU has 97 papers vs 100 for PaddleOCR.
- Investigation of the remaining `figure_inner_text` gap: MinerU emits no `figure_inner_text` raw label; 360/491 gold regions have no overlapping MinerU block and 429/491 are `ocr_bbox_fallback` (text inside raster/figure images with no PDF text layer). Changing `ocr_mode` to `ocr`/`txt` on a sample did not add those regions. Part of this is a MinerU model/schema limitation (sample page 5 misses native panel labels A/D while B/C/E/F are detected and mapped to `figure_inner_text`), but the benchmark is also biased: `ocr_bbox_fallback` gold boxes come from the PaddleOCR-sourced vault blocks, so PaddleOCR is scored against its own box segmentation while MinerU has to rediscover those regions. Report provider-independent `pdf_native` subsets separately before drawing a provider-quality conclusion.
- `callout_box` is also not a current MinerU DocVortex block type; MinerU emits `text`/`paragraph_title` in 47/57 gold callout regions. Some are correctly classified as `callout_box` (for example the bullet list on `CAYP5AKS` page 2), while headings and merged blocks are missed. This is a provider-agnostic callout/segmentation role-classification gap, not evidence that MinerU cannot recognize the text. Only 57 gold regions are `callout_box`, so a MinerU-specific heuristic is low-value and risks overfitting.
- Targeted MinerU fixes applied after the benchmark: accept the `uploading` extraction state in both v1/v4 polling, accept `structured_content.json` as a fallback payload shape, map `chart_footnote`, and flatten nested DocVortex captions/titles (the change that produced this report). MinerU tests and `ruff` pass.
- The three missing Chinese PDFs fail on the provider side: Tasks v1 returns `failed` with `ocr_mode=auto`, `ocr`, and `txt`; the legacy v4 endpoint returns `-60012 task not found or expire`. They were retried and remain provider errors rather than silently excluded.
- Direct `paperforge-ocr parse <pdf> --provider mineru-api --json` was verified on a 2-page paper: it produces the same standard bundle layout as PaddleOCR (`raw/raw_document.json`, `derived/resolved_document.json`, `exports/fulltext.md`, `bundle.manifest.json`) with `provider: mineru-api`.
