# PaddleOCR Multi-Image PDF Speed Investigation

Date: 2026-12-18. Goal: speed up multi-image PDF parsing without losing image roles or splitting the document's L1 raw file.

## Measured breakdown (MedSAM 4 pages, 4.8 MB, PaddleOCR-VL-1.6 API)

| Run | Upload (`submit`) | Server/poll | Result fetch | Result size | Notes |
|---|---:|---:|---:|---:|---|
| Original PDF, run A | 9.6 s | ~0.1 s (cached/done) | 0.5 s | 74 KB | 1 JSONL line, 4 pages |
| Original PDF, earlier cold | ~10 s | ~48 s | 0.5 s | — | previous 58 s total |
| Original PDF, split into 4 page jobs, concurrent | 1.9–6.9 s/job | 21–47 s/job | 0.5 s/job | small | wall **47.6 s** |
| Image-downsampled PDF (`rewrite_images` 150 DPI, JPEG 75) | 1.6–14.7 s | 0–33 s (cache varies) | 0.4 s | 74 KB | 4.8 MB → **1.5 MB** in 0.38 s; labels identical |
| Rasterized page PDFs (150/200 DPI) | 2.7–11.4 s | 78 s / FAILED | — | — | rejected: loses text/vector/formula/image roles |

Key facts:
- Result download is not the bottleneck (0.3–0.5 s, 74 KB).
- Upload is variable (1–15 s; 4.8 MB PDF) and dominates small/cached jobs.
- Server processing/queue dominates cold multi-image jobs (20–75 s); the API queue can be saturated (`errorCode 10010`).
- Repeated identical content is served much faster (server-side cache); client bundle cache already avoids repeat uploads.
- Downsampling embedded images preserves all 60 raw blocks and raw-label counts exactly on MedSAM (`text 21, header 8, figure_title 7, chart 5, footer 4, number 4, image 4, paragraph_title 3, ...`), because text/vector/image XObjects remain; only image resolution changes.

## Recommended changes (keep unified raw file)

1. **Pre-upload image optimization (biggest safe win)**
   - Downsample embedded raster images to ~150 DPI / JPEG 75 before upload, preserving page size, text, vectors, and image XObjects (image roles stay).
   - Optional `paddleocr.compress_images` config; default on for files above a threshold (e.g., >2 MB or images >200 DPI).
   - Must stay out of PaperForge-ocr core imports to keep the Apache-2.0 / no-`fitz` guard: implement as optional preprocessor (e.g., `pikepdf`/qpdf-based or a host-side helper), or explicit extra.
   - Verify OCR text/boxes and raw labels against original on a fixture corpus before enabling by default.

2. **Optional page-level parallel jobs + merge into one RawDocument**
   - Split multi-page PDFs into page/chunk PDFs (or use `pageRanges` when a page range is requested), submit with bounded concurrency (2–4; official async client supports `asyncio.gather`), poll/fetch in parallel.
   - Merge results by page number into one `RawDocument` (`pages` sorted, block IDs page-prefixed, `raw_hash` recomputed, `provider_name="paddleocr"`), so downstream still sees one unified raw file.
   - Handle `10010` queue-full with backoff and fall back to a single job; do not blindly raise concurrency.
   - Split page 2 of MedSAM alone was 3.9 MB; combine with image optimization to cut that upload too.

3. **Transport and API flags**
   - Keep `requests.Session` connection reuse; stream multipart uploads (already via `files`; urllib fallback loads whole file—prefer requests when available).
   - Keep `useDocOrientationClassify=false`, `useDocUnwarping=false`, `useChartRecognition=false` defaults (avoids server 500s and extra work).
   - Do not rasterize whole pages (tested: 150 DPI failed, 200 DPI took 78 s and loses native text/formula/image-role fidelity).
   - Result JSONL is tiny; no download optimization needed unless image/markdown assets are requested.

4. **Benchmark/verify**
   - Compare optimized vs original on MedSAM/Attention/Swin/AlphaFold: wall time, upload bytes, raw-label counts, text equality/character coverage, block bbox IoU.
   - Test cold vs cached runs separately; report server queue variance.
   - Candidate fast model `PP-StructureV3` vs `PaddleOCR-VL-1.6` only after checking output contract and role accuracy.

## Follow-up experiments (2026-12-18)

### Model / API route

| Test (unique PDF copy to bypass server cache) | Model | Wall time | Notes |
|---|---|---:|---|
| Attention 5 pages, 452 KB | PaddleOCR-VL-1.6 | 15.1 s | baseline |
| Attention 5 pages, 452 KB | PaddleOCR-VL-1.8 | 10.5 s | ~30% faster; raw labels differ on page 1 (no header/footer, text split 9 vs 7) |
| Attention 5 pages, 452 KB | PP-StructureV3 | 103.4 s | much slower; reject |
| Attention 5 pages | PP-StructureV4 | HTTP 400 `模型传参错误` | not available on this endpoint |
| Attention 5 pages | PaddleOCR-VL (alias) | HTTP 400 `10010` queue full | retry needed |

### Page splitting test (MedSAM, 4 pages, 4 concurrent page jobs)

- Wall time **181.2 s** (page 1 timed out at 180 s; page 2 117.5 s; pages 3/4 9–13 s), vs single-job 58 s cold.
- Server queue contention (`10010`) makes parallel page jobs unreliable; splitting also loses document-level context for cross-page captions/tables/section hierarchy and changes page-local role context.
- Do not enable page splitting by default. If ever used for long documents, chunk with overlap and merge into one RawDocument, bounded concurrency, and validate labels.

### Scaling page dimensions / rasterization

- Scaling page content to 70% with preserved text/vector/image XObjects failed immediately: `OCR服务请求失败，状态码 500`.
- Rasterizing pages (150/200 DPI) failed or took 78 s and loses native roles/formulas; rejected.
- Image downsampling reduces upload bytes but does not reduce server-side page rasterization/VLM work enough to fix the cold multi-image latency.

### Practical conclusion

The dominant cold cost is server-side VLM/layout processing, not upload/download. Real speed levers are:
1. Optional local GPU serving (PaddleOCR-VL / PP-StructureV3 via vLLM/FastDeploy) for users with NVIDIA GPUs; avoids cloud queue/upload but requires large model install.
2. PaddleOCR-VL-1.8 (30% faster on small fixture) only after raw-label/role regression is acceptable.
3. Server/client cache for repeated files; partial `pageRanges` for subset work.
4. Keep image downsampling as an upload optimization only; do not expect it to solve server time.
