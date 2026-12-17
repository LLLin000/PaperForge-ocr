# Native Text-Layer / CPU Layout Feasibility

Date: 2026-12-18. Question: can PaperForge-ocr drop remote OCR (or replace it with CPU inference) while keeping performance and layout quality?

## Measured facts (same machine, Windows, CPU)

Sample PDFs: `build/promo_cache/{attn,medsam,swin,af2}_sub.pdf` (4–5 pages each).

| Paper | Pdfium native lines | Native text chars | PaddleOCR bundle chars | Native extraction + preparsed pipeline | PaddleOCR API (cold) |
|---|---:|---:|---:|---:|---:|
| attn_sub | 317 | 14,491 | 15,170 | ~1.8 s | 3.1 s |
| medsam_sub | 752 | 17,718 | 18,210 | ~2.3 s | 58.0 s |
| swin_sub | 638 | 19,536 | 20,408 | ~2.3 s | (cached) |
| af2_sub | 837 | 28,596 | 26,635 | ~3.1 s | (cached) |

Native extraction itself is 0.09–0.40 s per paper (`PdfiumBackend.extract_page_lines` / `extract_page_text_blocks` / `extract_page_images`).

CPU OCR measured locally with RapidOCR ONNX (PP-OCRv4 mobile, `rapidocr_onnxruntime` 1.2.3 and `rapidocr` 3.7.0, 120–150 DPI):

| Page | Detection | Recognition | Total |
|---|---:|---:|---:|
| attn page 1 | 5.4 s | 32.5 s | 40.5 s |
| medsam page 1 | 2.8 s | 48.5 s | 52.8 s |
| attn page 1 (v3, 120 DPI) | — | — | 57.3 s |

CPU OCR is not a performance substitute for the remote provider on this hardware. PaperForge-ocr's own arbitration stack is already CPU-only (1.96 MB ONNX + GBDT, 9.7 ms/page median, ~216 ms/page postprocess); only text recognition is remote/heavy.

## Prototype: native blocks into the existing pipeline

A throwaway prototype built L1 blocks from `extract_page_text_blocks` plus PDF image placements and ran `parse_document(..., provider="preparsed")`:

- Figures recovered: attn 2/2, medsam 4/4 (with image blocks); swin 1 vs OCR 3, af2 3 vs OCR 4 (vector/composite figures missed).
- Block granularity: 167–647 native blocks vs 60–75 OCR blocks. Roles skew to `body_paragraph`; headings/captions partly recovered, formulas not labelled.
- Text coverage is complete or better than OCR, with no recognition errors and formulas preserved as native text.

Conclusion: native extraction is fast and text-exact, but raw native blocks are not layout blocks. Quality parity needs a paragraph/block merger and a lightweight layout/role classifier; the existing 1.96 MB arbiter can be reused, with OCR bundles on digital PDFs used as teacher labels.

## Recommendation: `auto` provider, not "CPU OCR everywhere"

Add a page-routed provider in PaperForge-ocr:

1. **Page precheck (cheap, deterministic first; optional tiny ONNX classifier later)**
   - native text chars / line count, valid-Unicode ratio, replacement-glyph ratio, font count;
   - image/ink area ratio, vector-rule count;
   - classify page as `digital`, `scanned`, or `garbled`.
2. **Digital pages: native path**
   - PDF spans/lines → paragraph merger (column-aware, line-gap + font-size aware);
   - PDF images/vector bands → candidate `image` / `table` / `formula` blocks;
   - existing `xy_cut_plus_order` + `HybridOCRArbiter` + VOE association;
   - optionally extend the 1.96 MB ONNX arbiter with a small native block-layout head.
3. **Scanned/garbled pages: existing OCR providers**
   - PaddleOCR API / MinerU / optional RapidOCR local for offline or privacy-only mode;
   - only OCR the pages that need it; cache per page.
4. **Output stays L1–L5 unchanged**; `provider_name="native"` or `"auto"` is recorded in `raw/raw_document.json`, so downstream PaperForge-trans needs no schema change.

Expected result: digital papers in ~2–4 s end-to-end instead of 3–58 s OCR; scanned papers unchanged (OCR quality); mixed PDFs pay OCR only for scanned pages. This keeps PaperForge-ocr's CPU-only layout engine and avoids making local CPU OCR the default.

## Work items to reach parity

1. `providers/native.py` + `auto` router with page-level fallback and cancellation.
2. Paragraph/block merger using PDF line geometry + font spans.
3. Vector/composite figure grouping (reuse VOE + PDF vectors/images); formula detection from native font/symbol cues.
4. Distill role labels from existing OCR bundles on digital PDFs into a small ONNX/GBDT head; evaluate on the existing benchmark splits.
5. Regression benchmark: native vs OCR bundle on the same digital corpus (role Macro-F1, figure/caption F1, text coverage, ms/page); scanned fixtures stay on OCR.
