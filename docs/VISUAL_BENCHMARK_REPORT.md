# PaperForge-ocr Visual Benchmark Report (Rebuilt 2026-12-20 — Native-PDF Manual Gold)

> **Benchmark rebuilt.** This version uses manual, vision-verified, adjudicated labels projected onto **PDF-native content** (text lines, images, vector regions), not OCR model block IDs. Corpus: **100 papers / 639 pages**, split **dev 50 papers / 321 pages** + **sealed_holdout 50 / 318 pages**, with **22.5% (144 pages) blind double-annotation** across 3 audit rounds (role agreement 99.13% / 96.41% / 97.25%, κ 0.9893 / 0.9555 / 0.9662). It replaces the previous 72-paper / 144-page Dual-VLM consensus report, which is preserved at `docs/archive/legacy-2026-12-10/VISUAL_BENCHMARK_REPORT_dual_vlm_v2.md`.

- Gold records: `639` pages, `100` papers, `13,065` native regions from `13,506` manual block labels
- Gold construction: `benchmarks/gold/native_content.py`; evaluation: `benchmarks/gold/native_eval.py`
- Native projection: 99,772 PDF-native lines, 99,211 assigned (99.44%), 561 unassigned (0.56%); 1,494 fallback regions (11.4%, mostly chrome 926 and raster figure-inner-text 429; body only 54; figure/table asset 0)
- Runtime (s): `1440.6` (live parse for 1.6 and 1.8 + scoring)

## Splits

- Manifest: derived from the 100-paper split manifest (dev 50 / sealed_holdout 50); no journal overlap in known journals (`[]`; 7 old `unknown_journal` placeholder papers excluded from overlap check)
- Papers by split: `{'dev': 50, 'sealed_holdout': 50}`; pages by split: `{'dev': 321, 'sealed_holdout': 318}`
- Journals by split: `{'dev': ['2013 39th annual northeast bioengineering conference nebec 2013', 'advanced electronic materials', 'advanced healthcare materials', 'advanced therapeutics', 'arthroscopy the journal of arthroscopic related surgery', 'bioelectromagnetics', 'biomacromolecules', 'biomaterials science', 'biophysical reviews', 'bmc musculoskeletal disorders', 'bmj', 'cancer cell', 'clinical orthopaedics and related research', 'clinics in shoulder and elbow', 'diabetes research and clinical practice', 'frontiers in human neuroscience', 'frontiers in physiology', 'gels', 'histology and histopathology', 'international journal of polymeric materials and polymeric biomaterials', 'iscience', 'jaaos global research and reviews', 'jama network open', 'journal of applied physiology', 'journal of biomechanical engineering', 'journal of clinical medicine', 'journal of nanoscience and nanotechnology', 'journal of receptors and signal transduction', 'journal of shoulder and elbow surgery', 'materials science and engineering c', 'materials science and engineering c materials for biological applications', 'materials today proceedings', 'medicina', 'micromachines', 'nature communications', 'osteoarthritis and cartilage', 'peerj', 'plos one', 'rheumatology international', 'rsc advances', 'science new york n y', 'the american journal of sports medicine', 'tissue engineering', 'turkish journal of medical sciences'], 'sealed_holdout': ['acs applied materials interfaces', 'acs biomaterials science engineering', 'advanced drug delivery reviews', 'advanced functional materials', 'advanced materials', 'american journal of sports medicine', 'annals of internal medicine', 'arthritis rheumatology', 'bioactive materials', 'cells', 'chemical engineering journal', 'chemical reviews', 'clinical orthopaedics related research', 'current rheumatology reports', 'current stem cell research therapy', 'diagnostics', 'european polymer journal', 'frontiers in bioengineering and biotechnology', 'frontiers in cell and developmental biology', 'frontiers in cellular and infection microbiology', 'hss journal the musculoskeletal journal of hospital for special surgery', 'international journal of nanomedicine', 'international orthopaedics', 'journal of biomedical materials research part a', 'journal of bone and joint surgery', 'journal of nanobiotechnology', 'journal of the mechanical behavior of biomedical materials', 'journal of tissue engineering and regenerative medicine', 'journal of translational medicine', 'jses international', 'jses reviews reports and techniques', 'knee surgery sports traumatology arthroscopy', 'langmuir the acs journal of surfaces and colloids', 'macromolecular bioscience', 'materials today', 'matrix biology', 'molecular medicine reports', 'musculoskeletal surgery', 'nano energy', 'nanoscale horizons', 'nature reviews rheumatology', 'pain research and management', 'progress in polymer science', 'revista brasileira de ortopedia english edition', 'scientific reports', 'shoulder elbow', 'skeletal radiology', 'theranostics']}`
- Journal overlap (dev ∩ sealed_holdout): `[]`

## Variant 1.6

- Papers ok: `100`; errors: `0`; runtime_s: `183.7`
- Pages evaluated: `639`; Macro-F1 (roles): `0.7709`
- Heading survival: `1037/1056` recall `0.982`
- Body survival: `2736/3206` recall `0.8534`; false swallow `9` (0.0028), broad swallow `494` (0.1541)
- Chrome suppression: `2488/2505` = `0.9932`
- Mapping: matched `12549` / gold `13065` (match_rate `0.9605`), missing `516`, extra `850`, geom-mapped `12854`, dropped unmapped figure/table/emitted ids `7334/1940/8879`

| Role | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| body_or_formula | 0.9343 | 0.86 | 0.8956 | 2757 | 194 | 449 |
| callout_box | 0.4118 | 0.3684 | 0.3889 | 21 | 30 | 36 |
| chrome_noise | 0.9641 | 0.9317 | 0.9476 | 2334 | 87 | 171 |
| figure_asset | 0.8057 | 0.9004 | 0.8504 | 253 | 61 | 28 |
| figure_caption | 0.9085 | 0.9591 | 0.9331 | 258 | 26 | 11 |
| figure_inner_text | 0.9908 | 0.4399 | 0.6093 | 216 | 2 | 275 |
| frontmatter_meta | 0.8225 | 0.6985 | 0.7555 | 658 | 142 | 284 |
| heading | 0.9574 | 0.9801 | 0.9686 | 1035 | 46 | 21 |
| other | 0.0 | 0.0 | 0.0 | 0 | 0 | 102 |
| paper_title | 0.951 | 0.951 | 0.951 | 97 | 5 | 5 |
| reference | 0.9987 | 0.9937 | 0.9962 | 3758 | 5 | 24 |
| table_asset | 0.912 | 0.7808 | 0.8413 | 114 | 11 | 32 |
| table_caption | 0.8636 | 0.9048 | 0.8837 | 114 | 18 | 12 |

| Object metric | P | R | F1 |
|---|---|---|---|
| caption_match | 0.9458 | 0.8452 | 0.8927 |
| complete_figure | 0.8874 | 0.8277 | 0.8565 |
| inner_text | 0.9464 | 0.3687 | 0.5306 |
| same_figure | 0.8736 | 0.7677 | 0.8172 |
| table_pairing | 0.8462 | 0.541 | 0.66 |

| Stratum | Macro-F1 | Heading R | Body R | Pages |
|---|---|---|---|---|
| callout_box | 0.774 | 1.0 | 0.9259 | 5 |
| formula_methods | 0.8994 | 1.0 | 0.807 | 20 |
| frontmatter_abstract | 0.6175 | 0.9521 | 0.8389 | 115 |
| general_page | 0.6803 | 1.0 | 0.8564 | 45 |
| multipanel_figures | 0.7 | 1.0 | 0.8263 | 87 |
| reference_tail | 0.6393 | 0.9689 | 0.9128 | 134 |
| table_layouts | 0.6823 | 0.9925 | 0.7341 | 82 |
| two_column_headings | 0.7445 | 0.9891 | 0.9056 | 151 |

### Split `dev` (papers `50`, pages `321`)

- Macro-F1: `0.7765`; heading R `0.9858` (485/492); body R `0.8753` (1362/1556); chrome `0.9898`
- Mapping: matched `6127`/`6309` rate `0.9712`, missing `182`, extra `324`

| Role | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| body_or_formula | 0.9264 | 0.8811 | 0.9032 | 1371 | 109 | 185 |
| callout_box | 0.3333 | 0.375 | 0.3529 | 9 | 18 | 15 |
| chrome_noise | 0.9713 | 0.9265 | 0.9484 | 1185 | 35 | 94 |
| figure_asset | 0.7966 | 0.9592 | 0.8704 | 141 | 36 | 6 |
| figure_caption | 0.9122 | 0.9441 | 0.9278 | 135 | 13 | 8 |
| figure_inner_text | 0.9672 | 0.3856 | 0.5514 | 59 | 2 | 94 |
| frontmatter_meta | 0.8395 | 0.6705 | 0.7455 | 293 | 56 | 144 |
| heading | 0.9488 | 0.9797 | 0.964 | 482 | 26 | 10 |
| other | 0.0 | 0.0 | 0.0 | 0 | 0 | 63 |
| paper_title | 0.9388 | 0.9787 | 0.9583 | 46 | 3 | 1 |
| reference | 0.9995 | 0.9962 | 0.9978 | 1834 | 1 | 7 |
| table_asset | 1.0 | 0.9839 | 0.9919 | 61 | 0 | 1 |
| table_caption | 0.8451 | 0.9231 | 0.8824 | 60 | 11 | 5 |

| Object metric | P | R | F1 |
|---|---|---|---|
| caption_match | 0.9342 | 0.8353 | 0.882 |
| complete_figure | 0.8807 | 0.8136 | 0.8458 |
| inner_text | 0.888 | 0.4422 | 0.5904 |
| same_figure | 0.8875 | 0.8987 | 0.8931 |
| table_pairing | 0.8525 | 0.8 | 0.8254 |

- Content normalization: NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0
- Content overall: regions `4630` matched `4576` missing `54` coverage `0.9883`; CER micro `0.2372` macro `0.2387` (matched-only micro `0.2353` macro `0.2297`); WER micro `0.2923` macro `0.3078` (matched-only micro `0.2905` macro `0.2996`)

| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |
|---|---|---|---|---|---|---|
| body_or_formula | 1513 | 0.2653 | 0.331 | 0.4179 | 0.4857 | 0.9954 |
| callout_box | 24 | 0.069 | 0.0913 | 0.1264 | 0.1566 | 0.9583 |
| figure_caption | 143 | 0.1001 | 0.1625 | 0.1193 | 0.1782 | 0.979 |
| figure_inner_text | 24 | 0.4222 | 0.4444 | 0.5 | 0.4583 | 0.5417 |
| frontmatter_meta | 424 | 0.2629 | 0.3839 | 0.2867 | 0.4452 | 0.9552 |
| heading | 487 | 0.1775 | 0.2521 | 0.1553 | 0.2205 | 0.9877 |
| paper_title | 47 | 0.1992 | 0.288 | 0.1834 | 0.2805 | 1.0 |
| reference | 1841 | 0.0655 | 0.1227 | 0.0724 | 0.1462 | 0.9984 |
| table_asset | 62 | 1.0473 | 0.8358 | 1.4245 | 0.8839 | 1.0 |
| table_caption | 65 | 0.2217 | 0.2866 | 0.2062 | 0.2579 | 0.9385 |

- Formula proxy (PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)): gold_regions `993` symbol P/R/F1 `0.2185`/`0.7234`/`0.3357` symbol CER `2.6594` (gold/pred/tp `1233`/`4082`/`892`)
- Table proxy (PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)): regions `62` CER micro `1.0473` macro `1.4245`; WER micro `0.8358` macro `0.8839`
- Reading order (Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)): pages `255` mean Kendall tau `0.9676` concordant rate `0.9884` (concordant `9306` / discordant `109`)
- Content checks: heading present `481/487` (missing `6`); body present `1376/1513` (missing `7`); text regions engine-nonempty `4439/4630`

### Split `sealed_holdout` (papers `50`, pages `318`)

- Macro-F1: `0.764`; heading R `0.9787` (552/564); body R `0.8327` (1374/1650); chrome `0.9967`
- Mapping: matched `6422`/`6756` rate `0.9506`, missing `334`, extra `526`

| Role | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| body_or_formula | 0.9422 | 0.84 | 0.8882 | 1386 | 85 | 264 |
| callout_box | 0.5 | 0.3636 | 0.4211 | 12 | 12 | 21 |
| chrome_noise | 0.9567 | 0.9372 | 0.9468 | 1149 | 52 | 77 |
| figure_asset | 0.8175 | 0.8358 | 0.8266 | 112 | 25 | 22 |
| figure_caption | 0.9044 | 0.9762 | 0.9389 | 123 | 13 | 3 |
| figure_inner_text | 1.0 | 0.4645 | 0.6343 | 157 | 0 | 181 |
| frontmatter_meta | 0.8093 | 0.7228 | 0.7636 | 365 | 86 | 140 |
| heading | 0.9651 | 0.9805 | 0.9727 | 553 | 20 | 11 |
| other | 0.0 | 0.0 | 0.0 | 0 | 0 | 39 |
| paper_title | 0.9623 | 0.9273 | 0.9444 | 51 | 2 | 4 |
| reference | 0.9979 | 0.9912 | 0.9946 | 1924 | 4 | 17 |
| table_asset | 0.8281 | 0.631 | 0.7162 | 53 | 11 | 31 |
| table_caption | 0.8852 | 0.8852 | 0.8852 | 54 | 7 | 7 |

| Object metric | P | R | F1 |
|---|---|---|---|
| caption_match | 0.96 | 0.8571 | 0.9057 |
| complete_figure | 0.8938 | 0.8417 | 0.867 |
| inner_text | 1.0 | 0.3246 | 0.4901 |
| same_figure | 0.7143 | 0.25 | 0.3704 |
| table_pairing | 0.8393 | 0.3983 | 0.5402 |

- Content normalization: NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0
- Content overall: regions `5019` matched `4896` missing `123` coverage `0.9755`; CER micro `0.263` macro `0.2682` (matched-only micro `0.2554` macro `0.2498`); WER micro `0.318` macro `0.3267` (matched-only micro `0.3103` macro `0.3098`)

| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |
|---|---|---|---|---|---|---|
| body_or_formula | 1639 | 0.3054 | 0.3629 | 0.4455 | 0.502 | 0.9902 |
| callout_box | 33 | 0.3239 | 0.3824 | 0.1012 | 0.1494 | 0.9697 |
| figure_caption | 126 | 0.1066 | 0.1571 | 0.1514 | 0.2082 | 0.9921 |
| figure_inner_text | 38 | 0.9883 | 0.9848 | 0.9087 | 0.9079 | 0.1053 |
| frontmatter_meta | 491 | 0.3513 | 0.5236 | 0.3844 | 0.5679 | 0.9226 |
| heading | 558 | 0.1362 | 0.1921 | 0.103 | 0.1392 | 0.9875 |
| paper_title | 55 | 0.2623 | 0.3412 | 0.251 | 0.3189 | 0.9818 |
| reference | 1938 | 0.1011 | 0.15 | 0.0955 | 0.1485 | 0.9917 |
| table_asset | 83 | 0.9759 | 0.7522 | 1.2289 | 0.8995 | 0.9518 |
| table_caption | 58 | 0.2104 | 0.2449 | 0.1998 | 0.2581 | 0.9138 |

- Formula proxy (PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)): gold_regions `952` symbol P/R/F1 `0.2421`/`0.5349`/`0.3333` symbol CER `1.8262` (gold/pred/tp `1692`/`3738`/`905`)
- Table proxy (PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)): regions `83` CER micro `0.9759` macro `1.2289`; WER micro `0.7522` macro `0.8995`
- Reading order (Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)): pages `249` mean Kendall tau `0.9668` concordant rate `0.9856` (concordant `10472` / discordant `153`)
- Content checks: heading present `550/558` (missing `7`); body present `1472/1639` (missing `16`); text regions engine-nonempty `4736/5019`

### Content metrics (overall)

- Content normalization: NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0
- Content overall: regions `9649` matched `9472` missing `177` coverage `0.9817`; CER micro `0.2508` macro `0.254` (matched-only micro `0.2458` macro `0.2401`); WER micro `0.3058` macro `0.3176` (matched-only micro `0.3009` macro `0.3049`)

| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |
|---|---|---|---|---|---|---|
| body_or_formula | 3152 | 0.2864 | 0.3478 | 0.4322 | 0.4942 | 0.9927 |
| callout_box | 57 | 0.2615 | 0.3115 | 0.1118 | 0.1524 | 0.9649 |
| figure_caption | 269 | 0.1036 | 0.1596 | 0.1343 | 0.1922 | 0.9851 |
| figure_inner_text | 62 | 0.9746 | 0.9501 | 0.7505 | 0.7339 | 0.2742 |
| frontmatter_meta | 915 | 0.313 | 0.4678 | 0.3391 | 0.511 | 0.9377 |
| heading | 1045 | 0.1555 | 0.2208 | 0.1274 | 0.1771 | 0.9876 |
| paper_title | 102 | 0.2361 | 0.3196 | 0.2198 | 0.3012 | 0.9902 |
| reference | 3779 | 0.0842 | 0.137 | 0.0843 | 0.1474 | 0.995 |
| table_asset | 145 | 1.0182 | 0.8011 | 1.3126 | 0.8928 | 0.9724 |
| table_caption | 123 | 0.2174 | 0.2705 | 0.2032 | 0.258 | 0.9268 |

- Formula proxy (PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)): gold_regions `1945` symbol P/R/F1 `0.2298`/`0.6144`/`0.3345` symbol CER `2.1774` (gold/pred/tp `2925`/`7820`/`1797`)
- Table proxy (PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)): regions `145` CER micro `1.0182` macro `1.3126`; WER micro `0.8011` macro `0.8928`
- Reading order (Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)): pages `504` mean Kendall tau `0.9672` concordant rate `0.9869` (concordant `19778` / discordant `262`)
- Content checks: heading present `1031/1045` (missing `13`); body present `2848/3152` (missing `23`); text regions engine-nonempty `9175/9649`

## Variant 1.8

- Papers ok: `100`; errors: `0`; runtime_s: `220.8`
- Pages evaluated: `639`; Macro-F1 (roles): `0.7963`
- Heading survival: `1043/1056` recall `0.9877`
- Body survival: `2727/3206` recall `0.8506`; false swallow `11` (0.0034), broad swallow `508` (0.1585)
- Chrome suppression: `2483/2505` = `0.9912`
- Mapping: matched `12990` / gold `13065` (match_rate `0.9943`), missing `75`, extra `517`, geom-mapped `13211`, dropped unmapped figure/table/emitted ids `7307/1914/8815`

| Role | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| body_or_formula | 0.9137 | 0.8556 | 0.8837 | 2743 | 259 | 463 |
| callout_box | 0.4231 | 0.386 | 0.4037 | 22 | 30 | 35 |
| chrome_noise | 0.9651 | 0.9489 | 0.9569 | 2377 | 86 | 128 |
| figure_asset | 0.8153 | 0.911 | 0.8605 | 256 | 58 | 25 |
| figure_caption | 0.912 | 0.9628 | 0.9367 | 259 | 25 | 10 |
| figure_inner_text | 0.9928 | 0.8371 | 0.9083 | 411 | 3 | 80 |
| frontmatter_meta | 0.7877 | 0.7367 | 0.7614 | 694 | 187 | 248 |
| heading | 0.949 | 0.9858 | 0.967 | 1041 | 56 | 15 |
| other | 0.0 | 0.0 | 0.0 | 0 | 0 | 102 |
| paper_title | 0.9612 | 0.9706 | 0.9659 | 99 | 4 | 3 |
| reference | 0.9997 | 0.9952 | 0.9975 | 3764 | 1 | 18 |
| table_asset | 0.8636 | 0.7808 | 0.8201 | 114 | 18 | 32 |
| table_caption | 0.8065 | 0.9921 | 0.8897 | 125 | 30 | 1 |

| Object metric | P | R | F1 |
|---|---|---|---|
| caption_match | 0.9435 | 0.8613 | 0.9005 |
| complete_figure | 0.8722 | 0.8319 | 0.8516 |
| inner_text | 0.9372 | 0.691 | 0.7955 |
| same_figure | 0.9351 | 0.7273 | 0.8182 |
| table_pairing | 0.8134 | 0.5956 | 0.6877 |

| Stratum | Macro-F1 | Heading R | Body R | Pages |
|---|---|---|---|---|
| callout_box | 0.77 | 1.0 | 0.9259 | 5 |
| formula_methods | 0.9758 | 1.0 | 0.8158 | 20 |
| frontmatter_abstract | 0.5568 | 0.9452 | 0.8389 | 115 |
| general_page | 0.5869 | 1.0 | 0.8564 | 45 |
| multipanel_figures | 0.6832 | 1.0 | 0.8147 | 87 |
| reference_tail | 0.6485 | 0.9896 | 0.9408 | 134 |
| table_layouts | 0.7013 | 1.0 | 0.7421 | 82 |
| two_column_headings | 0.7643 | 0.9935 | 0.8882 | 151 |

### Split `dev` (papers `50`, pages `321`)

- Macro-F1: `0.8193`; heading R `0.9919` (488/492); body R `0.8631` (1343/1556); chrome `0.9922`
- Mapping: matched `6273`/`6309` rate `0.9943`, missing `36`, extra `186`

| Role | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| body_or_formula | 0.9143 | 0.8708 | 0.892 | 1355 | 127 | 201 |
| callout_box | 0.5 | 0.6667 | 0.5714 | 16 | 16 | 8 |
| chrome_noise | 0.9712 | 0.9484 | 0.9597 | 1213 | 36 | 66 |
| figure_asset | 0.8068 | 0.966 | 0.8793 | 142 | 34 | 5 |
| figure_caption | 0.906 | 0.9441 | 0.9247 | 135 | 14 | 8 |
| figure_inner_text | 0.9752 | 0.7712 | 0.8613 | 118 | 3 | 35 |
| frontmatter_meta | 0.8 | 0.6957 | 0.7442 | 304 | 76 | 133 |
| heading | 0.9453 | 0.9837 | 0.9641 | 484 | 28 | 8 |
| other | 0.0 | 0.0 | 0.0 | 0 | 0 | 63 |
| paper_title | 0.9787 | 0.9787 | 0.9787 | 46 | 1 | 1 |
| reference | 1.0 | 0.9951 | 0.9975 | 1832 | 0 | 9 |
| table_asset | 0.9531 | 0.9839 | 0.9683 | 61 | 3 | 1 |
| table_caption | 0.8333 | 1.0 | 0.9091 | 65 | 13 | 0 |

| Object metric | P | R | F1 |
|---|---|---|---|
| caption_match | 0.9351 | 0.8471 | 0.8889 |
| complete_figure | 0.8661 | 0.822 | 0.8435 |
| inner_text | 0.9482 | 0.7291 | 0.8243 |
| same_figure | 0.9706 | 0.8354 | 0.898 |
| table_pairing | 0.8382 | 0.8769 | 0.8571 |

- Content normalization: NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0
- Content overall: regions `4630` matched `4627` missing `3` coverage `0.9994`; CER micro `0.2369` macro `0.2298` (matched-only micro `0.2367` macro `0.2293`); WER micro `0.2882` macro `0.2918` (matched-only micro `0.2881` macro `0.2913`)

| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |
|---|---|---|---|---|---|---|
| body_or_formula | 1513 | 0.2713 | 0.3366 | 0.427 | 0.4937 | 0.9993 |
| callout_box | 24 | 0.432 | 0.4567 | 0.6747 | 0.6618 | 1.0 |
| figure_caption | 143 | 0.0896 | 0.1434 | 0.092 | 0.138 | 1.0 |
| figure_inner_text | 24 | 0.0444 | 0.0 | 0.0833 | 0.0 | 1.0 |
| frontmatter_meta | 424 | 0.1982 | 0.3049 | 0.2117 | 0.3216 | 1.0 |
| heading | 487 | 0.1712 | 0.2449 | 0.148 | 0.2153 | 0.9959 |
| paper_title | 47 | 0.1981 | 0.2808 | 0.1826 | 0.2753 | 1.0 |
| reference | 1841 | 0.0619 | 0.1102 | 0.066 | 0.1359 | 1.0 |
| table_asset | 62 | 1.0183 | 0.7983 | 1.3783 | 0.8406 | 1.0 |
| table_caption | 65 | 0.1977 | 0.2556 | 0.14 | 0.1839 | 1.0 |

- Formula proxy (PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)): gold_regions `783` symbol P/R/F1 `0.2765`/`0.8175`/`0.4133` symbol CER `2.2117` (gold/pred/tp `1233`/`3645`/`1008`)
- Table proxy (PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)): regions `62` CER micro `1.0183` macro `1.3783`; WER micro `0.7983` macro `0.8406`
- Reading order (Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)): pages `255` mean Kendall tau `0.9671` concordant rate `0.9915` (concordant `9340` / discordant `80`)
- Content checks: heading present `485/487` (missing `2`); body present `1377/1513` (missing `1`); text regions engine-nonempty `4484/4630`

### Split `sealed_holdout` (papers `50`, pages `318`)

- Macro-F1: `0.7721`; heading R `0.984` (555/564); body R `0.8388` (1384/1650); chrome `0.9902`
- Mapping: matched `6717`/`6756` rate `0.9942`, missing `39`, extra `331`

| Role | P | R | F1 | TP | FP | FN |
|---|---|---|---|---|---|---|
| body_or_formula | 0.9132 | 0.8412 | 0.8757 | 1388 | 132 | 262 |
| callout_box | 0.3 | 0.1818 | 0.2264 | 6 | 14 | 27 |
| chrome_noise | 0.9588 | 0.9494 | 0.9541 | 1164 | 50 | 62 |
| figure_asset | 0.8261 | 0.8507 | 0.8382 | 114 | 24 | 20 |
| figure_caption | 0.9185 | 0.9841 | 0.9502 | 124 | 11 | 2 |
| figure_inner_text | 1.0 | 0.8669 | 0.9287 | 293 | 0 | 45 |
| frontmatter_meta | 0.7784 | 0.7723 | 0.7753 | 390 | 111 | 115 |
| heading | 0.9521 | 0.9876 | 0.9695 | 557 | 28 | 7 |
| other | 0.0 | 0.0 | 0.0 | 0 | 0 | 39 |
| paper_title | 0.9464 | 0.9636 | 0.955 | 53 | 3 | 2 |
| reference | 0.9995 | 0.9954 | 0.9974 | 1932 | 1 | 9 |
| table_asset | 0.7794 | 0.631 | 0.6974 | 53 | 15 | 31 |
| table_caption | 0.7792 | 0.9836 | 0.8696 | 60 | 17 | 1 |

| Object metric | P | R | F1 |
|---|---|---|---|
| caption_match | 0.9535 | 0.8786 | 0.9145 |
| complete_figure | 0.8783 | 0.8417 | 0.8596 |
| inner_text | 0.9302 | 0.6683 | 0.7778 |
| same_figure | 0.6667 | 0.3 | 0.4138 |
| table_pairing | 0.7879 | 0.4407 | 0.5652 |

- Content normalization: NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0
- Content overall: regions `5019` matched `5011` missing `8` coverage `0.9984`; CER micro `0.2546` macro `0.2452` (matched-only micro `0.2543` macro `0.244`); WER micro `0.3052` macro `0.2999` (matched-only micro `0.305` macro `0.2988`)

| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |
|---|---|---|---|---|---|---|
| body_or_formula | 1639 | 0.3006 | 0.3564 | 0.4392 | 0.5007 | 1.0 |
| callout_box | 33 | 0.2716 | 0.3069 | 0.1498 | 0.2059 | 1.0 |
| figure_caption | 126 | 0.0992 | 0.1337 | 0.1378 | 0.1796 | 1.0 |
| figure_inner_text | 38 | 0.4784 | 0.6447 | 0.4657 | 0.4985 | 0.9737 |
| frontmatter_meta | 491 | 0.2289 | 0.4064 | 0.2009 | 0.3414 | 0.9959 |
| heading | 558 | 0.1273 | 0.1816 | 0.093 | 0.1301 | 0.9946 |
| paper_title | 55 | 0.2429 | 0.3213 | 0.214 | 0.2811 | 1.0 |
| reference | 1938 | 0.1092 | 0.1497 | 0.1059 | 0.1561 | 0.9995 |
| table_asset | 83 | 0.9489 | 0.7121 | 1.1675 | 0.8414 | 1.0 |
| table_caption | 58 | 0.1448 | 0.1633 | 0.111 | 0.1448 | 0.9828 |

- Formula proxy (PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)): gold_regions `832` symbol P/R/F1 `0.3742`/`0.7736`/`0.5044` symbol CER `1.3794` (gold/pred/tp `1692`/`3498`/`1309`)
- Table proxy (PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)): regions `83` CER micro `0.9489` macro `1.1675`; WER micro `0.7121` macro `0.8414`
- Reading order (Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)): pages `250` mean Kendall tau `0.9565` concordant rate `0.9857` (concordant `10653` / discordant `154`)
- Content checks: heading present `554/558` (missing `3`); body present `1482/1639` (missing `0`); text regions engine-nonempty `4845/5019`

### Content metrics (overall)

- Content normalization: NFKC; soft-hyphen removed; EOL hyphenation rejoined; whitespace collapsed; CER case-sensitive, WER tokens lowercased; missing=CER/WER 1.0
- Content overall: regions `9649` matched `9638` missing `11` coverage `0.9989`; CER micro `0.2461` macro `0.2378` (matched-only micro `0.2459` macro `0.2369`); WER micro `0.2971` macro `0.296` (matched-only micro `0.297` macro `0.2952`)

| Content role | Regions | CER micro | WER micro | CER macro | WER macro | Coverage |
|---|---|---|---|---|---|---|
| body_or_formula | 3152 | 0.2866 | 0.347 | 0.4334 | 0.4973 | 0.9997 |
| callout_box | 57 | 0.3109 | 0.3434 | 0.3708 | 0.3979 | 1.0 |
| figure_caption | 269 | 0.0947 | 0.1382 | 0.1134 | 0.1575 | 1.0 |
| figure_inner_text | 62 | 0.4678 | 0.6033 | 0.3177 | 0.3055 | 0.9839 |
| frontmatter_meta | 915 | 0.2156 | 0.3658 | 0.2059 | 0.3322 | 0.9978 |
| heading | 1045 | 0.1478 | 0.2118 | 0.1186 | 0.1698 | 0.9952 |
| paper_title | 102 | 0.2242 | 0.3049 | 0.1995 | 0.2784 | 1.0 |
| reference | 3779 | 0.0867 | 0.1308 | 0.0865 | 0.1462 | 0.9997 |
| table_asset | 145 | 0.99 | 0.7625 | 1.2576 | 0.8411 | 1.0 |
| table_caption | 123 | 0.1776 | 0.22 | 0.1263 | 0.1654 | 0.9919 |

- Formula proxy (PROXY: math-symbol multiset P/R/F1 + symbol CER (not full LaTeX CDM)): gold_regions `1615` symbol P/R/F1 `0.3244`/`0.7921`/`0.4603` symbol CER `1.7303` (gold/pred/tp `2925`/`7143`/`2317`)
- Table proxy (PROXY: table_asset region text CER/WER (no HTML/TEDS in gold)): regions `145` CER micro `0.99` macro `1.2576`; WER micro `0.7625` macro `0.8411`
- Reading order (Reference-based: emitted prose order vs XY-cut over GOLD native bboxes (not manual RO gold)): pages `505` mean Kendall tau `0.9619` concordant rate `0.9884` (concordant `19993` / discordant `234`)
- Content checks: heading present `1039/1045` (missing `5`); body present `2859/3152` (missing `1`); text regions engine-nonempty `9329/9649`

## Paired delta (1.8 − 1.6)

- Macro-F1 delta: `0.0254`
- Heading recall delta: `0.0057`; body recall delta: `-0.0028`
- False swallow rate delta: `0.0006`; broad: `0.0044`
- Chrome suppression delta: `-0.002`
- Mapping matched delta: `441.0`; missing delta: `-441.0`

| Role | ΔF1 (1.8−1.6) |
|---|---|
| body_or_formula | -0.0119 |
| callout_box | 0.0148 |
| chrome_noise | 0.0093 |
| figure_asset | 0.0101 |
| figure_caption | 0.0036 |
| figure_inner_text | 0.299 |
| frontmatter_meta | 0.0059 |
| heading | -0.0016 |
| other | 0.0 |
| paper_title | 0.0149 |
| reference | 0.0013 |
| table_asset | -0.0212 |
| table_caption | 0.006 |

| Object metric | ΔF1 |
|---|---|
| caption_match | 0.0078 |
| complete_figure | -0.0049 |
| inner_text | 0.2649 |
| same_figure | 0.001 |
| table_pairing | 0.0277 |

