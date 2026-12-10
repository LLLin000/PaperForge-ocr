# PaperForge-ocr v0.1.4 ML-First Systemic Upgrade Roadmap

> **Baseline**: `v0.1.3` (`d201643`, Arbiter `2026.12.10-v6-vec-stack`)
> **Evidence Source**: Visual audit of `dev` + `SoM-eval` recognition overlays (`sealed_holdout` and `Blind-100` untouched per `AGENTS.md`).
> **Guiding Principle**: Fix root-cause structural bottlenecks and uncage ML models rather than adding journal-specific regexes or coordinate patches.

---

## 1. Visual Audit Findings (Verified Against Rendered Overlays)

A full block-by-block visual inspection of 14 representative `dev` + `SoM-eval` pages surfaced **7 systemic issues** (including 4 that aggregate metrics alone could not expose):

| # | Severity | Issue | Verified Mechanism |
|---|---|---|---|
| **1** | **P0** | **Invisible PDF Ghost Text Layer & Split-Header False Orphans** | Publisher PDFs (notably MDPI) retain clipped/masked draft text (e.g., `x FOR PEER REVIEW` + deleted paragraphs) in the PDF text layer under visually pure-white page regions. `FPDFText_*` extracts them blindly (`9`–`17` invisible lines/page), and line-level center checks misflag left/right split headers whose midpoint falls in blank center space. |
| **2** | **P0** | **Global Hard-Cut Rules Overriding High-Confidence ML (`Seam-3`)** | On a 3-panel horizontal figure sitting below two side-by-side column figures, `Seam-3` scored `p_same = 0.9989 / 0.9941 / 0.9965` across all three panels, yet `scoring.py` (`col_distinct_caps`, lines 819–858) inserted a page-global column `hard_cut` ignoring vertical band separation, amputating panel `(a)` permanently via complete-linkage veto. |
| **3** | **P0** | **Split-Table-Caption Self-Theft (`TableWeakCaptionRecoveryPass`)** | When Pass 1 merges a bare `"Table N"` block with its adjacent title block (`next_block`), `next_block` is NOT retired from `caption_records`. Because `next_block` sits closer to the table asset, it steals the table from its own merged parent—producing an unnumbered `table_main_*` ID and leaving the merged `"Table N ..."` as `unmatched_caption`. |
| **4** | **P1** | **Figure vs. Table Disambiguation + Composite Objects ("图包表 / 表包图")** | (a) Upstream `figure_title` labels on top-band running headers (`K. RO ET AL.`, journal titles) get blindly converted to `table_caption` and steal tables from true `Table N` captions. (b) Tables lack a dedicated `table_caption_match` ML head. (c) Disjoint figure/table asset pools tear apart side-by-side composite visuals (e.g., meta-analysis forest plots with HTML `table` left + `chart` right under `FIGURE N`). |
| **5** | **P1** | **Unnumbered / Caption-Split Figures Locked Out of ML** | Layouts with `"Figure 5"` above the chart and unnumbered description below (`Graph showing...`), or `vision_footnote` captions, are locked by `seed_roles` (`footnote`) or gated out by `is_formal_legend` before `Seam-1` / `Seam-2` ever evaluate them. Multi-block long captions also remain split without L2 style continuity merging. |
| **6** | **P2** | **Chinese Bilingual Frontmatter Misclassified as `callout_box` + Nested Duplicate OCR Boxes** | `v6` `meta_callout` (trained predominantly on English journals, 146 `callout_box` positives) misroutes Chinese bilingual frontmatter (`中图分类号`, `关键词`, English author/affiliation/title blocks on p1) to `callout_box`. Upstream OCR also emits nested non-empty sub-boxes inside parent lines (e.g., sub-fragments duplicating a combined metadata line), which current empty-only ghost detection misses. |
| **7** | **P2** | **`inner_text` Retraining, Text/Formula Box Figures & Dual-VLM `H2` Adjudication** | (a) `Seam-4` `inner_text` weights are legacy and leak non-contained diagram text labeled `text`. (b) Pure text+formula framed figures (e.g., BMJ `Fig 1` sample-size box with zero `image` blocks) have no container-level figure/callout representation. (c) High Dual-VLM disagreement masking (`47%–74%` on object pairs) requires stratified `H2` human adjudication to calibrate true lower bounds and expand clean training data. |

---

## 2. Systemic Architecture Plan (`v0.1.4`)

### Track A — Immediate P0 Structural Fixes (Zero Retraining, Immediate High-Confidence Gains)

1. **Pixel-Visible PDF Native Coverage (`evidence/pdf_spans.py`, `runtime/pipeline.py`)**
   - Upgrade `compute_pdf_native_text_coverage` to:
     - Match coverage at **word/span level** (not merged full-width line center, eliminating split left/right header false orphans).
     - Apply a lightweight **rendered pixel ink visibility check** (72 DPI grayscale patch over candidate orphan bboxes: require dark/non-white pixel fraction `>= 0.015`, filtering out clipped/masked invisible publisher ghost layers like MDPI `FOR PEER REVIEW`).
   - Only trigger coverage degradation or future backfill on **visually verified** orphan text.

2. **Uncage `Seam-3` from Page-Global Column Hard Cuts (`association/figures/scoring.py`)**
   - Scope `col_distinct_caps` strictly to **vertically co-banded** captions/assets (same vertical band, never cutting a full-width multi-panel figure beneath two upper column figures), and never hard-cut pairs sharing a full-width formal caption directly below/above them.
   - Keep `hard_cuts` strictly for genuine physical separators (intervening prose block in gap, intervening different-numbered caption, or vector separator rule); let `Seam-3` probability + correlation clustering decide ambiguous cross-column geometry.

3. **Retire Consumed Sub-Captions in `TableWeakCaptionRecoveryPass` (`association/tables/passes.py`)**
   - When a bare `"Table N"` caption merges with its adjacent title block (`next_block`), mark `next_block`'s own `caption_record` (if any) as `"merged_into_parent"` so it cannot compete against or steal the table from its merged parent.
   - Prevent top-band running headers (`y1 <= 0.10` or cross-page repeating chrome / short ALL-CAPS author or journal headers without explicit `Table` prefix) from being promoted to `table_caption` in `_reconcile_page_figure_table_contexts` and `TableCorpus`.

4. **Non-Empty Nested Duplicate Box Suppression (`layout/ordering.py` / `semantics/seed_roles.py`)**
   - Generalize duplicate ghost-box detection beyond empty boxes: when block `B` is spatially nested (`>= 85%` area overlap) inside another same-page text block `A` AND `B`'s normalized text is a verbatim substring of `A`'s text, mark `B` as `duplicate_ghost_box` (`render_default=False`) to eliminate duplicate metadata/prose emissions.

---

### Track B — ML-First Object & Role Upgrades (Unified Probabilistic Models)

5. **Unified L3 Visual Asset Posterior + `table_caption_match` ML Head + Composite Objects ("图包表 / 表包图")**
   - **Unified L3 Asset Typing**: Run visual+vector asset classification once across all media/table blocks to produce calibrated `(p_figure, p_table, p_decorative)` posteriors shared by both figure and table association.
   - **Symmetric `table_caption_match` ML Head**: Train a lightweight GBDT/MLP head (mirroring `Seam-2` `caption_match`) under the Phase 0A leakage firewall to replace hand-tuned additive table scoring weights.
   - **Composite Visual Objects (`figure_wrapping_table` / `table_wrapping_figure`)**:
     - Allow tightly adjacent cross-modal `(table, chart/image)` pairs (high vertical overlap `>= 0.60` with small horizontal gap, or tight vertical stack with zero intervening prose) to form composite candidates evaluated by `Seam-3`.
     - Resolve ownership direction by the governing caption:
       - **`Figure N` caption wins ("图包表")**: e.g., Meta-analysis forest plots—crop the combined bbox as `figure_00N` and attach the `table` block as `embedded_table_html` (removing it from standalone unmatched/mispaired tables).
       - **`Table N` caption wins ("表包图")**: e.g., tables with embedded sparklines/schematics—attach the `image/chart` segment to `table_00N` (removing it from `unmatched_assets`).

6. **ML-First Unnumbered Captions & Multi-Block Caption Continuation**
   - **Unlock Candidates for ML**: Stop `seed_roles` from hard-locking `vision_footnote` / `footnote` blocks tightly adjacent to visual assets (`v_gap <= 0.08 * ph`, `x_overlap >= 0.40`). Route them into `Seam-1` and `Seam-2` (`caption_match`) using non-lexical features (asset proximity/alignment, L2 typography contrast vs. body median, style similarity with other page captions, alternating asset-caption sequence).
   - **Joint Asset-Caption Partitioning**: When `Seam-2` scores high for an intervening unnumbered caption between two vertically stacked charts, emit a soft split signal so the two figures separate cleanly without enumerating prefix regexes (`Graph showing`, `Photomicrograph`, etc.).
   - **L2 Style-Guided Caption Continuation**: Merge adjacent caption continuation blocks when typography (font family/size), indentation/width, and grammatical continuation align.

7. **Zero-Leakage Retraining & `H2` Adjudication Cycle (`v7` Arbiter Bundle)**
   - Run a focused `H2` human adjudication pass on `50–80` high-disagreement pages from `dev` + newly mined pages (strictly disjoint from `sealed_holdout` and `Blind-100` via `split_firewall.py`).
   - Expand training diversity under zero-leakage guarantees:
     - Chinese bilingual frontmatter metadata (`中图分类号`, `关键词`, bilingual author/affiliation/title blocks) + diverse `callout_box` layouts → retrain `seam1_meta_callout`.
     - Unnumbered/near-asset captions + cross-modal composite pairs → retrain `Seam-1`, `Seam-2`, `Seam-3`, and new `table_caption_match`.
     - Modern diagram-adjacent text labels → retrain `Seam-4` `inner_text`.

---

## 3. Recommended Execution Order & Verification Gates

1. **Wave 1 (Track A — P0 Cleanups, No Model Retrain)**:
   - Execute items `1`–`4` in parallel subagents with synthetic regression tests covering every discovered failure mode (MDPI invisible ghost text, split left/right header coverage, `Fig. 12` 3-panel merge beneath 2-column upper figures, `Table 3` split-caption self-theft, header `figure_title` table theft, nested duplicate sub-box suppression).
   - Gate: `ruff` clean, full `pytest` green, 72-paper visual benchmark + SoM-100 + Blind-100 showing measurable `table_pairing` precision/recall lift and zero regressions.
2. **Wave 2 (Track B — Composite Objects + Uncaged Unnumbered Captions + `v7` ML Bundle)**:
   - Implement composite "图包表 / 表包图" representation + unlock near-asset `vision_footnote` into `Seam-1`/`Seam-2`.
   - Perform stratified `H2` adjudication + Chinese bilingual frontmatter & `callout_box` data expansion strictly behind `split_firewall.py`.
   - Train & export `v7` bundle (`table_caption_match` + refreshed `Seam-1/2/3/4` + `meta_callout`) with `0.0` NumPy parity and locked `sealed_holdout` final gate.
