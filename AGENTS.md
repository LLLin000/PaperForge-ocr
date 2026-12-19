# PaperForge-ocr Agent Rules

## Coordination & Delegation
- **Main agent = architect & coordinator**: own problem framing, cross-module invariants, anti-overfitting discipline, task slicing, integration, and final synthesis.
- **Delegate concrete legwork to subagents**: dispatch read-only deep dives (`scout`), self-contained code/ML slices (`task`), and code/risk audits (`reviewer`) in parallel once file ownership and interfaces are defined. Keep subagent scopes disjoint and self-contained; run repo-wide checks once after joining.

## Holistic Design & Anti-Overfitting
- **Systemic root cause over symptom patches**: fix accuracy gaps at the representation, physical L2 evidence, global solver, or ML feature/training layer—prefer generalizable physics and calibrated probabilistic scoring over journal-specific regexes or local coordinate thresholds.
- **Strict holdout isolation**: keep `sealed_holdout`, `Blind-100`, and unseen-journal eval splits untouched during diagnosis and tuning. Inspect raw failure cases only on `dev` / synthetic fixtures; evaluate holdout splits only as a final gate after locking changes.
- **Verify every accuracy claim with reproducible gates**: pair any behavioral change with synthetic regression tests (`tests/`) plus `ruff check src tests benchmarks ml` and `pytest -q`, and run `benchmarks/run_visual_benchmark.py` / `benchmarks/bench_diff.py --fail-on-regression` before accepting model or association changes.

## Key References
- `docs/SDK.md` — SDK 0.1.0 external integration contract (PaperForge-sdk). Any externally visible CLI/JSON/JSONL change must update the SDK adapter, protocol docs, and tests.
- `docs/architecture.md` — 5-layer IR (L1–L5), principles A1–A8, and Apache-2.0 `PdfiumBackend` invariants. Read before changing pipeline boundaries or IR schemas.
- `docs/REPAIR_PLAYBOOK.md` — ML vs. deterministic guardrail boundaries and the bug→test→benchmark repair loop. Read before fixing real-paper conversion bugs or adjusting Seam 1–4 thresholds.
- `tests/test_architecture_guards.py` — host isolation, zero-`PyMuPDF`-in-core, secret/path hygiene, and arbiter bundle SHA-256 contracts. Must stay green on every change.
- `docs/VISUAL_BENCHMARK_REPORT.md` & `docs/BENCHMARK_REPORT.md` — active benchmark SSOTs; treat `docs/archive/` as historical-only and never cite it as live behavior.
