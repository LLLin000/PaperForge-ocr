# SDK Integration Contract

PaperForge-ocr is an independent tool, but its **official external integration layer is `PaperForge-sdk`**:

- Repository: https://github.com/LLLin000/PaperForge-sdk
- SDK / protocol version: `0.1.0` (tag `v0.1.0`)
- Protocol docs: https://github.com/LLLin000/PaperForge-sdk/blob/v0.1.0/docs/protocol.md
- JSON Schema: https://github.com/LLLin000/PaperForge-sdk/blob/v0.1.0/protocol/paperforge-protocol-0.1.0.schema.json

The SDK does **not** import this Python package. It invokes the stable `paperforge-ocr`
CLI/JSON/JSONL boundary and wraps results in the unified `RunResult` / `Artifact` /
`Event` envelopes.

## Mandatory rules for future development

1. **Expose user-facing capabilities through the CLI contract.** New externally useful
   operations, options, JSON fields, event fields, or output artifacts must be available
   through machine-readable CLI output and then added to the `PaperForge-sdk` OCR adapter
   (`src/adapters/ocr.rs`), protocol docs, and tests in the same change set. Do not make
   external consumers import internal Python modules or parse human-readable stdout.
2. **Preserve the existing contract.** Keep `--version`, command names, machine-readable
   flags, stdout JSON/JSONL shape, exit-code meanings, bundle paths, and summary fields
   stable. Additive fields are preferred; removing/renaming fields or changing meaning
   requires a coordinated SDK/protocol version bump and adapter update.
3. **Keep stdout machine-only in machine modes.** With `--json` / `--progress`, stdout
   contains only protocol JSON/JSONL. Human diagnostics, Python warnings, and tracebacks
   belong on stderr.
4. **Never print secrets.** Provider tokens/config must not appear in summaries, events,
   warnings, bundle metadata, or logs.
5. **Version independently.** `tool_version` reported by the SDK comes from
   `paperforge-ocr --version`. The SDK version and protocol version are independent from
   this package version.
6. **Do not add a second SDK inside this repo.** The developer-facing SDK lives only in
   `PaperForge-sdk`; this repo owns runtime/CLI behavior.

## Current SDK 0.1.0 contract

Tool name: `ocr`. Operations: `ocr.parse`, `ocr.derive`.

### `ocr.parse`

Command used by the SDK:

```text
paperforge-ocr parse <source> --bundle <bundle_dir> --provider <provider> --json --progress
  [--doc-id <id>] [--pdf <pdf_path>] [--provider-config <json>]
  [--arbiter hybrid|geom_only|off] [--caged-seam1]
  [--pdf-backend pdfium|pymupdf] [--no-materialize] [--no-markdown]
```

- Input: PDF or prepared OCR payload (`ocr_payload.json`, `blocks.raw.jsonl`,
  `raw_document.json`).
- SDK defaults: `provider=paddleocr` for `.pdf`, otherwise `preparsed`; if no bundle
  directory is supplied, `<source parent>/<stem>.ocr_bundle` is used.
- Progress: with `--progress`, provider events are JSON objects such as
  `{"event":"ocr_progress","provider":"paddleocr","state":"running",...}` on stdout,
  emitted before the final summary.
- Final summary (pretty JSON on stdout) must include:
  `doc_id`, `bundle_dir`, `result_hash`, `raw_hash`, `overall_health`, `figure_status`,
  `table_status`, `degradations`, `consistency_passed`, `consistency_errors`,
  `page_count`, `block_count`, `figure_count`, `table_count`.
- Exit codes: `0` success; `2` derived output completed but consistency failed (the SDK
  maps this to `verification_failed` while still parsing the summary); other non-zero
  codes are failures with stderr diagnostics.
- Bundle artifacts referenced by the SDK:
  - `document_bundle` → bundle directory (role `document_bundle`)
  - `raw/raw_document.json` → `ocr_raw`
  - `derived/resolved_document.json` → `ocr_ir`
  - `exports/fulltext.md` → `markdown`
  - `bundle.manifest.json` → `ocr_manifest`
- Warnings come from `degradations` (and `consistency_errors` on failure).

### `ocr.derive`

Command used by the SDK:

```text
paperforge-ocr rebuild <bundle_dir> --json [--pdf <pdf_path>] [engine flags...]
```

- Re-derives from existing `raw/` without calling a provider.
- Must emit the same summary object and artifact layout as `ocr.parse` (as present).

## Change checklist

When changing this repo's CLI/JSON contract:

- [ ] Update `docs/SDK.md` and the matching section in `PaperForge-sdk/docs/protocol.md`
      and JSON Schema if the envelope changes.
- [ ] Update `PaperForge-sdk` adapter (`src/adapters/ocr.rs`) and its tests.
- [ ] Run this repo's tests/lint and `PaperForge-sdk` `cargo test` / `cargo clippy --all-targets -- -D warnings`.
- [ ] Confirm `paperforge-ocr --version` still reports the runtime version correctly.
