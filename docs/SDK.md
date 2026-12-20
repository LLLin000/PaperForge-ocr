# SDK Integration Contract

PaperForge-ocr is an independent tool, but its **official external integration layer is `PaperForge-sdk`**:

- Repository: https://github.com/LLLin000/PaperForge-sdk
- SDK version: `0.1.2` (tag `v0.1.2`); protocol version: `0.1.0`
- Engine runtime version: `0.1.6`
- Protocol docs: https://github.com/LLLin000/PaperForge-sdk/blob/v0.1.2/docs/protocol.md
- JSON Schema: https://github.com/LLLin000/PaperForge-sdk/blob/v0.1.2/protocol/paperforge-protocol-0.1.0.schema.json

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

## Current SDK v0.1.2 / protocol 0.1.0 contract

Tool name: `ocr`. Operations: `ocr.parse`, `ocr.derive`, `ocr.providers`, `ocr.doctor`.

### Provider status contract (v0.1.6)

`paperforge-ocr providers --json` is the single source of truth for all OCR
providers and aliases. Every provider item shares one schema:
`name`, `aliases`, `provider_name`, `provider_version`, `execution_mode`,
`coordinate_space`, `supports_tables`, `supports_formulas`,
`supports_reading_order`, `max_batch_pages`, `state` (`ready`, `auth_required`,
or `dependency_missing`), `ready`, `reason`, `credential_env` (environment
variable names only—never secret values), and `help_url`.

`paperforge-ocr doctor --json` keeps `providers` as the canonical-name list
for compatibility and adds `provider_status` with the same snapshots.
Credentials remain owned by PaperForge-ocr providers; `paperforge-trans` only
passes `--ocr-provider` / `--ocr-config` through and must not duplicate provider
lists, credential lookup, or readiness checks.

### `ocr.parse`

Command used by the SDK:

```text
paperforge-ocr parse <source> --bundle <bundle_dir> --provider <provider> --json --progress
  [--doc-id <id>] [--pdf <pdf_path>]
  [--provider-config <json> | --provider-config-file <path>]
  [--cancel-stdin]
  [--arbiter hybrid|geom_only|off] [--caged-seam1]
  [--pdf-backend pdfium|pymupdf] [--no-materialize] [--no-markdown]
```

- Input: PDF or prepared OCR payload (`ocr_payload.json`, `blocks.raw.jsonl`,
  `raw_document.json`).
- Provider config: pass either inline `--provider-config <json>` or
  `--provider-config-file <path>` (mutually exclusive; both must contain a JSON object).
  Prefer `--provider-config-file` in SDK/host integrations so credentials never appear in argv.
- Cancellation: with `--cancel-stdin`, a daemon thread watches `sys.stdin` lines; sending
  `cancel`, `stop`, or `q` (case-insensitive, whitespace-trimmed) signals cancellation to
  the active provider. On `ProviderCancelled`, `--progress` flushes
  `{"event":"cancelled"}` to stdout (otherwise `cancelled` is printed to stderr) and the
  CLI exits with code `130`.
- SDK defaults: `provider=paddleocr` for `.pdf`, otherwise `preparsed`; if no bundle
  directory is supplied, `<source parent>/<stem>.ocr_bundle` is used.
- Progress: with `--progress`, provider events are flushed immediately as JSONL objects
  such as `{"event":"ocr_progress","provider":"paddleocr","state":"running",...}` on stdout,
  emitted before the final summary.
- Final summary (pretty JSON on stdout) must include:
  `doc_id`, `bundle_dir`, `result_hash`, `raw_hash`, `overall_health`, `figure_status`,
  `table_status`, `degradations`, `consistency_passed`, `consistency_errors`,
  `page_count`, `block_count`, `figure_count`, `table_count`.
- Exit codes: `0` success; `2` derived output completed but consistency failed (the SDK
  maps this to `verification_failed` while still parsing the summary); `130` cancelled
  via `--cancel-stdin` / `ProviderCancelled`; other non-zero codes are failures with
  stderr diagnostics.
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

### `ocr.providers`

Command used by the SDK:

```text
paperforge-ocr providers --json
```

- Emits `{"providers": [...]}` using the provider status contract above.
- Read-only; never calls an external provider or prints secrets.

### `ocr.doctor`

Command used by the SDK:

```text
paperforge-ocr doctor --json
```

- Emits runtime dependencies, model-bundle verification, `providers` names, and
  `provider_status`.
- Exit code `0` means `status: "ok"`; `1` means `status: "degraded"` and still
  emits the JSON report.

## Change checklist

When changing this repo's CLI/JSON contract:

- [ ] Update `docs/SDK.md` and the matching section in `PaperForge-sdk/docs/protocol.md`
      and JSON Schema if the envelope changes.
- [ ] Update `PaperForge-sdk` adapter (`src/adapters/ocr.rs`) and its tests.
- [ ] Run this repo's tests/lint and `PaperForge-sdk` `cargo test` / `cargo clippy --all-targets -- -D warnings`.
- [ ] Confirm `paperforge-ocr --version` still reports the runtime version correctly.
