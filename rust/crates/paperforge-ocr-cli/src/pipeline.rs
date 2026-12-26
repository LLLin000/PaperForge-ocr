//! End-to-end Phase R4 5-layer OCR pipeline orchestration (`parse` & `rebuild`)
//! with SDK-compatible CLI flags, `--progress` JSONL events, graceful `--cancel-stdin`
//! cancellation (exit `130`), PFEC binary L2 cache reuse, and consistency exit code `2`.

use std::collections::{BTreeMap, BTreeSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Instant;

use paperforge_ocr_arbiter::{ArbiterHeads, HeadOutput};
use paperforge_ocr_assoc::{
    apply_object_writebacks, default_geometric_affinity, group_page_assets,
    pair_captions_to_objects, parse_caption_ref, resolve_media_asset_conflicts, AssetProposal,
    CaptionUnit, GroupOptions, ObjectProfile, PairEdgeScore, StructuredBlock,
    DEFAULT_MAX_NODES_ENHANCED, DEFAULT_MERGE_THRESHOLD,
};
use paperforge_ocr_core::{
    default_model_dir, dump_canonical_json, load_model_manifest, sha256_file_hex, write_text_atomic,
};
use paperforge_ocr_evidence::{
    compute_pdf_fingerprint, probe_pdfium_library, read_evidence_cache,
    read_evidence_cache_unchecked, write_evidence_cache, CachedEvidenceBundle, ExtractOptions,
    PdfiumBackend, DEFAULT_MAX_FORM_DEPTH,
};
use paperforge_ocr_export::{
    crop_and_write_asset, expand_figure_crop_bbox, expand_table_crop_bbox, to_pixel_rect,
    write_document_bundle, BundleWriteOptions, CropPadding, PageBitmapCache, PngEncoder,
    RenderOptions,
};
use paperforge_ocr_ir::{
    BBox, BlockRole, CoordinateSpace, DecisionRecord, MacroZone, OwnershipLedgerSnapshot,
    PdfCharSpan, RawDocument, ResolvedBlock, ResolvedDocument, ResolvedFigure, ResolvedTable,
    SpaceBBox, IR_SCHEMA_VERSION,
};
use paperforge_ocr_layout::{decode_macro_zones, xy_cut_plus_order_ids, LayoutBlock};
use paperforge_ocr_providers::{
    canonical_provider_name, default_provider_for, MinerUProvider, NativePdfOptions,
    NativePdfProvider, PaddleOcrProvider, PreParsedProvider, ProviderError,
};
use paperforge_ocr_semantics::{
    apply_chrome_suppression, assign_seed_roles, detect_chrome_and_watermark_keys,
    extract_meta_callout_features, extract_seam1_block_features, post_match_normalize,
    pre_match_normalize, FigureClaimRef, SemanticBlock, SpanMeta, TableClaimRef,
};
use serde::Serialize;
use serde_json::{json, Value};

const PFEC_REL_PATH: &str = "evidence/evidence_cache.pfec";
const RAW_DOC_REL_PATH: &str = "raw/raw_document.json";

/// Exit outcome returned to `main()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PipelineExit {
    Ok,
    ConsistencyFailed,
    Cancelled,
}

impl PipelineExit {
    pub fn code(self) -> i32 {
        match self {
            Self::Ok => 0,
            Self::ConsistencyFailed => 2,
            Self::Cancelled => 130,
        }
    }
}

/// Shared execution flags for `parse` and `rebuild`.
#[derive(Debug, Clone)]
pub struct EngineArgs {
    pub pdf_path: Option<PathBuf>,
    pub pdfium_lib: Option<PathBuf>,
    pub ort_lib: Option<PathBuf>,
    pub model_dir: Option<PathBuf>,
    pub arbiter_mode: String,
    pub caged_seam1: bool,
    pub pdf_backend: String,
    pub max_nodes: usize,
    pub format: String,
    pub materialize_assets: bool,
    pub export_markdown: bool,
    pub as_json: bool,
    pub progress: bool,
    pub cancel_stdin: bool,
}

impl Default for EngineArgs {
    fn default() -> Self {
        Self {
            pdf_path: None,
            pdfium_lib: None,
            ort_lib: None,
            model_dir: None,
            arbiter_mode: "hybrid".to_string(),
            caged_seam1: false,
            pdf_backend: "pdfium".to_string(),
            max_nodes: DEFAULT_MAX_NODES_ENHANCED,
            format: "gfm".to_string(),
            materialize_assets: true,
            export_markdown: true,
            as_json: false,
            progress: false,
            cancel_stdin: false,
        }
    }
}

/// Parsed `parse` command arguments.
#[derive(Debug, Clone)]
pub struct ParseArgs {
    pub source: PathBuf,
    pub bundle_dir: PathBuf,
    pub provider: Option<String>,
    pub provider_config: Option<Value>,
    pub doc_id: Option<String>,
    pub engine: EngineArgs,
}

/// Parsed `rebuild` command arguments.
#[derive(Debug, Clone)]
pub struct RebuildArgs {
    pub bundle_dir: PathBuf,
    pub engine: EngineArgs,
}

#[derive(Debug, Default, Serialize)]
struct StageTimingsUs {
    l1_provider: u128,
    l2_evidence: u128,
    l3_semantics_layout: u128,
    l4_arbiter_assoc: u128,
    l5_crop_export: u128,
    total: u128,
}

#[derive(Debug, Serialize)]
struct PipelineSummary {
    doc_id: String,
    provider: String,
    bundle_dir: String,
    result_hash: String,
    raw_hash: String,
    overall_health: String,
    figure_status: String,
    table_status: String,
    page_count: usize,
    block_count: usize,
    figure_count: usize,
    table_count: usize,
    consistency_passed: bool,
    consistency_errors: Vec<String>,
    degradations: Vec<String>,
    cache_hit: bool,
    arbiter_mode: String,
    stage_us: StageTimingsUs,
}

fn spawn_cancel_watcher(enabled: bool) -> Arc<AtomicBool> {
    let flag = Arc::new(AtomicBool::new(false));
    if !enabled {
        return flag;
    }
    let f = Arc::clone(&flag);
    let _ = thread::Builder::new()
        .name("paperforge-ocr-rs-cancel".to_string())
        .spawn(move || {
            let stdin = io::stdin();
            let mut handle = stdin.lock();
            let mut line = String::new();
            loop {
                line.clear();
                match handle.read_line(&mut line) {
                    Ok(0) => break,
                    Ok(_) => {
                        let cmd = line.trim().to_ascii_lowercase();
                        if matches!(cmd.as_str(), "cancel" | "stop" | "q") {
                            f.store(true, Ordering::SeqCst);
                            break;
                        }
                    }
                    Err(_) => break,
                }
            }
        });
    flag
}

fn emit_progress(enabled: bool, event: &str, payload: Value) {
    if !enabled {
        return;
    }
    let mut obj = match payload {
        Value::Object(m) => m,
        _ => serde_json::Map::new(),
    };
    obj.insert("event".to_string(), Value::String(event.to_string()));
    if let Ok(line) = serde_json::to_string(&Value::Object(obj)) {
        let mut out = io::stdout().lock();
        let _ = writeln!(out, "{line}");
        let _ = out.flush();
    }
}

fn check_cancelled(flag: &AtomicBool, progress: bool) -> bool {
    if flag.load(Ordering::SeqCst) {
        if progress {
            emit_progress(true, "cancelled", json!({}));
        } else {
            eprintln!("cancelled");
        }
        true
    } else {
        false
    }
}

fn parse_engine_flag(
    args: &[String],
    idx: &mut usize,
    engine: &mut EngineArgs,
) -> Result<bool, String> {
    match args[*idx].as_str() {
        "--pdf" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--pdf requires a path".to_string())?;
            engine.pdf_path = Some(PathBuf::from(val));
            *idx += 2;
            Ok(true)
        }
        "--pdfium-lib" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--pdfium-lib requires a path".to_string())?;
            engine.pdfium_lib = Some(PathBuf::from(val));
            *idx += 2;
            Ok(true)
        }
        "--ort-lib" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--ort-lib requires a path".to_string())?;
            engine.ort_lib = Some(PathBuf::from(val));
            *idx += 2;
            Ok(true)
        }
        "--model-dir" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--model-dir requires a path".to_string())?;
            engine.model_dir = Some(PathBuf::from(val));
            *idx += 2;
            Ok(true)
        }
        "--arbiter" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--arbiter requires hybrid|off".to_string())?;
            match val.as_str() {
                "hybrid" | "model" => engine.arbiter_mode = "hybrid".to_string(),
                "off" => engine.arbiter_mode = "off".to_string(),
                "geom_only" => {
                    eprintln!(
                        "warning: --arbiter geom_only is retired; running with embedded ML arbiter (hybrid)"
                    );
                    engine.arbiter_mode = "hybrid".to_string();
                }
                other => {
                    return Err(format!(
                        "Invalid --arbiter `{other}`; expected hybrid (or model) or off"
                    ));
                }
            }
            *idx += 2;
            Ok(true)
        }
        "--caged-seam1" => {
            engine.caged_seam1 = true;
            *idx += 1;
            Ok(true)
        }
        "--pdf-backend" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--pdf-backend requires pdfium|pymupdf".to_string())?;
            match val.as_str() {
                "pdfium" | "pymupdf" => engine.pdf_backend = val.clone(),
                other => {
                    return Err(format!(
                        "Invalid --pdf-backend `{other}`; expected pdfium or pymupdf"
                    ));
                }
            }
            *idx += 2;
            Ok(true)
        }
        "--max-nodes" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--max-nodes requires an integer".to_string())?;
            engine.max_nodes = val
                .parse::<usize>()
                .map_err(|e| format!("Invalid --max-nodes `{val}`: {e}"))?
                .max(1);
            *idx += 2;
            Ok(true)
        }
        "--format" => {
            let val = args
                .get(*idx + 1)
                .ok_or_else(|| "--format requires gfm|obsidian".to_string())?;
            match val.as_str() {
                "gfm" | "obsidian" => engine.format = val.clone(),
                other => {
                    return Err(format!(
                        "Invalid --format `{other}`; expected gfm or obsidian"
                    ));
                }
            }
            *idx += 2;
            Ok(true)
        }
        "--no-materialize" => {
            engine.materialize_assets = false;
            *idx += 1;
            Ok(true)
        }
        "--no-markdown" => {
            engine.export_markdown = false;
            *idx += 1;
            Ok(true)
        }
        "--json" => {
            engine.as_json = true;
            *idx += 1;
            Ok(true)
        }
        "--progress" => {
            engine.progress = true;
            *idx += 1;
            Ok(true)
        }
        "--cancel-stdin" => {
            engine.cancel_stdin = true;
            *idx += 1;
            Ok(true)
        }
        _ => Ok(false),
    }
}

pub fn parse_parse_args(args: &[String]) -> Result<ParseArgs, String> {
    if args.is_empty() {
        return Err("parse requires <source> --bundle <dir>".to_string());
    }
    let source = PathBuf::from(&args[0]);
    let mut bundle_dir: Option<PathBuf> = None;
    let mut provider: Option<String> = None;
    let mut provider_config: Option<Value> = None;
    let mut doc_id: Option<String> = None;
    let mut engine = EngineArgs::default();

    let mut i = 1;
    while i < args.len() {
        if parse_engine_flag(args, &mut i, &mut engine)? {
            continue;
        }
        match args[i].as_str() {
            "--bundle" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--bundle requires a directory path".to_string())?;
                bundle_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--provider" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--provider requires a name".to_string())?;
                provider = Some(val.clone());
                i += 2;
            }
            "--provider-config" => {
                let raw = args
                    .get(i + 1)
                    .ok_or_else(|| "--provider-config requires a JSON string".to_string())?;
                let parsed: Value = serde_json::from_str(raw)
                    .map_err(|e| format!("Invalid --provider-config JSON: {e}"))?;
                provider_config = Some(parsed);
                i += 2;
            }
            "--provider-config-file" => {
                let cfg_path = args
                    .get(i + 1)
                    .ok_or_else(|| "--provider-config-file requires a path".to_string())?;
                let raw = std::fs::read_to_string(cfg_path).map_err(|e| {
                    format!("Failed reading --provider-config-file `{cfg_path}`: {e}")
                })?;
                let parsed: Value = serde_json::from_str(&raw).map_err(|e| {
                    format!("Invalid JSON in --provider-config-file `{cfg_path}`: {e}")
                })?;
                provider_config = Some(parsed);
                i += 2;
            }
            "--doc-id" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--doc-id requires a string".to_string())?;
                doc_id = Some(val.clone());
                i += 2;
            }
            other => return Err(format!("Unknown flag for parse: {other}")),
        }
    }

    let bundle_dir = bundle_dir.ok_or_else(|| "parse requires --bundle <dir>".to_string())?;
    Ok(ParseArgs {
        source,
        bundle_dir,
        provider,
        provider_config,
        doc_id,
        engine,
    })
}

pub fn parse_rebuild_args(args: &[String]) -> Result<RebuildArgs, String> {
    if args.is_empty() {
        return Err("rebuild requires <bundle_dir>".to_string());
    }
    let bundle_dir = PathBuf::from(&args[0]);
    let mut engine = EngineArgs::default();

    let mut i = 1;
    while i < args.len() {
        if parse_engine_flag(args, &mut i, &mut engine)? {
            continue;
        }
        return Err(format!("Unknown flag for rebuild: {}", args[i]));
    }

    Ok(RebuildArgs { bundle_dir, engine })
}

pub fn cmd_parse(args: &ParseArgs) -> Result<PipelineExit, String> {
    let cancel = spawn_cancel_watcher(args.engine.cancel_stdin);
    let progress = args.engine.progress;
    let t_total = Instant::now();
    let mut stage_us = StageTimingsUs::default();

    if check_cancelled(&cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    if !args.source.is_file() {
        return Err(format!("source file not found: {}", args.source.display()));
    }

    let requested_provider = args
        .provider
        .as_deref()
        .unwrap_or_else(|| default_provider_for(&args.source));
    let provider = canonical_provider_name(requested_provider).map_err(|e| e.to_string())?;

    let is_pdf_source = args
        .source
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("pdf"));
    let resolved_pdf = args
        .engine
        .pdf_path
        .clone()
        .or_else(|| is_pdf_source.then(|| args.source.clone()));

    let doc_id_owned = args
        .doc_id
        .clone()
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| infer_doc_id(&args.source));

    emit_progress(
        progress,
        "stage",
        json!({"stage": "L1_provider", "status": "started", "provider": provider}),
    );
    let t_l1 = Instant::now();
    let mut cached_evidence: Option<CachedEvidenceBundle> = None;
    let raw_doc = match provider {
        "preparsed" => PreParsedProvider::new()
            .parse_file(&args.source, args.doc_id.as_deref())
            .map_err(|e: ProviderError| e.to_string())?,
        "native_pdf" => {
            let pdf_for_extract = resolved_pdf.as_deref().unwrap_or(&args.source);
            let (doc, ev) = NativePdfProvider::new()
                .parse_pdf(
                    pdf_for_extract,
                    &doc_id_owned,
                    &NativePdfOptions {
                        pdfium_lib: args.engine.pdfium_lib.clone(),
                        max_form_depth: DEFAULT_MAX_FORM_DEPTH,
                        collect_vectors: true,
                        collect_images: true,
                    },
                )
                .map_err(|e| e.to_string())?;
            cached_evidence = Some(ev);
            doc
        }
        "mineru" => {
            let prov = MinerUProvider::from_env_with_json(args.provider_config.as_ref())
                .map_err(|e| e.to_string())?;
            match prov.parse_file(&args.source, args.doc_id.as_deref(), Some(&cancel)) {
                Ok(doc) => doc,
                Err(ProviderError::Cancelled) => {
                    emit_progress(progress, "cancelled", json!({}));
                    return Ok(PipelineExit::Cancelled);
                }
                Err(other) => return Err(other.to_string()),
            }
        }
        "paddleocr" => {
            let prov = PaddleOcrProvider::from_env_with_json(args.provider_config.as_ref())
                .map_err(|e| e.to_string())?;
            match prov.parse_file(&args.source, args.doc_id.as_deref(), Some(&cancel)) {
                Ok(doc) => doc,
                Err(ProviderError::Cancelled) => {
                    emit_progress(progress, "cancelled", json!({}));
                    return Ok(PipelineExit::Cancelled);
                }
                Err(other) => return Err(other.to_string()),
            }
        }
        other => return Err(format!("Unsupported provider: {other}")),
    };
    let mut raw_doc = raw_doc;
    if let Some(ref forced_id) = args.doc_id {
        if !forced_id.trim().is_empty() {
            raw_doc.doc_id = forced_id.clone();
        }
    }

    // Persist immutable raw/raw_document.json atomically.
    let raw_path = args.bundle_dir.join(RAW_DOC_REL_PATH);
    let raw_json = dump_canonical_json(&raw_doc).map_err(|e| e.to_string())?;
    write_text_atomic(&raw_path, &raw_json).map_err(|e| e.to_string())?;
    stage_us.l1_provider = t_l1.elapsed().as_micros();
    emit_progress(
        progress,
        "stage",
        json!({"stage": "L1_provider", "status": "done", "elapsed_us": stage_us.l1_provider, "pages": raw_doc.pages.len()}),
    );

    if check_cancelled(&cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    // Persist PFEC binary cache immediately if native_pdf already extracted L2 evidence.
    let mut cache_hit = false;
    let pfec_path = args.bundle_dir.join(PFEC_REL_PATH);
    let t_l2 = Instant::now();
    if let Some(ref ev) = cached_evidence {
        if let Some(ref pdf_p) = resolved_pdf {
            if let Ok(fp) = compute_pdf_fingerprint(pdf_p) {
                let _ = write_evidence_cache(&pfec_path, &fp, ev);
            }
        }
    } else if let Some(ref pdf_p) = resolved_pdf {
        let (ev, hit) = load_or_extract_evidence(
            &raw_doc.doc_id,
            pdf_p,
            &pfec_path,
            args.engine.pdfium_lib.as_deref(),
        )?;
        cached_evidence = ev;
        cache_hit = hit;
    }
    stage_us.l2_evidence = t_l2.elapsed().as_micros();
    emit_progress(
        progress,
        "stage",
        json!({"stage": "L2_evidence", "status": "done", "cache_hit": cache_hit, "elapsed_us": stage_us.l2_evidence}),
    );

    run_layers_3_to_5(
        &raw_doc,
        cached_evidence.as_ref(),
        cache_hit,
        resolved_pdf.as_deref(),
        &args.bundle_dir,
        &args.engine,
        &cancel,
        t_total,
        stage_us,
    )
}

pub fn cmd_rebuild(args: &RebuildArgs) -> Result<PipelineExit, String> {
    let cancel = spawn_cancel_watcher(args.engine.cancel_stdin);
    let progress = args.engine.progress;
    let t_total = Instant::now();
    let mut stage_us = StageTimingsUs::default();

    if check_cancelled(&cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    let raw_path = args.bundle_dir.join(RAW_DOC_REL_PATH);
    if !raw_path.is_file() {
        return Err(format!(
            "Bundle missing immutable raw observation: {}",
            raw_path.display()
        ));
    }

    emit_progress(
        progress,
        "stage",
        json!({"stage": "L1_provider", "status": "started", "mode": "rebuild"}),
    );
    let t_l1 = Instant::now();
    let raw_doc = PreParsedProvider::new()
        .parse_file(&raw_path, None)
        .map_err(|e| e.to_string())?;
    stage_us.l1_provider = t_l1.elapsed().as_micros();
    emit_progress(
        progress,
        "stage",
        json!({"stage": "L1_provider", "status": "done", "elapsed_us": stage_us.l1_provider}),
    );

    if check_cancelled(&cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    // L2: prefer PFEC binary cache hit (<1 ms!).
    let pfec_path = args.bundle_dir.join(PFEC_REL_PATH);
    let t_l2 = Instant::now();
    let (cached_evidence, cache_hit) = if let Some(ref pdf_p) = args.engine.pdf_path {
        load_or_extract_evidence(
            &raw_doc.doc_id,
            pdf_p,
            &pfec_path,
            args.engine.pdfium_lib.as_deref(),
        )?
    } else if pfec_path.is_file() {
        match read_evidence_cache_unchecked(&pfec_path) {
            Ok((_hdr, ev)) => (Some(ev), true),
            Err(_) => (None, false),
        }
    } else {
        (None, false)
    };
    stage_us.l2_evidence = t_l2.elapsed().as_micros();
    emit_progress(
        progress,
        "stage",
        json!({"stage": "L2_evidence", "status": "done", "cache_hit": cache_hit, "elapsed_us": stage_us.l2_evidence}),
    );

    run_layers_3_to_5(
        &raw_doc,
        cached_evidence.as_ref(),
        cache_hit,
        args.engine.pdf_path.as_deref(),
        &args.bundle_dir,
        &args.engine,
        &cancel,
        t_total,
        stage_us,
    )
}

fn load_or_extract_evidence(
    doc_id: &str,
    pdf_path: &Path,
    pfec_path: &Path,
    pdfium_lib: Option<&Path>,
) -> Result<(Option<CachedEvidenceBundle>, bool), String> {
    if pfec_path.is_file() {
        if let Ok((_hdr, ev)) = read_evidence_cache(pfec_path, pdf_path) {
            return Ok((Some(ev), true));
        }
    }
    if probe_pdfium_library(pdfium_lib).is_none() {
        return Ok((None, false));
    }
    let backend = match pdfium_lib {
        Some(p) => PdfiumBackend::with_library_path(p),
        None => PdfiumBackend::new(),
    };
    let handle = backend.open(pdf_path).map_err(|e| e.to_string())?;
    let (evidence, page_spans, page_images) = handle
        .extract_document(doc_id.to_string(), ExtractOptions::default())
        .map_err(|e| e.to_string())?;
    let bundle = CachedEvidenceBundle {
        evidence,
        page_spans,
        page_images,
    };
    if let Ok(fp) = compute_pdf_fingerprint(pdf_path) {
        let _ = write_evidence_cache(pfec_path, &fp, &bundle);
    }
    Ok((Some(bundle), false))
}

fn infer_doc_id(source: &Path) -> String {
    let stem = source
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("document");
    if matches!(stem, "ocr_payload" | "blocks.raw" | "raw_document") {
        source
            .parent()
            .and_then(|p| {
                if p.file_name().and_then(|n| n.to_str()) == Some("raw") {
                    p.parent()
                } else {
                    Some(p)
                }
            })
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or(stem)
            .to_string()
    } else {
        stem.to_string()
    }
}

fn resolve_arbiter_model_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(dir) = explicit {
        if dir.join("ocr_arbiter_heads.npz").is_file() {
            return Some(dir.to_path_buf());
        }
        return None;
    }
    let home = std::env::var_os("USERPROFILE")
        .or_else(|| std::env::var_os("HOME"))
        .map(PathBuf::from);
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));

    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = std::env::var_os("PAPERFORGE_OCR_MODEL_MANIFEST").map(PathBuf::from) {
        candidates.push(p);
    }
    if let Some(ref h) = home {
        candidates.push(h.join(".paperforge/models/ocr-arbiter/manifest.json"));
        candidates.push(h.join(".paperforge/models/manifest.json"));
    }
    if let Some(ref ed) = exe_dir {
        if ed.join("ocr_arbiter_heads.npz").is_file() {
            return Some(ed.clone());
        }
        candidates.push(ed.join("manifest.json"));
        candidates.push(ed.join("models/arbiter/manifest.json"));
        candidates.push(ed.join("models/manifest.json"));
    }
    candidates.push(PathBuf::from("models/arbiter/manifest.json"));
    candidates.push(PathBuf::from("../models/arbiter/manifest.json"));

    for cand in candidates {
        if cand.is_file() {
            if let Ok(mm) = load_model_manifest(&cand) {
                if let Some(dir) = default_model_dir(&mm.bundle_version)
                    .filter(|p| p.join("ocr_arbiter_heads.npz").is_file())
                {
                    return Some(dir);
                }
            }
            if let Some(parent) = cand.parent() {
                if parent.join("ocr_arbiter_heads.npz").is_file() {
                    return Some(parent.to_path_buf());
                }
            }
        }
    }
    None
}

fn load_arbiter_heads(explicit: Option<&Path>) -> Result<ArbiterHeads, String> {
    if let Some(dir) = explicit {
        let npz_path = dir.join("ocr_arbiter_heads.npz");
        return ArbiterHeads::load_npz(&npz_path).map_err(|e| {
            format!(
                "failed to load arbiter heads from {}: {e}",
                npz_path.display()
            )
        });
    }
    if let Some(model_dir) = resolve_arbiter_model_dir(None) {
        let npz_path = model_dir.join("ocr_arbiter_heads.npz");
        if let Ok(heads) = ArbiterHeads::load_npz(&npz_path) {
            return Ok(heads);
        }
    }
    ArbiterHeads::load_embedded().map_err(|e| format!("failed to load embedded arbiter heads: {e}"))
}

#[allow(clippy::too_many_arguments)]
fn run_layers_3_to_5(
    raw_doc: &RawDocument,
    evidence: Option<&CachedEvidenceBundle>,
    cache_hit: bool,
    pdf_path: Option<&Path>,
    bundle_dir: &Path,
    engine: &EngineArgs,
    cancel: &AtomicBool,
    t_total: Instant,
    mut stage_us: StageTimingsUs,
) -> Result<PipelineExit, String> {
    let progress = engine.progress;
    let mut degradations: Vec<String> = Vec::new();
    if engine.pdf_backend == "pymupdf" {
        degradations.push("pdf_backend_pymupdf_mapped_to_pdfium".to_string());
    }
    if pdf_path.is_some() && evidence.is_none() {
        degradations.push("pdfium_unavailable_no_l2_evidence".to_string());
    }

    if check_cancelled(cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    // ── L3: Semantics (seed roles, chrome suppression, pre_match_normalize) + Layout (XY-Cut++, Viterbi)
    let t_l3 = Instant::now();
    let page_dims: BTreeMap<i32, (f64, f64)> = raw_doc
        .pages
        .iter()
        .map(|p| (p.page, (p.width.max(1.0), p.height.max(1.0))))
        .collect();
    let ev_by_page: BTreeMap<i32, (usize, f64, f64, Vec<BBox>)> = evidence
        .map(|ev| {
            ev.evidence
                .pages
                .iter()
                .enumerate()
                .map(|(idx, pe)| {
                    let v_rules = pe
                        .vector_layout
                        .as_ref()
                        .map(|vl| vl.v_rules.iter().map(|r| r.bbox.as_bbox()).collect())
                        .unwrap_or_default();
                    (
                        pe.page,
                        (
                            idx,
                            pe.page_width_pt.max(1.0),
                            pe.page_height_pt.max(1.0),
                            v_rules,
                        ),
                    )
                })
                .collect()
        })
        .unwrap_or_default();

    let mut semantic_blocks: Vec<SemanticBlock> = Vec::new();
    for page in &raw_doc.pages {
        let mut page_sem: Vec<SemanticBlock> = Vec::with_capacity(page.blocks.len());
        let spans = evidence
            .and_then(|ev| ev_by_page.get(&page.page).map(|(idx, _, _, _)| (*idx, ev)))
            .and_then(|(idx, ev)| ev.page_spans.get(idx))
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let (pw_pt, ph_pt) = ev_by_page
            .get(&page.page)
            .map(|(_, w, h, _)| (*w, *h))
            .unwrap_or((page.width.max(1.0), page.height.max(1.0)));

        for rb in &page.blocks {
            let norm = rb
                .bbox
                .ensure_normalized(page.width.max(1.0), page.height.max(1.0), true)
                .map(|s| s.as_bbox())
                .unwrap_or(BBox::ZERO);
            let mut sb = SemanticBlock {
                block_id: rb.block_id.clone(),
                page: rb.page,
                bbox: Some(norm.to_array()),
                page_width: 1.0,
                page_height: 1.0,
                raw_label: rb.raw_label.clone(),
                text: rb.text.clone(),
                ..Default::default()
            };
            if !spans.is_empty() && !norm.is_empty() {
                sb.span_metadata = collect_block_spans(norm, spans, pw_pt, ph_pt);
            }
            page_sem.push(sb);
        }

        // Order blocks per page with deterministic XY-Cut++ using PDFium vertical rules.
        let layout_views: Vec<LayoutBlock> = page_sem.iter().map(|b| b.to_layout_block()).collect();
        let v_rules = ev_by_page
            .get(&page.page)
            .map(|(_, _, _, vr)| vr.as_slice())
            .unwrap_or(&[]);
        let ordered_ids = xy_cut_plus_order_ids(&layout_views, 1.0, 1.0, v_rules);
        let order_rank: BTreeMap<String, usize> = ordered_ids
            .into_iter()
            .enumerate()
            .map(|(idx, id)| (id, idx))
            .collect();
        page_sem.sort_by_key(|b| {
            (
                order_rank.get(&b.block_id).copied().unwrap_or(usize::MAX),
                b.block_id.clone(),
            )
        });
        semantic_blocks.extend(page_sem);
    }

    let mut seeded = assign_seed_roles(&semantic_blocks);
    let chrome_keys = detect_chrome_and_watermark_keys(&seeded);
    apply_chrome_suppression(&mut seeded, &chrome_keys);
    let (pre_blocks, doc_structure) = pre_match_normalize(&seeded, None);

    // Viterbi macro-zone decoding for document flow.
    let layout_all: Vec<LayoutBlock> = pre_blocks.iter().map(|b| b.to_layout_block()).collect();
    let chrome_set: BTreeSet<(i32, String)> = chrome_keys
        .repeating_chrome_keys
        .iter()
        .chain(chrome_keys.watermark_keys.iter())
        .cloned()
        .collect();
    let macro_zones_vec = decode_macro_zones(
        &layout_all,
        &chrome_set,
        doc_structure.blueprint.ref_start_page,
        None,
    );
    let mut pre_blocks = pre_blocks;
    for (blk, z) in pre_blocks.iter_mut().zip(macro_zones_vec.iter()) {
        if blk.zone.is_empty() {
            blk.zone = (*z).to_string();
        }
    }
    stage_us.l3_semantics_layout = t_l3.elapsed().as_micros();
    emit_progress(
        progress,
        "stage",
        json!({"stage": "L3_semantics_layout", "status": "done", "elapsed_us": stage_us.l3_semantics_layout, "blocks": pre_blocks.len()}),
    );

    if check_cancelled(cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    // ── L4: Embedded/Disk Arbiter ML scoring + Grouping + Captions + Conflict Resolution + Writeback + post_match_normalize
    let t_l4 = Instant::now();
    let mut decisions: Vec<DecisionRecord> = Vec::new();
    let effective_arbiter_mode = engine.arbiter_mode.clone();

    if engine.arbiter_mode != "off" && !pre_blocks.is_empty() {
        let heads = load_arbiter_heads(engine.model_dir.as_deref())?;
        let struct_feats = extract_seam1_block_features(&pre_blocks, None, None);
        let seam1_rows: Vec<Vec<f32>> = if let Some(tfidf) = heads.tfidf_svd.get("seam1_role") {
            pre_blocks
                .iter()
                .zip(struct_feats.iter())
                .map(|(blk, sf)| {
                    let mut row = Vec::with_capacity(sf.len() + tfidf.n_comp);
                    row.extend_from_slice(sf);
                    row.extend_from_slice(&tfidf.transform_one(&blk.text));
                    row
                })
                .collect()
        } else {
            struct_feats.into_iter().map(|r| r.to_vec()).collect()
        };
        let _mc_feats = extract_meta_callout_features(&pre_blocks, None, None);
        let probs = match heads.predict_head("seam1_role", &seam1_rows) {
            Ok(HeadOutput::Multiclass { probs }) => probs,
            Ok(other) => {
                return Err(format!(
                    "unexpected output kind from seam1_role head: {other:?}"
                ));
            }
            Err(e) => {
                return Err(format!("seam1_role arbiter inference failed: {e}"));
            }
        };
        for (blk, row_p) in pre_blocks.iter_mut().zip(probs.iter()) {
            if let Some((best_idx, &best_p)) =
                row_p.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1))
            {
                if best_p > blk.role_confidence as f32 {
                    blk.role_confidence = best_p as f64;
                }
                if best_p >= 0.90 && blk.role_source.is_empty() {
                    blk.role_source = format!("arbiter_seam1_c{best_idx}");
                }
            }
        }
    }

    // Group visual/table assets per page & build caption units.
    let mut blocks_by_page: BTreeMap<i32, Vec<&SemanticBlock>> = BTreeMap::new();
    for blk in &pre_blocks {
        blocks_by_page.entry(blk.page).or_default().push(blk);
    }

    let mut all_clusters = Vec::new();
    let mut all_captions = Vec::new();
    for (&page_num, pblocks) in &blocks_by_page {
        let mut assets = Vec::new();
        let mut profiles: BTreeMap<String, ObjectProfile> = BTreeMap::new();

        for blk in pblocks {
            let role_cand = blk.role_candidate.as_deref().unwrap_or(&blk.role);
            let raw_l = blk.raw_label.to_ascii_lowercase();
            let bb = match blk.bbox {
                Some(arr) => BBox::from_xyxy(arr[0], arr[1], arr[2], arr[3]),
                None => continue,
            };
            if bb.is_empty() {
                continue;
            }

            let is_table_asset = matches!(role_cand, "table_asset" | "table_html")
                || matches!(raw_l.as_str(), "table" | "table_body");
            let is_fig_asset = matches!(role_cand, "media_asset" | "figure_asset")
                || matches!(raw_l.as_str(), "image" | "figure" | "chart");
            if is_table_asset || is_fig_asset {
                let kind = if is_table_asset { "table" } else { "figure" };
                assets.push(AssetProposal {
                    proposal_id: blk.block_id.clone(),
                    page: page_num,
                    bbox: bb,
                    source_block_ids: vec![blk.block_id.clone()],
                    has_table_html: role_cand == "table_html"
                        || blk.text.to_ascii_lowercase().contains("<table"),
                    float_region_ids: Vec::new(),
                    features: BTreeMap::new(),
                });
                profiles.insert(
                    blk.block_id.clone(),
                    ObjectProfile {
                        semantic_kind: kind.to_string(),
                        representation: if is_table_asset { "table" } else { "raster" }.to_string(),
                        composition: "single".to_string(),
                        role: "scientific".to_string(),
                        kind_probs: BTreeMap::new(),
                        role_probs: BTreeMap::new(),
                    },
                );
            }

            let is_cap_candidate = matches!(
                role_cand,
                "figure_caption"
                    | "figure_caption_candidate"
                    | "table_caption"
                    | "table_caption_candidate"
            ) || matches!(raw_l.as_str(), "figure_title" | "table_title");
            if is_cap_candidate || parse_caption_ref(&blk.text).is_some() {
                if let Some(cref) = parse_caption_ref(&blk.text) {
                    all_captions.push(CaptionUnit {
                        caption_id: blk.block_id.clone(),
                        page: page_num,
                        bbox: bb,
                        source_block_ids: vec![blk.block_id.clone()],
                        text: blk.text.clone(),
                        caption_ref: Some(cref),
                        slot_hint: "primary_caption".to_string(),
                        is_formal: true,
                        style_consistency: 1.0,
                    });
                }
            }
        }

        if !assets.is_empty() {
            let mut edges = Vec::new();
            for a_i in 0..assets.len() {
                for b_i in (a_i + 1)..assets.len() {
                    let k_a = profiles
                        .get(&assets[a_i].proposal_id)
                        .map(|p| p.semantic_kind.as_str())
                        .unwrap_or("unknown");
                    let k_b = profiles
                        .get(&assets[b_i].proposal_id)
                        .map(|p| p.semantic_kind.as_str())
                        .unwrap_or("unknown");
                    if k_a == "table" || k_b == "table" {
                        continue;
                    }
                    let prob = default_geometric_affinity(assets[a_i].bbox, assets[b_i].bbox);
                    edges.push(PairEdgeScore {
                        src_id: assets[a_i].proposal_id.clone(),
                        dst_id: assets[b_i].proposal_id.clone(),
                        probability: prob,
                        hard_barrier: None,
                    });
                }
            }
            let clusters = group_page_assets(
                page_num,
                &assets,
                &profiles,
                &edges,
                &all_captions,
                GroupOptions {
                    max_nodes: engine.max_nodes,
                    merge_threshold: DEFAULT_MERGE_THRESHOLD,
                    geo_boost_weight: 0.0,
                },
            );
            all_clusters.extend(clusters);
        }
    }

    let paired = pair_captions_to_objects(&all_captions, &all_clusters);
    let mut fig_inv = paired.figure_inventory;
    let mut tbl_inv = paired.table_inventory;

    let mut wb_blocks: Vec<StructuredBlock> = pre_blocks
        .iter()
        .map(|b| StructuredBlock {
            block_id: b.block_id.clone(),
            page: b.page,
            bbox: b.bbox.map(|a| a.to_vec()).unwrap_or_default(),
            role: b.role.clone(),
            seed_role: Some(b.seed_role.clone()),
            role_candidate: b.role_candidate.clone(),
            raw_label: b.raw_label.clone(),
            text: b.text.clone(),
            page_width: 1.0,
            page_height: 1.0,
            render_default: Some(b.render_default),
            index_default: Some(b.index_default),
            in_visual_container: b.in_visual_container,
            object_owner_id: b.object_owner_id.clone(),
            object_consumed: Some(b.object_consumed),
            ..Default::default()
        })
        .collect();

    let conflict_resolutions =
        resolve_media_asset_conflicts(&mut fig_inv, &mut tbl_inv, &mut wb_blocks);
    let wb_report = apply_object_writebacks(&mut wb_blocks, &mut fig_inv, &mut tbl_inv);

    for cr in &conflict_resolutions {
        decisions.push(DecisionRecord {
            block_id: cr.block_id.clone(),
            page: cr.page,
            bbox: SpaceBBox::from_bbox(BBox::ZERO, CoordinateSpace::PageNormalized),
            stage: "conflict_resolution".to_string(),
            old_role: None,
            new_role: Some(cr.winner.clone()),
            reason: cr.reason.clone(),
            confidence: Some(cr.figure_evidence.max(cr.table_evidence)),
            evidence: Vec::new(),
        });
    }

    // Apply writeback ownership claims back onto SemanticBlocks before post_match_normalize.
    let wb_by_key: BTreeMap<(i32, String), &StructuredBlock> = wb_blocks
        .iter()
        .map(|b| ((b.page, b.block_id.clone()), b))
        .collect();
    for blk in &mut pre_blocks {
        if let Some(wb) = wb_by_key.get(&(blk.page, blk.block_id.clone())) {
            blk.object_owner_id = wb.object_owner_id.clone();
            blk.object_consumed = wb.object_consumed.unwrap_or(false);
        }
    }

    let fig_claims: Vec<FigureClaimRef> = fig_inv
        .matched_figures
        .iter()
        .map(|f| FigureClaimRef {
            page: f.page.unwrap_or(1),
            legend_page: f.legend_page,
            legend_block_id: (!f.legend_block_id.is_empty()).then(|| f.legend_block_id.clone()),
            asset_pages: f.asset_pages.clone(),
            asset_block_ids: f.asset_block_ids.clone(),
            matched_assets: f
                .matched_assets
                .iter()
                .map(|m| (m.page.unwrap_or(f.page.unwrap_or(1)), m.block_id.clone()))
                .collect(),
        })
        .collect();
    let tbl_claims: Vec<TableClaimRef> = tbl_inv
        .tables
        .iter()
        .map(|t| TableClaimRef {
            page: t.page.unwrap_or(1),
            caption_block_id: (!t.caption_block_id.is_empty()).then(|| t.caption_block_id.clone()),
            has_asset: t.has_asset || !t.asset_block_id.is_empty(),
            asset_page: t.asset_page,
            asset_block_id: (!t.asset_block_id.is_empty()).then(|| t.asset_block_id.clone()),
        })
        .collect();

    let (post_blocks, _ds_final) =
        post_match_normalize(&pre_blocks, &fig_claims, &tbl_claims, Some(doc_structure));
    stage_us.l4_arbiter_assoc = t_l4.elapsed().as_micros();
    emit_progress(
        progress,
        "stage",
        json!({
            "stage": "L4_assoc",
            "status": "done",
            "elapsed_us": stage_us.l4_arbiter_assoc,
            "figures": fig_inv.matched_figures.len(),
            "tables": tbl_inv.tables.len(),
            "writebacks": wb_report.applied_count,
        }),
    );

    if check_cancelled(cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    // ── L5: Build frozen ResolvedDocument + crop expansion/materialization + bundle write
    let t_l5 = Instant::now();
    let valid_fig_ids: BTreeSet<String> = fig_inv
        .matched_figures
        .iter()
        .map(|f| f.figure_id.clone())
        .collect();
    let valid_tbl_ids: BTreeSet<String> =
        tbl_inv.tables.iter().map(|t| t.table_id.clone()).collect();

    let mut resolved_blocks: Vec<ResolvedBlock> = Vec::with_capacity(post_blocks.len());
    let mut ledger = OwnershipLedgerSnapshot::default();
    let mut page_order_counter: BTreeMap<i32, i32> = BTreeMap::new();
    let mut fig_inner_map: BTreeMap<String, Vec<String>> = BTreeMap::new();

    for blk in &post_blocks {
        let wb = wb_by_key.get(&(blk.page, blk.block_id.clone()));
        let raw_owner_id = wb
            .and_then(|w| w.object_owner_id.clone())
            .or_else(|| blk.object_owner_id.clone());
        let owner_family = wb.and_then(|w| w.object_owner_family.clone());
        let assoc_reason = wb.and_then(|w| w.object_association_reason.clone());

        // Prevent orphan owner refs: only retain owner_id referencing a committed figure/table.
        let (owner_id, resolved_family) = match raw_owner_id {
            Some(oid) if valid_fig_ids.contains(&oid) => (Some(oid), Some("figure".to_string())),
            Some(oid) if valid_tbl_ids.contains(&oid) => (Some(oid), Some("table".to_string())),
            _ => (None, None),
        };
        let _ = owner_family;

        let mut role = map_block_role(&blk.role);
        let mut consumed = wb
            .and_then(|w| w.object_consumed)
            .unwrap_or(blk.object_consumed);

        // Enforce consistency invariant: FigureInnerText MUST be owned by a committed figure.
        if role == BlockRole::FigureInnerText {
            if let Some(ref oid) = owner_id {
                if resolved_family.as_deref() == Some("figure") {
                    consumed = true;
                    fig_inner_map
                        .entry(oid.clone())
                        .or_default()
                        .push(blk.block_id.clone());
                } else {
                    role = BlockRole::BodyParagraph;
                    consumed = false;
                }
            } else {
                role = BlockRole::BodyParagraph;
                consumed = false;
            }
        }
        if matches!(role, BlockRole::FigureAsset | BlockRole::TableAsset) && owner_id.is_some() {
            consumed = true;
        }
        if let Some(ref oid) = owner_id {
            ledger
                .asset_owners
                .insert(format!("p{}:{}", blk.page, blk.block_id), oid.clone());
        }

        let order = page_order_counter.entry(blk.page).or_insert(0);
        let reading_order = *order;
        *order += 1;

        let bbox_arr = blk.bbox.unwrap_or([0.0; 4]);
        let bbox = SpaceBBox::new(
            bbox_arr[0].clamp(0.0, 1.0),
            bbox_arr[1].clamp(0.0, 1.0),
            bbox_arr[2].clamp(0.0, 1.0),
            bbox_arr[3].clamp(0.0, 1.0),
            CoordinateSpace::PageNormalized,
        )
        .unwrap_or(SpaceBBox::from_bbox(
            BBox::ZERO,
            CoordinateSpace::PageNormalized,
        ));

        let heading_level = match role {
            BlockRole::SectionHeading => Some(1),
            BlockRole::SubsectionHeading => Some(2),
            BlockRole::SubSubsectionHeading => Some(3),
            _ => None,
        };

        resolved_blocks.push(ResolvedBlock {
            block_id: blk.block_id.clone(),
            page: blk.page,
            text: blk.text.clone(),
            bbox,
            role,
            zone: map_macro_zone(&blk.zone),
            reading_order,
            owner_id,
            owner_family: resolved_family,
            association_reason: assoc_reason,
            consumed,
            heading_level,
            confidence: if blk.role_confidence > 0.0 {
                blk.role_confidence
            } else {
                1.0
            },
        });
    }

    let block_bbox_by_id: BTreeMap<(i32, String), SpaceBBox> = resolved_blocks
        .iter()
        .map(|b| ((b.page, b.block_id.clone()), b.bbox))
        .collect();
    let block_text_by_id: BTreeMap<(i32, String), String> = resolved_blocks
        .iter()
        .map(|b| ((b.page, b.block_id.clone()), b.text.clone()))
        .collect();

    let mut resolved_figures: Vec<ResolvedFigure> =
        Vec::with_capacity(fig_inv.matched_figures.len());
    for f in &fig_inv.matched_figures {
        let fpage = f.page.unwrap_or(1);
        let initial_crop = bbox_vec_to_space(&f.crop_bbox)
            .or_else(|| bbox_vec_to_space(&f.cluster_bbox))
            .or_else(|| bbox_vec_to_space(&f.asset_bbox));
        let mut inner_ids = fig_inner_map.remove(&f.figure_id).unwrap_or_default();
        inner_ids.sort();
        inner_ids.dedup();
        let mut fig = ResolvedFigure {
            figure_id: f.figure_id.clone(),
            figure_number: f.figure_number,
            page: fpage,
            legend_block_id: (!f.legend_block_id.is_empty()).then(|| f.legend_block_id.clone()),
            asset_block_ids: f.asset_block_ids.clone(),
            inner_text_block_ids: inner_ids,
            caption_text: f.text.clone(),
            crop_bbox: initial_crop,
            image_path: None,
            status: f
                .association_status
                .clone()
                .unwrap_or_else(|| "matched".to_string()),
            confidence: if f.match_score > 0.0 {
                f.match_score
            } else {
                1.0
            },
        };
        if let Some(exp) =
            expand_figure_crop_bbox(&fig, &resolved_blocks, CropPadding::ZERO, 1.0, 1.0)
        {
            fig.crop_bbox = Some(exp);
        }
        resolved_figures.push(fig);
    }

    let mut resolved_tables: Vec<ResolvedTable> = Vec::with_capacity(tbl_inv.tables.len());
    for t in &tbl_inv.tables {
        let tpage = t.page.or(t.asset_page).unwrap_or(1);
        let mut asset_ids = Vec::new();
        if !t.asset_block_id.is_empty() {
            asset_ids.push(t.asset_block_id.clone());
        }
        for s in &t.segments {
            if !s.asset_block_id.is_empty() && !asset_ids.contains(&s.asset_block_id) {
                asset_ids.push(s.asset_block_id.clone());
            }
        }
        let initial_crop = bbox_vec_to_space(&t.render_bbox)
            .or_else(|| bbox_vec_to_space(&t.asset_bbox))
            .or_else(|| {
                asset_ids
                    .first()
                    .and_then(|aid| block_bbox_by_id.get(&(tpage, aid.clone())).copied())
            });
        let html_content = if t.asset_block_id.is_empty() {
            None
        } else {
            block_text_by_id
                .get(&(t.asset_page.unwrap_or(tpage), t.asset_block_id.clone()))
                .filter(|s| s.to_ascii_lowercase().contains("<table"))
                .cloned()
        };
        let mut tbl = ResolvedTable {
            table_id: t.table_id.clone(),
            table_number: None,
            page: tpage,
            caption_block_id: (!t.caption_block_id.is_empty()).then(|| t.caption_block_id.clone()),
            asset_block_ids: asset_ids,
            caption_text: t.caption_text.clone(),
            crop_bbox: initial_crop,
            image_path: None,
            html_content,
            status: if t.match_status.is_empty() {
                "matched".to_string()
            } else {
                t.match_status.clone()
            },
            confidence: if t.match_score > 0.0 {
                t.match_score
            } else {
                1.0
            },
        };
        if let Some(exp) =
            expand_table_crop_bbox(&tbl, &resolved_blocks, CropPadding::ZERO, 1.0, 1.0)
        {
            tbl.crop_bbox = Some(exp);
        }
        resolved_tables.push(tbl);
    }

    // Optional asset crop materialization via bounded 2-page LRU PDFium bitmap cache.
    if engine.materialize_assets && (!resolved_figures.is_empty() || !resolved_tables.is_empty()) {
        if let Some(pdf_p) = pdf_path {
            if probe_pdfium_library(engine.pdfium_lib.as_deref()).is_some() {
                materialize_crops(
                    pdf_p,
                    engine.pdfium_lib.as_deref(),
                    bundle_dir,
                    &mut resolved_figures,
                    &mut resolved_tables,
                    &resolved_blocks,
                    cancel,
                    &mut degradations,
                );
            } else {
                degradations.push("crop_materialize_skipped_pdfium_missing".to_string());
            }
        }
    }

    if check_cancelled(cancel, progress) {
        return Ok(PipelineExit::Cancelled);
    }

    let resolved_doc = ResolvedDocument {
        doc_id: raw_doc.doc_id.clone(),
        schema_version: IR_SCHEMA_VERSION.to_string(),
        blocks: resolved_blocks,
        figures: resolved_figures,
        tables: resolved_tables,
        decisions,
        ledger,
    };

    let page_count = raw_doc
        .pages
        .len()
        .max(page_dims.keys().copied().max().unwrap_or(0) as usize);
    let pdf_fingerprint = pdf_path
        .and_then(|p| sha256_file_hex(p).ok())
        .map(|hex| format!("sha256:{hex}"));
    let bundle_opts = BundleWriteOptions {
        page_count,
        ml_mode: effective_arbiter_mode.clone(),
        degradations: degradations.clone(),
        provider_name: raw_doc.provider_name.clone(),
        provider_version: raw_doc.provider_version.clone(),
        raw_hash: raw_doc.raw_hash.clone(),
        pdf_fingerprint,
        check_assets_on_disk: engine.materialize_assets && pdf_path.is_some(),
        render_options: RenderOptions {
            obsidian_embeds: engine.format == "obsidian",
            ..RenderOptions::default()
        },
    };
    let write_res = write_document_bundle(bundle_dir, &resolved_doc, &bundle_opts)
        .map_err(|e| e.to_string())?;
    stage_us.l5_crop_export = t_l5.elapsed().as_micros();
    stage_us.total = t_total.elapsed().as_micros();

    emit_progress(
        progress,
        "stage",
        json!({
            "stage": "L5_export",
            "status": "done",
            "elapsed_us": stage_us.l5_crop_export,
            "result_hash": write_res.result_hash,
            "consistency_passed": write_res.consistency.passed,
        }),
    );

    let summary = PipelineSummary {
        doc_id: write_res.doc_id,
        provider: raw_doc.provider_name.clone(),
        bundle_dir: bundle_dir.display().to_string(),
        result_hash: write_res.result_hash,
        raw_hash: raw_doc.raw_hash.clone(),
        overall_health: write_res.health.overall_status,
        figure_status: write_res.health.figure_status,
        table_status: write_res.health.table_status,
        page_count,
        block_count: resolved_doc.blocks.len(),
        figure_count: resolved_doc.figures.len(),
        table_count: resolved_doc.tables.len(),
        consistency_passed: write_res.consistency.passed,
        consistency_errors: write_res.consistency.errors,
        degradations,
        cache_hit,
        arbiter_mode: effective_arbiter_mode,
        stage_us,
    };

    if engine.as_json {
        if engine.progress {
            // Single-line compact JSON avoids splitting summary lines alongside progress events.
            println!(
                "{}",
                serde_json::to_string(&summary).map_err(|e| e.to_string())?
            );
        } else {
            let val = serde_json::to_value(&summary).map_err(|e| e.to_string())?;
            print!("{}", dump_canonical_json(&val).map_err(|e| e.to_string())?);
        }
    } else {
        println!(
            "Processed {} -> {} (hash={}, health={}, consistency={}, cache_hit={}, total_ms={:.2})",
            summary.doc_id,
            summary.bundle_dir,
            &summary.result_hash[..summary.result_hash.len().min(12)],
            summary.overall_health,
            if summary.consistency_passed {
                "PASS"
            } else {
                "FAIL"
            },
            summary.cache_hit,
            summary.stage_us.total as f64 / 1000.0
        );
    }

    if summary.consistency_passed {
        Ok(PipelineExit::Ok)
    } else {
        Ok(PipelineExit::ConsistencyFailed)
    }
}

#[allow(clippy::too_many_arguments)]
fn materialize_crops(
    pdf_path: &Path,
    pdfium_lib: Option<&Path>,
    bundle_dir: &Path,
    figures: &mut [ResolvedFigure],
    tables: &mut [ResolvedTable],
    blocks: &[ResolvedBlock],
    cancel: &AtomicBool,
    degradations: &mut Vec<String>,
) {
    let backend = match pdfium_lib {
        Some(p) => PdfiumBackend::with_library_path(p),
        None => PdfiumBackend::new(),
    };
    let handle = match backend.open(pdf_path) {
        Ok(h) => h,
        Err(e) => {
            degradations.push(format!("crop_pdf_open_failed:{e}"));
            return;
        }
    };
    let mut cache = PageBitmapCache::default();
    let encoder = PngEncoder::default();
    let render_scale = 2.0_f64;

    for fig in figures.iter_mut() {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let Some(crop_bbox) =
            expand_figure_crop_bbox(fig, blocks, CropPadding::uniform(0.008), 1.0, 1.0)
                .or(fig.crop_bbox)
        else {
            continue;
        };
        let pno = (fig.page - 1).max(0) as usize;
        if pno >= handle.page_count() {
            continue;
        }
        let (pw, ph, _rot) = match handle.page_geometry(pno) {
            Ok(g) => g,
            Err(_) => continue,
        };
        if cache.get(pno, render_scale).is_none() {
            if let Ok(bm) = handle.render_page_bgr(pno, render_scale, true) {
                cache.insert(pno, render_scale, bm);
            }
        }
        let Some(bm) = cache.get(pno, render_scale) else {
            continue;
        };
        let Ok(rect) = to_pixel_rect(crop_bbox, bm.width, bm.height, pw, ph) else {
            continue;
        };
        let rel = format!("assets/figures/{}.png", fig.figure_id);
        let dst = bundle_dir.join(&rel);
        if crop_and_write_asset(bm, rect, &dst, &encoder, &fig.figure_id, "figure", &rel).is_ok() {
            fig.crop_bbox = Some(crop_bbox);
            fig.image_path = Some(rel);
        }
    }

    for tbl in tables.iter_mut() {
        if cancel.load(Ordering::SeqCst) {
            return;
        }
        let Some(crop_bbox) = tbl.crop_bbox else {
            continue;
        };
        let pno = (tbl.page - 1).max(0) as usize;
        if pno >= handle.page_count() {
            continue;
        }
        let (pw, ph, _rot) = match handle.page_geometry(pno) {
            Ok(g) => g,
            Err(_) => continue,
        };
        if cache.get(pno, render_scale).is_none() {
            if let Ok(bm) = handle.render_page_bgr(pno, render_scale, true) {
                cache.insert(pno, render_scale, bm);
            }
        }
        let Some(bm) = cache.get(pno, render_scale) else {
            continue;
        };
        let Ok(rect) = to_pixel_rect(crop_bbox, bm.width, bm.height, pw, ph) else {
            continue;
        };
        let rel = format!("assets/tables/{}.png", tbl.table_id);
        let dst = bundle_dir.join(&rel);
        if crop_and_write_asset(bm, rect, &dst, &encoder, &tbl.table_id, "table", &rel).is_ok() {
            tbl.crop_bbox = Some(crop_bbox);
            tbl.image_path = Some(rel);
        }
    }
}

fn collect_block_spans(
    block_bbox: BBox,
    spans: &[PdfCharSpan],
    pw_pt: f64,
    ph_pt: f64,
) -> Vec<SpanMeta> {
    let mut out = Vec::new();
    for sp in spans {
        if out.len() >= 12 {
            break;
        }
        let Some(sb_raw) = sp.bbox else {
            continue;
        };
        let Ok(sb_norm) = sb_raw.ensure_normalized(pw_pt, ph_pt, true) else {
            continue;
        };
        let sb = sb_norm.as_bbox();
        if !block_bbox.overlaps(sb) {
            continue;
        }
        out.push(SpanMeta {
            text: sp.text.clone(),
            size: (sp.size.is_finite() && sp.size > 0.0).then_some(sp.size),
            font: sp.font.clone(),
            is_bold: sp.is_bold,
            is_italic: sp.is_italic,
            color: sp.color,
            direction: sp.direction,
            wmode: sp.wmode,
        });
    }
    out
}

fn bbox_vec_to_space(coords: &[f64]) -> Option<SpaceBBox> {
    if coords.len() < 4 {
        return None;
    }
    let b = BBox::from_slice(coords)?;
    if b.is_empty() {
        return None;
    }
    Some(SpaceBBox::from_bbox(
        b.clamped(0.0, 0.0, 1.0, 1.0),
        CoordinateSpace::PageNormalized,
    ))
}

fn map_block_role(role: &str) -> BlockRole {
    match role {
        "body_paragraph" | "tail_candidate_body" => BlockRole::BodyParagraph,
        "abstract_heading" => BlockRole::AbstractHeading,
        "abstract_body" => BlockRole::AbstractBody,
        "section_heading" => BlockRole::SectionHeading,
        "subsection_heading" => BlockRole::SubsectionHeading,
        "sub_subsection_heading" => BlockRole::SubSubsectionHeading,
        "figure_caption" | "figure_caption_candidate" => BlockRole::FigureCaption,
        "table_caption" | "table_caption_candidate" => BlockRole::TableCaption,
        "figure_asset" | "media_asset" => BlockRole::FigureAsset,
        "table_asset" | "table_html" => BlockRole::TableAsset,
        "figure_inner_text" => BlockRole::FigureInnerText,
        "display_formula" | "formula" => BlockRole::Formula,
        "reference_heading" => BlockRole::ReferenceHeading,
        "reference_item" => BlockRole::ReferenceItem,
        "backmatter_heading" | "backmatter_heading_candidate" => BlockRole::BackmatterHeading,
        "backmatter_body" => BlockRole::BackmatterBody,
        "frontmatter_noise" | "noise" | "ocr_raw_error" | "formula_number" => {
            BlockRole::FrontmatterNoise
        }
        "frontmatter_heading" | "paper_title" | "authors" | "author_bio" | "keywords" => {
            BlockRole::FrontmatterHeading
        }
        "callout_box" | "structured_insert" | "structured_insert_candidate" | "non_body_insert" => {
            BlockRole::CalloutBox
        }
        "page_header" => BlockRole::PageHeader,
        "page_footer" => BlockRole::PageFooter,
        "watermark" => BlockRole::Watermark,
        "footnote" => BlockRole::Footnote,
        _ => BlockRole::Unknown,
    }
}

fn map_macro_zone(zone: &str) -> MacroZone {
    match zone.to_ascii_uppercase().as_str() {
        "FRONTMATTER" => MacroZone::Frontmatter,
        "ABSTRACT" => MacroZone::Abstract,
        "BODY" => MacroZone::Body,
        "REFERENCES" => MacroZone::References,
        "BACKMATTER" => MacroZone::Backmatter,
        "APPENDIX" => MacroZone::Appendix,
        _ => MacroZone::Unknown,
    }
}
