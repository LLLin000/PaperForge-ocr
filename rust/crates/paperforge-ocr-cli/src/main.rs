//! `paperforge-ocr-rs` CLI (Phase R4): standalone SDK-compatible end-to-end OCR runtime
//! (`providers`, `parse`, `rebuild`, `doctor`, `hash`) plus shadow-parity commands
//! (`shadow-layout`, `shadow-evidence`, `shadow-arbiter`, `shadow-assoc`, `shadow-export`).

mod pipeline;

use std::collections::{BTreeMap, BTreeSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use paperforge_ocr_arbiter::{
    apply_mc_neighborhood_stacker, preprocess_rgb_to_chw, probe_ort_library, roi_align_mean,
    ArbiterHeads, HeadOutput, NpzArchive, OnnxBackbone, OnnxOptions, BACKBONE_INPUT_H,
    BACKBONE_INPUT_W, DEFAULT_MAX_CACHED_PAGES, EMBEDDED_ARBITER_BACKBONE_ONNX,
    EMBEDDED_ARBITER_HEADS_NPZ, EMBEDDED_ARBITER_MANIFEST_JSON,
};
use paperforge_ocr_assoc::{
    apply_object_writebacks, group_page_assets, pair_captions_to_objects, parse_caption_ref,
    resolve_media_asset_conflicts, AssetProposal, CaptionRef, CaptionUnit, ConflictResolution,
    FigureInventory, GroupOptions, ObjectCluster, ObjectProfile, PairEdgeScore, StructuredBlock,
    TableInventory, WritebackReport, DEFAULT_MAX_NODES_PARITY, DEFAULT_MERGE_THRESHOLD,
};
use paperforge_ocr_core::{
    compute_result_hash, default_model_dir, dump_canonical_json, load_engine_manifest_json,
    load_model_manifest, parse_model_manifest_str, verify_model_bundle, verify_model_bundle_bytes,
    RESULT_HASH_ARTIFACTS,
};
use paperforge_ocr_evidence::{
    compute_pdf_fingerprint, probe_pdfium_library, read_evidence_cache, write_evidence_cache,
    CachedEvidenceBundle, ExtractOptions, PdfiumBackend, DEFAULT_MAX_FORM_DEPTH,
};
use paperforge_ocr_export::{
    audit_bundle_consistency, build_health_report, render_fulltext_markdown, write_document_bundle,
    BundleWriteOptions, RenderOptions,
};
use paperforge_ocr_ir::{BBox, ResolvedDocument};
use paperforge_ocr_layout::{decode_macro_zones, xy_cut_plus_order_ids, LayoutBlock};
use paperforge_ocr_providers::{providers_report, providers_report_json};
use paperforge_ocr_semantics::{META_CALLOUT_FEAT_DIM, SEAM1_BLOCK_FEAT_DIM};
use serde::{Deserialize, Serialize};

const VERSION: &str = env!("CARGO_PKG_VERSION");

#[derive(Debug, Deserialize)]
struct LayoutCaseInput {
    #[serde(default)]
    case_id: Option<String>,
    #[serde(default)]
    blocks: Vec<LayoutBlock>,
    #[serde(default = "default_one")]
    page_width: f64,
    #[serde(default = "default_one")]
    page_height: f64,
    #[serde(default)]
    v_rules: Vec<[f64; 4]>,
}

#[derive(Debug, Deserialize)]
struct ZoneCaseInput {
    #[serde(default)]
    case_id: Option<String>,
    #[serde(default)]
    blocks: Vec<LayoutBlock>,
    #[serde(default)]
    chrome_keys: Vec<(i32, String)>,
    #[serde(default)]
    ref_start_page: Option<i32>,
    #[serde(default)]
    has_cover_p1: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct BatchShadowInput {
    #[serde(default)]
    layout_cases: Vec<LayoutCaseInput>,
    #[serde(default)]
    zone_cases: Vec<ZoneCaseInput>,
}

#[derive(Debug, Deserialize)]
struct SingleShadowInput {
    #[serde(default)]
    blocks: Vec<LayoutBlock>,
    #[serde(default = "default_one")]
    page_width: f64,
    #[serde(default = "default_one")]
    page_height: f64,
    #[serde(default)]
    v_rules: Vec<[f64; 4]>,
    #[serde(default)]
    chrome_keys: Vec<(i32, String)>,
    #[serde(default)]
    ref_start_page: Option<i32>,
    #[serde(default)]
    has_cover_p1: Option<bool>,
}

#[derive(Debug, Serialize)]
struct LayoutCaseOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    case_id: Option<String>,
    ordered_block_ids: Vec<String>,
    elapsed_us: u128,
}

#[derive(Debug, Serialize)]
struct ZoneCaseOutput {
    #[serde(skip_serializing_if = "Option::is_none")]
    case_id: Option<String>,
    zones: Vec<String>,
    elapsed_us: u128,
}

#[derive(Debug, Serialize)]
struct BatchShadowOutput {
    layout_results: Vec<LayoutCaseOutput>,
    zone_results: Vec<ZoneCaseOutput>,
    layout_elapsed_us: u128,
    zone_elapsed_us: u128,
    elapsed_us: u128,
}

#[derive(Debug, Serialize)]
struct SingleShadowOutput {
    ordered_block_ids: Vec<String>,
    zones: Vec<String>,
    layout_elapsed_us: u128,
    zone_elapsed_us: u128,
    elapsed_us: u128,
}

fn default_one() -> f64 {
    1.0
}

fn usage() {
    eprintln!(
        "Usage:\n  paperforge-ocr-rs --version\n  paperforge-ocr-rs doctor [--json]\n  paperforge-ocr-rs providers [--json]\n  paperforge-ocr-rs parse <source> --bundle <dir> [--provider preparsed|native_pdf|mineru|paddleocr] [--provider-config <json>] [--provider-config-file <path>] [--doc-id <id>] [--pdf <pdf>] [--pdfium-lib <path>] [--ort-lib <path>] [--model-dir <path>] [--arbiter hybrid|off] [--caged-seam1] [--pdf-backend pdfium|pymupdf] [--max-nodes N] [--format gfm|obsidian] [--no-materialize] [--no-markdown] [--json] [--progress] [--cancel-stdin]\n  paperforge-ocr-rs rebuild <bundle_dir> [--pdf <pdf>] [--pdfium-lib <path>] [--ort-lib <path>] [--model-dir <path>] [--arbiter hybrid|off] [--caged-seam1] [--pdf-backend pdfium|pymupdf] [--max-nodes N] [--format gfm|obsidian] [--no-materialize] [--no-markdown] [--json] [--progress] [--cancel-stdin]\n  paperforge-ocr-rs hash <bundle_dir> [--json]\n  paperforge-ocr-rs shadow-layout <input.json> [--json]\n  paperforge-ocr-rs shadow-evidence <pdf_path> [--pdfium-lib <path>] [--cache <path>] [--max-form-depth N] [--json]\n  paperforge-ocr-rs shadow-arbiter <model_dir> [--pdf <pdf>] [--pdfium-lib <path>] [--ort-lib <path>] [--input-json <features.json>] [--features-out <path.bin>] [--batch-size N] [--max-cached-pages N] [--json]\n  paperforge-ocr-rs shadow-assoc <input.json> [--max-nodes N] [--json]\n  paperforge-ocr-rs shadow-export <input.json> --output <dir> [--format gfm|obsidian] [--json]"
    );
}

fn parse_usage() {
    println!(
        "Usage: paperforge-ocr-rs parse <source> --bundle <dir> [--provider preparsed|native_pdf|mineru|paddleocr] [--provider-config <json>] [--provider-config-file <path>] [--doc-id <id>] [--pdf <pdf>] [--pdfium-lib <path>] [--ort-lib <path>] [--model-dir <path>] [--arbiter hybrid|off] [--caged-seam1] [--pdf-backend pdfium|pymupdf] [--max-nodes N] [--format gfm|obsidian] [--no-materialize] [--no-markdown] [--json] [--progress] [--cancel-stdin]"
    );
}

fn rebuild_usage() {
    println!(
        "Usage: paperforge-ocr-rs rebuild <bundle_dir> [--pdf <pdf>] [--pdfium-lib <path>] [--ort-lib <path>] [--model-dir <path>] [--arbiter hybrid|off] [--caged-seam1] [--pdf-backend pdfium|pymupdf] [--max-nodes N] [--format gfm|obsidian] [--no-materialize] [--no-markdown] [--json] [--progress] [--cancel-stdin]"
    );
}

fn cmd_providers(as_json: bool) -> Result<(), String> {
    let pdfium_available = probe_pdfium_library(None).is_some();
    if as_json {
        let payload = providers_report_json(pdfium_available);
        print!(
            "{}",
            dump_canonical_json(&payload).map_err(|e| e.to_string())?
        );
    } else {
        for item in providers_report(pdfium_available) {
            println!(
                "{}: {} ({}) [{}, mode={}, tables={}, formulas={}]",
                item.name,
                item.state,
                item.reason,
                item.provider_version,
                item.execution_mode,
                item.supports_tables,
                item.supports_formulas
            );
        }
    }
    Ok(())
}

fn cmd_doctor(as_json: bool) -> Result<(), String> {
    let _manifest_val = load_engine_manifest_json().map_err(|e| e.to_string())?;
    let engine_version = env!("CARGO_PKG_VERSION");

    let pdfium_env = env::var("PAPERFORGE_PDFIUM_PATH")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let pdfium_info = probe_pdfium_library(None);
    if pdfium_env.is_some() && pdfium_info.is_none() {
        return Err(format!(
            "PAPERFORGE_PDFIUM_PATH is set ({}) but PDFium could not be loaded",
            pdfium_env.as_deref().unwrap_or("")
        ));
    }
    let pdfium_available = pdfium_info.is_some();
    let pdfium_path = pdfium_info.map(|i| i.path);

    // Verify on-disk model bundle if explicitly configured or co-located; otherwise verify embedded bundle.
    let mut model_report = None;
    let mut npz_keys_count: Option<usize> = None;
    let exe_dir = env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let mut model_manifest_candidates: Vec<PathBuf> = Vec::new();
    if let Some(p) = env::var_os("PAPERFORGE_OCR_MODEL_MANIFEST").map(PathBuf::from) {
        model_manifest_candidates.push(p);
    }
    model_manifest_candidates.push(PathBuf::from("models/arbiter/manifest.json"));
    model_manifest_candidates.push(PathBuf::from("../models/arbiter/manifest.json"));
    if let Some(ref ed) = exe_dir {
        model_manifest_candidates.push(ed.join("models/arbiter/manifest.json"));
        model_manifest_candidates.push(ed.join("models/manifest.json"));
        model_manifest_candidates.push(ed.join("manifest.json"));
    }

    for cand in model_manifest_candidates {
        if cand.is_file() {
            if let Ok(mm) = load_model_manifest(&cand) {
                let model_dir = default_model_dir(&mm.bundle_version)
                    .filter(|p| p.is_dir())
                    .or_else(|| cand.parent().map(Path::to_path_buf));
                if let Some(dir) = model_dir {
                    let npz_path = dir.join("ocr_arbiter_heads.npz");
                    if npz_path.is_file() {
                        npz_keys_count = NpzArchive::open(&npz_path).ok().map(|a| a.len());
                    }
                    model_report = verify_model_bundle(&mm, &dir).ok();
                }
            }
            break;
        }
    }

    if model_report.is_none() {
        if let Ok(mm) = parse_model_manifest_str(EMBEDDED_ARBITER_MANIFEST_JSON) {
            npz_keys_count = NpzArchive::from_bytes(EMBEDDED_ARBITER_HEADS_NPZ.to_vec())
                .ok()
                .map(|a| a.len());
            model_report = Some(verify_model_bundle_bytes(
                &mm,
                &[
                    ("mobilenetv3_small_s16.onnx", EMBEDDED_ARBITER_BACKBONE_ONNX),
                    ("ocr_arbiter_heads.npz", EMBEDDED_ARBITER_HEADS_NPZ),
                ],
                "<embedded>",
            ));
        }
    }

    let ort_info = probe_ort_library(None);
    let ort_available = ort_info.is_some();
    let ort_version = ort_info.as_ref().map(|i| i.version.clone());
    let ort_path = ort_info.map(|i| i.path);

    let provider_statuses = providers_report(pdfium_available);
    let provider_names: Vec<&str> = provider_statuses.iter().map(|p| p.name.as_str()).collect();
    let models_ok = model_report.as_ref().map(|m| m.ok).unwrap_or(false);
    let overall_status = if models_ok { "ok" } else { "degraded" };

    let report = serde_json::json!({
        "binary": "paperforge-ocr-rs",
        "version": VERSION,
        "engine_version": engine_version,
        "phase": "R4",
        "status": overall_status,
        "os": env::consts::OS,
        "arch": env::consts::ARCH,
        "crates": [
            "paperforge-ocr-ir",
            "paperforge-ocr-core",
            "paperforge-ocr-evidence",
            "paperforge-ocr-layout",
            "paperforge-ocr-semantics",
            "paperforge-ocr-arbiter",
            "paperforge-ocr-assoc",
            "paperforge-ocr-export",
            "paperforge-ocr-providers",
            "paperforge-ocr-cli"
        ],
        "providers": provider_names,
        "provider_status": provider_statuses,
        "seam1_block_feat_dim": SEAM1_BLOCK_FEAT_DIM,
        "meta_callout_feat_dim": META_CALLOUT_FEAT_DIM,
        "pdfium_available": pdfium_available,
        "pdfium_path": pdfium_path,
        "ort_available": ort_available,
        "ort_version": ort_version,
        "ort_path": ort_path,
        "npz_keys_count": npz_keys_count,
        "result_hash_artifacts": RESULT_HASH_ARTIFACTS,
        "model_verification": model_report,
    });

    if as_json {
        print!(
            "{}",
            dump_canonical_json(&report).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "paperforge-ocr-rs {VERSION} (engine {engine_version}, phase R4, status={overall_status}, {}/{})",
            env::consts::OS,
            env::consts::ARCH
        );
        println!("pdfium_available: {pdfium_available}");
        println!("ort_available: {ort_available}");
        println!("providers: {}", provider_names.join(", "));
        if let Some(cnt) = npz_keys_count {
            println!("npz_keys_count: {cnt}");
        }
        if let Some(mr) = model_report {
            println!(
                "model_bundle {} ok={} dir={}",
                mr.bundle_version, mr.ok, mr.model_dir
            );
        } else {
            println!("model_bundle: not located");
        }
    }
    Ok(())
}

fn cmd_hash(bundle_dir: &Path, as_json: bool) -> Result<(), String> {
    let hash_opt = compute_result_hash(bundle_dir).map_err(|e| e.to_string())?;
    let disk_hash = fs::read_to_string(bundle_dir.join("result-hash.txt"))
        .ok()
        .map(|s| s.trim().to_string());
    let matches_disk = match (&hash_opt, &disk_hash) {
        (Some(a), Some(b)) => Some(a == b),
        _ => None,
    };

    if as_json {
        let payload = serde_json::json!({
            "bundle_dir": bundle_dir.display().to_string(),
            "result_hash": hash_opt,
            "disk_result_hash": disk_hash,
            "matches_disk": matches_disk,
        });
        print!(
            "{}",
            dump_canonical_json(&payload).map_err(|e| e.to_string())?
        );
    } else if let Some(h) = hash_opt {
        println!("{h}");
    } else {
        return Err(format!(
            "Incomplete bundle (missing one or more RESULT_HASH_ARTIFACTS): {}",
            bundle_dir.display()
        ));
    }
    Ok(())
}

fn run_layout_case(case: LayoutCaseInput) -> LayoutCaseOutput {
    let v_rules: Vec<BBox> = case
        .v_rules
        .into_iter()
        .map(|r| BBox::from_xyxy(r[0], r[1], r[2], r[3]))
        .collect();
    let t0 = Instant::now();
    let ordered_block_ids =
        xy_cut_plus_order_ids(&case.blocks, case.page_width, case.page_height, &v_rules);
    let elapsed_us = t0.elapsed().as_micros();
    LayoutCaseOutput {
        case_id: case.case_id,
        ordered_block_ids,
        elapsed_us,
    }
}

fn run_zone_case(case: ZoneCaseInput) -> ZoneCaseOutput {
    let chrome: BTreeSet<(i32, String)> = case.chrome_keys.into_iter().collect();
    let t0 = Instant::now();
    let zones: Vec<String> = decode_macro_zones(
        &case.blocks,
        &chrome,
        case.ref_start_page,
        case.has_cover_p1,
    )
    .into_iter()
    .map(str::to_string)
    .collect();
    let elapsed_us = t0.elapsed().as_micros();
    ZoneCaseOutput {
        case_id: case.case_id,
        zones,
        elapsed_us,
    }
}

fn cmd_shadow_layout(input_path: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(input_path)
        .map_err(|e| format!("Failed reading {}: {e}", input_path.display()))?;
    let val: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid JSON in {}: {e}", input_path.display()))?;

    let is_batch = val.get("layout_cases").is_some() || val.get("zone_cases").is_some();
    if is_batch {
        let batch: BatchShadowInput =
            serde_json::from_value(val).map_err(|e| format!("Invalid batch shadow input: {e}"))?;
        let t_total = Instant::now();

        let t_layout = Instant::now();
        let layout_results: Vec<LayoutCaseOutput> = batch
            .layout_cases
            .into_iter()
            .map(run_layout_case)
            .collect();
        let layout_elapsed_us = t_layout.elapsed().as_micros();

        let t_zone = Instant::now();
        let zone_results: Vec<ZoneCaseOutput> =
            batch.zone_cases.into_iter().map(run_zone_case).collect();
        let zone_elapsed_us = t_zone.elapsed().as_micros();

        let out = BatchShadowOutput {
            layout_results,
            zone_results,
            layout_elapsed_us,
            zone_elapsed_us,
            elapsed_us: t_total.elapsed().as_micros(),
        };
        print!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
        println!();
    } else {
        let single: SingleShadowInput =
            serde_json::from_value(val).map_err(|e| format!("Invalid single shadow input: {e}"))?;
        let v_rules: Vec<BBox> = single
            .v_rules
            .into_iter()
            .map(|r| BBox::from_xyxy(r[0], r[1], r[2], r[3]))
            .collect();
        let chrome: BTreeSet<(i32, String)> = single.chrome_keys.into_iter().collect();

        let t_total = Instant::now();
        let t_layout = Instant::now();
        let ordered_block_ids = xy_cut_plus_order_ids(
            &single.blocks,
            single.page_width,
            single.page_height,
            &v_rules,
        );
        let layout_elapsed_us = t_layout.elapsed().as_micros();

        let t_zone = Instant::now();
        let zones: Vec<String> = decode_macro_zones(
            &single.blocks,
            &chrome,
            single.ref_start_page,
            single.has_cover_p1,
        )
        .into_iter()
        .map(str::to_string)
        .collect();
        let zone_elapsed_us = t_zone.elapsed().as_micros();

        let out = SingleShadowOutput {
            ordered_block_ids,
            zones,
            layout_elapsed_us,
            zone_elapsed_us,
            elapsed_us: t_total.elapsed().as_micros(),
        };
        print!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
        println!();
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct SampleSpanOut {
    text: String,
    size: f64,
    font: String,
    flags: i32,
    color: i64,
    bbox: Option<[f64; 4]>,
    is_bold: bool,
    is_italic: bool,
}

#[derive(Debug, Serialize)]
struct PageEvidenceSummaryOut {
    page: i32,
    width_pt: f64,
    height_pt: f64,
    rotation: i32,
    span_count: usize,
    line_count: usize,
    h_rules: usize,
    v_rules: usize,
    rects: usize,
    table_bands: usize,
    header_rules: usize,
    figure_frames: usize,
    image_boxes: usize,
    h_rule_boxes: Vec<[f64; 4]>,
    v_rule_boxes: Vec<[f64; 4]>,
    text: String,
    sample_spans: Vec<SampleSpanOut>,
}

#[derive(Debug, Serialize)]
struct ShadowEvidenceOutput {
    pdf_path: String,
    pdfium_lib: Option<String>,
    page_count: usize,
    max_form_depth: usize,
    pdfium_load_us: u128,
    extract_us: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_path: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_bytes: Option<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_write_us: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_read_us: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    cache_roundtrip_exact: Option<bool>,
    pages: Vec<PageEvidenceSummaryOut>,
}

fn cmd_shadow_evidence(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("shadow-evidence requires <pdf_path>".to_string());
    }
    let pdf_path = PathBuf::from(&args[0]);
    let mut pdfium_lib: Option<PathBuf> = None;
    let mut cache_path: Option<PathBuf> = None;
    let mut max_form_depth: usize = DEFAULT_MAX_FORM_DEPTH;
    let mut as_json = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pdfium-lib" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--pdfium-lib requires a path".to_string())?;
                pdfium_lib = Some(PathBuf::from(val));
                i += 2;
            }
            "--cache" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--cache requires a path".to_string())?;
                cache_path = Some(PathBuf::from(val));
                i += 2;
            }
            "--max-form-depth" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--max-form-depth requires an integer".to_string())?;
                max_form_depth = val
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid --max-form-depth `{val}`: {e}"))?;
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => return Err(format!("Unknown flag for shadow-evidence: {other}")),
        }
    }

    let backend = match &pdfium_lib {
        Some(p) => PdfiumBackend::with_library_path(p),
        None => PdfiumBackend::new(),
    };
    let doc_id = pdf_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "doc".to_string());
    let opts = ExtractOptions {
        max_form_depth,
        collect_vectors: true,
        collect_images: true,
    };

    let t_load = Instant::now();
    let _ = probe_pdfium_library(pdfium_lib.as_deref())
        .ok_or_else(|| "Failed to locate/load PDFium dynamic library".to_string())?;
    let pdfium_load_us = t_load.elapsed().as_micros();

    let t_extract = Instant::now();
    let handle = backend.open(&pdf_path).map_err(|e| e.to_string())?;
    let (evidence, page_spans, page_images) = handle
        .extract_document(doc_id, opts)
        .map_err(|e| e.to_string())?;
    let extract_us = t_extract.elapsed().as_micros();
    drop(handle);

    let bundle = CachedEvidenceBundle {
        evidence,
        page_spans,
        page_images,
    };

    let (cache_bytes, cache_write_us, cache_read_us, cache_roundtrip_exact) =
        if let Some(ref cpath) = cache_path {
            let fp = compute_pdf_fingerprint(&pdf_path).map_err(|e| e.to_string())?;
            let t_w = Instant::now();
            let written = write_evidence_cache(cpath, &fp, &bundle).map_err(|e| e.to_string())?;
            let write_us = t_w.elapsed().as_micros();

            let t_r = Instant::now();
            let (_hdr, reloaded) =
                read_evidence_cache(cpath, &pdf_path).map_err(|e| e.to_string())?;
            let read_us = t_r.elapsed().as_micros();
            let exact = reloaded == bundle;
            (Some(written), Some(write_us), Some(read_us), Some(exact))
        } else {
            (None, None, None, None)
        };

    let mut pages_out = Vec::with_capacity(bundle.evidence.pages.len());
    for (idx, pe) in bundle.evidence.pages.iter().enumerate() {
        let spans = bundle.page_spans.get(idx).map(Vec::as_slice).unwrap_or(&[]);
        let imgs = bundle
            .page_images
            .get(idx)
            .map(Vec::as_slice)
            .unwrap_or(&[]);
        let vl = pe.vector_layout.as_ref();
        let h_rule_boxes: Vec<[f64; 4]> = vl
            .map(|v| {
                v.h_rules
                    .iter()
                    .take(100)
                    .map(|r| [r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1])
                    .collect()
            })
            .unwrap_or_default();
        let v_rule_boxes: Vec<[f64; 4]> = vl
            .map(|v| {
                v.v_rules
                    .iter()
                    .take(100)
                    .map(|r| [r.bbox.x0, r.bbox.y0, r.bbox.x1, r.bbox.y1])
                    .collect()
            })
            .unwrap_or_default();
        let text = pe
            .lines
            .iter()
            .map(|l| l.text.as_str())
            .collect::<Vec<_>>()
            .join("\n");
        let sample_spans: Vec<SampleSpanOut> = spans
            .iter()
            .take(20)
            .map(|sp| SampleSpanOut {
                text: sp.text.clone(),
                size: sp.size,
                font: sp.font.clone(),
                flags: sp.flags,
                color: sp.color,
                bbox: sp.bbox.map(|b| [b.x0, b.y0, b.x1, b.y1]),
                is_bold: sp.is_bold,
                is_italic: sp.is_italic,
            })
            .collect();

        pages_out.push(PageEvidenceSummaryOut {
            page: pe.page,
            width_pt: pe.page_width_pt,
            height_pt: pe.page_height_pt,
            rotation: pe.rotation,
            span_count: spans.len(),
            line_count: pe.lines.len(),
            h_rules: vl.map(|v| v.h_rules.len()).unwrap_or(0),
            v_rules: vl.map(|v| v.v_rules.len()).unwrap_or(0),
            rects: vl.map(|v| v.rects.len()).unwrap_or(0),
            table_bands: vl.map(|v| v.table_bands.len()).unwrap_or(0),
            header_rules: vl.map(|v| v.header_rules.len()).unwrap_or(0),
            figure_frames: vl.map(|v| v.figure_frames.len()).unwrap_or(0),
            image_boxes: imgs.len(),
            h_rule_boxes,
            v_rule_boxes,
            text,
            sample_spans,
        });
    }

    let out = ShadowEvidenceOutput {
        pdf_path: pdf_path.display().to_string(),
        pdfium_lib: pdfium_lib.map(|p| p.display().to_string()),
        page_count: bundle.evidence.pages.len(),
        max_form_depth,
        pdfium_load_us,
        extract_us,
        cache_path: cache_path.map(|p| p.display().to_string()),
        cache_bytes,
        cache_write_us,
        cache_read_us,
        cache_roundtrip_exact,
        pages: pages_out,
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "pages={} extract_us={} cache_write_us={:?} cache_read_us={:?} roundtrip_exact={:?}",
            out.page_count,
            out.extract_us,
            out.cache_write_us,
            out.cache_read_us,
            out.cache_roundtrip_exact
        );
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct McStackerInput {
    probs: Vec<Vec<f64>>,
    seq_ids: Vec<String>,
    #[serde(default)]
    container_ids: Option<Vec<String>>,
}

#[derive(Debug, Deserialize)]
struct RoiAlignInput {
    feat: Vec<f32>,
    channels: usize,
    feat_h: usize,
    feat_w: usize,
    boxes: Vec<[f32; 4]>,
}

#[derive(Debug, Default, Deserialize)]
struct ArbiterBatchInput {
    #[serde(default)]
    heads: BTreeMap<String, Vec<Vec<f32>>>,
    #[serde(default)]
    pca: BTreeMap<String, Vec<Vec<f32>>>,
    #[serde(default)]
    tfidf_svd: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    mc_stacker: Option<McStackerInput>,
    #[serde(default)]
    roi_align: Option<RoiAlignInput>,
}

#[derive(Debug, Serialize)]
struct PageFeatureSummary {
    page: usize,
    channels: usize,
    feat_h: usize,
    feat_w: usize,
    render_w: u32,
    render_h: u32,
    mean: f32,
    std: f32,
    l2_norm: f32,
    min: f32,
    max: f32,
    channel_means: Vec<f32>,
    roi_full_page: Vec<f32>,
}

#[derive(Debug, Serialize)]
struct VisionOutput {
    pdf_path: String,
    page_count: usize,
    batch_size: usize,
    dynamic_batch: bool,
    ort_version: String,
    ort_path: String,
    cache_len: usize,
    cache_capacity: usize,
    ort_load_us: u128,
    pdfium_open_us: u128,
    render_us: u128,
    preprocess_us: u128,
    ort_us: u128,
    total_us: u128,
    #[serde(skip_serializing_if = "Option::is_none")]
    features_out: Option<String>,
    pages: Vec<PageFeatureSummary>,
}

#[derive(Debug, Serialize)]
struct ShadowArbiterOutput {
    model_dir: String,
    npz_key_count: usize,
    npz_load_us: u128,
    heads_loaded: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    heads_eval_us: Option<u128>,
    #[serde(skip_serializing_if = "Option::is_none")]
    head_results: Option<BTreeMap<String, HeadOutput>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pca_results: Option<BTreeMap<String, Vec<Vec<f32>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    tfidf_results: Option<BTreeMap<String, Vec<Vec<f32>>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    mc_stacker_result: Option<Vec<Vec<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    roi_align_result: Option<Vec<Vec<f32>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    vision: Option<VisionOutput>,
}

fn summarize_feature_map(
    page: usize,
    feat: &paperforge_ocr_arbiter::FeatureMap,
    render_w: u32,
    render_h: u32,
) -> PageFeatureSummary {
    let n = feat.data.len().max(1) as f64;
    let mut sum = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut min_v = f32::INFINITY;
    let mut max_v = f32::NEG_INFINITY;
    for &v in &feat.data {
        let vf = v as f64;
        sum += vf;
        sum_sq += vf * vf;
        if v < min_v {
            min_v = v;
        }
        if v > max_v {
            max_v = v;
        }
    }
    let mean = sum / n;
    let var = (sum_sq / n - mean * mean).max(0.0);
    let hw = (feat.feat_h * feat.feat_w).max(1);
    let mut channel_means = Vec::with_capacity(feat.channels);
    for c in 0..feat.channels {
        let slice = &feat.data[c * hw..(c + 1) * hw];
        let cs: f64 = slice.iter().map(|&v| v as f64).sum();
        channel_means.push((cs / hw as f64) as f32);
    }
    let roi_full_page = roi_align_mean(
        &feat.data,
        feat.channels,
        feat.feat_h,
        feat.feat_w,
        &[[0.0, 0.0, 1.0, 1.0]],
    )
    .into_iter()
    .next()
    .unwrap_or_default();

    PageFeatureSummary {
        page,
        channels: feat.channels,
        feat_h: feat.feat_h,
        feat_w: feat.feat_w,
        render_w,
        render_h,
        mean: mean as f32,
        std: var.sqrt() as f32,
        l2_norm: sum_sq.sqrt() as f32,
        min: min_v,
        max: max_v,
        channel_means,
        roi_full_page,
    }
}

fn cmd_shadow_arbiter(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("shadow-arbiter requires <model_dir>".to_string());
    }
    let model_dir = PathBuf::from(&args[0]);
    let mut pdf_path: Option<PathBuf> = None;
    let mut pdfium_lib: Option<PathBuf> = None;
    let mut ort_lib: Option<PathBuf> = None;
    let mut input_json: Option<PathBuf> = None;
    let mut features_out: Option<PathBuf> = None;
    let mut batch_size: usize = 8;
    let mut max_cached_pages: usize = DEFAULT_MAX_CACHED_PAGES;
    let mut as_json = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--pdf" => {
                pdf_path = Some(PathBuf::from(
                    args.get(i + 1)
                        .ok_or_else(|| "--pdf requires a path".to_string())?,
                ));
                i += 2;
            }
            "--pdfium-lib" => {
                pdfium_lib = Some(PathBuf::from(
                    args.get(i + 1)
                        .ok_or_else(|| "--pdfium-lib requires a path".to_string())?,
                ));
                i += 2;
            }
            "--ort-lib" => {
                ort_lib = Some(PathBuf::from(
                    args.get(i + 1)
                        .ok_or_else(|| "--ort-lib requires a path".to_string())?,
                ));
                i += 2;
            }
            "--input-json" => {
                input_json = Some(PathBuf::from(
                    args.get(i + 1)
                        .ok_or_else(|| "--input-json requires a path".to_string())?,
                ));
                i += 2;
            }
            "--features-out" => {
                features_out =
                    Some(PathBuf::from(args.get(i + 1).ok_or_else(|| {
                        "--features-out requires a path".to_string()
                    })?));
                i += 2;
            }
            "--batch-size" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--batch-size requires an integer".to_string())?;
                batch_size = val
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid --batch-size `{val}`: {e}"))?
                    .max(1);
                i += 2;
            }
            "--max-cached-pages" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--max-cached-pages requires an integer".to_string())?;
                max_cached_pages = val
                    .parse::<usize>()
                    .map_err(|e| format!("Invalid --max-cached-pages `{val}`: {e}"))?;
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => return Err(format!("Unknown flag for shadow-arbiter: {other}")),
        }
    }

    let npz_path = model_dir.join("ocr_arbiter_heads.npz");
    let t_npz = Instant::now();
    let heads = ArbiterHeads::load_npz(&npz_path).map_err(|e| e.to_string())?;
    let npz_load_us = t_npz.elapsed().as_micros();
    let npz_key_count = heads.npz_key_count;
    let heads_loaded = heads.loaded_head_names();

    let mut heads_eval_us = None;
    let mut head_results = None;
    let mut pca_results = None;
    let mut tfidf_results = None;
    let mut mc_stacker_result = None;
    let mut roi_align_result = None;

    if let Some(ref in_path) = input_json {
        let raw = fs::read_to_string(in_path)
            .map_err(|e| format!("Failed reading {}: {e}", in_path.display()))?;
        let batch_in: ArbiterBatchInput = serde_json::from_str(&raw)
            .map_err(|e| format!("Invalid JSON in {}: {e}", in_path.display()))?;

        let t_eval = Instant::now();
        let mut h_out = BTreeMap::new();
        for (name, rows) in &batch_in.heads {
            let res = heads.predict_head(name, rows).map_err(|e| e.to_string())?;
            h_out.insert(name.clone(), res);
        }
        let mut p_out = BTreeMap::new();
        for (name, rows) in &batch_in.pca {
            let proj = heads
                .pca_projections
                .get(name)
                .ok_or_else(|| format!("Unknown PCA projection `{name}`"))?;
            let mut projected = Vec::with_capacity(rows.len());
            for row in rows {
                projected.push(proj.project(row).map_err(|e| e.to_string())?);
            }
            p_out.insert(name.clone(), projected);
        }
        let mut t_out = BTreeMap::new();
        for (name, texts) in &batch_in.tfidf_svd {
            let tfidf = heads
                .tfidf_svd
                .get(name)
                .ok_or_else(|| format!("Unknown TF-IDF/SVD `{name}`"))?;
            t_out.insert(name.clone(), tfidf.transform_batch(texts));
        }
        if let Some(ref mc) = batch_in.mc_stacker {
            let stacker = heads
                .mc_stacker
                .as_ref()
                .ok_or_else(|| "seam1_mc_stack not present in NPZ".to_string())?;
            mc_stacker_result = Some(
                apply_mc_neighborhood_stacker(
                    stacker,
                    &mc.probs,
                    &mc.seq_ids,
                    mc.container_ids.as_deref(),
                )
                .map_err(|e| e.to_string())?,
            );
        }
        if let Some(ref roi) = batch_in.roi_align {
            roi_align_result = Some(roi_align_mean(
                &roi.feat,
                roi.channels,
                roi.feat_h,
                roi.feat_w,
                &roi.boxes,
            ));
        }
        heads_eval_us = Some(t_eval.elapsed().as_micros());
        if !h_out.is_empty() {
            head_results = Some(h_out);
        }
        if !p_out.is_empty() {
            pca_results = Some(p_out);
        }
        if !t_out.is_empty() {
            tfidf_results = Some(t_out);
        }
    }

    let vision = if let Some(ref pdf) = pdf_path {
        let onnx_path = model_dir.join("mobilenetv3_small_s16.onnx");
        let t_total = Instant::now();

        let t_ort_load = Instant::now();
        let mut backbone = OnnxBackbone::load(
            &onnx_path,
            OnnxOptions {
                ort_lib_path: ort_lib.clone(),
                max_cached_pages,
                ..OnnxOptions::default()
            },
        )
        .map_err(|e| e.to_string())?;
        let ort_load_us = t_ort_load.elapsed().as_micros();

        let backend = match &pdfium_lib {
            Some(p) => PdfiumBackend::with_library_path(p),
            None => PdfiumBackend::new(),
        };
        let t_pdf_open = Instant::now();
        let handle = backend.open(pdf).map_err(|e| e.to_string())?;
        let pdfium_open_us = t_pdf_open.elapsed().as_micros();
        let page_count = handle.page_count();

        let per_img = 3 * BACKBONE_INPUT_H * BACKBONE_INPUT_W;
        let mut render_us = 0_u128;
        let mut preprocess_us = 0_u128;
        let mut ort_us = 0_u128;
        let mut pages_out = Vec::with_capacity(page_count);
        let mut raw_dump: Vec<u8> = if features_out.is_some() {
            Vec::with_capacity(page_count * 96 * 16 * 12 * 4)
        } else {
            Vec::new()
        };

        let mut chw_buf = vec![0.0_f32; batch_size.min(page_count.max(1)) * per_img];
        let mut p_start = 0;
        while p_start < page_count {
            let p_end = (p_start + batch_size).min(page_count);
            let chunk_n = p_end - p_start;
            let mut dims = Vec::with_capacity(chunk_n);
            chw_buf.resize(chunk_n * per_img, 0.0_f32);

            for (offset, pno) in (p_start..p_end).enumerate() {
                let t_r = Instant::now();
                let (disp_w, disp_h, _rot) =
                    handle.page_geometry(pno).map_err(|e| e.to_string())?;
                let sx = BACKBONE_INPUT_W as f64 / disp_w.max(1.0);
                let sy = BACKBONE_INPUT_H as f64 / disp_h.max(1.0);
                let scale = sx.min(sy);
                let bm = handle
                    .render_page_bgr(pno, scale, true)
                    .map_err(|e| e.to_string())?;
                render_us += t_r.elapsed().as_micros();
                dims.push((bm.width, bm.height));

                let t_pp = Instant::now();
                let dst = &mut chw_buf[offset * per_img..(offset + 1) * per_img];
                preprocess_rgb_to_chw(
                    &bm.bytes,
                    bm.width as usize,
                    bm.height as usize,
                    bm.stride as usize,
                    dst,
                )
                .map_err(|e| e.to_string())?;
                preprocess_us += t_pp.elapsed().as_micros();
            }

            let t_o = Instant::now();
            let feats = backbone
                .run_chw_batch(&chw_buf[..chunk_n * per_img], chunk_n, batch_size)
                .map_err(|e| e.to_string())?;
            ort_us += t_o.elapsed().as_micros();

            for (offset, feat) in feats.into_iter().enumerate() {
                let page_num = p_start + offset + 1;
                let (rw, rh) = dims[offset];
                if features_out.is_some() {
                    for &v in &feat.data {
                        raw_dump.extend_from_slice(&v.to_le_bytes());
                    }
                }
                pages_out.push(summarize_feature_map(page_num, &feat, rw, rh));
                backbone.cache_feature_map(page_num, feat);
            }
            p_start = p_end;
        }
        drop(handle);

        let features_out_str = if let Some(ref fout) = features_out {
            fs::write(fout, &raw_dump)
                .map_err(|e| format!("Failed writing {}: {e}", fout.display()))?;
            Some(fout.display().to_string())
        } else {
            None
        };

        let total_us = t_total.elapsed().as_micros();
        Some(VisionOutput {
            pdf_path: pdf.display().to_string(),
            page_count,
            batch_size,
            dynamic_batch: backbone.supports_dynamic_batch(),
            ort_version: backbone.ort_version().to_string(),
            ort_path: backbone.ort_path().to_string(),
            cache_len: backbone.cache_len(),
            cache_capacity: backbone.cache_capacity(),
            ort_load_us,
            pdfium_open_us,
            render_us,
            preprocess_us,
            ort_us,
            total_us,
            features_out: features_out_str,
            pages: pages_out,
        })
    } else {
        None
    };

    let out = ShadowArbiterOutput {
        model_dir: model_dir.display().to_string(),
        npz_key_count,
        npz_load_us,
        heads_loaded,
        heads_eval_us,
        head_results,
        pca_results,
        tfidf_results,
        mc_stacker_result,
        roi_align_result,
        vision,
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "npz_keys={} npz_load_us={} heads={}",
            out.npz_key_count,
            out.npz_load_us,
            out.heads_loaded.len()
        );
        if let Some(ev) = out.heads_eval_us {
            println!("heads_eval_us={ev}");
        }
        if let Some(ref v) = out.vision {
            println!(
                "vision pages={} ort={} dynamic_batch={} render_us={} preprocess_us={} ort_us={} total_us={} cache={}/{}",
                v.page_count,
                v.ort_version,
                v.dynamic_batch,
                v.render_us,
                v.preprocess_us,
                v.ort_us,
                v.total_us,
                v.cache_len,
                v.cache_capacity
            );
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct AssocGroupingCase {
    #[serde(default)]
    case_id: Option<String>,
    #[serde(default = "default_page_one")]
    page: i32,
    #[serde(default)]
    assets: Vec<AssetProposal>,
    #[serde(default)]
    profiles: BTreeMap<String, ObjectProfile>,
    #[serde(default)]
    pair_edges: Vec<PairEdgeScore>,
    #[serde(default)]
    captions: Vec<CaptionUnit>,
    #[serde(default)]
    max_nodes: Option<usize>,
    #[serde(default = "default_merge_threshold")]
    merge_threshold: f64,
    #[serde(default)]
    geo_boost_weight: f64,
}

fn default_page_one() -> i32 {
    1
}

fn default_merge_threshold() -> f64 {
    DEFAULT_MERGE_THRESHOLD
}

#[derive(Debug, Default, Deserialize)]
struct ShadowAssocInput {
    #[serde(default)]
    grouping_cases: Vec<AssocGroupingCase>,
    #[serde(default)]
    caption_texts: Vec<String>,
    #[serde(default)]
    pair_captions: Vec<CaptionUnit>,
    #[serde(default)]
    pair_clusters: Vec<ObjectCluster>,
    #[serde(default)]
    figure_inventory: Option<FigureInventory>,
    #[serde(default)]
    table_inventory: Option<TableInventory>,
    #[serde(default)]
    structured_blocks: Vec<StructuredBlock>,
    #[serde(default)]
    resolve_conflicts: bool,
}

#[derive(Debug, Serialize)]
struct AssocGroupingResult {
    #[serde(skip_serializing_if = "Option::is_none")]
    case_id: Option<String>,
    max_nodes: usize,
    clusters: Vec<ObjectCluster>,
    elapsed_us: u128,
}

#[derive(Debug, Serialize)]
struct ShadowAssocOutput {
    max_nodes: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    grouping_results: Vec<AssocGroupingResult>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    parsed_captions: Vec<Option<CaptionRef>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    figure_inventory: Option<FigureInventory>,
    #[serde(skip_serializing_if = "Option::is_none")]
    table_inventory: Option<TableInventory>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    conflict_resolutions: Vec<ConflictResolution>,
    #[serde(skip_serializing_if = "Option::is_none")]
    writebacks: Option<WritebackReport>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    structured_blocks: Vec<StructuredBlock>,
    grouping_elapsed_us: u128,
    caption_elapsed_us: u128,
    writeback_elapsed_us: u128,
    elapsed_us: u128,
}

fn cmd_shadow_assoc(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("shadow-assoc requires <input.json>".to_string());
    }
    let input_path = PathBuf::from(&args[0]);
    let mut cli_max_nodes: Option<usize> = None;
    let mut as_json = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--max-nodes" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--max-nodes requires an integer".to_string())?;
                cli_max_nodes = Some(
                    val.parse::<usize>()
                        .map_err(|e| format!("Invalid --max-nodes `{val}`: {e}"))?
                        .max(1),
                );
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => return Err(format!("Unknown flag for shadow-assoc: {other}")),
        }
    }

    let raw = fs::read_to_string(&input_path)
        .map_err(|e| format!("Failed reading {}: {e}", input_path.display()))?;
    let input: ShadowAssocInput = serde_json::from_str(&raw)
        .map_err(|e| format!("Invalid JSON in {}: {e}", input_path.display()))?;

    let default_max_nodes = cli_max_nodes.unwrap_or(DEFAULT_MAX_NODES_PARITY);
    let t_total = Instant::now();

    let t_grp = Instant::now();
    let mut grouping_results = Vec::with_capacity(input.grouping_cases.len());
    for case in input.grouping_cases {
        let max_nodes = cli_max_nodes
            .or(case.max_nodes)
            .unwrap_or(default_max_nodes)
            .max(1);
        let opts = GroupOptions {
            max_nodes,
            merge_threshold: case.merge_threshold,
            geo_boost_weight: case.geo_boost_weight,
        };
        let tc = Instant::now();
        let clusters = group_page_assets(
            case.page,
            &case.assets,
            &case.profiles,
            &case.pair_edges,
            &case.captions,
            opts,
        );
        grouping_results.push(AssocGroupingResult {
            case_id: case.case_id,
            max_nodes,
            clusters,
            elapsed_us: tc.elapsed().as_micros(),
        });
    }
    let grouping_elapsed_us = t_grp.elapsed().as_micros();

    let t_cap = Instant::now();
    let parsed_captions: Vec<Option<CaptionRef>> = input
        .caption_texts
        .iter()
        .map(|s| parse_caption_ref(s))
        .collect();
    let mut fig_inv = input.figure_inventory;
    let mut tbl_inv = input.table_inventory;
    if !input.pair_captions.is_empty() || !input.pair_clusters.is_empty() {
        let paired = pair_captions_to_objects(&input.pair_captions, &input.pair_clusters);
        if fig_inv.is_none() {
            fig_inv = Some(paired.figure_inventory);
        }
        if tbl_inv.is_none() {
            tbl_inv = Some(paired.table_inventory);
        }
    }
    let caption_elapsed_us = t_cap.elapsed().as_micros();

    let t_wb = Instant::now();
    let mut blocks = input.structured_blocks;
    let mut conflict_resolutions = Vec::new();
    let mut writebacks = None;
    if let (Some(ref mut fi), Some(ref mut ti)) = (&mut fig_inv, &mut tbl_inv) {
        if input.resolve_conflicts {
            conflict_resolutions = resolve_media_asset_conflicts(fi, ti, &mut blocks);
        }
        if !blocks.is_empty() {
            writebacks = Some(apply_object_writebacks(&mut blocks, fi, ti));
        }
    }
    let writeback_elapsed_us = t_wb.elapsed().as_micros();

    let out = ShadowAssocOutput {
        max_nodes: default_max_nodes,
        grouping_results,
        parsed_captions,
        figure_inventory: fig_inv,
        table_inventory: tbl_inv,
        conflict_resolutions,
        writebacks,
        structured_blocks: blocks,
        grouping_elapsed_us,
        caption_elapsed_us,
        writeback_elapsed_us,
        elapsed_us: t_total.elapsed().as_micros(),
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "grouping_cases={} parsed_captions={} conflicts={} writebacks={} elapsed_us={}",
            out.grouping_results.len(),
            out.parsed_captions.len(),
            out.conflict_resolutions.len(),
            out.writebacks
                .as_ref()
                .map(|w| w.applied_count)
                .unwrap_or(0),
            out.elapsed_us
        );
    }
    Ok(())
}

#[derive(Debug, Serialize)]
struct ShadowExportOutput {
    doc_id: String,
    output_dir: String,
    format: String,
    result_hash: String,
    consistency_passed: bool,
    consistency_errors: Vec<String>,
    consistency_warnings: Vec<String>,
    health_overall: String,
    readiness_status: String,
    markdown_bytes: usize,
    files_written: Vec<String>,
    leaked_inner_text: bool,
    elapsed_us: u128,
}

fn cmd_shadow_export(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("shadow-export requires <input.json> --output <dir>".to_string());
    }
    let input_path = PathBuf::from(&args[0]);
    let mut output_dir: Option<PathBuf> = None;
    let mut format = "gfm".to_string();
    let mut as_json = false;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--output" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--output requires a directory path".to_string())?;
                output_dir = Some(PathBuf::from(val));
                i += 2;
            }
            "--format" => {
                let val = args
                    .get(i + 1)
                    .ok_or_else(|| "--format requires gfm or obsidian".to_string())?;
                match val.as_str() {
                    "gfm" | "obsidian" => format = val.clone(),
                    other => {
                        return Err(format!(
                            "Invalid --format `{other}`; expected `gfm` or `obsidian`"
                        ));
                    }
                }
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => return Err(format!("Unknown flag for shadow-export: {other}")),
        }
    }

    let out_dir = output_dir.ok_or_else(|| "shadow-export requires --output <dir>".to_string())?;
    let raw = fs::read_to_string(&input_path)
        .map_err(|e| format!("Failed reading {}: {e}", input_path.display()))?;
    let doc: ResolvedDocument = serde_json::from_str(&raw).map_err(|e| {
        format!(
            "Invalid ResolvedDocument JSON in {}: {e}",
            input_path.display()
        )
    })?;

    let render_options = RenderOptions {
        obsidian_embeds: format == "obsidian",
        ..RenderOptions::default()
    };
    let page_count = doc
        .blocks
        .iter()
        .map(|b| b.page.max(0) as usize)
        .max()
        .unwrap_or(0);

    let t0 = Instant::now();
    let render_output = render_fulltext_markdown(&doc, &render_options);
    let markdown_bytes = render_output.markdown.len();
    let (_health_summary, _health_json) =
        build_health_report(&doc, &render_output.markdown, page_count, "hybrid", &[]);
    let pre_audit = audit_bundle_consistency(&doc, &render_output, None);
    let leaked_inner_text = render_output
        .emitted_block_events
        .iter()
        .any(|e| e.role == "figure_inner_text")
        || pre_audit.errors.iter().any(|e| {
            e.contains("inner_text_leaked_to_export") || e.contains("inner_text_verbatim_leak")
        });

    let bundle_opts = BundleWriteOptions {
        page_count,
        render_options,
        ..BundleWriteOptions::default()
    };
    let res = write_document_bundle(&out_dir, &doc, &bundle_opts).map_err(|e| e.to_string())?;
    let elapsed_us = t0.elapsed().as_micros();

    let out = ShadowExportOutput {
        doc_id: res.doc_id,
        output_dir: out_dir.display().to_string(),
        format,
        result_hash: res.result_hash,
        consistency_passed: res.consistency.passed && pre_audit.passed,
        consistency_errors: res.consistency.errors,
        consistency_warnings: res.consistency.warnings,
        health_overall: res.health.overall_status,
        readiness_status: res.readiness.status.as_str().to_string(),
        markdown_bytes,
        files_written: res.files_written,
        leaked_inner_text,
        elapsed_us,
    };

    if as_json {
        println!(
            "{}",
            serde_json::to_string(&out).map_err(|e| e.to_string())?
        );
    } else {
        println!(
            "doc_id={} format={} result_hash={} consistency_passed={} markdown_bytes={} leaked_inner_text={} elapsed_us={}",
            out.doc_id,
            out.format,
            out.result_hash,
            out.consistency_passed,
            out.markdown_bytes,
            out.leaked_inner_text,
            out.elapsed_us
        );
    }
    Ok(())
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() {
        usage();
        process::exit(2);
    }

    let res = match args[0].as_str() {
        "--version" | "-V" | "version" => {
            println!("paperforge-ocr-rs {VERSION}");
            Ok(())
        }
        "doctor" => {
            let as_json = args.iter().skip(1).any(|a| a == "--json");
            cmd_doctor(as_json)
        }
        "providers" => {
            let as_json = args.iter().skip(1).any(|a| a == "--json");
            cmd_providers(as_json)
        }
        "parse" => {
            if args.iter().skip(1).any(|a| a == "--help" || a == "-h") {
                parse_usage();
                process::exit(0);
            }
            match pipeline::parse_parse_args(&args[1..]).and_then(|pa| pipeline::cmd_parse(&pa)) {
                Ok(exit) => process::exit(exit.code()),
                Err(err) => Err(err),
            }
        }
        "rebuild" => {
            if args.iter().skip(1).any(|a| a == "--help" || a == "-h") {
                rebuild_usage();
                process::exit(0);
            }
            match pipeline::parse_rebuild_args(&args[1..]).and_then(|ra| pipeline::cmd_rebuild(&ra))
            {
                Ok(exit) => process::exit(exit.code()),
                Err(err) => Err(err),
            }
        }
        "hash" => {
            if args.len() < 2 {
                usage();
                process::exit(2);
            }
            let as_json = args.iter().skip(2).any(|a| a == "--json");
            cmd_hash(Path::new(&args[1]), as_json)
        }
        "shadow-layout" => {
            if args.len() < 2 {
                usage();
                process::exit(2);
            }
            cmd_shadow_layout(Path::new(&args[1]))
        }
        "shadow-evidence" => cmd_shadow_evidence(&args[1..]),
        "shadow-arbiter" => cmd_shadow_arbiter(&args[1..]),
        "shadow-assoc" => cmd_shadow_assoc(&args[1..]),
        "shadow-export" => cmd_shadow_export(&args[1..]),
        "-h" | "--help" | "help" => {
            usage();
            Ok(())
        }
        other => Err(format!("Unknown subcommand: {other}")),
    };

    if let Err(err) = res {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
