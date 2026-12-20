//! `paperforge-ocr-rs` CLI (Phase R1): version, doctor, bundle hash, shadow layout/Viterbi,
//! and shadow PDFium L2 evidence extraction + binary cache.

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;
use std::time::Instant;

use paperforge_ocr_core::{
    compute_result_hash, default_model_dir, dump_canonical_json, load_engine_manifest_json,
    load_model_manifest, verify_model_bundle, RESULT_HASH_ARTIFACTS,
};
use paperforge_ocr_evidence::{
    compute_pdf_fingerprint, probe_pdfium_library, read_evidence_cache, write_evidence_cache,
    CachedEvidenceBundle, ExtractOptions, PdfiumBackend, DEFAULT_MAX_FORM_DEPTH,
};
use paperforge_ocr_ir::BBox;
use paperforge_ocr_layout::{decode_macro_zones, xy_cut_plus_order_ids, LayoutBlock};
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
        "Usage:\n  paperforge-ocr-rs --version\n  paperforge-ocr-rs doctor [--json]\n  paperforge-ocr-rs hash <bundle_dir> [--json]\n  paperforge-ocr-rs shadow-layout <input.json> [--json]\n  paperforge-ocr-rs shadow-evidence <pdf_path> [--pdfium-lib <path>] [--cache <path>] [--max-form-depth N] [--json]"
    );
}

fn cmd_doctor(as_json: bool) -> Result<(), String> {
    let manifest_val = load_engine_manifest_json().map_err(|e| e.to_string())?;
    let engine_version = manifest_val["engine_version"]
        .as_str()
        .unwrap_or("unknown")
        .to_string();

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

    // Optional model manifest verification when env var or bundled path exists.
    let mut model_report = None;
    let model_manifest_candidates: Vec<PathBuf> = [
        env::var_os("PAPERFORGE_OCR_MODEL_MANIFEST").map(PathBuf::from),
        Some(PathBuf::from(
            "src/paperforge_ocr/arbiter/models/manifest.json",
        )),
        Some(PathBuf::from(
            "../src/paperforge_ocr/arbiter/models/manifest.json",
        )),
    ]
    .into_iter()
    .flatten()
    .collect();

    for cand in model_manifest_candidates {
        if cand.is_file() {
            if let Ok(mm) = load_model_manifest(&cand) {
                let model_dir = default_model_dir(&mm.bundle_version)
                    .filter(|p| p.is_dir())
                    .or_else(|| cand.parent().map(Path::to_path_buf));
                if let Some(dir) = model_dir {
                    model_report = verify_model_bundle(&mm, &dir).ok();
                }
            }
            break;
        }
    }

    let report = serde_json::json!({
        "binary": "paperforge-ocr-rs",
        "version": VERSION,
        "engine_version": engine_version,
        "phase": "R1",
        "os": env::consts::OS,
        "arch": env::consts::ARCH,
        "crates": [
            "paperforge-ocr-ir",
            "paperforge-ocr-core",
            "paperforge-ocr-layout",
            "paperforge-ocr-evidence",
            "paperforge-ocr-cli"
        ],
        "pdfium_available": pdfium_available,
        "pdfium_path": pdfium_path,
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
            "paperforge-ocr-rs {VERSION} (engine {engine_version}, phase R1, {}/{})",
            env::consts::OS,
            env::consts::ARCH
        );
        println!("pdfium_available: {pdfium_available}");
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
