//! `paperforge-ocr-rs` CLI (Phase R0): version, doctor, bundle hash, and shadow layout/Viterbi.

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
        "Usage:\n  paperforge-ocr-rs --version\n  paperforge-ocr-rs doctor [--json]\n  paperforge-ocr-rs hash <bundle_dir> [--json]\n  paperforge-ocr-rs shadow-layout <input.json> [--json]"
    );
}

fn cmd_doctor(as_json: bool) -> Result<(), String> {
    let manifest_val = load_engine_manifest_json().map_err(|e| e.to_string())?;
    let engine_version = manifest_val["engine_version"]
        .as_str()
        .unwrap_or("unknown")
        .to_string();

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
        "phase": "R0",
        "os": env::consts::OS,
        "arch": env::consts::ARCH,
        "crates": [
            "paperforge-ocr-ir",
            "paperforge-ocr-core",
            "paperforge-ocr-layout",
            "paperforge-ocr-cli"
        ],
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
            "paperforge-ocr-rs {VERSION} (engine {engine_version}, phase R0, {}/{})",
            env::consts::OS,
            env::consts::ARCH
        );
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
