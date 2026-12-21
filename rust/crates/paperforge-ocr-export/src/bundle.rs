//! Atomic `DocumentBundle` L5 projection writer with deterministic canonical JSON,
//! Windows-safe `replace_with_retry`, and byte-exact `result-hash.txt`.

use std::path::{Path, PathBuf};

use paperforge_ocr_core::{
    compute_result_hash, dump_canonical_json, dump_canonical_jsonl, write_text_atomic, CoreError,
};
use paperforge_ocr_ir::{ConsistencyReport, HealthSummary, ResolvedDocument, IR_SCHEMA_VERSION};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use thiserror::Error;

use crate::markdown::{
    build_render_map, build_role_index, build_structure_tree, render_fulltext_markdown,
    role_wire_name, RenderOptions,
};
use crate::quality::{
    audit_bundle_consistency, build_health_report, evaluate_readiness, ReadinessEvaluation,
};

/// Bundle schema version matching `paperforge_ocr.storage.bundle.BUNDLE_SCHEMA_VERSION`.
pub const BUNDLE_SCHEMA_VERSION: &str = "2.0.0";

/// Errors produced when writing a `DocumentBundle`.
#[derive(Debug, Error)]
pub enum BundleError {
    #[error("Core bundle error: {0}")]
    Core(#[from] CoreError),
    #[error("JSON serialization error: {0}")]
    Json(#[from] serde_json::Error),
    #[error("Failed to compute result-hash.txt: required artifact missing in {0}")]
    MissingHashArtifact(PathBuf),
}

/// Options controlling `write_document_bundle` output metadata and rendering flavor.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct BundleWriteOptions {
    pub page_count: usize,
    pub ml_mode: String,
    pub degradations: Vec<String>,
    pub provider_name: String,
    pub provider_version: String,
    pub raw_hash: String,
    #[serde(default)]
    pub pdf_fingerprint: Option<String>,
    pub check_assets_on_disk: bool,
    pub render_options: RenderOptions,
}

impl Default for BundleWriteOptions {
    fn default() -> Self {
        Self {
            page_count: 0,
            ml_mode: "hybrid".to_string(),
            degradations: Vec::new(),
            provider_name: "paperforge-ocr".to_string(),
            provider_version: env!("CARGO_PKG_VERSION").to_string(),
            raw_hash: String::new(),
            pdf_fingerprint: None,
            check_assets_on_disk: false,
            render_options: RenderOptions::default(),
        }
    }
}

/// Summary returned after atomically committing a `DocumentBundle`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BundleWriteResult {
    pub doc_id: String,
    pub bundle_dir: PathBuf,
    pub result_hash: String,
    pub files_written: Vec<String>,
    pub health: HealthSummary,
    pub readiness: ReadinessEvaluation,
    pub consistency: ConsistencyReport,
}

fn structured_block_rows(doc: &ResolvedDocument) -> Vec<Value> {
    doc.blocks
        .iter()
        .map(|b| {
            json!({
                "doc_id": doc.doc_id,
                "block_id": b.block_id,
                "page": b.page,
                "text": b.text,
                "bbox": b.bbox,
                "role": role_wire_name(b.role),
                "zone": b.zone,
                "reading_order": b.reading_order,
                "_object_owner_id": b.owner_id,
                "_object_owner_family": b.owner_family,
                "_object_association_reason": b.association_reason,
                "_object_consumed": b.consumed,
                "heading_level": b.heading_level,
                "confidence": b.confidence,
            })
        })
        .collect()
}

fn figure_inventory_json(doc: &ResolvedDocument) -> Value {
    let matched: Vec<Value> = doc
        .figures
        .iter()
        .map(|f| {
            json!({
                "figure_id": f.figure_id,
                "figure_number": f.figure_number,
                "page": f.page,
                "legend_block_id": f.legend_block_id,
                "asset_block_ids": f.asset_block_ids,
                "inner_text_block_ids": f.inner_text_block_ids,
                "text": f.caption_text,
                "crop_bbox": f.crop_bbox,
                "image_path": f.image_path,
                "association_status": f.status,
                "confidence": f.confidence,
            })
        })
        .collect();
    json!({
        "matched_figures": matched,
        "ledger_snapshot": doc.ledger,
    })
}

fn table_inventory_json(doc: &ResolvedDocument) -> Value {
    let tables: Vec<Value> = doc
        .tables
        .iter()
        .map(|t| {
            json!({
                "table_id": t.table_id,
                "table_number": t.table_number,
                "page": t.page,
                "caption_block_id": t.caption_block_id,
                "asset_block_ids": t.asset_block_ids,
                "caption_text": t.caption_text,
                "crop_bbox": t.crop_bbox,
                "image_path": t.image_path,
                "assistive_text": t.html_content.clone().unwrap_or_default(),
                "has_asset": !t.asset_block_ids.is_empty() || t.crop_bbox.is_some(),
                "status": t.status,
                "confidence": t.confidence,
            })
        })
        .collect();
    json!({
        "tables": tables,
    })
}

/// Atomically write all L4/L5 `DocumentBundle` artifacts plus `bundle.manifest.json`
/// and byte-exact `result-hash.txt` (computed via `paperforge_ocr_core::compute_result_hash`).
///
/// Every file is written via sibling temp file + `sync_all` + `replace_with_retry` so
/// Windows AV/indexer locks never corrupt existing committed bundles.
pub fn write_document_bundle(
    bundle_dir: &Path,
    doc: &ResolvedDocument,
    options: &BundleWriteOptions,
) -> Result<BundleWriteResult, BundleError> {
    let mut files_written: Vec<String> = Vec::new();
    let mut write_rel = |rel: &str, content: &str| -> Result<(), BundleError> {
        let target = bundle_dir.join(rel);
        write_text_atomic(&target, content)?;
        files_written.push(rel.to_string());
        Ok(())
    };

    let inferred_pages = doc
        .blocks
        .iter()
        .map(|b| b.page.max(0) as usize)
        .max()
        .unwrap_or(0);
    let page_count = options.page_count.max(inferred_pages);

    // 1. Render L5 projections
    let render_output = render_fulltext_markdown(doc, &options.render_options);
    let render_map = build_render_map(&render_output);
    let role_index = build_role_index(doc);
    let structure_tree = build_structure_tree(doc, &render_output);

    // 2. Write derived IR & canonical RESULT_HASH_ARTIFACTS inputs
    let block_rows = structured_block_rows(doc);
    write_rel(
        "derived/blocks.structured.jsonl",
        &dump_canonical_jsonl(&block_rows)?,
    )?;
    write_rel(
        "derived/figure_inventory.json",
        &dump_canonical_json(&figure_inventory_json(doc))?,
    )?;
    write_rel(
        "derived/table_inventory.json",
        &dump_canonical_json(&table_inventory_json(doc))?,
    )?;
    write_rel("derived/resolved_document.json", &dump_canonical_json(doc)?)?;
    if !doc.decisions.is_empty() {
        write_rel(
            "derived/decisions.jsonl",
            &dump_canonical_jsonl(&doc.decisions)?,
        )?;
    }

    // 3. Write L5 exports (plus backward-compatible root fulltext.md)
    write_rel("exports/fulltext.md", &render_output.markdown)?;
    write_rel("fulltext.md", &render_output.markdown)?;
    write_rel(
        "exports/render-map.json",
        &dump_canonical_json(&render_map)?,
    )?;
    write_rel(
        "exports/role-index.json",
        &dump_canonical_json(&role_index)?,
    )?;
    write_rel(
        "exports/structure-tree.json",
        &dump_canonical_json(&structure_tree)?,
    )?;

    // 4. Compute & write quality reports
    let (health_summary, health_json) = build_health_report(
        doc,
        &render_output.markdown,
        page_count,
        &options.ml_mode,
        &options.degradations,
    );
    let fulltext_chars = render_output.markdown.chars().count();
    let readiness = evaluate_readiness(&health_json, doc, fulltext_chars);
    let asset_check_dir = if options.check_assets_on_disk {
        Some(bundle_dir)
    } else {
        None
    };
    let consistency = audit_bundle_consistency(doc, &render_output, asset_check_dir);

    write_rel("quality/health.json", &dump_canonical_json(&health_json)?)?;
    write_rel(
        "quality/readiness.json",
        &dump_canonical_json(&readiness.to_json_value())?,
    )?;
    write_rel(
        "quality/consistency.json",
        &dump_canonical_json(&consistency)?,
    )?;

    // 5. Compute byte-exact result-hash.txt over the 7 canonical artifacts
    let result_hash = compute_result_hash(bundle_dir)?
        .ok_or_else(|| BundleError::MissingHashArtifact(bundle_dir.to_path_buf()))?;

    // 6. Write bundle.manifest.json and result-hash.txt last
    let manifest = json!({
        "schema_version": BUNDLE_SCHEMA_VERSION,
        "ir_schema_version": IR_SCHEMA_VERSION,
        "doc_id": doc.doc_id,
        "engine": "paperforge-ocr-rust",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "provider_name": options.provider_name,
        "provider_version": options.provider_version,
        "raw_hash": options.raw_hash,
        "result_hash": result_hash,
        "page_count": page_count,
        "block_count": doc.blocks.len(),
        "figure_count": doc.figures.len(),
        "table_count": doc.tables.len(),
        "health_overall": health_summary.overall_status,
        "readiness_status": readiness.status.as_str(),
        "consistency_passed": consistency.passed,
    });
    write_rel("bundle.manifest.json", &dump_canonical_json(&manifest)?)?;
    // Backward-compatible root meta.json for legacy Python / daemon readers.
    let pdf_fp = options
        .pdf_fingerprint
        .as_deref()
        .map(str::trim)
        .unwrap_or("");
    let meta = json!({
        "status": "done",
        "ocr_status": "done",
        "pipeline_version": env!("CARGO_PKG_VERSION"),
        "engine": "paperforge-ocr-rs",
        "engine_version": env!("CARGO_PKG_VERSION"),
        "provider": options.provider_name,
        "pdf_fingerprint": pdf_fp,
        "raw_version": {
            "pdf_fingerprint": pdf_fp,
        },
        "page_count": page_count,
        "block_count": doc.blocks.len(),
        "figure_count": doc.figures.len(),
        "table_count": doc.tables.len(),
        "result_hash": result_hash,
    });
    write_rel("meta.json", &dump_canonical_json(&meta)?)?;
    write_rel("result-hash.txt", &format!("{result_hash}\n"))?;

    files_written.sort();

    Ok(BundleWriteResult {
        doc_id: doc.doc_id.clone(),
        bundle_dir: bundle_dir.to_path_buf(),
        result_hash,
        files_written,
        health: health_summary,
        readiness,
        consistency,
    })
}
