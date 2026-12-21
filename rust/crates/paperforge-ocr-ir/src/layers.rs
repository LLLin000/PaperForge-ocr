//! 5-Layer Frozen Intermediate Representation (IR) for PaperForge-ocr.
//!
//! Layers:
//! - L1 Observation: `RawBlock`, `RawPage`, `RawDocument`
//! - L2 Evidence: `PdfCharSpan`, `PdfLineEvidence`, `VectorRule`, `VectorRect`,
//!   `PageVectorLayout`, `PdfNativeHints`, `DocumentBlueprint`,
//!   `PageEvidence`, `DocumentEvidence`
//! - L3 Candidate: `RoleScore`, `RoleCandidate`, `ClaimProposal`, `LayoutOrderCandidate`
//! - L4 Decision: `BlockRole`, `MacroZone`, `ResolvedBlock`, `ResolvedFigure`,
//!   `ResolvedTable`, `DecisionRecord`, `OwnershipLedgerSnapshot`,
//!   `ResolvedDocument`
//! - L5 Projection: `MarkdownExport`, `ReaderFigureProjection`, `HealthSummary`,
//!   `ConsistencyReport`

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::geometry::SpaceBBox;

/// Default schema version matching Python `RawDocument` / `ResolvedDocument`.
pub const IR_SCHEMA_VERSION: &str = "2.0.0";

fn default_schema_version() -> String {
    IR_SCHEMA_VERSION.to_string()
}

fn default_direction() -> [f64; 2] {
    [1.0, 0.0]
}

fn default_line_source() -> String {
    "pdf_span_line".to_string()
}

fn default_orientation_h() -> String {
    "h".to_string()
}

fn default_stroke_width() -> f64 {
    0.5
}

fn default_true() -> bool {
    true
}

fn default_ml_source() -> String {
    "ml".to_string()
}

fn default_layout_method() -> String {
    "xy_cut_plus".to_string()
}

fn default_matched() -> String {
    "matched".to_string()
}

fn default_one() -> f64 {
    1.0
}

fn default_ml_mode() -> String {
    "hybrid".to_string()
}

fn default_green() -> String {
    "green".to_string()
}

// ─────────────────────────────────────────────────────────────────────────────
// L1 Observation (Immutable)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawBlock {
    pub block_id: String,
    pub page: i32,
    pub text: String,
    pub raw_label: String,
    pub raw_order: i32,
    pub bbox: SpaceBBox,
    #[serde(default)]
    pub raw_bbox: Option<SpaceBBox>,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub extra: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawPage {
    pub page: i32,
    pub width: f64,
    pub height: f64,
    #[serde(default)]
    pub blocks: Vec<RawBlock>,
    #[serde(default)]
    pub rotation: i32,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawDocument {
    pub doc_id: String,
    pub provider_name: String,
    pub provider_version: String,
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub raw_hash: String,
    #[serde(default)]
    pub pages: Vec<RawPage>,
    #[serde(default)]
    pub metadata: BTreeMap<String, Value>,
}

impl RawDocument {
    pub fn all_blocks(&self) -> Vec<&RawBlock> {
        self.pages.iter().flat_map(|p| p.blocks.iter()).collect()
    }
}

// ─────────────────────────────────────────────────────────────────────────────
// L2 Evidence
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PdfCharSpan {
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub size: f64,
    #[serde(default)]
    pub font: String,
    #[serde(default)]
    pub flags: i32,
    #[serde(default)]
    pub color: i64,
    #[serde(default)]
    pub bbox: Option<SpaceBBox>,
    #[serde(default)]
    pub direction: Option<[f64; 2]>,
    #[serde(default)]
    pub wmode: i32,
    #[serde(default)]
    pub is_bold: bool,
    #[serde(default)]
    pub is_italic: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PdfLineEvidence {
    pub page: i32,
    pub text: String,
    pub bbox: SpaceBBox,
    #[serde(default)]
    pub source_bbox_pdf: Option<SpaceBBox>,
    #[serde(default = "default_direction")]
    pub direction: [f64; 2],
    #[serde(default = "default_line_source")]
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRule {
    pub page: i32,
    pub bbox: SpaceBBox,
    #[serde(default = "default_orientation_h")]
    pub orientation: String,
    #[serde(default = "default_stroke_width")]
    pub stroke_width: f64,
    #[serde(default)]
    pub is_dashed: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct VectorRect {
    pub page: i32,
    pub bbox: SpaceBBox,
    #[serde(default)]
    pub is_filled: bool,
    #[serde(default = "default_true")]
    pub is_stroked: bool,
    #[serde(default)]
    pub fill_color: Option<i64>,
    #[serde(default)]
    pub stroke_color: Option<i64>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PageVectorLayout {
    pub page: i32,
    #[serde(default)]
    pub h_rules: Vec<VectorRule>,
    #[serde(default)]
    pub v_rules: Vec<VectorRule>,
    #[serde(default)]
    pub rects: Vec<VectorRect>,
    #[serde(default)]
    pub table_bands: Vec<SpaceBBox>,
    #[serde(default)]
    pub header_rules: Vec<VectorRule>,
    #[serde(default)]
    pub figure_frames: Vec<SpaceBBox>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct PdfNativeHints {
    #[serde(default)]
    pub toc_entries: Vec<(i32, String, i32)>,
    #[serde(default)]
    pub toc_is_flat: bool,
    #[serde(default)]
    pub fig_anchor_pages: BTreeMap<i32, i32>,
    #[serde(default)]
    pub table_anchor_pages: BTreeMap<i32, i32>,
    #[serde(default)]
    pub fig_dest_pages: BTreeSet<i32>,
    #[serde(default)]
    pub table_dest_pages: BTreeSet<i32>,
    #[serde(default)]
    pub ref_anchor_page: Option<i32>,
    #[serde(default)]
    pub repeating_small_xref_boxes: BTreeMap<i32, Vec<SpaceBBox>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct DocumentBlueprint {
    #[serde(default)]
    pub total_pages: i32,
    #[serde(default)]
    pub body_font_size: f64,
    #[serde(default)]
    pub body_font_family: String,
    #[serde(default)]
    pub caption_font_size: f64,
    #[serde(default)]
    pub caption_style_distinct: bool,
    #[serde(default)]
    pub ref_start_page: Option<i32>,
    #[serde(default)]
    pub running_header_keys: BTreeSet<(i32, String)>,
    #[serde(default)]
    pub running_footer_keys: BTreeSet<(i32, String)>,
    #[serde(default)]
    pub watermark_keys: BTreeSet<(i32, String)>,
    #[serde(default)]
    pub formula_connector_keys: BTreeSet<(i32, String)>,
    #[serde(default)]
    pub non_figure_icon_keys: BTreeSet<(i32, String)>,
    #[serde(default)]
    pub cluster_role_priors: BTreeMap<String, BTreeMap<String, f64>>,
    #[serde(default)]
    pub page_zones: BTreeMap<i32, String>,
    #[serde(default)]
    pub native_hints: PdfNativeHints,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PageEvidence {
    pub page: i32,
    pub page_width_pt: f64,
    pub page_height_pt: f64,
    #[serde(default)]
    pub rotation: i32,
    #[serde(default)]
    pub spans_by_block: BTreeMap<String, Vec<PdfCharSpan>>,
    #[serde(default)]
    pub lines: Vec<PdfLineEvidence>,
    #[serde(default)]
    pub vector_layout: Option<PageVectorLayout>,
    #[serde(default)]
    pub visual_feature_ref: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DocumentEvidence {
    pub doc_id: String,
    #[serde(default)]
    pub pages: Vec<PageEvidence>,
    #[serde(default)]
    pub blueprint: DocumentBlueprint,
    #[serde(default)]
    pub native_hints: PdfNativeHints,
}

// ─────────────────────────────────────────────────────────────────────────────
// L3 Candidate
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleScore {
    pub role: String,
    pub score: f64,
    #[serde(default = "default_ml_source")]
    pub source: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoleCandidate {
    pub block_id: String,
    pub page: i32,
    pub seed_role: String,
    #[serde(default)]
    pub scores: Vec<RoleScore>,
    #[serde(default)]
    pub top_role: String,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub guardrail_locked: bool,
    #[serde(default)]
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ClaimProposal {
    pub pass_name: String,
    pub entity_family: String,
    #[serde(default)]
    pub entity_no: Option<i32>,
    pub claim_type: String,
    #[serde(default)]
    pub legend_block_ids: Vec<String>,
    #[serde(default)]
    pub asset_block_ids: Vec<String>,
    #[serde(default)]
    pub group_ids: Vec<String>,
    #[serde(default)]
    pub text_block_ids: Vec<String>,
    #[serde(default)]
    pub confidence: f64,
    #[serde(default)]
    pub evidence_rank: i32,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub diagnostics: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LayoutOrderCandidate {
    pub page: i32,
    #[serde(default)]
    pub ordered_block_ids: Vec<String>,
    #[serde(default = "default_col_count")]
    pub column_count: i32,
    #[serde(default)]
    pub region_boxes: Vec<SpaceBBox>,
    #[serde(default = "default_layout_method")]
    pub method: String,
}

fn default_col_count() -> i32 {
    1
}

// ─────────────────────────────────────────────────────────────────────────────
// L4 Decision (Final Committed State)
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlockRole {
    BodyParagraph,
    AbstractHeading,
    AbstractBody,
    SectionHeading,
    SubsectionHeading,
    SubSubsectionHeading,
    FigureCaption,
    TableCaption,
    FigureAsset,
    TableAsset,
    FigureInnerText,
    Formula,
    ReferenceHeading,
    ReferenceItem,
    BackmatterHeading,
    BackmatterBody,
    FrontmatterNoise,
    FrontmatterHeading,
    CalloutBox,
    PageHeader,
    PageFooter,
    Watermark,
    Footnote,
    Unknown,
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum MacroZone {
    Frontmatter,
    Abstract,
    #[default]
    Body,
    References,
    Backmatter,
    Appendix,
    Unknown,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedBlock {
    pub block_id: String,
    pub page: i32,
    pub text: String,
    pub bbox: SpaceBBox,
    pub role: BlockRole,
    #[serde(default)]
    pub zone: MacroZone,
    #[serde(default)]
    pub reading_order: i32,
    #[serde(default)]
    pub owner_id: Option<String>,
    #[serde(default)]
    pub owner_family: Option<String>,
    #[serde(default)]
    pub association_reason: Option<String>,
    #[serde(default)]
    pub consumed: bool,
    #[serde(default)]
    pub heading_level: Option<i32>,
    #[serde(default = "default_one")]
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedFigure {
    pub figure_id: String,
    #[serde(default)]
    pub figure_number: Option<i32>,
    pub page: i32,
    #[serde(default)]
    pub legend_block_id: Option<String>,
    #[serde(default)]
    pub asset_block_ids: Vec<String>,
    #[serde(default)]
    pub inner_text_block_ids: Vec<String>,
    #[serde(default)]
    pub caption_text: String,
    #[serde(default)]
    pub crop_bbox: Option<SpaceBBox>,
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default = "default_matched")]
    pub status: String,
    #[serde(default = "default_one")]
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedTable {
    pub table_id: String,
    #[serde(default)]
    pub table_number: Option<i32>,
    pub page: i32,
    #[serde(default)]
    pub caption_block_id: Option<String>,
    #[serde(default)]
    pub asset_block_ids: Vec<String>,
    #[serde(default)]
    pub caption_text: String,
    #[serde(default)]
    pub crop_bbox: Option<SpaceBBox>,
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default)]
    pub html_content: Option<String>,
    #[serde(default = "default_matched")]
    pub status: String,
    #[serde(default = "default_one")]
    pub confidence: f64,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DecisionRecord {
    pub block_id: String,
    pub page: i32,
    pub bbox: SpaceBBox,
    pub stage: String,
    #[serde(default)]
    pub old_role: Option<String>,
    #[serde(default)]
    pub new_role: Option<String>,
    pub reason: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub evidence: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct OwnershipLedgerSnapshot {
    #[serde(default)]
    pub asset_owners: BTreeMap<String, String>,
    #[serde(default)]
    pub reserved_groups: BTreeSet<String>,
    #[serde(default)]
    pub text_attachments: BTreeMap<String, Vec<String>>,
    #[serde(default)]
    pub conflict_count: i32,
    #[serde(default)]
    pub journal: Vec<BTreeMap<String, Value>>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolvedDocument {
    pub doc_id: String,
    #[serde(default = "default_schema_version")]
    pub schema_version: String,
    #[serde(default)]
    pub blocks: Vec<ResolvedBlock>,
    #[serde(default)]
    pub figures: Vec<ResolvedFigure>,
    #[serde(default)]
    pub tables: Vec<ResolvedTable>,
    #[serde(default)]
    pub decisions: Vec<DecisionRecord>,
    #[serde(default)]
    pub ledger: OwnershipLedgerSnapshot,
}

// ─────────────────────────────────────────────────────────────────────────────
// L5 Projection
// ─────────────────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MarkdownExport {
    pub doc_id: String,
    pub markdown: String,
    #[serde(default)]
    pub asset_refs: Vec<String>,
    #[serde(default)]
    pub block_count: usize,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReaderFigureProjection {
    pub figure_id: String,
    #[serde(default)]
    pub figure_number: Option<i32>,
    pub page: i32,
    pub caption_text: String,
    #[serde(default)]
    pub asset_block_ids: Vec<String>,
    #[serde(default)]
    pub image_path: Option<String>,
    #[serde(default = "default_matched")]
    pub completeness_status: String,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HealthSummary {
    pub doc_id: String,
    pub overall_status: String,
    #[serde(default = "default_ml_mode")]
    pub ml_mode: String,
    #[serde(default)]
    pub degradations: Vec<String>,
    #[serde(default = "default_green")]
    pub figure_status: String,
    #[serde(default = "default_green")]
    pub table_status: String,
    #[serde(default)]
    pub metrics: BTreeMap<String, Value>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConsistencyReport {
    pub doc_id: String,
    pub passed: bool,
    #[serde(default)]
    pub error_count: usize,
    #[serde(default)]
    pub warning_count: usize,
    #[serde(default)]
    pub errors: Vec<String>,
    #[serde(default)]
    pub warnings: Vec<String>,
}
