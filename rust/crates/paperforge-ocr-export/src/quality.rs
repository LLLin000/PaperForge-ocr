//! Health summary, 6-indicator readiness policy evaluation, and IR-native bundle
//! consistency auditor (including `figure_inner_text` non-leakage verification).

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use paperforge_ocr_ir::{
    BlockRole, ConsistencyReport, HealthSummary, ResolvedBlock, ResolvedDocument, ResolvedFigure,
    ResolvedTable,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::markdown::RenderOutput;

/// Readiness policy schema version matching Python `readiness.py`.
pub const READINESS_POLICY_VERSION: &str = "ocr_readiness_policy_v1";

/// Normalized indicator traffic-light status.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ReadinessStatus {
    Red,
    Unknown,
    Yellow,
    Green,
}

impl ReadinessStatus {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Red => "red",
            Self::Unknown => "unknown",
            Self::Yellow => "yellow",
            Self::Green => "green",
        }
    }

    pub const fn rank(self) -> u8 {
        match self {
            Self::Red => 0,
            Self::Unknown => 1,
            Self::Yellow => 2,
            Self::Green => 3,
        }
    }

    pub const fn score(self) -> f64 {
        match self {
            Self::Green => 1.0,
            Self::Yellow => 0.6,
            Self::Red => 0.2,
            Self::Unknown => 0.5,
        }
    }
}

/// Single normalized readiness indicator with applicability, signals, and evidence strings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QualityIndicator {
    pub status: ReadinessStatus,
    pub applicability: String,
    pub signals: BTreeMap<String, Value>,
    pub evidence: Vec<String>,
}

/// The 6 canonical readiness indicators matching `paperforge_ocr.quality.readiness`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadinessIndicators {
    pub rendered_text_integrity: QualityIndicator,
    pub body_reference_structure: QualityIndicator,
    pub figure_table_integrity: QualityIndicator,
    pub metadata_frontmatter_quality: QualityIndicator,
    pub confidence_and_fallbacks: QualityIndicator,
    pub abstract_structure: QualityIndicator,
}

/// Outcome of a single use-case readiness gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UseCaseGateResult {
    pub indicator: String,
    pub actual_status: ReadinessStatus,
    pub min_status: ReadinessStatus,
    pub required: bool,
    pub passes: bool,
}

/// Per-use-case readiness recommendation.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct UseCaseRecommendation {
    pub status: String,
    pub gates: Vec<UseCaseGateResult>,
    pub reasons: Vec<String>,
}

/// Complete 6-indicator readiness policy evaluation output.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReadinessEvaluation {
    pub status: ReadinessStatus,
    pub score: f64,
    pub policy_version: String,
    pub hard_red_triggers: Vec<String>,
    pub indicators: ReadinessIndicators,
    pub recommended_use: BTreeMap<String, UseCaseRecommendation>,
}

impl ReadinessEvaluation {
    /// Convert to canonical `quality/readiness.json` wire shape.
    pub fn to_json_value(&self) -> Value {
        json!({
            "schema_version": "ocr_quality_v1",
            "quality_indicators": self.indicators,
            "user_readiness": {
                "status": self.status.as_str(),
                "score": self.score,
                "policy_version": self.policy_version,
                "basis": "policy_estimate",
                "hard_red_triggers": self.hard_red_triggers,
            },
            "recommended_use": self.recommended_use,
        })
    }
}

/// Build both the frozen L5 `HealthSummary` IR and the detailed `quality/health.json` payload.
pub fn build_health_report(
    doc: &ResolvedDocument,
    rendered_markdown: &str,
    page_count: usize,
    ml_mode: &str,
    degradations: &[String],
) -> (HealthSummary, Value) {
    let section_heading_count = doc
        .blocks
        .iter()
        .filter(|b| {
            matches!(
                b.role,
                BlockRole::SectionHeading
                    | BlockRole::SubsectionHeading
                    | BlockRole::SubSubsectionHeading
            )
        })
        .count();
    let abstract_found = doc
        .blocks
        .iter()
        .any(|b| matches!(b.role, BlockRole::AbstractHeading | BlockRole::AbstractBody));
    let reference_item_count = doc
        .blocks
        .iter()
        .filter(|b| b.role == BlockRole::ReferenceItem)
        .count();
    let references_found = reference_item_count > 0
        || doc
            .blocks
            .iter()
            .any(|b| b.role == BlockRole::ReferenceHeading);

    let body_blocks: Vec<&ResolvedBlock> = doc
        .blocks
        .iter()
        .filter(|b| b.role == BlockRole::BodyParagraph)
        .collect();
    let body_anchor_pages: BTreeSet<i32> = body_blocks
        .iter()
        .filter(|b| b.page > 0)
        .map(|b| b.page)
        .collect();
    let body_spine_quality = if body_blocks.len() >= 5 && body_anchor_pages.len() >= 2 {
        "strong"
    } else if !body_blocks.is_empty() {
        "partial"
    } else {
        "weak"
    };

    let figure_caption_count = doc
        .blocks
        .iter()
        .filter(|b| b.role == BlockRole::FigureCaption)
        .count();
    let active_figures: Vec<&ResolvedFigure> = doc
        .figures
        .iter()
        .filter(|f| !matches!(f.status.as_str(), "RESERVED" | "HOLD"))
        .collect();
    let held_figure_count = doc.figures.iter().filter(|f| f.status == "HOLD").count();
    let matched_figure_count = active_figures.len();

    let table_caption_count = doc
        .blocks
        .iter()
        .filter(|b| b.role == BlockRole::TableCaption)
        .count();
    let formal_table_count = doc.tables.len();
    let table_asset_count = doc
        .tables
        .iter()
        .filter(|t| !t.asset_block_ids.is_empty() || t.crop_bbox.is_some())
        .count();
    let empty_table_count = formal_table_count.saturating_sub(table_asset_count);

    let profile = if page_count <= 2 {
        "short_form"
    } else {
        "standard"
    };
    let mut waived_gates: Vec<&'static str> = Vec::new();
    let mut structural_blockers = 0_usize;
    if profile == "short_form" {
        waived_gates.push("abstract_found");
        waived_gates.push("section_heading_count");
    } else {
        if !abstract_found {
            structural_blockers += 1;
        }
        if !references_found {
            structural_blockers += 1;
        }
        if section_heading_count < 2 {
            structural_blockers += 1;
        }
    }

    let overall_status = match structural_blockers {
        0 => "green",
        1 => "yellow",
        _ => "red",
    };

    let figure_status = if figure_caption_count == 0 && matched_figure_count == 0 {
        "green"
    } else if figure_caption_count > 0 && matched_figure_count == 0 {
        "red"
    } else if held_figure_count > 0 {
        "yellow"
    } else {
        "green"
    };

    let table_status = if formal_table_count == 0 {
        "green"
    } else if table_asset_count == 0 {
        "red"
    } else if table_asset_count * 10 >= formal_table_count * 9 {
        "green"
    } else if table_asset_count * 10 >= formal_table_count * 6 {
        "yellow"
    } else {
        "red"
    };

    let needs_rebuild = structural_blockers >= 2
        || (!abstract_found && !references_found && profile != "short_form");
    let degraded_mode_active = !degradations.is_empty();
    let fulltext_chars = rendered_markdown.chars().count();

    let mut metrics = BTreeMap::new();
    metrics.insert("page_count".to_string(), json!(page_count));
    metrics.insert("blocks_count".to_string(), json!(doc.blocks.len()));
    metrics.insert(
        "section_heading_count".to_string(),
        json!(section_heading_count),
    );
    metrics.insert(
        "matched_figure_count".to_string(),
        json!(matched_figure_count),
    );
    metrics.insert("formal_table_count".to_string(), json!(formal_table_count));
    metrics.insert("rendered_text_gap_count".to_string(), json!(0));
    metrics.insert("output_fulltext_chars".to_string(), json!(fulltext_chars));

    let summary = HealthSummary {
        doc_id: doc.doc_id.clone(),
        overall_status: overall_status.to_string(),
        ml_mode: ml_mode.to_string(),
        degradations: degradations.to_vec(),
        figure_status: figure_status.to_string(),
        table_status: table_status.to_string(),
        metrics,
    };

    let detailed = json!({
        "doc_id": doc.doc_id,
        "page_count": page_count,
        "blocks_count": doc.blocks.len(),
        "section_heading_count": section_heading_count,
        "abstract_found": abstract_found,
        "references_found": references_found,
        "reference_item_count": reference_item_count,
        "figure_caption_count": figure_caption_count,
        "figure_asset_count": matched_figure_count,
        "matched_figure_count_v2": matched_figure_count,
        "held_figure_count": held_figure_count,
        "table_caption_count": table_caption_count,
        "formal_table_count": formal_table_count,
        "table_asset_count": table_asset_count,
        "empty_table_count": empty_table_count,
        "overall": overall_status,
        "needs_rebuild": needs_rebuild,
        "structural_blockers": structural_blockers,
        "health_profile": profile,
        "waived_gates": waived_gates,
        "body_spine_quality": body_spine_quality,
        "body_anchor_pages": body_anchor_pages.into_iter().collect::<Vec<_>>(),
        "body_spine_sample_count": body_blocks.len(),
        "layout_audit_status": "pass",
        "layout_anomaly_count": 0,
        "rendered_text_gap_count": 0,
        "output_fulltext_chars": fulltext_chars,
        "degraded_mode_active": degraded_mode_active,
        "degradations": degradations,
        "span_coverage_quality": if degraded_mode_active { "weak" } else { "strong" },
        "ml_mode": ml_mode,
        "figure_status": figure_status,
        "table_status": table_status,
        "structure_status": overall_status,
        "dimension_statuses": {
            "structure": overall_status,
            "figure": figure_status,
            "table": table_status,
        },
        "title_present": false,
        "authors_present": false,
        "doi_present": false,
        "abstract_island_count": 1,
        "ledger_conflict_count": doc.ledger.conflict_count,
    });

    (summary, detailed)
}

fn eval_gate(
    indicator_name: &str,
    actual: ReadinessStatus,
    min_status: ReadinessStatus,
    required: bool,
) -> UseCaseGateResult {
    UseCaseGateResult {
        indicator: indicator_name.to_string(),
        actual_status: actual,
        min_status,
        required,
        passes: actual.rank() >= min_status.rank(),
    }
}

/// Evaluate the 6 normalized readiness indicators, weighted score, hard-red triggers,
/// and per-use-case recommendations.
pub fn evaluate_readiness(
    health: &Value,
    doc: &ResolvedDocument,
    fulltext_chars: usize,
) -> ReadinessEvaluation {
    let gap_count = health["rendered_text_gap_count"].as_u64().unwrap_or(0);
    let body_spine = health["body_spine_quality"].as_str().unwrap_or("unknown");
    let refs_found = health["references_found"].as_bool().unwrap_or(false);
    let heading_count = health["section_heading_count"].as_u64().unwrap_or(0);
    let health_profile = health["health_profile"].as_str().unwrap_or("standard");
    let layout_status = health["layout_audit_status"].as_str().unwrap_or("pass");
    let anomaly_count = health["layout_anomaly_count"].as_u64().unwrap_or(0);
    let abstract_found = health["abstract_found"].as_bool().unwrap_or(false);
    let degraded = health["degraded_mode_active"].as_bool().unwrap_or(false);
    let span_quality = health["span_coverage_quality"].as_str().unwrap_or("strong");
    let title_present = health["title_present"].as_bool().unwrap_or(false);
    let authors_present = health["authors_present"].as_bool().unwrap_or(false);
    let doi_present = health["doi_present"].as_bool().unwrap_or(false);

    // 1. rendered_text_integrity
    let rti_status = if gap_count > 10 {
        ReadinessStatus::Red
    } else if gap_count >= 4 || body_spine == "weak" {
        ReadinessStatus::Yellow
    } else {
        ReadinessStatus::Green
    };
    let mut rti_signals = BTreeMap::new();
    rti_signals.insert("gap_count".to_string(), json!(gap_count));
    rti_signals.insert("body_spine_quality".to_string(), json!(body_spine));
    let rendered_text_integrity = QualityIndicator {
        status: rti_status,
        applicability: "applicable".to_string(),
        evidence: vec![
            format!("rendered_text_gap_count={gap_count}"),
            format!("body_spine_quality={body_spine}"),
        ],
        signals: rti_signals,
    };

    // 2. body_reference_structure
    let brs_status = if (health_profile == "standard" && !refs_found && heading_count < 2)
        || (layout_status == "fail" && body_spine == "weak")
    {
        ReadinessStatus::Red
    } else if anomaly_count > 0 || body_spine == "partial" {
        ReadinessStatus::Yellow
    } else {
        ReadinessStatus::Green
    };
    let mut brs_signals = BTreeMap::new();
    brs_signals.insert("health_profile".to_string(), json!(health_profile));
    brs_signals.insert("layout_audit_status".to_string(), json!(layout_status));
    brs_signals.insert("layout_anomaly_count".to_string(), json!(anomaly_count));
    brs_signals.insert("body_spine_quality".to_string(), json!(body_spine));
    brs_signals.insert("references_found".to_string(), json!(refs_found));
    brs_signals.insert("section_heading_count".to_string(), json!(heading_count));
    let body_reference_structure = QualityIndicator {
        status: brs_status,
        applicability: "applicable".to_string(),
        evidence: vec![
            format!("body_spine_quality={body_spine}"),
            format!("references_found={refs_found}"),
            format!("section_heading_count={heading_count}"),
        ],
        signals: brs_signals,
    };

    // 3. figure_table_integrity
    let fig_cap_count = doc
        .blocks
        .iter()
        .filter(|b| b.role == BlockRole::FigureCaption)
        .count();
    let matched_figs = doc
        .figures
        .iter()
        .filter(|f| !matches!(f.status.as_str(), "RESERVED" | "HOLD"))
        .count();
    let held_figs = doc.figures.iter().filter(|f| f.status == "HOLD").count();
    let table_assets = doc
        .tables
        .iter()
        .filter(|t| !t.asset_block_ids.is_empty() || t.crop_bbox.is_some())
        .count();
    let has_fig_evidence = fig_cap_count > 0 || matched_figs > 0 || held_figs > 0;
    let has_tbl_evidence = !doc.tables.is_empty();
    let (fti_status, fti_applicability) = if !has_fig_evidence && !has_tbl_evidence {
        (ReadinessStatus::Green, "not_applicable")
    } else if has_fig_evidence && matched_figs == 0 && fig_cap_count > 0 {
        (ReadinessStatus::Red, "applicable")
    } else if held_figs > 0 {
        (ReadinessStatus::Yellow, "applicable")
    } else {
        (ReadinessStatus::Green, "applicable")
    };
    let mut fti_signals = BTreeMap::new();
    fti_signals.insert("matched_figure_count".to_string(), json!(matched_figs));
    fti_signals.insert("held_figure_count".to_string(), json!(held_figs));
    fti_signals.insert("figure_caption_count".to_string(), json!(fig_cap_count));
    fti_signals.insert("table_asset_count".to_string(), json!(table_assets));
    fti_signals.insert("table_count".to_string(), json!(doc.tables.len()));
    let figure_table_integrity = QualityIndicator {
        status: fti_status,
        applicability: fti_applicability.to_string(),
        evidence: vec![
            format!("matched_figure_count={matched_figs}"),
            format!("held_figure_count={held_figs}"),
            format!("table_asset_count={table_assets}"),
        ],
        signals: fti_signals,
    };

    // 4. metadata_frontmatter_quality
    let mfq_status = if !title_present || !authors_present {
        ReadinessStatus::Yellow
    } else {
        ReadinessStatus::Green
    };
    let mut mfq_signals = BTreeMap::new();
    mfq_signals.insert("title_present".to_string(), json!(title_present));
    mfq_signals.insert("authors_present".to_string(), json!(authors_present));
    mfq_signals.insert("doi_present".to_string(), json!(doi_present));
    mfq_signals.insert("abstract_found".to_string(), json!(abstract_found));
    let metadata_frontmatter_quality = QualityIndicator {
        status: mfq_status,
        applicability: "applicable".to_string(),
        evidence: vec![
            format!("title_present={title_present}"),
            format!("authors_present={authors_present}"),
            format!("abstract_found={abstract_found}"),
        ],
        signals: mfq_signals,
    };

    // 5. confidence_and_fallbacks
    let cf_status = if degraded || !matches!(span_quality, "good" | "acceptable" | "strong") {
        ReadinessStatus::Yellow
    } else {
        ReadinessStatus::Green
    };
    let mut cf_signals = BTreeMap::new();
    cf_signals.insert("degraded_mode_active".to_string(), json!(degraded));
    cf_signals.insert("span_coverage_quality".to_string(), json!(span_quality));
    let confidence_and_fallbacks = QualityIndicator {
        status: cf_status,
        applicability: "applicable".to_string(),
        evidence: vec![
            format!("degraded_mode_active={degraded}"),
            format!("span_coverage_quality={span_quality}"),
        ],
        signals: cf_signals,
    };

    // 6. abstract_structure
    let island_count = health["abstract_island_count"].as_u64().unwrap_or(1);
    let abs_status = if island_count > 1 {
        ReadinessStatus::Yellow
    } else {
        ReadinessStatus::Green
    };
    let mut abs_signals = BTreeMap::new();
    abs_signals.insert("abstract_island_count".to_string(), json!(island_count));
    abs_signals.insert("abstract_found".to_string(), json!(abstract_found));
    let abstract_structure = QualityIndicator {
        status: abs_status,
        applicability: "applicable".to_string(),
        evidence: vec![
            format!("abstract_island_count={island_count}"),
            format!("abstract_found={abstract_found}"),
        ],
        signals: abs_signals,
    };

    let indicators = ReadinessIndicators {
        rendered_text_integrity,
        body_reference_structure,
        figure_table_integrity,
        metadata_frontmatter_quality,
        confidence_and_fallbacks,
        abstract_structure,
    };

    // Hard-red policy triggers matching readiness.py
    let mut hard_red_triggers = Vec::new();
    if gap_count > 10 {
        hard_red_triggers.push("rendered_text_gap_excessive".to_string());
    }
    if body_spine == "weak" && !refs_found {
        hard_red_triggers.push("body_weak_and_no_refs".to_string());
    }
    if fulltext_chars < 2000 {
        hard_red_triggers.push("fulltext_too_short".to_string());
    }

    // Weighted aggregate score
    let mut weighted_sum = 0.0_f64;
    let mut total_weight = 0.0_f64;
    for (ind, weight) in [
        (&indicators.rendered_text_integrity, 0.35),
        (&indicators.body_reference_structure, 0.25),
        (&indicators.figure_table_integrity, 0.20),
        (&indicators.metadata_frontmatter_quality, 0.10),
        (&indicators.confidence_and_fallbacks, 0.10),
    ] {
        if ind.applicability == "not_applicable" {
            continue;
        }
        weighted_sum += weight * ind.status.score();
        total_weight += weight;
    }

    let mut score = if total_weight > 0.0 {
        weighted_sum / total_weight
    } else {
        0.0
    };
    let status = if !hard_red_triggers.is_empty() {
        score = score.min(0.3);
        ReadinessStatus::Red
    } else if score >= 0.75 {
        ReadinessStatus::Green
    } else if score >= 0.40 {
        ReadinessStatus::Yellow
    } else {
        ReadinessStatus::Red
    };
    let rounded_score = (score * 10_000.0).round() / 10_000.0;

    // Per-use-case gates
    let mut recommended_use = BTreeMap::new();
    let reading_gates = vec![
        eval_gate(
            "rendered_text_integrity",
            indicators.rendered_text_integrity.status,
            ReadinessStatus::Yellow,
            true,
        ),
        eval_gate(
            "body_reference_structure",
            indicators.body_reference_structure.status,
            ReadinessStatus::Yellow,
            true,
        ),
    ];
    let reading_ok = reading_gates.iter().all(|g| g.passes);
    recommended_use.insert(
        "reading".to_string(),
        UseCaseRecommendation {
            status: if reading_ok { "ok" } else { "not_recommended" }.to_string(),
            gates: reading_gates,
            reasons: if reading_ok {
                vec![]
            } else {
                vec!["Required gates not satisfied".to_string()]
            },
        },
    );

    let qa_gates = vec![
        eval_gate(
            "rendered_text_integrity",
            indicators.rendered_text_integrity.status,
            ReadinessStatus::Yellow,
            true,
        ),
        eval_gate(
            "body_reference_structure",
            indicators.body_reference_structure.status,
            ReadinessStatus::Yellow,
            true,
        ),
        eval_gate(
            "metadata_frontmatter_quality",
            indicators.metadata_frontmatter_quality.status,
            ReadinessStatus::Yellow,
            false,
        ),
    ];
    let qa_ok = qa_gates.iter().filter(|g| g.required).all(|g| g.passes);
    recommended_use.insert(
        "qa".to_string(),
        UseCaseRecommendation {
            status: if qa_ok { "ok" } else { "not_recommended" }.to_string(),
            gates: qa_gates,
            reasons: if qa_ok {
                vec![]
            } else {
                vec!["Required gates not satisfied".to_string()]
            },
        },
    );

    let ftr_rec = if indicators.figure_table_integrity.applicability == "not_applicable" {
        UseCaseRecommendation {
            status: "not_applicable".to_string(),
            gates: vec![],
            reasons: vec!["No figure/table evidence detected".to_string()],
        }
    } else {
        let g = eval_gate(
            "figure_table_integrity",
            indicators.figure_table_integrity.status,
            ReadinessStatus::Yellow,
            true,
        );
        let ok = g.passes;
        UseCaseRecommendation {
            status: if ok { "ok" } else { "not_recommended" }.to_string(),
            gates: vec![g],
            reasons: if ok {
                vec![]
            } else {
                vec!["Required gates not satisfied".to_string()]
            },
        }
    };
    recommended_use.insert("figure_table_reasoning".to_string(), ftr_rec);

    let sc_gates = vec![
        eval_gate(
            "body_reference_structure",
            indicators.body_reference_structure.status,
            ReadinessStatus::Green,
            true,
        ),
        eval_gate(
            "rendered_text_integrity",
            indicators.rendered_text_integrity.status,
            ReadinessStatus::Yellow,
            true,
        ),
    ];
    let sc_ok = sc_gates.iter().all(|g| g.passes);
    recommended_use.insert(
        "section_chunking".to_string(),
        UseCaseRecommendation {
            status: if sc_ok { "ok" } else { "not_recommended" }.to_string(),
            gates: sc_gates,
            reasons: if sc_ok {
                vec![]
            } else {
                vec!["Required gates not satisfied".to_string()]
            },
        },
    );

    ReadinessEvaluation {
        status,
        score: rounded_score,
        policy_version: READINESS_POLICY_VERSION.to_string(),
        hard_red_triggers,
        indicators,
        recommended_use,
    }
}

/// Audit IR-native consistency across figures, tables, ownership ledger, rendered markdown,
/// and (when `bundle_dir` is provided) on-disk asset files.
///
/// Explicitly verifies:
/// - No duplicate figure/table IDs
/// - No multi-owner asset conflicts
/// - No orphan `owner_id` references pointing to non-existent figures/tables
/// - Zero `figure_inner_text` leakage into `render_output.emitted_block_events` or markdown
/// - Unexpanded crop bbox detection when `crop_bbox` fails to enclose owned `figure_inner_text`
/// - Missing on-disk assets referenced by figures/tables
pub fn audit_bundle_consistency(
    doc: &ResolvedDocument,
    render_output: &RenderOutput,
    bundle_dir: Option<&Path>,
) -> ConsistencyReport {
    let mut errors: Vec<String> = Vec::new();
    let mut warnings: Vec<String> = Vec::new();

    if doc.ledger.conflict_count > 0 {
        errors.push(format!(
            "ownership_ledger_conflict:conflict_count={}",
            doc.ledger.conflict_count
        ));
    }

    // 1. Figure & table identity and multi-owner asset checks
    let mut fig_by_id: BTreeMap<&str, &ResolvedFigure> = BTreeMap::new();
    let mut matched_fig_pages: BTreeSet<i32> = BTreeSet::new();
    let mut asset_owners: BTreeMap<(i32, &str), BTreeSet<&str>> = BTreeMap::new();

    for fig in &doc.figures {
        if matches!(fig.status.as_str(), "RESERVED" | "HOLD") {
            if fig.status == "HOLD" {
                warnings.push(format!("held_figure:{}", fig.figure_id));
            }
            continue;
        }
        if fig_by_id.insert(fig.figure_id.as_str(), fig).is_some() {
            errors.push(format!("duplicate_figure_id:{}", fig.figure_id));
        }
        matched_fig_pages.insert(fig.page);
        for abid in &fig.asset_block_ids {
            asset_owners
                .entry((fig.page, abid.as_str()))
                .or_default()
                .insert(fig.figure_id.as_str());
        }
    }

    let mut tbl_by_id: BTreeMap<&str, &ResolvedTable> = BTreeMap::new();
    for tbl in &doc.tables {
        if tbl_by_id.insert(tbl.table_id.as_str(), tbl).is_some() {
            errors.push(format!("duplicate_table_id:{}", tbl.table_id));
        }
        for abid in &tbl.asset_block_ids {
            asset_owners
                .entry((tbl.page, abid.as_str()))
                .or_default()
                .insert(tbl.table_id.as_str());
        }
    }

    for ((pg, bid), owners) in &asset_owners {
        if owners.len() > 1 {
            let joined = owners.iter().copied().collect::<Vec<_>>().join(",");
            errors.push(format!(
                "multi_owner_asset_conflict:p{pg}:{bid}:owners={joined}"
            ));
        }
    }

    // 2. Render-map known blocks & emitted key lookup
    let block_by_key: BTreeMap<(i32, &str), &ResolvedBlock> = doc
        .blocks
        .iter()
        .map(|b| ((b.page, b.block_id.as_str()), b))
        .collect();

    let mut emitted_keys: BTreeSet<(i32, &str)> = BTreeSet::new();
    for ev in &render_output.emitted_block_events {
        let key = (ev.page, ev.block_id.as_str());
        emitted_keys.insert(key);
        if !block_by_key.contains_key(&key) {
            errors.push(format!(
                "render_map_unknown_emitted_block:p{}:{}",
                ev.page, ev.block_id
            ));
        }
    }

    // 3. Orphan owners, consumed leaks, and figure_inner_text non-leakage
    let all_captions_lower: Vec<String> = doc
        .figures
        .iter()
        .map(|f| f.caption_text.to_lowercase())
        .collect();

    for blk in &doc.blocks {
        let bkey = (blk.page, blk.block_id.as_str());

        // Check orphan owner references
        if let Some(ref oid) = blk.owner_id {
            let known_fig = fig_by_id.contains_key(oid.as_str());
            let known_tbl = tbl_by_id.contains_key(oid.as_str());
            let held_fig = doc
                .figures
                .iter()
                .any(|f| f.figure_id == *oid && matches!(f.status.as_str(), "RESERVED" | "HOLD"));
            if !known_fig && !known_tbl && !held_fig {
                errors.push(format!(
                    "orphan_owner_ref:p{}:{}:owner={oid}",
                    blk.page, blk.block_id
                ));
            }
        }

        if blk.role == BlockRole::FigureInnerText {
            if blk.owner_id.is_none() || !blk.consumed {
                if blk.owner_id.is_none() && !blk.consumed && !matched_fig_pages.contains(&blk.page)
                {
                    warnings.push(format!(
                        "unmatched_page_panel_label:p{}:{}",
                        blk.page, blk.block_id
                    ));
                } else {
                    errors.push(format!("unowned_inner_text:p{}:{}", blk.page, blk.block_id));
                }
            }
            if emitted_keys.contains(&bkey) {
                errors.push(format!(
                    "inner_text_leaked_to_export:p{}:{}",
                    blk.page, blk.block_id
                ));
            }
            // Also guard against verbatim leakage into rendered markdown text (when text is
            // distinctive enough and not simply quoted inside a figure caption).
            let trimmed = blk.text.trim();
            if trimmed.len() >= 12 {
                let needle = trimmed.to_lowercase();
                let in_caption = all_captions_lower.iter().any(|c| c.contains(&needle));
                if !in_caption && render_output.markdown.to_lowercase().contains(&needle) {
                    errors.push(format!(
                        "inner_text_verbatim_leak:p{}:{}",
                        blk.page, blk.block_id
                    ));
                }
            }
            // Check crop bbox encloses owned inner_text on the same page & coordinate space
            if let Some(ref oid) = blk.owner_id {
                if let Some(fig) = fig_by_id.get(oid.as_str()) {
                    if fig.page == blk.page {
                        if let Some(crop) = fig.crop_bbox {
                            if crop.space == blk.bbox.space {
                                let tol = match crop.space {
                                    paperforge_ocr_ir::CoordinateSpace::PageNormalized => 0.005,
                                    _ => 2.0,
                                };
                                if !crop.as_bbox().contains(blk.bbox.as_bbox(), tol) {
                                    errors.push(format!(
                                        "unexpanded_inner_text_crop:p{}:{}:owner={oid}",
                                        blk.page, blk.block_id
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        } else if blk.consumed && emitted_keys.contains(&bkey) {
            errors.push(format!(
                "consumed_block_leaked_to_export:p{}:{}",
                blk.page, blk.block_id
            ));
        }
    }

    // 4. Inventory vs render_output object refs
    let rm_fig_ids: BTreeSet<&str> = render_output
        .figure_refs
        .iter()
        .map(|f| f.figure_id.as_str())
        .collect();
    for fid in fig_by_id.keys() {
        if !rm_fig_ids.contains(fid) {
            errors.push(format!("figure_missing_from_render_map:{fid}"));
        }
    }
    for fid in &rm_fig_ids {
        if !fig_by_id.contains_key(fid) && !fid.starts_with("unresolved_cluster_") {
            errors.push(format!("dangling_render_map_figure:{fid}"));
        }
    }

    let rm_tbl_ids: BTreeSet<&str> = render_output
        .table_refs
        .iter()
        .map(|t| t.table_id.as_str())
        .collect();
    for tid in tbl_by_id.keys() {
        if !rm_tbl_ids.contains(tid) {
            errors.push(format!("table_missing_from_render_map:{tid}"));
        }
    }
    for tid in &rm_tbl_ids {
        if !tbl_by_id.contains_key(tid) {
            errors.push(format!("dangling_render_map_table:{tid}"));
        }
    }

    // 5. On-disk asset existence checks when bundle_dir is provided
    if let Some(root) = bundle_dir {
        for fref in &render_output.figure_refs {
            if let Some(ref rel) = fref.asset_ref {
                let p = root.join(rel);
                let ok = p.is_file() && p.metadata().map(|m| m.len() > 0).unwrap_or(false);
                if !ok {
                    errors.push(format!("missing_figure_asset:{}:{rel}", fref.figure_id));
                }
            }
        }
        for tref in &render_output.table_refs {
            if let Some(ref rel) = tref.asset_ref {
                let p = root.join(rel);
                let ok = p.is_file() && p.metadata().map(|m| m.len() > 0).unwrap_or(false);
                if !ok {
                    errors.push(format!("missing_table_asset:{}:{rel}", tref.table_id));
                }
            }
        }
    }

    ConsistencyReport {
        doc_id: doc.doc_id.clone(),
        passed: errors.is_empty(),
        error_count: errors.len(),
        warning_count: warnings.len(),
        errors,
        warnings,
    }
}
