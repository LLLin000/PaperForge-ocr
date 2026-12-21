//! Pre-parsed OCR payload importer (`raw_document.json`, `blocks.raw.jsonl`,
//! `ocr_payload.json` including PaddleOCR `layoutParsingResults` / `prunedResult` shapes).

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use paperforge_ocr_ir::{
    CoordinateSpace, RawBlock, RawDocument, RawPage, SpaceBBox, IR_SCHEMA_VERSION,
};
use serde_json::{Map, Value};

use crate::base::{compute_raw_hash, ensure_raw_hash, ProviderError};

/// Provider that imports pre-parsed JSON/JSONL OCR payloads into immutable L1 `RawDocument`.
#[derive(Debug, Clone)]
pub struct PreParsedProvider {
    version: String,
}

impl Default for PreParsedProvider {
    fn default() -> Self {
        Self::new()
    }
}

impl PreParsedProvider {
    pub fn new() -> Self {
        Self {
            version: env!("CARGO_PKG_VERSION").to_string(),
        }
    }

    pub fn with_version(version: impl Into<String>) -> Self {
        Self {
            version: version.into(),
        }
    }

    /// Parse a pre-parsed file (`raw_document.json`, `blocks.raw.jsonl`, or `ocr_payload.json`).
    pub fn parse_file(
        &self,
        path: &Path,
        doc_id: Option<&str>,
    ) -> Result<RawDocument, ProviderError> {
        let stem = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("document");
        let resolved_id = match doc_id.filter(|s| !s.trim().is_empty()) {
            Some(id) => id.to_string(),
            None if matches!(stem, "ocr_payload" | "blocks.raw" | "raw_document") => path
                .parent()
                .and_then(|p| {
                    // For `<bundle>/raw/raw_document.json`, step up from `raw/`.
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
                .to_string(),
            None => stem.to_string(),
        };

        let text = fs::read_to_string(path).map_err(|source| ProviderError::Io {
            path: path.to_path_buf(),
            source,
        })?;
        let is_jsonl = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"));

        if is_jsonl {
            let mut rows = Vec::new();
            for line in text.lines() {
                let trimmed = line.trim();
                if trimmed.is_empty() {
                    continue;
                }
                rows.push(serde_json::from_str::<Value>(trimmed)?);
            }
            self.normalize_value(&Value::Array(rows), &resolved_id)
        } else {
            let payload: Value = serde_json::from_str(&text)?;
            self.normalize_value(&payload, &resolved_id)
        }
    }

    /// Normalize an in-memory JSON value into an immutable L1 `RawDocument`.
    pub fn normalize_value(
        &self,
        payload: &Value,
        doc_id: &str,
    ) -> Result<RawDocument, ProviderError> {
        if is_raw_document_payload(payload) {
            let mut doc: RawDocument = serde_json::from_value(payload.clone())?;
            if doc.doc_id.trim().is_empty() {
                doc.doc_id = doc_id.to_string();
            }
            if doc.schema_version.trim().is_empty() {
                doc.schema_version = IR_SCHEMA_VERSION.to_string();
            }
            return Ok(ensure_raw_hash(doc));
        }

        if is_paddleocr_payload(payload) {
            return Ok(normalize_paddleocr_payload(
                payload,
                doc_id,
                "preparsed",
                &self.version,
            ));
        }

        if let Some(arr) = payload.as_array() {
            return Ok(normalize_row_slice(arr, doc_id, "preparsed", &self.version));
        }

        if let Some(obj) = payload.as_object() {
            if let Some(blocks) = obj.get("blocks").and_then(Value::as_array) {
                return Ok(normalize_row_slice(
                    blocks,
                    doc_id,
                    "preparsed",
                    &self.version,
                ));
            }
        }

        Err(ProviderError::InvalidPayload(
            "expected RawDocument, PaddleOCR layoutParsingResults, blocks array, or JSONL rows"
                .to_string(),
        ))
    }
}

fn is_raw_document_payload(v: &Value) -> bool {
    v.as_object().is_some_and(|m| {
        m.contains_key("pages") && m.contains_key("doc_id") && m.contains_key("provider_name")
    })
}

fn is_paddleocr_payload(v: &Value) -> bool {
    if let Some(m) = v.as_object() {
        if m.contains_key("layoutParsingResults") || m.contains_key("prunedResult") {
            return true;
        }
        for nested in ["result", "data"] {
            if m.get(nested)
                .and_then(Value::as_object)
                .is_some_and(|nm| nm.contains_key("layoutParsingResults"))
            {
                return true;
            }
        }
        return false;
    }
    if let Some(arr) = v.as_array() {
        if let Some(first) = arr.first() {
            return is_paddleocr_payload(first);
        }
    }
    false
}

fn iter_paddleocr_pages<'a>(v: &'a Value, out: &mut Vec<&'a Map<String, Value>>) {
    if let Some(m) = v.as_object() {
        if let Some(lpr) = m.get("layoutParsingResults").and_then(Value::as_array) {
            for item in lpr {
                if let Some(im) = item.as_object() {
                    out.push(im);
                }
            }
            return;
        }
        for nested in ["result", "data"] {
            if let Some(lpr) = m
                .get(nested)
                .and_then(Value::as_object)
                .and_then(|nm| nm.get("layoutParsingResults"))
                .and_then(Value::as_array)
            {
                for item in lpr {
                    if let Some(im) = item.as_object() {
                        out.push(im);
                    }
                }
                return;
            }
        }
        if m.contains_key("prunedResult") {
            out.push(m);
        }
        return;
    }
    if let Some(arr) = v.as_array() {
        for item in arr {
            if is_paddleocr_payload(item) {
                iter_paddleocr_pages(item, out);
            }
        }
    }
}

fn value_f64(v: Option<&Value>) -> Option<f64> {
    v.and_then(|x| {
        x.as_f64()
            .or_else(|| x.as_i64().map(|n| n as f64))
            .or_else(|| x.as_str().and_then(|s| s.parse::<f64>().ok()))
    })
    .filter(|n| n.is_finite())
}

fn value_i32(v: Option<&Value>) -> Option<i32> {
    v.and_then(|x| {
        x.as_i64()
            .map(|n| n as i32)
            .or_else(|| x.as_f64().map(|f| f as i32))
            .or_else(|| x.as_str().and_then(|s| s.parse::<i32>().ok()))
    })
}

fn extract_bbox_array(m: &Map<String, Value>, keys: &[&str]) -> Option<[f64; 4]> {
    for key in keys {
        let Some(val) = m.get(*key) else {
            continue;
        };
        if let Some(arr) = val.as_array() {
            if arr.len() >= 4 {
                let x0 = value_f64(arr.first())?;
                let y0 = value_f64(arr.get(1))?;
                let x1 = value_f64(arr.get(2))?;
                let y1 = value_f64(arr.get(3))?;
                return Some([x0, y0, x1, y1]);
            }
        } else if let Some(obj) = val.as_object() {
            let x0 = value_f64(obj.get("x0"))?;
            let y0 = value_f64(obj.get("y0"))?;
            let x1 = value_f64(obj.get("x1"))?;
            let y1 = value_f64(obj.get("y1"))?;
            return Some([x0, y0, x1, y1]);
        }
    }
    None
}

fn value_text(v: Option<&Value>) -> String {
    match v {
        Some(Value::String(s)) => s.clone(),
        Some(Value::Null) | None | Some(Value::Array(_)) => String::new(),
        Some(other) => other.to_string(),
    }
}

pub(crate) fn normalize_paddleocr_payload(
    payload: &Value,
    doc_id: &str,
    provider_name: &str,
    provider_version: &str,
) -> RawDocument {
    let mut raw_pages = Vec::new();
    iter_paddleocr_pages(payload, &mut raw_pages);

    let mut pages = Vec::with_capacity(raw_pages.len());
    for (pidx, page_res) in raw_pages.into_iter().enumerate() {
        let page_num = (pidx + 1) as i32;
        let pruned = page_res
            .get("prunedResult")
            .and_then(Value::as_object)
            .unwrap_or(page_res);
        let parsing = pruned
            .get("parsing_res_list")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();

        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        for b in &parsing {
            if let Some(bm) = b.as_object() {
                if let Some(bb) = extract_bbox_array(bm, &["block_bbox", "bbox"]) {
                    max_x = max_x.max(bb[2]);
                    max_y = max_y.max(bb[3]);
                }
            }
        }
        let mut pw = value_f64(pruned.get("width"))
            .or_else(|| value_f64(page_res.get("width")))
            .unwrap_or(0.0);
        let mut ph = value_f64(pruned.get("height"))
            .or_else(|| value_f64(page_res.get("height")))
            .unwrap_or(0.0);
        if pw <= 0.0 || ph <= 0.0 {
            if max_x > 0.0 && max_x <= 1.0 && max_y <= 1.0 {
                pw = 1.0;
                ph = 1.0;
            } else {
                pw = if max_x > 1.0 { max_x } else { 1200.0 };
                ph = if max_y > 1.0 { max_y } else { 1600.0 };
            }
        }

        let mut blocks = Vec::with_capacity(parsing.len());
        for (bidx, b) in parsing.iter().enumerate() {
            let Some(bm) = b.as_object() else {
                continue;
            };
            let bb = extract_bbox_array(bm, &["block_bbox", "bbox"]).unwrap_or([0.0; 4]);
            let (norm_box, raw_box) = to_norm_and_raw_bbox(bb, pw, ph);
            let raw_order = value_i32(bm.get("block_order")).unwrap_or(bidx as i32);
            let raw_label = bm
                .get("block_label")
                .or_else(|| bm.get("raw_label"))
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            let text = value_text(bm.get("block_content").or_else(|| bm.get("text")));
            let conf = value_f64(bm.get("block_score").or_else(|| bm.get("confidence")));

            let mut extra = BTreeMap::new();
            if let Some(pid) = bm.get("block_id") {
                extra.insert("provider_block_id".to_string(), pid.clone());
            }
            if let Some(gid) = bm.get("group_id") {
                extra.insert("group_id".to_string(), gid.clone());
            }

            blocks.push(RawBlock {
                block_id: format!("p{page_num}_b{bidx}"),
                page: page_num,
                text,
                raw_label,
                raw_order,
                bbox: norm_box,
                raw_bbox: raw_box,
                confidence: conf,
                extra,
            });
        }

        pages.push(RawPage {
            page: page_num,
            width: pw,
            height: ph,
            blocks,
            rotation: value_i32(pruned.get("rotation")).unwrap_or(0),
        });
    }

    let raw_hash = compute_raw_hash(&pages);
    RawDocument {
        doc_id: doc_id.to_string(),
        provider_name: provider_name.to_string(),
        provider_version: provider_version.to_string(),
        schema_version: IR_SCHEMA_VERSION.to_string(),
        raw_hash,
        pages,
        metadata: BTreeMap::new(),
    }
}

fn normalize_row_slice(
    rows: &[Value],
    doc_id: &str,
    provider_name: &str,
    provider_version: &str,
) -> RawDocument {
    let mut by_page: BTreeMap<i32, Vec<&Map<String, Value>>> = BTreeMap::new();
    for row in rows {
        let Some(m) = row.as_object() else {
            continue;
        };
        let pg = value_i32(m.get("page")).unwrap_or(1);
        by_page.entry(pg).or_default().push(m);
    }

    let mut pages = Vec::with_capacity(by_page.len());
    for (pg, prows) in by_page {
        let mut pw = 0.0_f64;
        let mut ph = 0.0_f64;
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        for r in &prows {
            if let (Some(w), Some(h)) = (
                value_f64(r.get("page_width")),
                value_f64(r.get("page_height")),
            ) {
                if w > 0.0 && h > 0.0 {
                    pw = w;
                    ph = h;
                    break;
                }
            }
            if let Some(bb) = extract_bbox_array(r, &["bbox", "block_bbox"]) {
                max_x = max_x.max(bb[2]);
                max_y = max_y.max(bb[3]);
            }
        }
        if pw <= 0.0 || ph <= 0.0 {
            if max_x > 0.0 && max_x <= 1.0 && max_y <= 1.0 {
                pw = 1.0;
                ph = 1.0;
            } else {
                pw = if max_x > 1.0 { max_x } else { 1200.0 };
                ph = if max_y > 1.0 { max_y } else { 1600.0 };
            }
        }

        let mut blocks = Vec::with_capacity(prows.len());
        for (idx, r) in prows.into_iter().enumerate() {
            let block_id = r
                .get("block_id")
                .and_then(|v| match v {
                    Value::String(s) if !s.is_empty() => Some(s.clone()),
                    Value::Number(n) => Some(n.to_string()),
                    _ => None,
                })
                .unwrap_or_else(|| format!("p{pg}_b{idx}"));
            let bb = extract_bbox_array(r, &["bbox", "block_bbox"]).unwrap_or([0.0; 4]);
            let (norm_box, raw_box) = to_norm_and_raw_bbox(bb, pw, ph);
            let raw_order = value_i32(r.get("raw_order")).unwrap_or(idx as i32);
            let text = value_text(r.get("text").or_else(|| r.get("block_content")));
            let raw_label = r
                .get("raw_label")
                .or_else(|| r.get("block_label"))
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty())
                .unwrap_or("unknown")
                .to_string();
            let confidence = value_f64(r.get("confidence"));

            blocks.push(RawBlock {
                block_id,
                page: pg,
                text,
                raw_label,
                raw_order,
                bbox: norm_box,
                raw_bbox: raw_box,
                confidence,
                extra: BTreeMap::new(),
            });
        }

        pages.push(RawPage {
            page: pg,
            width: pw,
            height: ph,
            blocks,
            rotation: 0,
        });
    }

    let raw_hash = compute_raw_hash(&pages);
    RawDocument {
        doc_id: doc_id.to_string(),
        provider_name: provider_name.to_string(),
        provider_version: provider_version.to_string(),
        schema_version: IR_SCHEMA_VERSION.to_string(),
        raw_hash,
        pages,
        metadata: BTreeMap::new(),
    }
}

fn to_norm_and_raw_bbox(bb: [f64; 4], pw: f64, ph: f64) -> (SpaceBBox, Option<SpaceBBox>) {
    let max_coord = bb.into_iter().fold(0.0_f64, f64::max);
    if (pw - 1.0).abs() < 1e-9 && (ph - 1.0).abs() < 1e-9 && max_coord <= 1.0 {
        let norm = SpaceBBox::new(
            bb[0].clamp(0.0, 1.0),
            bb[1].clamp(0.0, 1.0),
            bb[2].clamp(0.0, 1.0),
            bb[3].clamp(0.0, 1.0),
            CoordinateSpace::PageNormalized,
        )
        .unwrap_or(SpaceBBox {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            space: CoordinateSpace::PageNormalized,
        });
        (norm, None)
    } else {
        let raw = SpaceBBox::new(bb[0], bb[1], bb[2], bb[3], CoordinateSpace::Provider).unwrap_or(
            SpaceBBox {
                x0: 0.0,
                y0: 0.0,
                x1: 0.0,
                y1: 0.0,
                space: CoordinateSpace::Provider,
            },
        );
        let norm = raw.normalize(pw, ph, true).unwrap_or(SpaceBBox {
            x0: 0.0,
            y0: 0.0,
            x1: 0.0,
            y1: 0.0,
            space: CoordinateSpace::PageNormalized,
        });
        (norm, Some(raw))
    }
}
