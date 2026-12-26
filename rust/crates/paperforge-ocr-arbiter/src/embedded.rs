//! Compile-time embedded OCR Arbiter model bundle (~1.96 MB total).
//!
//! Embedding `manifest.json`, `ocr_arbiter_heads.npz`, and `mobilenetv3_small_s16.onnx`
//! directly into `paperforge-ocr-rs` guarantees every invocation runs with the real ML
//! arbiter without external model downloads or fragile `geom_only` fallbacks.

/// Embedded `models/arbiter/manifest.json` (SHA-256 & schema metadata).
pub const EMBEDDED_ARBITER_MANIFEST_JSON: &str =
    include_str!("../../../../models/arbiter/manifest.json");

/// Embedded `models/arbiter/ocr_arbiter_heads.npz` (119 keys / 15 ML heads).
pub const EMBEDDED_ARBITER_HEADS_NPZ: &[u8] =
    include_bytes!("../../../../models/arbiter/ocr_arbiter_heads.npz");

/// Embedded `models/arbiter/mobilenetv3_small_s16.onnx` (MobileNetV3-Small visual backbone).
pub const EMBEDDED_ARBITER_BACKBONE_ONNX: &[u8] =
    include_bytes!("../../../../models/arbiter/mobilenetv3_small_s16.onnx");
