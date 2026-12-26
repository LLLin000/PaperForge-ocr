//! Phase R2 Layer 2 OCR Arbiter runtime:
//! - Pure-Rust zero-copy `.npz` / `.npy` v1/v2/v3 loader (`npz`)
//! - Exact numerical-parity ML heads: LightGBM, MLP, TF-IDF/SVD, PCA, MC stacker (`heads`)
//! - Dynamic ONNX Runtime C API MobileNetV3-Small backbone + PIL-exact bilinear resize (`onnx_backbone`)

pub mod embedded;
pub mod heads;
pub mod npz;
pub mod onnx_backbone;

pub use embedded::{
    EMBEDDED_ARBITER_BACKBONE_ONNX, EMBEDDED_ARBITER_HEADS_NPZ, EMBEDDED_ARBITER_MANIFEST_JSON,
};
pub use heads::{
    apply_mc_neighborhood_stacker, roi_align_mean, ArbiterHeads, DenseLayer, HeadError, HeadKind,
    HeadOutput, LgbmHead, McNeighborhoodStacker, MlpHead, PcaProjection, TfidfSvd,
};
pub use npz::{DType, NpyArray, NpzArchive, NpzError};
pub use onnx_backbone::{
    preprocess_rgb_to_chw, probe_ort_library, resize_bilinear_pil, resolve_ort_library_path,
    BackboneError, FeatureMap, OnnxBackbone, OnnxOptions, OrtLibInfo, BACKBONE_CHANNELS,
    BACKBONE_FEAT_H, BACKBONE_FEAT_W, BACKBONE_INPUT_H, BACKBONE_INPUT_W, DEFAULT_MAX_CACHED_PAGES,
    IMAGENET_MEAN, IMAGENET_STD,
};
