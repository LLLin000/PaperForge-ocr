"""Layer 2 Neuro-Symbolic OCR Arbiter (ONNX MobileNetV3 + pure-NumPy heads)."""

from paperforge_ocr.arbiter.hybrid import (
    DEFAULT_MODELS_DIR,
    HybridOCRArbiter,
    NoOpArbiter,
    OCRArbiter,
    create_ocr_arbiter,
    extract_asset_geom_features,
    extract_pair_geom_features,
    extract_same_figure_context_features,
    extract_seam1_block_features,
    extract_table_asset_geom_features,
    resolve_arbiter_mode,
)

__all__ = [
    "DEFAULT_MODELS_DIR",
    "HybridOCRArbiter",
    "NoOpArbiter",
    "OCRArbiter",
    "create_ocr_arbiter",
    "extract_asset_geom_features",
    "extract_pair_geom_features",
    "extract_same_figure_context_features",
    "extract_seam1_block_features",
    "extract_table_asset_geom_features",
    "resolve_arbiter_mode",
]
