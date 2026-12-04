"""Shipped ONNX + NumPy model bundle for the PaperForge OCR Arbiter."""

from __future__ import annotations

from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent

__all__ = ["MODELS_DIR", "get_models_dir"]


def get_models_dir() -> Path:
    """Return the directory containing the frozen arbiter model artifacts."""
    return MODELS_DIR
