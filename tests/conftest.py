"""Shared pytest configuration and src-path registration for PaperForge-ocr."""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
TESTS_DIR = REPO_ROOT / "tests"
for path in (str(TESTS_DIR), str(SRC_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)
