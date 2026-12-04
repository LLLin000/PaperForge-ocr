"""Optional local fixture-path helpers (CI-portable skip-if-absent)."""

from __future__ import annotations

import os
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def get_reference_fixtures_dir() -> Path | None:
    """Locate optional local reference fixtures via env var or sibling workspace."""
    env_dir = os.environ.get("PFOCR_REFERENCE_FIXTURES")
    if env_dir:
        candidate = Path(env_dir)
        if candidate.is_dir():
            return candidate
    sibling = (
        REPO_ROOT.parent.parent
        / "Med"
        / "Research"
        / "99_System"
        / "LiteraturePipeline"
        / "github-release"
        / "tests"
        / "fixtures"
    )
    if sibling.is_dir():
        return sibling
    return None


def get_real_academic_pdfs() -> list[Path]:
    """Locate optional local multi-page academic PDFs for extended parity checks."""
    env_dir = os.environ.get("PFOCR_ZOTERO_STORAGE")
    storage_dir = (
        Path(env_dir)
        if env_dir
        else REPO_ROOT.parent.parent / "Med" / "Research" / "99_System" / "Zotero" / "storage"
    )
    if not storage_dir.is_dir():
        return []
    candidates = [
        storage_dir
        / "25AQPG4N"
        / "He - 2024 - Gel microspheres enhance the stemness of ADSCs by regulating cell-ECM interaction.pdf",
        storage_dir
        / "2AETLSJS"
        / "Collarile 等 - 2018 - Biophysical stimulation improves clinical results of matrix-assisted autologous chondrocyte implanta.pdf",
        storage_dir
        / "26EUQKI8"
        / "Imler 等 - 2024 - Evolutionary immunology to explore original antivi.pdf",
    ]
    return [p for p in candidates if p.is_file()]
