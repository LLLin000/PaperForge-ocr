"""Sequential pairing pass runner."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from paperforge_ocr.association.pairing.types import PassReport


def run_pairing_passes(state: Any, pass_classes: Sequence[type]) -> list[PassReport]:
    """Instantiate and execute each pairing pass in order against ``state``."""
    reports: list[PassReport] = []
    for pass_cls in pass_classes:
        reports.append(pass_cls().run(state))
    return reports
