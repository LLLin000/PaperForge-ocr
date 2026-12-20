"""Uniform readiness/status snapshots for every registered OCR provider.

The snapshot is the single machine-readable provider-status contract shared by
``paperforge-ocr providers --json``, ``doctor --json`` and external SDK consumers.
Credentials are reported only as environment variable names, never values.
"""

from __future__ import annotations

import importlib.util
import os
import shutil
from pathlib import Path

from paperforge_ocr.providers.base import (
    list_providers,
    provider_aliases,
    resolve_provider,
)

_PADDLE_ENV = ("PADDLEOCR_ACCESS_TOKEN", "PADDLEOCR_API_TOKEN")
_MINERU_API_ENV = ("MINERU_API_KEY", "MINERU_TOKEN")
_MINERU_AKSK_ENV = ("MINERU_ACCESS_KEY", "MINERU_SECRET_KEY")
_MINERU_OPENXLAB_ENV = ("OPENXLAB_AK", "OPENXLAB_SK")

_HELP_URLS = {
    "paddleocr": "https://aistudio.baidu.com/paddleocr/task",
    "mineru": "https://opendatalab.github.io/MinerU/usage/cli_tools/",
    "mineru-api": "https://mineru.net/apiManage/token",
    "preparsed": None,
}


def _env_present(names: tuple[str, ...]) -> bool:
    return any(bool(os.environ.get(name, "").strip()) for name in names)


def canonical_provider_name(name: str) -> str:
    key = (name or "").strip().lower()
    aliases = provider_aliases()
    canonical = aliases.get(key, key)
    registered = list_providers()
    if canonical not in registered:
        available = ", ".join(registered)
        raise ValueError(f"Unknown OCR provider {name!r}; registered: [{available}]")
    return canonical


def _aliases_for(canonical: str) -> list[str]:
    return sorted(alias for alias, target in provider_aliases().items() if target == canonical)


def provider_status(name: str) -> dict[str, object]:
    """Return a stable status snapshot for one provider (alias accepted)."""
    canonical = canonical_provider_name(name)
    caps = resolve_provider(canonical).capabilities
    credential_env: tuple[str, ...] = ()
    help_url = _HELP_URLS.get(canonical)
    state = "ready"
    reason = "provider is ready"

    if canonical == "paddleocr":
        credential_env = _PADDLE_ENV
        if not _env_present(_PADDLE_ENV):
            state = "auth_required"
            reason = "PaddleOCR API token is required to parse PDFs remotely"
    elif canonical == "mineru-api":
        credential_env = _MINERU_API_ENV + _MINERU_AKSK_ENV + _MINERU_OPENXLAB_ENV
        has_api_key = _env_present(_MINERU_API_ENV)
        has_aksk = (
            (_env_present(("MINERU_ACCESS_KEY",)) and _env_present(("MINERU_SECRET_KEY",)))
            or (_env_present(("OPENXLAB_AK",)) and _env_present(("OPENXLAB_SK",)))
        )
        if not (has_api_key or has_aksk):
            state = "auth_required"
            reason = "MinerU API requires MINERU_API_KEY or MINERU_ACCESS_KEY + MINERU_SECRET_KEY"
    elif canonical == "mineru":
        credential_env = ()
        has_sdk = importlib.util.find_spec("mineru") is not None
        has_cli = bool(shutil.which("mineru") or shutil.which("magic-pdf"))
        if not (has_sdk or has_cli):
            state = "dependency_missing"
            reason = "local MinerU SDK/CLI not found (install mineru[core] or choose mineru-api)"
    elif canonical == "preparsed":
        state = "ready"
        reason = "accepts pre-parsed OCR payloads without external credentials"

    return {
        "name": canonical,
        "aliases": _aliases_for(canonical),
        "provider_name": caps.provider_name,
        "provider_version": caps.provider_version,
        "execution_mode": caps.execution_mode.value,
        "coordinate_space": caps.coordinate_space.value,
        "supports_tables": caps.supports_tables,
        "supports_formulas": caps.supports_formulas,
        "supports_reading_order": caps.supports_reading_order,
        "max_batch_pages": caps.max_batch_pages,
        "state": state,
        "ready": state == "ready",
        "reason": reason,
        "credential_env": list(credential_env),
        "help_url": help_url,
    }


def provider_statuses() -> list[dict[str, object]]:
    """Return snapshots for all canonical providers, sorted by name."""
    return [provider_status(name) for name in list_providers()]


def default_provider_for(source: str | Path) -> str:
    """Return the OCR library's default provider for a source path/extension."""
    if isinstance(source, str) and source.lower().endswith(".pdf"):
        return "paddleocr"
    if isinstance(source, Path) and source.suffix.lower() == ".pdf":
        return "paddleocr"
    return "preparsed"
