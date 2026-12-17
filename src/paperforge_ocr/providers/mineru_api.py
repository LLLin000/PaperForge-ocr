"""MinerU precise OCR API v4 provider (not the markdown-only Agent API)."""

from __future__ import annotations

import email.utils
import json
import os
import random
import time
import urllib.error
import zipfile
from collections.abc import Callable, Mapping, Sequence
from io import BytesIO
from pathlib import Path, PurePosixPath
from typing import Any
from uuid import uuid4

from paperforge_ocr.ir.geometry import CoordinateSpace
from paperforge_ocr.ir.layers import RawDocument
from paperforge_ocr.providers.base import ExecutionMode, ProviderCapabilities
from paperforge_ocr.providers.mineru import MinerUProviderError, normalize_mineru_payload


class MinerUApiProviderError(MinerUProviderError):
    """Raised when MinerU cloud OCR fails."""


class MinerUApiProvider:
    def __init__(
        self, *, token: str | None = None, base_url: str | None = None,
        model_version: str = "vlm", language: str = "ch", is_ocr: bool = False,
        enable_formula: bool = True, enable_table: bool = True, timeout: float = 120,
        job_timeout_s: float = 600, poll_interval_s: float = 3.0, max_retries: int = 3,
        retry_backoff_s: float = 1.0, session: Any = None, transport: Any = None,
        max_upload_mb: int = 200,
    ) -> None:
        if model_version not in {"pipeline", "vlm", "MinerU-HTML"}:
            raise ValueError(f"Unsupported MinerU API model_version: {model_version}")
        self.token = token or os.getenv("MINERU_API_KEY")
        self.base_url = (
            base_url or os.getenv("MINERU_API_URL") or os.getenv("MINERU_API_BASE_URL")
            or "https://mineru.net/api/v4"
        ).rstrip("/")
        self.model_version = model_version
        self.language = language
        self.is_ocr = is_ocr
        self.enable_formula = enable_formula
        self.enable_table = enable_table
        self.timeout = timeout
        self.job_timeout_s = job_timeout_s
        self.poll_interval_s = poll_interval_s
        self.max_retries = max_retries
        self.retry_backoff_s = retry_backoff_s
        self._session = session or transport
        self.max_upload_bytes = max_upload_mb * 1024 * 1024
        self._capabilities = ProviderCapabilities(
            provider_name="mineru-api", provider_version=model_version,
            execution_mode=ExecutionMode.ASYNC_REMOTE, coordinate_space=CoordinateSpace.PROVIDER,
            supports_tables=enable_table, supports_formulas=enable_formula,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def supported_execution_modes(self) -> tuple[ExecutionMode, ...]:
        return (ExecutionMode.PREPARSED_IMPORT, ExecutionMode.ASYNC_REMOTE)

    def _http(self) -> Any:
        if self._session is None:
            import requests
            self._session = requests.Session()
        return self._session

    def _request(self, method: str, url: str, *, authenticated: bool = True, **kwargs: Any) -> Any:
        headers = dict(kwargs.pop("headers", {}) or {})
        if authenticated:
            if not self.token:
                raise MinerUApiProviderError("MINERU_API_KEY is required to OCR a PDF with MinerU API v4")
            headers["Authorization"] = f"Bearer {self.token}"
        for attempt in range(self.max_retries + 1):
            try:
                body = kwargs.get("data")
                if hasattr(body, "seek"):
                    body.seek(0)
                response = self._http().request(method, url, headers=headers, timeout=self.timeout, **kwargs)
                status = int(getattr(response, "status_code", 200))
                if (status in {408, 409, 425, 429} or status >= 500) and attempt < self.max_retries:
                    retry_after = (getattr(response, "headers", {}) or {}).get("Retry-After")
                    try:
                        delay = max(0.0, float(retry_after))
                    except (TypeError, ValueError):
                        try:
                            retry_at = email.utils.parsedate_to_datetime(retry_after)
                            delay = max(0.0, retry_at.timestamp() - time.time())
                        except (TypeError, ValueError, OverflowError):
                            delay = self.retry_backoff_s * (2 ** attempt)
                    time.sleep(delay + random.uniform(0, min(delay * 0.1, 1.0)))
                    continue
                if status >= 400:
                    raise MinerUApiProviderError(f"MinerU API HTTP {status}: {getattr(response, 'text', '')[:500]}")
                return response
            except MinerUApiProviderError:
                raise
            except Exception as exc:
                try:
                    import requests
                    retryable = isinstance(exc, requests.RequestException)
                except ImportError:
                    retryable = False
                retryable = retryable or isinstance(
                    exc, (TimeoutError, OSError, urllib.error.URLError)
                )
                if not retryable or attempt >= self.max_retries:
                    raise MinerUApiProviderError(f"MinerU API request failed: {exc}") from exc
                time.sleep(self.retry_backoff_s * (2 ** attempt) + random.uniform(0, min(self.retry_backoff_s * 0.1, 1.0)))
        raise MinerUApiProviderError("MinerU API request exhausted retries")

    @staticmethod
    def _json(response: Any) -> Mapping[str, Any]:
        try:
            data = response.json()
        except Exception as exc:
            raise MinerUApiProviderError(f"MinerU API returned invalid JSON: {exc}") from exc
        if not isinstance(data, Mapping):
            raise MinerUApiProviderError("MinerU API returned a non-object JSON response")
        code = data.get("code", 0)
        if code not in (0, "0", None):
            known = {"A0202": "invalid or expired API token", "A0211": "token expired; refresh the API token"}
            explanation = known.get(str(code), "check API credentials, quota, and request parameters")
            raise MinerUApiProviderError(f"MinerU API error {code}: {data.get('msg') or data.get('message') or explanation}")
        return data

    def _normalize_zip(self, content: bytes, *, doc_id: str) -> RawDocument:
        try:
            with zipfile.ZipFile(BytesIO(content)) as archive:
                if archive.testzip() is not None:
                    raise MinerUApiProviderError("MinerU result ZIP failed integrity validation")
                for info in archive.infolist():
                    path = PurePosixPath(info.filename)
                    if path.is_absolute() or ".." in path.parts:
                        raise MinerUApiProviderError("MinerU result ZIP contains an unsafe path")
                candidates = [i for i in archive.infolist() if i.filename.lower().endswith(".json")]
                candidates.sort(key=lambda i: ("content_list" not in i.filename, "middle" not in i.filename, i.filename))
                for info in candidates:
                    try:
                        payload = json.loads(archive.read(info))
                        return normalize_mineru_payload(payload, doc_id=doc_id, provider_version=self.model_version)
                    except (json.JSONDecodeError, MinerUProviderError):
                        continue
        except zipfile.BadZipFile as exc:
            raise MinerUApiProviderError("MinerU result was not a valid ZIP archive") from exc
        raise MinerUApiProviderError("MinerU result ZIP contains no supported content_list or middle JSON")

    def parse_document(
        self, source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]], *,
        doc_id: str | None = None, progress: Callable[[str, dict[str, object]], None] | None = None,
        **kwargs: Any,
    ) -> RawDocument:
        if isinstance(source, (Mapping, list, tuple)):
            return normalize_mineru_payload(source, doc_id=doc_id or "in_memory", provider_version=self.model_version)
        path = Path(source)
        if path.suffix.lower() == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            return normalize_mineru_payload(payload, doc_id=doc_id or path.stem, provider_version=self.model_version)
        if path.suffix.lower() != ".pdf":
            raise MinerUApiProviderError(f"Unsupported MinerU API input source: {source!r}")
        if not self.token:
            raise MinerUApiProviderError("MINERU_API_KEY is required to OCR a PDF with MinerU API v4")
        size = path.stat().st_size
        if size > self.max_upload_bytes:
            raise MinerUApiProviderError(f"PDF is {size / 1024 / 1024:.1f} MiB; MinerU API upload limit is {self.max_upload_bytes / 1024 / 1024:.0f} MiB")
        total_pages = None
        try:
            import pypdfium2
            pdf = pypdfium2.PdfDocument(str(path))
            total_pages = len(pdf)
            pdf.close()
        except ImportError:
            pass
        except Exception as exc:
            raise MinerUApiProviderError(f"Could not inspect PDF page count: {exc}") from exc
        if total_pages is not None and total_pages > 200:
            raise MinerUApiProviderError(f"PDF has {total_pages} pages; MinerU API limit is 200 pages")

        data_id = uuid4().hex[:30]
        payload = {"files": [{"name": path.name, "data_id": data_id}], "model_version": self.model_version,
                   "language": self.language, "is_ocr": self.is_ocr,
                   "enable_formula": self.enable_formula, "enable_table": self.enable_table}
        result = self._json(self._request("POST", f"{self.base_url}/file-urls/batch", json=payload))
        data = result.get("data") or {}
        batch_id = data.get("batch_id")
        urls = data.get("file_urls") or []
        if not batch_id or not urls:
            raise MinerUApiProviderError("MinerU API upload preflight did not return batch_id and file_urls")
        with path.open("rb") as pdf_file:
            self._request(
                "PUT", urls[0], authenticated=False, data=pdf_file,
                headers={"Content-Type": "application/pdf"},
            )
        deadline = time.monotonic() + self.job_timeout_s
        while time.monotonic() < deadline:
            result = self._json(self._request("GET", f"{self.base_url}/extract-results/batch/{batch_id}"))
            rows = (result.get("data") or {}).get("extract_result") or []
            row = next(
                (r for r in rows if r.get("data_id") == data_id),
                next((r for r in rows if r.get("file_name") == path.name), {}),
            )
            state = str(row.get("state") or "pending").lower()
            if progress:
                event: dict[str, object] = {"provider": "mineru-api", "state": state, "batch_id": str(batch_id)}
                for key in ("extracted_pages", "total_pages"):
                    if row.get(key) is not None:
                        event[key] = row[key]
                progress("ocr_progress", event)
            if state == "failed":
                raise MinerUApiProviderError(f"MinerU API extraction failed: {row.get('err_msg') or 'unknown error'}")
            if state == "done":
                zip_url = row.get("full_zip_url")
                if not zip_url:
                    raise MinerUApiProviderError("MinerU API completed without full_zip_url")
                zip_response = self._request("GET", zip_url, authenticated=False)
                doc = self._normalize_zip(zip_response.content, doc_id=doc_id or path.stem)
                if not doc.pages or not any(page.blocks for page in doc.pages):
                    raise MinerUApiProviderError("MinerU result ZIP normalized to an empty document")
                return RawDocument(
                    doc_id=doc.doc_id, provider_name="mineru-api", provider_version=self.model_version,
                    schema_version=doc.schema_version, raw_hash=doc.raw_hash, pages=doc.pages,
                    metadata={**doc.metadata, "batch_id": str(batch_id), "source_format": doc.metadata.get("source_format")},
                )
            if state not in {"waiting-file", "pending", "running", "converting"}:
                raise MinerUApiProviderError(f"MinerU API returned unknown extraction state: {state}")
            time.sleep(self.poll_interval_s)
        raise MinerUApiProviderError(f"MinerU API job timed out after {self.job_timeout_s:g}s (batch {batch_id})")
