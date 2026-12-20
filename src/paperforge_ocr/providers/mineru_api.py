"""MinerU precise OCR API v4 provider (not the markdown-only Agent API)."""

from __future__ import annotations

import base64
import email.utils
import hmac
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
from urllib.parse import quote, urlsplit
from uuid import uuid4

from paperforge_ocr.ir.geometry import CoordinateSpace
from paperforge_ocr.ir.layers import RawDocument
from paperforge_ocr.providers.base import ExecutionMode, ProviderCancelled, ProviderCapabilities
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
        max_upload_mb: int = 200, api_protocol: str = "auto", tier: str | None = None,
        ocr_mode: str = "auto", access_key: str | None = None,
        secret_key: str | None = None, openxlab_auth_url: str | None = None,
    ) -> None:
        if model_version not in {"pipeline", "vlm", "MinerU-HTML"}:
            raise ValueError(f"Unsupported MinerU API model_version: {model_version}")
        if api_protocol not in {"auto", "v1", "v4"}:
            raise ValueError("api_protocol must be 'auto', 'v1', or 'v4'")
        if tier is not None and tier not in {"flash", "basic", "standard", "advanced"}:
            raise ValueError(f"Unsupported MinerU API tier: {tier}")
        if ocr_mode not in {"auto", "txt", "ocr"}:
            raise ValueError(f"Unsupported MinerU API ocr_mode: {ocr_mode}")
        self.token = token or os.getenv("MINERU_API_KEY") or os.getenv("MINERU_TOKEN")
        self.access_key = (
            access_key or os.getenv("MINERU_ACCESS_KEY") or os.getenv("OPENXLAB_AK") or ""
        )
        self.secret_key = (
            secret_key or os.getenv("MINERU_SECRET_KEY") or os.getenv("OPENXLAB_SK") or ""
        )
        self.openxlab_auth_url = (
            openxlab_auth_url
            or os.getenv("OPENXLAB_AUTH_URL")
            or "https://openapi.openxlab.org.cn/api/v1/sso-be/api/v1/open/"
        ).rstrip("/") + "/"
        configured_url = (
            base_url or os.getenv("MINERU_API_URL") or os.getenv("MINERU_API_BASE_URL")
        )
        if configured_url:
            configured_url = configured_url.rstrip("/")
            self.base_url = configured_url if configured_url.endswith("/v4") else f"{configured_url}/v4"
            self.v1_base_url = configured_url[:-3] if configured_url.endswith("/v4") else configured_url
        else:
            self.v1_base_url = "https://mineru.net/api"
            self.base_url = f"{self.v1_base_url}/v4"
        self.api_protocol = api_protocol
        self.tier = tier
        self.ocr_mode = ocr_mode
        self._current_task_id: str | None = None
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

    @staticmethod
    def _openxlab_payload(data: Mapping[str, Any], action: str) -> Mapping[str, Any]:
        body: Any = data
        for _ in range(3):
            if not isinstance(body, Mapping):
                break
            if isinstance(body.get("data"), Mapping):
                body = body["data"]
                continue
            break
        if not isinstance(body, Mapping):
            raise MinerUApiProviderError(f"OpenXLab {action} returned an invalid payload")
        if str(data.get("msgCode") or data.get("code") or "") not in ("", "0", "10000"):
            raise MinerUApiProviderError(
                f"OpenXLab {action} failed: {data.get('msg') or data.get('message') or 'unknown error'}"
            )
        return body

    def _ensure_token(self, cancel_event: Any = None) -> str:
        if self.token:
            return self.token
        if not (self.access_key and self.secret_key):
            raise MinerUApiProviderError(
                "MinerU API requires MINERU_API_KEY or "
                "MINERU_ACCESS_KEY + MINERU_SECRET_KEY (OpenXLab AK/SK)"
            )
        headers = {"Content-Type": "application/json", "accept": "application/json"}
        auth_response = self._request(
            "POST",
            self.openxlab_auth_url + "auth",
            authenticated=False,
            cancel_event=cancel_event,
            json={"ak": self.access_key.strip()},
            headers=headers,
        )
        auth_data = self._openxlab_payload(self._json(auth_response), "auth")
        nonce = str(auth_data.get("nonce") or "")
        algorithm = str(auth_data.get("algorithm") or "HmacSHA256")
        if not nonce:
            raise MinerUApiProviderError("OpenXLab auth response omitted nonce")
        digestmod = algorithm[4:] if algorithm.startswith("Hmac") else algorithm
        digest = hmac.new(
            self.secret_key.strip().encode("utf-8"),
            nonce.encode("utf-8"),
            digestmod,
        ).digest()
        signature = base64.b64encode(digest).decode("ascii")
        jwt_response = self._request(
            "POST",
            self.openxlab_auth_url + "getJwt",
            authenticated=False,
            cancel_event=cancel_event,
            json={"ak": self.access_key.strip(), "d": signature},
            headers=headers,
        )
        jwt_data = self._openxlab_payload(self._json(jwt_response), "getJwt")
        token = str(jwt_data.get("jwt") or "")
        if not token:
            raise MinerUApiProviderError("OpenXLab getJwt response omitted jwt")
        self.token = token
        return token

    def _request(
        self, method: str, url: str, *, authenticated: bool = True, cancel_event: Any = None, **kwargs: Any,
    ) -> Any:
        headers = dict(kwargs.pop("headers", {}) or {})
        if authenticated:
            headers["Authorization"] = f"Bearer {self._ensure_token(cancel_event)}"
        for attempt in range(self.max_retries + 1):
            try:
                body = kwargs.get("data")
                if hasattr(body, "seek"):
                    body.seek(0)
                response = self._http().request(method, url, headers=headers, timeout=self.timeout, **kwargs)
                status = int(getattr(response, "status_code", 200))
                if status in {408, 429, 500, 502, 503, 504} and attempt < self.max_retries:
                    retry_after = (getattr(response, "headers", {}) or {}).get("Retry-After")
                    try:
                        delay = max(0.0, float(retry_after))
                    except (TypeError, ValueError):
                        try:
                            retry_at = email.utils.parsedate_to_datetime(retry_after)
                            delay = max(0.0, retry_at.timestamp() - time.time())
                        except (TypeError, ValueError, OverflowError):
                            delay = self.retry_backoff_s * (2 ** attempt)
                    self._sleep(delay + random.uniform(0, min(delay * 0.1, 1.0)), cancel_event)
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
                self._sleep(
                    self.retry_backoff_s * (2 ** attempt) + random.uniform(0, min(self.retry_backoff_s * 0.1, 1.0)),
                    cancel_event,
                )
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

    def cancel(self) -> bool:
        """Cancel the active v1 task, if one has been created."""
        if not self._current_task_id:
            return False
        self._ensure_token()
        try:
            self._request(
                "POST", f"{self.v1_base_url}/v1/tasks/{quote(self._current_task_id, safe='')}/cancel",
                json={}, authenticated=True,
            )
        except MinerUApiProviderError as exc:
            if "HTTP 404" not in str(exc) and "HTTP 409" not in str(exc):
                raise
        self._current_task_id = None
        return True

    @staticmethod
    def _same_origin(left: str, right: str) -> bool:
        a, b = urlsplit(left), urlsplit(right)
        return (a.scheme.lower(), a.hostname, a.port) == (b.scheme.lower(), b.hostname, b.port)

    @staticmethod
    def _task_data(response: Any) -> Mapping[str, Any]:
        data = MinerUApiProvider._json(response)
        nested = data.get("data")
        return nested if isinstance(nested, Mapping) else data

    def _check_canceled(self, cancel_event: Any) -> None:
        if cancel_event is not None and cancel_event.is_set():
            self.cancel()
            raise ProviderCancelled("MinerU API task canceled")

    def _sleep(self, seconds: float, cancel_event: Any = None) -> None:
        if cancel_event is None:
            time.sleep(seconds)
            return
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            self._check_canceled(cancel_event)
            time.sleep(min(0.2, max(0.0, deadline - time.monotonic())))

    def _parse_v1(
        self, path: Path, *, doc_id: str, progress: Callable[[str, dict[str, object]], None] | None,
        cancel_event: Any, page_range: str | None,
    ) -> RawDocument:
        import hashlib

        size = path.stat().st_size
        with path.open("rb") as pdf_file:
            sha256sum = hashlib.file_digest(pdf_file, "sha256").hexdigest()
        file_info: dict[str, Any] = {
            "file_name": path.name, "bytes": size, "sha256sum": sha256sum,
        }
        if page_range:
            file_info["page_range"] = page_range
        task_payload: dict[str, Any] = {"files": [file_info], "output_formats": ["default"]}
        if self.tier:
            task_payload["tier"] = self.tier
        if self.ocr_mode:
            task_payload["ocr_mode"] = self.ocr_mode
        self._check_canceled(cancel_event)
        created_response = self._request(
            "POST", f"{self.v1_base_url}/v1/tasks", json=task_payload, cancel_event=cancel_event,
        )
        created = self._task_data(created_response)
        task_id = created.get("task_id")
        status = str(created.get("status") or "").lower()
        files = created.get("files")
        if not task_id or not status or not isinstance(files, list) or not files:
            raise MinerUApiProviderError("MinerU Tasks API create response omitted task_id, status, or files")
        self._current_task_id = str(task_id)
        file_row = files[0]
        if not isinstance(file_row, Mapping):
            raise MinerUApiProviderError("MinerU Tasks API returned an invalid file record")
        if str(file_row.get("status") or "").lower() == "waiting-file" and file_row.get("upload"):
            upload = file_row["upload"]
            if not isinstance(upload, Mapping) or not upload.get("url"):
                raise MinerUApiProviderError("MinerU Tasks API returned invalid upload details")
            headers = dict(upload.get("headers") or {})
            if self._same_origin(str(upload["url"]), f"{self.v1_base_url}/"):
                headers["Authorization"] = f"Bearer {self.token}"
            headers["Content-Length"] = str(size)
            with path.open("rb") as pdf_file:
                self._request(
                    "PUT", str(upload["url"]), authenticated=False, cancel_event=cancel_event,
                    data=pdf_file, headers=headers,
                )
        deadline = time.monotonic() + self.job_timeout_s
        while time.monotonic() < deadline:
            self._check_canceled(cancel_event)
            current_response = self._request(
                "GET", f"{self.v1_base_url}/v1/tasks/{quote(str(task_id), safe='')}", authenticated=True,
                cancel_event=cancel_event,
            )
            current = self._task_data(current_response)
            status = str(current.get("status") or "").lower()
            rows = current.get("files") or []
            file_row = rows[0] if rows and isinstance(rows[0], Mapping) else file_row
            if progress:
                progress("ocr_progress", {"provider": "mineru-api", "state": status, "task_id": str(task_id)})
            if status in {"failed", "canceled"}:
                detail = current.get("message") or current.get("error") or file_row.get("message") or status
                raise MinerUApiProviderError(f"MinerU API task {status}: {detail}")
            if status in {"completed", "partial"}:
                result_url = file_row.get("result_url") or current.get("result_url")
                if not result_url:
                    raise MinerUApiProviderError("MinerU Tasks API completed without result_url")
                download = self._request(
                    "GET", str(result_url),
                    authenticated=self._same_origin(str(result_url), f"{self.v1_base_url}/"),
                    stream=True,
                )
                doc = self._normalize_zip(self._download_zip(download), doc_id=doc_id)
                if not doc.pages or not any(page.blocks for page in doc.pages):
                    raise MinerUApiProviderError("MinerU result ZIP normalized to an empty document")
                return RawDocument(
                    doc_id=doc.doc_id, provider_name="mineru-api", provider_version=self.model_version,
                    schema_version=doc.schema_version, raw_hash=doc.raw_hash, pages=doc.pages,
                    metadata={**doc.metadata, "task_id": str(task_id), "source_format": doc.metadata.get("source_format")},
                )
            if status not in {"waiting-file", "uploading", "pending", "running"}:
                raise MinerUApiProviderError(f"MinerU Tasks API returned unknown status: {status}")
            self._sleep(self.poll_interval_s, cancel_event)
        self._current_task_id = None
        raise MinerUApiProviderError(f"MinerU API task timed out after {self.job_timeout_s:g}s (task {task_id})")


    @staticmethod
    def _download_zip(response: Any) -> BytesIO:
        result = BytesIO()
        chunks = getattr(response, "iter_content", None)
        if chunks is None:
            result.write(response.content)
        else:
            for chunk in chunks(chunk_size=64 * 1024):
                if chunk:
                    result.write(chunk)
        result.seek(0)
        return result

    def _normalize_zip(self, content: bytes | BytesIO, *, doc_id: str) -> RawDocument:
        try:
            with zipfile.ZipFile(BytesIO(content) if isinstance(content, bytes) else content) as archive:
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
        cancel_event = kwargs.get("cancel_event")
        self._ensure_token(cancel_event)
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
        cancel_event = kwargs.get("cancel_event")
        page_range = kwargs.get("page_range")
        selected = self.api_protocol
        if selected in {"auto", "v1"}:
            try:
                return self._parse_v1(
                    path, doc_id=doc_id or path.stem, progress=progress,
                    cancel_event=cancel_event, page_range=page_range,
                )
            except MinerUApiProviderError as exc:
                text = str(exc).lower()
                unavailable = (
                    "http 404:" in text or "http 405:" in text
                    or "api error 404:" in text or "api error 405:" in text
                    or ("http " not in text and "endpoint not found" in text)
                )
                if selected != "auto" or not unavailable:
                    raise
        if cancel_event is not None:
            self._check_canceled(cancel_event)
        return self._parse_v4(
            path, doc_id=doc_id or path.stem, progress=progress, cancel_event=cancel_event,
        )
    def _parse_v4(
        self, path: Path, *, doc_id: str,
        progress: Callable[[str, dict[str, object]], None] | None, cancel_event: Any = None,
    ) -> RawDocument:
        data_id = uuid4().hex[:30]
        payload = {"files": [{"name": path.name, "data_id": data_id}], "model_version": self.model_version,
                   "language": self.language, "is_ocr": self.is_ocr,
                   "enable_formula": self.enable_formula, "enable_table": self.enable_table}
        result = self._json(self._request(
            "POST", f"{self.base_url}/file-urls/batch", json=payload, cancel_event=cancel_event,
        ))
        data = result.get("data") or {}
        batch_id = data.get("batch_id")
        urls = data.get("file_urls") or []
        if not batch_id or not urls:
            raise MinerUApiProviderError("MinerU API upload preflight did not return batch_id and file_urls")
        with path.open("rb") as pdf_file:
            self._request(
                "PUT", urls[0], authenticated=False, cancel_event=cancel_event, data=pdf_file,
                headers={"Content-Type": "application/pdf"},
            )
        deadline = time.monotonic() + self.job_timeout_s
        while time.monotonic() < deadline:
            self._check_canceled(cancel_event)
            result = self._json(self._request(
                "GET", f"{self.base_url}/extract-results/batch/{batch_id}", cancel_event=cancel_event,
            ))
            rows = (result.get("data") or {}).get("extract_result") or []
            row = next((r for r in rows if r.get("data_id") == data_id),
                       next((r for r in rows if r.get("file_name") == path.name), {}))
            state = str(row.get("state") or "pending").lower()
            if progress:
                progress("ocr_progress", {"provider": "mineru-api", "state": state, "batch_id": str(batch_id)})
            if state == "failed":
                raise MinerUApiProviderError(f"MinerU API extraction failed: {row.get('err_msg') or 'unknown error'}")
            if state == "done":
                zip_url = row.get("full_zip_url")
                if not zip_url:
                    raise MinerUApiProviderError("MinerU API completed without full_zip_url")
                zip_response = self._request("GET", zip_url, authenticated=False)
                doc = self._normalize_zip(zip_response.content, doc_id=doc_id)
                if not doc.pages or not any(page.blocks for page in doc.pages):
                    raise MinerUApiProviderError("MinerU result ZIP normalized to an empty document")
                self._current_task_id = None
                return RawDocument(
                    doc_id=doc.doc_id, provider_name="mineru-api", provider_version=self.model_version,
                    schema_version=doc.schema_version, raw_hash=doc.raw_hash, pages=doc.pages,
                    metadata={**doc.metadata, "batch_id": str(batch_id), "source_format": doc.metadata.get("source_format")},
                )
            if state not in {"waiting-file", "uploading", "pending", "running", "converting"}:
                raise MinerUApiProviderError(f"MinerU API returned unknown extraction state: {state}")
            self._sleep(self.poll_interval_s, cancel_event)
        raise MinerUApiProviderError(f"MinerU API job timed out after {self.job_timeout_s:g}s (batch {batch_id})")

