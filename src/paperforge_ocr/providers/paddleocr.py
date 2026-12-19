"""PaddleOCR provider adapter: decoupled transport and L1 RawDocument normalization."""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from paperforge_ocr.ir.geometry import BBox, CoordinateSpace
from paperforge_ocr.ir.layers import RawBlock, RawDocument, RawPage
from paperforge_ocr.providers.base import (
    ExecutionMode,
    OCRProvider,
    ProviderCancelled,
    ProviderCapabilities,
    ProviderStatus,
    compute_raw_hash,
)

DEFAULT_JOB_URL = "https://paddleocr.aistudio-app.com/api/v2/ocr/jobs"
DEFAULT_MODEL = "PaddleOCR-VL-1.8"


class PaddleOCRProviderError(Exception):
    """Provider-level failure (transport / rejection / schema)."""


def normalize_provider_state(state: str) -> ProviderStatus:
    s = (state or "").strip().lower()
    if s in ("pending", "queued", "waiting"):
        return ProviderStatus.QUEUED
    if s == "running":
        return ProviderStatus.RUNNING
    if s in ("done", "complete", "completed", "success", "succeeded"):
        return ProviderStatus.DONE
    if s in ("error", "failed", "failure"):
        return ProviderStatus.FAILED
    return ProviderStatus.UNKNOWN


def extract_paddleocr_result_url(job_payload: Mapping[str, Any]) -> str | None:
    if not isinstance(job_payload, Mapping):
        return None
    data = job_payload.get("data")
    candidates = [job_payload]
    if isinstance(data, Mapping):
        candidates.insert(0, data)
    for candidate in candidates:
        result_url = candidate.get("resultUrl")
        value = (
            result_url.get("jsonUrl")
            if isinstance(result_url, Mapping)
            else result_url
        ) or candidate.get("resultJsonUrl")
        if value:
            return str(value)
    return None


def iter_paddleocr_page_results(raw_payload: Any) -> Iterator[dict[str, Any]]:
    """Yield per-page PaddleOCR layout results from dict or batched list payloads."""
    if isinstance(raw_payload, Mapping):
        if "layoutParsingResults" in raw_payload:
            for page_res in raw_payload.get("layoutParsingResults") or ():
                if isinstance(page_res, Mapping):
                    yield dict(page_res)
            return
        for nested_key in ("result", "data"):
            nested = raw_payload.get(nested_key)
            if isinstance(nested, Mapping) and "layoutParsingResults" in nested:
                for page_res in nested.get("layoutParsingResults") or ():
                    if isinstance(page_res, Mapping):
                        yield dict(page_res)
                return
        if "prunedResult" in raw_payload:
            yield dict(raw_payload)
        return

    if isinstance(raw_payload, Sequence) and not isinstance(raw_payload, (str, bytes)):
        for item in raw_payload:
            if not isinstance(item, Mapping):
                continue
            if "layoutParsingResults" in item or "result" in item or "data" in item or "prunedResult" in item:
                yield from iter_paddleocr_page_results(item)


def _infer_page_dims_from_blocks(
    blocks: Sequence[Mapping[str, Any]], width: float, height: float
) -> tuple[float, float]:
    if width > 0.0 and height > 0.0:
        return (width, height)
    max_x = max((float(b["block_bbox"][2]) for b in blocks if len(b.get("block_bbox") or ()) >= 4), default=0.0)
    max_y = max((float(b["block_bbox"][3]) for b in blocks if len(b.get("block_bbox") or ()) >= 4), default=0.0)
    return (max(1.0, max_x) if max_x > 1.0 else 1200.0, max(1.0, max_y) if max_y > 1.0 else 1600.0)


def normalize_paddleocr_payload(
    raw_payload: Any,
    *,
    doc_id: str,
    provider_name: str = "paddleocr",
    provider_version: str = DEFAULT_MODEL,
) -> RawDocument:
    """Normalize any PaddleOCR layoutParsingResults payload into immutable L1 RawDocument."""
    raw_pages: list[RawPage] = []
    for page_num, page_res in enumerate(iter_paddleocr_page_results(raw_payload), start=1):
        pruned = page_res.get("prunedResult")
        if pruned is not None and not isinstance(pruned, Mapping):
            raise ValueError(
                f"Malformed PaddleOCR page {page_num}: prunedResult must be a mapping, got {type(pruned).__name__}"
            )
        pruned = pruned or {}
        raw_blocks_list = pruned.get("parsing_res_list") or []
        pw = float(pruned.get("width") or 0.0)
        ph = float(pruned.get("height") or 0.0)
        pw, ph = _infer_page_dims_from_blocks(raw_blocks_list, pw, ph)

        ir_blocks: list[RawBlock] = []
        for idx, blk in enumerate(raw_blocks_list):
            if not isinstance(blk, Mapping):
                continue
            raw_bid = blk.get("block_id")
            block_id = f"p{page_num}_b{idx}" if raw_bid is None else str(raw_bid)
            # Ensure block_id uniqueness per page if duplicate raw IDs exist
            if raw_bid is not None and not str(raw_bid).startswith(f"p{page_num}_"):
                block_id = f"p{page_num}_b{raw_bid}"

            raw_order_val = blk.get("block_order")
            raw_order = int(raw_order_val) if raw_order_val is not None else idx

            bb_coords = blk.get("block_bbox") or blk.get("bbox") or [0.0, 0.0, 0.0, 0.0]
            if len(bb_coords) < 4:
                bb_coords = [0.0, 0.0, 0.0, 0.0]
            raw_box = BBox.from_xyxy(bb_coords, CoordinateSpace.PROVIDER)
            norm_box = raw_box.normalize(pw, ph, clamp=True)

            text = blk.get("block_content")
            if text is None:
                text = blk.get("text", "")
            if isinstance(text, list):
                text = ""

            extra: dict[str, Any] = {}
            if blk.get("group_id") is not None:
                extra["group_id"] = blk["group_id"]
            if raw_bid is not None:
                extra["provider_block_id"] = raw_bid
            if blk.get("block_polygon_points") is not None:
                extra["polygon"] = blk["block_polygon_points"]

            conf = blk.get("confidence") or blk.get("score")
            ir_blocks.append(
                RawBlock(
                    block_id=block_id,
                    page=page_num,
                    text=str(text or ""),
                    raw_label=str(blk.get("block_label") or blk.get("raw_label") or "unknown"),
                    raw_order=raw_order,
                    bbox=norm_box,
                    raw_bbox=raw_box,
                    confidence=float(conf) if conf is not None else None,
                    extra=extra,
                )
            )

        raw_pages.append(
            RawPage(
                page=page_num,
                width=pw,
                height=ph,
                blocks=tuple(ir_blocks),
                rotation=0,
            )
        )

    raw_hash = compute_raw_hash(raw_pages)
    return RawDocument(
        doc_id=doc_id,
        provider_name=provider_name,
        provider_version=provider_version,
        schema_version="2.0.0",
        raw_hash=raw_hash,
        pages=tuple(raw_pages),
    )


class _UrllibResponse:
    """Minimal ``requests.Response``-compatible adapter backed by stdlib ``urllib.request``."""

    def __init__(self, status_code: int, body: bytes) -> None:
        self.status_code = status_code
        self._body = body
        self.text = body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise PaddleOCRProviderError(f"HTTP {self.status_code}: {self.text[:200]}")


def _encode_multipart_formdata(
    fields: Mapping[str, str], files: Mapping[str, Any]
) -> tuple[bytes, str]:
    boundary = f"----paperforgeocr-{uuid.uuid4().hex}"
    chunks: list[bytes] = []
    for name, val in fields.items():
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
                f"{val}\r\n"
            ).encode()
        )
    for field_name, file_obj in files.items():
        filename = Path(getattr(file_obj, "name", "document.pdf") or "document.pdf").name
        content = file_obj.read()
        if isinstance(content, str):
            content = content.encode()
        chunks.append(
            (
                f"--{boundary}\r\n"
                f'Content-Disposition: form-data; name="{field_name}"; filename="{filename}"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n"
            ).encode()
        )
        chunks.append(content)
        chunks.append(b"\r\n")
    chunks.append(f"--{boundary}--\r\n".encode())
    return b"".join(chunks), f"multipart/form-data; boundary={boundary}"


class _UrllibSession:
    """Zero-dependency HTTP session fallback when ``requests`` is not installed."""

    def _send(self, req: urllib.request.Request, *, timeout: int) -> _UrllibResponse:
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _UrllibResponse(int(getattr(resp, "status", 200) or 200), resp.read())
        except urllib.error.HTTPError as exc:
            body = exc.read() if exc.fp is not None else str(exc).encode("utf-8", errors="replace")
            return _UrllibResponse(int(exc.code), body)
        except urllib.error.URLError:
            raise

    def post(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        data: Mapping[str, str] | None = None,
        files: Mapping[str, Any] | None = None,
        timeout: int = 120,
    ) -> _UrllibResponse:
        body, content_type = _encode_multipart_formdata(data or {}, files or {})
        req_headers = dict(headers or {})
        req_headers["Content-Type"] = content_type
        req = urllib.request.Request(url, data=body, headers=req_headers, method="POST")
        return self._send(req, timeout=timeout)

    def get(
        self,
        url: str,
        *,
        headers: Mapping[str, str] | None = None,
        timeout: int = 120,
    ) -> _UrllibResponse:
        req = urllib.request.Request(url, headers=dict(headers or {}), method="GET")
        return self._send(req, timeout=timeout)


class PaddleOCRTransport:
    """Optional HTTP transport client for PaddleOCR AI Studio async jobs API."""

    def __init__(
        self,
        token: str,
        job_url: str = DEFAULT_JOB_URL,
        model: str = DEFAULT_MODEL,
        optional_payload: dict[str, Any] | None = None,
        timeout: int = 120,
        max_retries: int = 3,
        retry_backoff_s: float = 1.0,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._token = token
        self._job_url = job_url.rstrip("/")
        self._model = model
        # Digital-native papers must keep source PDF coordinates; orientation/unwarping/chart
        # re-cropping causes provider-side job failures and offset boxes. Callers can override.
        self._optional_payload = {
            "useDocOrientationClassify": False,
            "useDocUnwarping": False,
            "useChartRecognition": False,
            **dict(optional_payload or {}),
        }
        self._timeout = timeout
        self._max_retries = max_retries
        self._retry_backoff_s = retry_backoff_s
        self._sleep = sleep
        self._session: Any = None

    def _retry_delay(self, response: Any, attempt: int) -> float:
        headers = getattr(response, "headers", {}) or {}
        try:
            return max(0.0, float(headers.get("Retry-After")))
        except (TypeError, ValueError):
            return self._retry_backoff_s * (2**attempt)

    def _request(self, method: str, url: str, **kwargs: Any) -> Any:
        for attempt in range(self._max_retries + 1):
            delay = self._retry_backoff_s * (2**attempt)
            try:
                for file_obj in (kwargs.get("files") or {}).values():
                    if hasattr(file_obj, "seek"):
                        file_obj.seek(0)
                resp = getattr(self._get_session(), method)(url, **kwargs)
            except Exception as exc:
                try:
                    import requests
                    network_error = isinstance(exc, requests.RequestException)
                except ImportError:
                    network_error = False
                if isinstance(exc, (urllib.error.URLError, urllib.error.HTTPError)):
                    network_error = True
                if not network_error or attempt == self._max_retries:
                    raise PaddleOCRProviderError(f"HTTP request failed: {exc}") from exc
            else:
                if resp.status_code not in (408, 429) and resp.status_code < 500:
                    return resp
                if attempt == self._max_retries:
                    return resp
                delay = self._retry_delay(resp, attempt)
            self._sleep(delay)
        raise AssertionError("unreachable")

    def _get_session(self) -> Any:
        if self._session is None:
            try:
                import requests

                self._session = requests.Session()
            except ImportError:
                self._session = _UrllibSession()
        return self._session

    def _headers(self) -> dict[str, str]:
        return {"Authorization": f"Bearer {self._token}"}

    def submit(
        self, pdf_path: str | Path, batch_id: str | None = None,
        page_ranges: str | Sequence[int] | None = None,
    ) -> str:
        with open(pdf_path, "rb") as fh:
            data: dict[str, str] = {"model": self._model}
            if self._optional_payload:
                data["optionalPayload"] = json.dumps(self._optional_payload)
            if batch_id:
                data["batchId"] = batch_id
            if page_ranges is not None:
                data["pageRanges"] = (
                    page_ranges if isinstance(page_ranges, str)
                    else json.dumps(list(page_ranges), separators=(",", ":"))
                )
            resp = self._request(
                "post",
                self._job_url,
                headers=self._headers(),
                data=data,
                files={"file": fh},
                timeout=self._timeout,
            )
        if resp.status_code not in (200, 201):
            raise PaddleOCRProviderError(
                f"upload rejected ({resp.status_code}): {resp.text[:300]}"
            )
        try:
            return str(resp.json()["data"]["jobId"])
        except (ValueError, KeyError, TypeError) as exc:
            raise PaddleOCRProviderError(f"upload response missing jobId: {resp.text[:200]}") from exc

    def get_job_status(self, job_id: str) -> tuple[ProviderStatus, dict[str, Any]]:
        resp = self._request(
            "get",
            f"{self._job_url}/{job_id}",
            headers=self._headers(),
            timeout=self._timeout,
        )
        if resp.status_code != 200:
            raise PaddleOCRProviderError(
                f"job status failed ({resp.status_code}): {resp.text[:200]}"
            )
        try:
            body = resp.json()
        except (ValueError, TypeError) as exc:
            raise PaddleOCRProviderError(f"Invalid job status JSON: {resp.text[:200]}") from exc
        payload = body.get("data", body) if isinstance(body, Mapping) else {}
        return normalize_provider_state(str(payload.get("state", ""))), dict(payload)

    def fetch_result(self, result_url: str) -> list[dict[str, Any]]:
        resp = self._request("get", result_url, timeout=self._timeout)
        if resp.status_code >= 400:
            raise PaddleOCRProviderError(f"Result fetch failed ({resp.status_code}): {resp.text[:200]}")
        try:
            return [json.loads(line) for line in resp.text.splitlines() if line.strip()]
        except ValueError as exc:
            raise PaddleOCRProviderError(f"Invalid result JSON: {resp.text[:200]}") from exc


class PaddleOCRProvider:
    """PaddleOCR provider; cancellation stops local polling, not the remote job."""

    def __init__(
        self,
        *,
        token: str | None = None,
        job_url: str | None = None,
        model: str | None = None,
        optional_payload: dict[str, Any] | None = None,
        timeout: int = 120,
        max_retries: int = 3,
        retry_backoff_s: float = 1.0,
        max_upload_mb: float = 50,
        poll_interval_s: float = 3.0,
        max_wait_s: float = 600.0,
        page_ranges: str | Sequence[int] | None = None,
    ) -> None:
        token = token or os.getenv("PADDLEOCR_ACCESS_TOKEN") or os.getenv("PADDLEOCR_API_TOKEN")
        configured_url = job_url or os.getenv("PADDLEOCR_JOB_URL")
        if not configured_url:
            base_url = os.getenv("PADDLEOCR_BASE_URL")
            configured_url = (
                base_url.rstrip("/")
                if base_url and base_url.rstrip("/").endswith("/api/v2/ocr/jobs")
                else f"{base_url.rstrip('/')}/api/v2/ocr/jobs" if base_url else DEFAULT_JOB_URL
            )
        model = model or os.getenv("PADDLEOCR_MODEL") or DEFAULT_MODEL
        self._model = model
        self._max_upload_bytes = int(max_upload_mb * 1024 * 1024)
        self._poll_interval_s = poll_interval_s
        self._max_wait_s = max_wait_s
        self._page_ranges = page_ranges
        self._transport = (
            PaddleOCRTransport(
                token=token,
                job_url=configured_url,
                model=model,
                optional_payload=optional_payload,
                timeout=timeout,
                max_retries=max_retries,
                retry_backoff_s=retry_backoff_s,
            )
            if token
            else None
        )
        self._capabilities = ProviderCapabilities(
            provider_name="paddleocr",
            provider_version=model,
            execution_mode=ExecutionMode.ASYNC_REMOTE,
            coordinate_space=CoordinateSpace.PROVIDER,
            supports_tables=True,
            supports_formulas=True,
            supports_reading_order=True,
            max_batch_pages=100,
        )

    @property
    def capabilities(self) -> ProviderCapabilities:
        return self._capabilities

    @property
    def transport(self) -> PaddleOCRTransport | None:
        return self._transport

    def normalize_to_raw_observation(
        self,
        raw_payload: Any,
        *,
        doc_id: str,
    ) -> RawDocument:
        return normalize_paddleocr_payload(
            raw_payload,
            doc_id=doc_id,
            provider_name="paddleocr",
            provider_version=self._model,
        )

    def parse_document(
        self,
        source: str | Path | Mapping[str, Any] | Sequence[Mapping[str, Any]],
        *,
        doc_id: str | None = None,
        poll_interval_s: float | None = None,
        max_wait_s: float | None = None,
        progress: Callable[[str, dict[str, object]], None] | None = None,
        **kwargs: Any,
    ) -> RawDocument:
        cancel_event = kwargs.get("cancel_event")
        if cancel_event is not None and cancel_event.is_set():
            raise ProviderCancelled("PaddleOCR operation cancelled")
        if isinstance(source, (Mapping, list, tuple)):
            resolved_id = doc_id or "in_memory"
            return self.normalize_to_raw_observation(source, doc_id=resolved_id)

        path = Path(source)
        resolved_id = doc_id or path.stem
        suffix = path.suffix.lower()
        if suffix == ".json":
            payload = json.loads(path.read_text(encoding="utf-8"))
            return self.normalize_to_raw_observation(payload, doc_id=resolved_id)
        if suffix == ".jsonl":
            payload = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
            return self.normalize_to_raw_observation(payload, doc_id=resolved_id)

        if suffix == ".pdf":
            if self._transport is None:
                raise PaddleOCRProviderError("PaddleOCR API token is required to submit a PDF remotely")
            limit = kwargs.get("max_upload_mb")
            max_bytes = int(float(limit) * 1024 * 1024) if limit is not None else self._max_upload_bytes
            if path.stat().st_size > max_bytes:
                raise PaddleOCRProviderError(f"PDF exceeds upload limit of {max_bytes / 1024 / 1024:g} MiB")
            if progress:
                progress("ocr_progress", {"provider": "paddleocr", "state": "submitted"})
            page_ranges = kwargs.get("page_ranges", self._page_ranges)
            if cancel_event is not None and cancel_event.is_set():
                raise ProviderCancelled("PaddleOCR operation cancelled")
            job_id = self._transport.submit(
                path, batch_id=kwargs.get("batch_id"), page_ranges=page_ranges
            )
            deadline = time.monotonic() + (
                self._max_wait_s if max_wait_s is None else max_wait_s
            )
            poll_interval = self._poll_interval_s if poll_interval_s is None else poll_interval_s
            previous_status = None
            previous_pages = None
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise ProviderCancelled("PaddleOCR operation cancelled")
                status, job_payload = self._transport.get_job_status(job_id)
                if cancel_event is not None and cancel_event.is_set():
                    raise ProviderCancelled("PaddleOCR operation cancelled")
                state = status.name.lower()
                extracted = job_payload.get("extracted_pages", job_payload.get("extract_progress"))
                extracted_pages = total_pages = None
                if isinstance(extracted, Mapping):
                    extracted_pages = extracted.get("extracted_pages", extracted.get("extractedPages", extracted.get("current")))
                    total_pages = extracted.get("total_pages", extracted.get("totalPages", extracted.get("total")))
                elif extracted is not None:
                    extracted_pages = extracted
                total_pages = job_payload.get("total_pages", total_pages)
                page_progress = (extracted_pages, total_pages)
                if progress and (status != previous_status or page_progress != previous_pages):
                    event: dict[str, object] = {"provider": "paddleocr", "state": state, "job_id": job_id}
                    if extracted_pages is not None:
                        event["extracted_pages"] = extracted_pages
                    if total_pages is not None:
                        event["total_pages"] = total_pages
                    progress("ocr_progress", event)
                previous_status, previous_pages = status, page_progress
                if status == ProviderStatus.DONE:
                    url = extract_paddleocr_result_url(job_payload)
                    if not url:
                        raise PaddleOCRProviderError("Job finished without a result URL")
                    if progress:
                        progress("ocr_progress", {"provider": "paddleocr", "state": "fetching", "job_id": job_id})
                    result = self._transport.fetch_result(url)
                    if not result:
                        raise PaddleOCRProviderError("PaddleOCR result contains no pages")
                    document = self.normalize_to_raw_observation(result, doc_id=resolved_id)
                    try:
                        import pypdfium2
                        pdf = pypdfium2.PdfDocument(str(path))
                        page_count = len(pdf)
                    except Exception:
                        page_count = 0
                    if page_count > 100 and not page_ranges:
                        metadata = dict(document.metadata)
                        metadata["warnings"] = [*metadata.get("warnings", []), f"PDF contains {page_count} pages; PaddleOCR supports up to 100 pages"]
                        document = replace(document, metadata=metadata)
                    if progress:
                        progress("ocr_progress", {"provider": "paddleocr", "state": "done", "job_id": job_id})
                    return document
                if status == ProviderStatus.FAILED:
                    message = next((str(job_payload[key]) for key in ("errMsg", "errorMsg", "message", "msg") if job_payload.get(key)), "job failed")
                    raise PaddleOCRProviderError(f"Remote PaddleOCR job {job_id} failed: {message}")
                if time.monotonic() >= deadline:
                    raise PaddleOCRProviderError(f"Timed out waiting for job {job_id}")
                # The official API has no documented remote-cancel endpoint; stop polling locally.
                if cancel_event is None:
                    time.sleep(poll_interval)
                else:
                    remaining = poll_interval
                    while remaining > 0:
                        if cancel_event.wait(min(0.2, remaining)):
                            raise ProviderCancelled("PaddleOCR operation cancelled")
                        remaining -= min(0.2, remaining)

        raise PaddleOCRProviderError(f"Unsupported PaddleOCR input source: {source!r}")


assert isinstance(PaddleOCRProvider(), OCRProvider)
