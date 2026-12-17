from __future__ import annotations

import io
import json
import sys
import zipfile
from pathlib import Path
from typing import Any

import pytest

from paperforge_ocr.providers.mineru import MinerUProviderError, normalize_mineru_payload
from paperforge_ocr.providers.mineru_api import MinerUApiProvider, MinerUApiProviderError


def _middle(*, bbox: bool = True) -> dict[str, Any]:
    block = {"type": "text", "text": "Hello 4.x", "bbox": [10, 20, 100, 50]} if bbox else {"type": "text", "text": "Hello 4.x"}
    return {"schema": "docvortex.middle", "schema_version": "2.0", "metadata": {"producer": {"version": "4.1"}},
            "extensions": {"docvortex_layout": {"pages": [{"width_pt": 612, "height_pt": 792}]}},
            "pages": [{"page_idx": 0, "blocks": [block]}]}


def test_docvortex_middle_preserves_geometry_and_rejects_missing_bbox() -> None:
    doc = normalize_mineru_payload(_middle(), doc_id="d")
    assert doc.metadata["source_format"] == "mineru_docvortex_middle"
    assert doc.provider_version == "4.1"
    assert doc.pages[0].width == 612
    assert doc.pages[0].blocks[0].text == "Hello 4.x"
    assert doc.pages[0].blocks[0].raw_bbox is not None
    with pytest.raises(MinerUProviderError, match="without bbox.*L1 geometry"):
        normalize_mineru_payload(_middle(bbox=False), doc_id="d")


def _result_zip() -> bytes:
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        archive.writestr("content_list.json", json.dumps([{"type": "text", "text": "cloud", "page_idx": 0, "bbox": [1, 2, 30, 40]}]))
    return out.getvalue()


class _Response:
    def __init__(self, data: Any = None, content: bytes = b"") -> None:
        self._data = data
        self.headers: dict[str, str] = {}
        self.content = content
        self.status_code = 200
        self.text = ""

    def json(self) -> Any:
        return self._data


class _Session:
    def __init__(self, states: list[str]) -> None:
        self.states = iter(states)
        self.calls: list[tuple[str, str, dict[str, Any]]] = []

    def request(self, method: str, url: str, **kwargs: Any) -> _Response:
        self.calls.append((method, url, kwargs))
        if method == "POST":
            self.payload = kwargs.get("json")
            return _Response({"code": 0, "data": {"batch_id": "b1", "file_urls": ["https://upload"]}})
        if url == "https://upload":
            return _Response()
        if url.endswith("/extract-results/batch/b1"):
            state = next(self.states)
            return _Response({"code": 0, "data": {"extract_result": [{"file_name": "x.pdf", "state": state,
                        "extracted_pages": 1, "total_pages": 1, "full_zip_url": "https://result"}]}})
        return _Response(content=_result_zip())


def test_cloud_api_upload_poll_and_progress(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-fake")
    session = _Session(["running", "done"])
    events = []
    provider = MinerUApiProvider(token="test", session=session, poll_interval_s=0, retry_backoff_s=0)
    doc = provider.parse_document(pdf, progress=lambda name, payload: events.append((name, payload)))
    assert doc.provider_name == "mineru-api"
    assert doc.pages[0].blocks[0].text == "cloud"
    assert [event[1]["state"] for event in events] == ["running", "done"]
    put = next(call for call in session.calls if call[0] == "PUT")
    assert "Authorization" not in put[2]["headers"]
    assert hasattr(put[2]["data"], "read")
    upload_data_id = session.calls[0][2]["json"]["files"][0]["data_id"]
    assert len(upload_data_id) <= 30


def test_cloud_api_base_url_env_and_retry_after(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MINERU_API_URL", "https://custom.example/api/v4")
    provider = MinerUApiProvider(token="x", session=_Session([]))
    assert provider.base_url == "https://custom.example/api/v4"

    response = _Response()
    response.status_code = 429
    response.headers["Retry-After"] = "5"

    class RetrySession:
        calls = 0

        def request(self, *_args: Any, **_kwargs: Any) -> _Response:
            self.calls += 1
            return response if self.calls == 1 else _Response({"code": 0})

    sleeps: list[float] = []
    monkeypatch.setattr("paperforge_ocr.providers.mineru_api.time.sleep", sleeps.append)
    provider = MinerUApiProvider(token="x", session=RetrySession(), retry_backoff_s=1)
    provider._request("GET", "https://host")
    assert 5.0 <= sleeps[0] <= 5.5


def test_cloud_api_failed_job_reports_provider_message(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "failure.pdf"
    pdf.write_bytes(b"%PDF-fake")

    class FailedSession(_Session):
        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            if method == "POST":
                return _Response({"code": 0, "data": {"batch_id": "b1", "file_urls": ["https://upload"]}})
            if url == "https://upload":
                return _Response()
            return _Response({"code": 0, "data": {"extract_result": [
                {"file_name": pdf.name, "state": "failed", "err_msg": "bad input"}
            ]}})

    provider = MinerUApiProvider(token="test", session=FailedSession([]), retry_backoff_s=0)
    with pytest.raises(MinerUApiProviderError, match="bad input"):
        provider.parse_document(pdf)


def test_cloud_api_requires_token_and_enforces_size(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"12345")
    with pytest.raises(MinerUApiProviderError, match="MINERU_API_KEY"):
        MinerUApiProvider(token="", session=_Session([])).parse_document(pdf)
    with pytest.raises(MinerUApiProviderError, match="upload limit"):
        MinerUApiProvider(token="x", max_upload_mb=0, session=_Session([])).parse_document(pdf)
