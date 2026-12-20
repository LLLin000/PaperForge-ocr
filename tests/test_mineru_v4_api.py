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


def _normalized_middle() -> dict[str, Any]:
    return {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "extensions": {"docvortex_layout": {"pages": [{"width_pt": 612, "height_pt": 792}]}},
        "pages": [{"page_idx": 0, "blocks": [
            {"type": "doc_title", "bbox": [0.1, 0.2, 0.5, 0.4], "content": [{"type": "text", "content": "Title"}]},
        ]}],
    }


def test_docvortex_normalized_bbox_is_kept_as_page_normalized() -> None:
    doc = normalize_mineru_payload(_normalized_middle(), doc_id="norm")
    blk = doc.pages[0].blocks[0]
    assert blk.bbox.x0 == pytest.approx(0.1)
    assert blk.bbox.y0 == pytest.approx(0.2)
    assert blk.bbox.x1 == pytest.approx(0.5)
    assert blk.bbox.y1 == pytest.approx(0.4)
    assert blk.raw_bbox.x0 == pytest.approx(61.2)
    assert blk.raw_bbox.y1 == pytest.approx(316.8)


def test_openxlab_ak_sk_exchanges_for_bearer_token() -> None:
    calls: list[tuple[str, dict[str, Any]]] = []

    class AuthSession:
        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            calls.append((url, kwargs.get("json") or {}))
            if url.endswith("/auth"):
                return _Response({"msgCode": "10000", "data": {"msgCode": "10000", "data": {
                    "nonce": "abc", "algorithm": "HmacSHA1"}}})
            if url.endswith("/getJwt"):
                return _Response({"msgCode": "10000", "data": {"msgCode": "10000", "data": {
                    "jwt": "jwt-token"}}})
            raise AssertionError(url)

    provider = MinerUApiProvider(
        token=None, access_key="ak-test", secret_key="sk-test",
        openxlab_auth_url="https://openxlab.test/open/", session=AuthSession(),
    )
    assert provider._ensure_token() == "jwt-token"
    assert provider.token == "jwt-token"
    assert calls[0][0].endswith("/auth") and calls[0][1] == {"ak": "ak-test"}
    assert calls[1][0].endswith("/getJwt") and calls[1][1]["ak"] == "ak-test"
    assert calls[1][1]["d"]


def _middle(*, bbox: bool = True) -> dict[str, Any]:
    block = {"type": "text", "text": "Hello 4.x", "bbox": [10, 20, 100, 50]} if bbox else {"type": "text", "text": "Hello 4.x"}
    return {"schema": "docvortex.middle", "schema_version": "2.0", "metadata": {"producer": {"version": "4.1"}},
            "extensions": {"docvortex_layout": {"pages": [{"width_pt": 612, "height_pt": 792}]}},
            "pages": [{"page_idx": 0, "blocks": [block]}]}


def test_docvortex_middle_flattens_nested_captions_and_maps_paragraph_titles() -> None:
    payload = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "metadata": {"producer": {"version": "4.4.1"}},
        "extensions": {"docvortex_layout": {"pages": [{"width_pt": 612, "height_pt": 792}]}},
        "pages": [{
            "page_idx": 0,
            "blocks": [
                {
                    "type": "paragraph_title",
                    "bbox": [0.1, 0.2, 0.5, 0.24],
                    "content": [{"type": "text", "content": "1. Introduction"}],
                },
                {
                    "type": "chart",
                    "bbox": [0.1, 0.3, 0.5, 0.6],
                    "content": [
                        {"type": "chart_body", "bbox": [0.1, 0.3, 0.5, 0.5], "image_path": "images/c.jpg", "content": ""},
                        {
                            "type": "chart_caption",
                            "bbox": [0.1, 0.52, 0.5, 0.56],
                            "content": [{"type": "text", "content": "Figure 1. Nested chart caption."}],
                        },
                    ],
                },
                {
                    "type": "table",
                    "bbox": [0.1, 0.65, 0.5, 0.85],
                    "content": [
                        {
                            "type": "table_caption",
                            "bbox": [0.1, 0.63, 0.5, 0.67],
                            "content": [{"type": "text", "content": "Table 1. Nested table caption."}],
                        },
                        {"type": "table_body", "bbox": [0.1, 0.67, 0.5, 0.85], "content": "<table><tr><td>A</td></tr></table>"},
                    ],
                },
            ],
        }],
    }
    doc = normalize_mineru_payload(payload, doc_id="nested")
    labels = [b.raw_label for b in doc.pages[0].blocks]
    assert labels == ["paragraph_title", "image", "figure_title", "table_title", "table"]
    assert doc.pages[0].blocks[2].text == "Figure 1. Nested chart caption."
    assert doc.pages[0].blocks[3].text == "Table 1. Nested table caption."
    assert doc.pages[0].blocks[2].bbox.y0 == pytest.approx(0.52)
    assert doc.pages[0].blocks[4].bbox.y1 == pytest.approx(0.85)


def test_docvortex_preserves_math_image_path_and_heading_level() -> None:
    payload = {
        "schema": "docvortex.middle",
        "schema_version": "2.0",
        "extensions": {"docvortex_layout": {"pages": [{"width_pt": 612, "height_pt": 792}]}},
        "pages": [{
            "page_idx": 0,
            "blocks": [
                {
                    "type": "text",
                    "bbox": [0.1, 0.2, 0.8, 0.25],
                    "content": [
                        {"type": "text", "content": "Energy "},
                        {"type": "equation_inline", "content": "x^2"},
                        {"type": "text", "content": " is minimized."},
                    ],
                },
                {
                    "type": "paragraph_title",
                    "bbox": [0.1, 0.3, 0.5, 0.34],
                    "level": 2,
                    "content": [{"type": "text", "content": "2.1 Method"}],
                },
                {
                    "type": "chart",
                    "bbox": [0.1, 0.4, 0.5, 0.7],
                    "content": [{
                        "type": "chart_body",
                        "bbox": [0.1, 0.4, 0.5, 0.62],
                        "image_path": "images/page_1_chart_1.jpg",
                        "content": "",
                    }],
                },
            ],
        }],
    }
    doc = normalize_mineru_payload(payload, doc_id="adapter")
    assert doc.pages[0].blocks[0].text == "Energy\n$x^2$\nis minimized."
    assert doc.pages[0].blocks[1].raw_label == "paragraph_title"
    assert doc.pages[0].blocks[1].extra["text_level"] == 2
    assert doc.pages[0].blocks[2].extra["img_path"] == "images/page_1_chart_1.jpg"


def test_structured_content_fallback_normalizes_without_schema_tag() -> None:
    payload = {
        "metadata": {"producer": {"version": "4.4.1"}},
        "extensions": {"docvortex_layout": {"pages": [{"width_pt": 612, "height_pt": 792}]}},
        "pages": [{
            "page_idx": 0,
            "blocks": [
                {"type": "paragraph_title", "bbox": [0.1, 0.2, 0.5, 0.24], "content": "1. Introduction"},
                {"type": "image", "bbox": [0.1, 0.3, 0.5, 0.6], "content": ""},
            ],
        }],
    }
    doc = normalize_mineru_payload(payload, doc_id="structured")
    assert [b.raw_label for b in doc.pages[0].blocks] == ["paragraph_title", "image"]
    assert doc.pages[0].blocks[0].text == "1. Introduction"


def test_cloud_api_accepts_uploading_state(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF-fake")
    session = _Session(["uploading", "done"])
    doc = MinerUApiProvider(token="test", session=session, poll_interval_s=0, retry_backoff_s=0).parse_document(pdf)
    assert doc.pages[0].blocks[0].text == "cloud"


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
        if method == "POST" and url.endswith("/v1/tasks"):
            response = _Response()
            response.status_code = 404
            response.text = "not found"
            return response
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
    legacy_create = next(call for call in session.calls if call[1].endswith("/file-urls/batch"))
    upload_data_id = legacy_create[2]["json"]["files"][0]["data_id"]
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
            if method == "POST" and url.endswith("/v1/tasks"):
                response = _Response()
                response.status_code = 404
                response.text = "not found"
                return response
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
def test_tasks_api_upload_poll_and_fixture_normalization(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    fixture = Path(__file__).parent / "fixtures" / "mineru_tasks_middle.json"
    pdf = tmp_path / "tasks.pdf"
    pdf.write_bytes(b"%PDF-tasks")
    middle = json.loads(fixture.read_text(encoding="utf-8"))

    def result_zip() -> bytes:
        out = io.BytesIO()
        with zipfile.ZipFile(out, "w") as archive:
            archive.writestr("tasks_middle.json", json.dumps(middle))
        return out.getvalue()

    class TasksSession:
        def __init__(self) -> None:
            self.calls: list[tuple[str, str, dict[str, Any]]] = []
            self.polls = iter(["pending", "running", "completed"])

        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            self.calls.append((method, url, kwargs))
            if method == "POST" and url.endswith("/v1/tasks"):
                return _Response({"task_id": "task-1", "status": "waiting-file", "files": [{
                    "file_id": "f1", "file_name": "tasks.pdf", "bytes": 10, "status": "waiting-file",
                    "upload": {"url": "https://mineru.net/upload", "headers": {"X-Upload": "yes"}},
                }]})
            if method == "PUT":
                return _Response()
            if method == "GET" and url.endswith("/v1/tasks/task-1"):
                status = next(self.polls)
                row: dict[str, Any] = {"file_id": "f1", "status": status}
                if status == "completed":
                    row["result_url"] = "https://mineru.net/result.zip"
                return _Response({"task_id": "task-1", "status": status, "files": [row]})
            if url.endswith("result.zip"):
                return _Response(content=result_zip())
            raise AssertionError((method, url))

    session = TasksSession()
    events: list[tuple[str, dict[str, object]]] = []
    provider = MinerUApiProvider(
        token="secret", session=session, poll_interval_s=0, retry_backoff_s=0,
        tier="advanced", ocr_mode="ocr",
    )
    doc = provider.parse_document(
        pdf, page_range="1-2", progress=lambda name, event: events.append((name, event)),
    )
    assert doc.pages[0].blocks[0].text == "MinerU Tasks API fixture"
    assert doc.metadata["task_id"] == "task-1"
    create = session.calls[0][2]["json"]
    assert create["files"][0]["file_name"] == pdf.name
    assert create["files"][0]["bytes"] == pdf.stat().st_size
    assert len(create["files"][0]["sha256sum"]) == 64
    assert create["files"][0]["page_range"] == "1-2"
    assert create["tier"] == "advanced" and create["ocr_mode"] == "ocr"
    upload = next(call for call in session.calls if call[0] == "PUT")[2]
    assert upload["headers"]["Authorization"] == "Bearer secret"
    assert upload["headers"]["Content-Length"] == str(pdf.stat().st_size)
    assert [event[1]["state"] for event in events] == ["pending", "running", "completed"]


def test_tasks_api_does_not_leak_auth_to_external_upload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "external.pdf"
    pdf.write_bytes(b"%PDF")

    class ExternalUpload(_Session):
        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            if method == "POST" and url.endswith("/v1/tasks"):
                return _Response({"task_id": "t", "status": "pending", "files": [{
                    "file_name": pdf.name, "status": "waiting-file",
                    "upload": {"url": "https://storage.example/upload", "headers": {}},
                }]})
            if method == "PUT":
                assert "Authorization" not in kwargs["headers"]
                return _Response()
            return _Response({"task_id": "t", "status": "failed", "files": [{"status": "failed"}]})

    with pytest.raises(MinerUApiProviderError, match="failed"):
        MinerUApiProvider(token="secret", session=ExternalUpload([]), poll_interval_s=0).parse_document(pdf)


def test_tasks_api_cancel_event_cancels_remote_task(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    from paperforge_ocr.providers.base import ProviderCancelled

    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "cancel.pdf"
    pdf.write_bytes(b"%PDF")
    event = threading.Event()

    class CancelSession:
        calls: list[tuple[str, str]] = []

        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            self.calls.append((method, url))
            if method == "POST" and url.endswith("/v1/tasks"):
                return _Response({"task_id": "cancel-me", "status": "pending", "files": [{"status": "pending"}]})
            if method == "GET":
                event.set()
                return _Response({"task_id": "cancel-me", "status": "running", "files": [{"status": "running"}]})
            if method == "POST" and url.endswith("/cancel"):
                return _Response({"status": "canceled"})
            raise AssertionError((method, url))

    session = CancelSession()
    with pytest.raises(ProviderCancelled, match="canceled"):
        MinerUApiProvider(token="secret", session=session, poll_interval_s=1).parse_document(
            pdf, cancel_event=event,
        )
    assert ("POST", "https://mineru.net/api/v1/tasks/cancel-me/cancel") in session.calls


def test_tasks_api_auto_falls_back_only_when_endpoint_is_missing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "x.pdf"
    pdf.write_bytes(b"%PDF")
    session = _Session(["pending", "done"])
    doc = MinerUApiProvider(token="x", session=session, poll_interval_s=0).parse_document(pdf)
    assert doc.pages[0].blocks[0].text == "cloud"
    assert session.calls[0][1] == "https://mineru.net/api/v1/tasks"
    assert any(url.endswith("/file-urls/batch") for _, url, _ in session.calls)
def test_tasks_api_does_not_fallback_on_server_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "pypdfium2", None)
    pdf = tmp_path / "server-error.pdf"
    pdf.write_bytes(b"%PDF")

    class ServerErrorSession:
        calls = 0

        def request(self, method: str, url: str, **kwargs: Any) -> _Response:
            self.calls += 1
            response = _Response()
            response.status_code = 503
            response.text = "temporarily unavailable"
            return response

    session = ServerErrorSession()
    with pytest.raises(MinerUApiProviderError, match="HTTP 503"):
        MinerUApiProvider(token="secret", session=session, retry_backoff_s=0).parse_document(pdf)
    assert session.calls == 4
