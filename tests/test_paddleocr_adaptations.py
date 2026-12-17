from __future__ import annotations

import json
from pathlib import Path

import pytest

from paperforge_ocr.providers.paddleocr import (
    DEFAULT_JOB_URL,
    PaddleOCRProvider,
    PaddleOCRProviderError,
    PaddleOCRTransport,
    extract_paddleocr_result_url,
)


def test_environment_precedence_and_base_url(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PADDLEOCR_ACCESS_TOKEN", "access")
    monkeypatch.setenv("PADDLEOCR_API_TOKEN", "api")
    monkeypatch.setenv("PADDLEOCR_BASE_URL", "https://host.example")
    monkeypatch.setenv("PADDLEOCR_MODEL", "env-model")
    assert PaddleOCRProvider(token="explicit").transport._token == "explicit"
    assert PaddleOCRProvider().transport._token == "access"
    assert PaddleOCRProvider().transport._job_url == "https://host.example/api/v2/ocr/jobs"
    assert PaddleOCRProvider().capabilities.provider_version == "env-model"
    monkeypatch.delenv("PADDLEOCR_ACCESS_TOKEN")
    assert PaddleOCRProvider().transport._token == "api"
    assert PaddleOCRProvider(job_url="https://explicit/jobs").transport._job_url == "https://explicit/jobs"
    monkeypatch.delenv("PADDLEOCR_BASE_URL")
    assert PaddleOCRProvider().transport._job_url == DEFAULT_JOB_URL


@pytest.mark.parametrize("payload", [
    {"data": {"resultUrl": {"jsonUrl": "a"}}},
    {"data": {"resultJsonUrl": "b"}},
    {"data": {"resultUrl": "c"}},
    {"resultJsonUrl": "d"},
])
def test_result_url_variants(payload: dict[str, object]) -> None:
    assert extract_paddleocr_result_url(payload) in {"a", "b", "c", "d"}


class FakeResponse:
    def __init__(self, status: int, body: str = "{}") -> None:
        self.status_code, self.text = status, body

    def json(self) -> object:
        return json.loads(self.text)


class FakeSession:
    def __init__(self, responses: list[FakeResponse]) -> None:
        self.responses = responses
        self.calls = 0

    def get(self, *_: object, **__: object) -> FakeResponse:
        self.calls += 1
        return self.responses.pop(0)


def test_retry_transient_and_not_client_error() -> None:
    delays: list[float] = []
    transport = PaddleOCRTransport("t", sleep=delays.append)
    session = FakeSession([FakeResponse(503), FakeResponse(429), FakeResponse(200, '{"data":{"state":"done"}}')])
    transport._session = session
    assert transport.get_job_status("id")[0].name == "DONE"
    assert session.calls == 3 and delays == [1.0, 2.0]
    session = FakeSession([FakeResponse(400, "bad")])
    transport._session = session
    with pytest.raises(PaddleOCRProviderError, match="400"):
        transport.get_job_status("id")
    assert session.calls == 1


def test_digital_pdf_optional_payload_defaults_and_override(tmp_path: Path) -> None:
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"pdf")

    class PostSession:
        def __init__(self) -> None:
            self.kwargs: dict[str, object] = {}

        def post(self, _url: str, **kwargs: object) -> FakeResponse:
            self.kwargs = kwargs
            return FakeResponse(200, '{"data":{"jobId":"job"}}')

    session = PostSession()
    transport = PaddleOCRTransport("t")
    transport._session = session
    assert transport.submit(pdf) == "job"
    payload = json.loads(dict(session.kwargs["data"])["optionalPayload"])  # type: ignore[arg-type]
    assert payload == {
        "useDocOrientationClassify": False,
        "useDocUnwarping": False,
        "useChartRecognition": False,
    }

    session = PostSession()
    transport = PaddleOCRTransport("t", optional_payload={"useDocUnwarping": True})
    transport._session = session
    transport.submit(pdf)
    payload = json.loads(dict(session.kwargs["data"])["optionalPayload"])  # type: ignore[arg-type]
    assert payload["useDocUnwarping"] is True
    assert payload["useDocOrientationClassify"] is False


def test_pdf_token_limit_failed_job_and_progress(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("PADDLEOCR_ACCESS_TOKEN", raising=False)
    monkeypatch.delenv("PADDLEOCR_API_TOKEN", raising=False)
    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"pdf")
    with pytest.raises(PaddleOCRProviderError, match="API token"):
        PaddleOCRProvider().parse_document(pdf)
    provider = PaddleOCRProvider(token="t", max_upload_mb=0)
    with pytest.raises(PaddleOCRProviderError, match="upload limit"):
        provider.parse_document(pdf)

    provider = PaddleOCRProvider(token="t")
    class Transport:
        def submit(self, *_: object, **__: object) -> str: return "job"
        def get_job_status(self, *_: object) -> tuple[object, dict[str, object]]:
            from paperforge_ocr.providers.base import ProviderStatus
            return ProviderStatus.FAILED, {"errMsg": "quota exceeded"}
    provider._transport = Transport()
    with pytest.raises(PaddleOCRProviderError, match="quota exceeded"):
        provider.parse_document(pdf)

    class DoneTransport:
        def submit(self, *_: object, **__: object) -> str: return "job"
        def get_job_status(self, *_: object) -> tuple[object, dict[str, object]]:
            from paperforge_ocr.providers.base import ProviderStatus
            return ProviderStatus.DONE, {"resultJsonUrl": "url"}
        def fetch_result(self, *_: object) -> list[dict[str, object]]: return []
    provider._transport = DoneTransport()
    events: list[dict[str, object]] = []
    provider.parse_document(pdf, progress=lambda _event, payload: events.append(payload))
    assert [event["state"] for event in events] == ["submitted", "done", "fetching", "done"]
