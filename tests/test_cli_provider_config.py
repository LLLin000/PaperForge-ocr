from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from paperforge_ocr import cli
from paperforge_ocr.runtime import pipeline


def test_parse_document_forwards_provider_config_and_progress(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    config = {"token": "secret", "model": "test-model"}
    def progress(event: str, payload: dict[str, object]) -> None:
        pass

    calls: dict[str, Any] = {}
    raw_doc = object()

    class Provider:
        capabilities = SimpleNamespace(provider_name="test")

        def parse_document(self, source: Any, **kwargs: Any) -> object:
            calls["source"] = source
            calls["kwargs"] = kwargs
            return raw_doc

    def resolve_provider(name: str, **kwargs: Any) -> Provider:
        calls["config"] = (name, kwargs)
        return Provider()

    monkeypatch.setattr(pipeline, "resolve_provider", resolve_provider)
    monkeypatch.setattr(pipeline, "DocumentBundle", lambda path: SimpleNamespace(write_raw_once=lambda *a, **kw: None))
    monkeypatch.setattr(pipeline, "derive_document", lambda *a, **kw: "result")

    result = pipeline.parse_document(
        {}, tmp_path / "bundle", provider="test", provider_config=config, doc_id="doc", progress=progress
    )

    assert result == "result"
    assert calls["config"] == ("test", config)
    assert calls["kwargs"] == {"doc_id": "doc", "progress": progress}


def test_cli_provider_config_and_progress_jsonl(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
    invoked: dict[str, Any] = {}
    monkeypatch.setattr(cli, "_result_summary", lambda result: {"doc_id": "doc", "bundle_dir": "bundle", "result_hash": "hash", "overall_health": "ok", "consistency_passed": True})

    def fake_parse_document(*args: Any, **kwargs: Any) -> Any:
        invoked.update(kwargs)
        kwargs["progress"]("ocr_progress", {"provider": "test", "state": "running"})
        return SimpleNamespace(consistency=SimpleNamespace(passed=True))

    monkeypatch.setattr(cli, "parse_document", fake_parse_document)
    assert cli.main(
        ["parse", "source", "--bundle", "bundle", "--provider-config", '{"token":"secret","model":"test"}', "--progress"]
    ) == 0

    output = capsys.readouterr().out.splitlines()
    assert json.loads(output[0]) == {"event": "ocr_progress", "provider": "test", "state": "running"}
    assert output[1].startswith("Parsed doc -> bundle")
    assert invoked["provider_config"] == {"token": "secret", "model": "test"}
    assert invoked["progress"] is not None


def test_cli_rejects_non_object_provider_config(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exc:
        cli.main(["parse", "source", "--bundle", "bundle", "--provider-config", "[]"])
    assert exc.value.code == 2
    assert "provider config must be a JSON object" in capsys.readouterr().err
