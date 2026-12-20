"""CLI contract tests for v0.1.6 / PaperForge-sdk v0.2.0 hardening."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from paperforge_ocr import __version__, cli
from paperforge_ocr.providers import ProviderCancelled


def test_version_is_0_1_6(capsys: pytest.CaptureFixture[str]) -> None:
    assert __version__ == "0.1.6"
    with pytest.raises(SystemExit) as exc:
        cli.main(["--version"])
    assert exc.value.code == 0
    assert "0.1.6" in capsys.readouterr().out


def test_cli_provider_config_file_loads_and_forwards(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cfg_file = tmp_path / "provider.json"
    cfg_file.write_text(json.dumps({"token": "file-secret", "model": "vlm"}), encoding="utf-8")

    invoked: dict[str, Any] = {}
    monkeypatch.setattr(
        cli,
        "_result_summary",
        lambda _result: {
            "doc_id": "doc",
            "bundle_dir": "bundle",
            "result_hash": "hash1234567890",
            "overall_health": "ok",
            "consistency_passed": True,
        },
    )

    def fake_parse_document(*_args: Any, **kwargs: Any) -> Any:
        invoked.update(kwargs)
        return SimpleNamespace(consistency=SimpleNamespace(passed=True))

    monkeypatch.setattr(cli, "parse_document", fake_parse_document)
    rc = cli.main(
        ["parse", "source.pdf", "--bundle", "bundle", "--provider-config-file", str(cfg_file)]
    )
    assert rc == 0
    assert invoked["provider_config"] == {"token": "file-secret", "model": "vlm"}


def test_cli_provider_config_file_rejects_conflict_and_bad_files(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    cfg_file = tmp_path / "provider.json"
    cfg_file.write_text('{"token": "ok"}', encoding="utf-8")

    with pytest.raises(SystemExit) as exc:
        cli.main(
            [
                "parse",
                "source.pdf",
                "--bundle",
                "bundle",
                "--provider-config",
                '{"token":"inline"}',
                "--provider-config-file",
                str(cfg_file),
            ]
        )
    assert exc.value.code == 2
    assert "not allowed with argument" in capsys.readouterr().err

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{not-json", encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["parse", "source.pdf", "--bundle", "bundle", "--provider-config-file", str(bad_json)])
    assert exc.value.code == 2
    assert "invalid JSON" in capsys.readouterr().err

    non_object = tmp_path / "array.json"
    non_object.write_text('["a"]', encoding="utf-8")
    with pytest.raises(SystemExit) as exc:
        cli.main(["parse", "source.pdf", "--bundle", "bundle", "--provider-config-file", str(non_object)])
    assert exc.value.code == 2
    assert "provider config must be a JSON object" in capsys.readouterr().err

    missing = tmp_path / "missing.json"
    with pytest.raises(SystemExit) as exc:
        cli.main(["parse", "source.pdf", "--bundle", "bundle", "--provider-config-file", str(missing)])
    assert exc.value.code == 2
    assert "cannot read provider config file" in capsys.readouterr().err


@pytest.mark.parametrize("line", ["cancel\n", "  STOP  \n", "q\n"])
def test_cli_cancel_stdin_progress_emits_cancelled_and_exits_130(
    line: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(line))

    def fake_parse_document(*_args: Any, **kwargs: Any) -> Any:
        cancel_event = kwargs["cancel_event"]
        assert cancel_event.wait(timeout=2.0), "cancel_event was not set from stdin"
        raise ProviderCancelled("OCR cancelled")

    monkeypatch.setattr(cli, "parse_document", fake_parse_document)
    rc = cli.main(["parse", "source.pdf", "--bundle", "bundle", "--progress", "--cancel-stdin"])
    assert rc == 130
    captured = capsys.readouterr()
    assert json.loads(captured.out.strip()) == {"event": "cancelled"}


def test_cli_cancel_stdin_without_progress_writes_stderr_and_exits_130(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO("cancel\n"))

    def fake_parse_document(*_args: Any, **kwargs: Any) -> Any:
        assert kwargs["cancel_event"].wait(timeout=2.0)
        raise ProviderCancelled("OCR cancelled")

    monkeypatch.setattr(cli, "parse_document", fake_parse_document)
    rc = cli.main(["parse", "source.pdf", "--bundle", "bundle", "--cancel-stdin"])
    assert rc == 130
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip() == "cancelled"
