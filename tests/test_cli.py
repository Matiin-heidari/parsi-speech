from __future__ import annotations

from pathlib import Path

import pytest
from typer.testing import CliRunner

from parsi_speech import __version__, download, models, registry
from parsi_speech.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output


def test_normalize_argument() -> None:
    result = runner.invoke(app, ["normalize", "مي شود 25% تخفيف"])
    assert result.exit_code == 0
    assert result.output == "می‌شود بیست و پنج درصد تخفیف\n"


def test_normalize_stdin_and_flags() -> None:
    result = runner.invoke(app, ["normalize", "--no-numbers", "--latin-digits"], input="۲۵ نفر\n")
    assert result.exit_code == 0
    assert result.output == "25 نفر\n"


def test_normalize_file_and_split(tmp_path: Path) -> None:
    f = tmp_path / "in.txt"
    f.write_text("سلام. خوبی؟\nخداحافظ", encoding="utf-8")
    result = runner.invoke(app, ["normalize", "-f", str(f), "--split"])
    assert result.exit_code == 0
    assert result.output.splitlines() == ["سلام.", "خوبی؟", "خداحافظ"]


def test_text_and_file_together_is_an_error(tmp_path: Path) -> None:
    f = tmp_path / "in.txt"
    f.write_text("x", encoding="utf-8")
    result = runner.invoke(app, ["normalize", "سلام", "-f", str(f)])
    assert result.exit_code != 0


def test_no_arguments_shows_help() -> None:
    result = runner.invoke(app, [])
    assert "normalize" in result.output


def test_normalize_informal() -> None:
    result = runner.invoke(app, ["normalize", "--informal", "ساعت ۱۴ می‌خواهم بروم."])
    assert result.exit_code == 0
    assert result.output.strip() == "ساعت چارده می‌خوام برم."


def test_models_list(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PARSI_SPEECH_HOME", str(tmp_path))
    result = runner.invoke(app, ["models", "list"])
    assert result.exit_code == 0
    line = next(x for x in result.output.splitlines() if x.startswith("nava"))
    assert "parsi-speech[whisper]" in line
    assert "not downloaded" in line


def test_models_pull(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pulled: list[str] = []

    def fake_fetch(info: registry.ModelInfo) -> Path:
        pulled.append(info.name)
        return tmp_path

    monkeypatch.setattr(download, "fetch", fake_fetch)
    assert runner.invoke(app, ["models", "pull"]).exit_code == 0
    assert pulled == list(models.DEFAULT_MODELS)
    pulled.clear()
    assert runner.invoke(app, ["models", "pull", "amir"]).exit_code == 0
    assert pulled == ["amir"]
    pulled.clear()
    assert runner.invoke(app, ["models", "pull", "--all"]).exit_code == 0
    assert pulled == list(registry.REGISTRY)
    assert runner.invoke(app, ["models", "pull", "amir", "nope"]).exit_code != 0
    assert runner.invoke(app, ["models", "pull", "amir", "--all"]).exit_code != 0


def test_models_pull_reports_a_failed_download(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv("PARSI_SPEECH_HOME", str(tmp_path))
    monkeypatch.setenv("PARSI_SPEECH_OFFLINE", "1")
    result = runner.invoke(app, ["models", "pull", "amir"])
    assert result.exit_code == 1


def test_default_models_match_the_defaults() -> None:
    from parsi_speech.asr.pipeline import ASR_MODELS
    from parsi_speech.tts.pipeline import DEFAULT_VOICE

    assert {DEFAULT_VOICE, ASR_MODELS[0]} < set(models.DEFAULT_MODELS)
