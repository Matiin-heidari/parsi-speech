from __future__ import annotations

from pathlib import Path

from typer.testing import CliRunner

from parsi_speech import __version__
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
