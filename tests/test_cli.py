from __future__ import annotations

from typer.testing import CliRunner

from parsi_speech import __version__
from parsi_speech.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert __version__ in result.output
