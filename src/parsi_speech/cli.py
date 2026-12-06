"""The ``parsi`` command."""

from __future__ import annotations

import sys
from typing import Annotated

import typer

from parsi_speech import __version__

app = typer.Typer(
    name="parsi",
    help="Persian speech tools. Run `parsi COMMAND --help` for details.",
    no_args_is_help=True,
    add_completion=False,
)


def _utf8_stdio() -> None:
    # Windows consoles default to a legacy code page that cannot print Persian.
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is not None:
            reconfigure(encoding="utf-8")


def _version(value: bool) -> None:
    if value:
        typer.echo(f"parsi-speech {__version__}")
        raise typer.Exit


@app.callback(invoke_without_command=True)
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Persian speech tools."""


def main() -> None:
    """Entry point for the ``parsi`` console script."""
    _utf8_stdio()
    app()


if __name__ == "__main__":
    main()
