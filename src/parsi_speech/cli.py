"""The ``parsi`` command."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated

import typer

from parsi_speech import __version__
from parsi_speech.frontend import Normalizer, split_sentences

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


@app.callback()
def _root(
    version: Annotated[
        bool,
        typer.Option("--version", callback=_version, is_eager=True, help="Show the version."),
    ] = False,
) -> None:
    """Persian speech tools."""


def _read_input(text: str | None, file: Path | None) -> str:
    if text is not None and file is not None:
        raise typer.BadParameter("give TEXT or --file, not both")
    if file is not None:
        return file.read_text(encoding="utf-8")
    if text is not None:
        return text
    if sys.stdin.isatty():
        raise typer.BadParameter("give TEXT, --file, or pipe text on stdin")
    return sys.stdin.read()


@app.command()
def normalize(
    text: Annotated[
        str | None, typer.Argument(help="Text to normalize. Omit to read stdin.")
    ] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", exists=True, dir_okay=False, help="Read text from a file."),
    ] = None,
    zwnj: Annotated[bool, typer.Option(help="Repair half-spaces.")] = True,
    numbers: Annotated[bool, typer.Option(help="Write numbers, dates and units as words.")] = True,
    english: Annotated[bool, typer.Option(help="Rewrite English words in Persian script.")] = True,
    finglish: Annotated[bool, typer.Option(help="Convert Finglish to Persian.")] = True,
    latin_digits: Annotated[
        bool, typer.Option("--latin-digits", help="Write leftover digits as 0-9.")
    ] = False,
    split: Annotated[bool, typer.Option("--split", help="Print one sentence per line.")] = False,
) -> None:
    """Print normalized Persian text.

    Example: parsi normalize "مي شود 25% تخفيف"
    """
    normalizer = Normalizer(
        zwnj=zwnj,
        verbalize=numbers,
        english=english,
        finglish=finglish,
        digits="latin" if latin_digits else "fa",
    )
    source = _read_input(text, file)
    for paragraph in source.splitlines() or [""]:
        result = normalizer(paragraph)
        if split:
            for sentence in split_sentences(result):
                typer.echo(sentence)
        else:
            typer.echo(result)


def main() -> None:
    """Entry point for the ``parsi`` console script."""
    _utf8_stdio()
    app()


if __name__ == "__main__":
    main()
