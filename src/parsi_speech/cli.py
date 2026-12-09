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
    informal: Annotated[
        bool, typer.Option("--informal", help="Spoken pronunciation (چارده، می‌خوام، خوبه).")
    ] = False,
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
        style="informal" if informal else "formal",
    )
    source = _read_input(text, file)
    for paragraph in source.splitlines() or [""]:
        result = normalizer(paragraph)
        if split:
            for sentence in split_sentences(result):
                typer.echo(sentence)
        else:
            typer.echo(result)


@app.command()
def phonemize(
    text: Annotated[str | None, typer.Argument(help="Text to convert. Omit to read stdin.")] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", exists=True, dir_okay=False, help="Read text from a file."),
    ] = None,
    format: Annotated[
        str,
        typer.Option(
            "--format",
            help="repr1 (ketAb-e xub, Ezafe marked), flat (ketAbe xub) or ipa.",
        ),
    ] = "repr1",
    beams: Annotated[int, typer.Option(min=1, max=8, help="Beam width (1 = fastest).")] = 1,
    normalize_text: Annotated[
        bool, typer.Option("--normalize/--no-normalize", help="Normalize the text first.")
    ] = True,
) -> None:
    """Print phonemes with Ezafe marked, one line per input line.

    Example: parsi phonemize "کتاب خوب"   ->   ketAb-e xub
    The G2P model (33 MB) is downloaded on first use.
    """
    from parsi_speech.g2p import G2P

    if format not in ("repr1", "flat", "ipa"):
        raise typer.BadParameter("--format must be repr1, flat or ipa")
    g2p = G2P(beams=beams)
    source = _read_input(text, file)
    for line in source.splitlines() or [""]:
        typer.echo(g2p(line, normalize=normalize_text, format=format) if line.strip() else "")  # type: ignore[arg-type]


@app.command()
def say(
    text: Annotated[str | None, typer.Argument(help="Text to speak. Omit to read stdin.")] = None,
    file: Annotated[
        Path | None,
        typer.Option("--file", "-f", exists=True, dir_okay=False, help="Read text from a file."),
    ] = None,
    output: Annotated[Path, typer.Option("--output", "-o", help="WAV file to write.")] = Path(
        "out.wav"
    ),
    voice: Annotated[str, typer.Option("--voice", "-v", help="See `parsi voices`.")] = "default",
    speaker: Annotated[
        str | None, typer.Option("--speaker", help="Speaker of a multi-speaker voice.")
    ] = None,
    speed: Annotated[float, typer.Option(min=0.5, max=2.0, help="1.0 is normal speed.")] = 1.0,
    normalize_text: Annotated[
        bool, typer.Option("--normalize/--no-normalize", help="Normalize the text first.")
    ] = True,
    informal: Annotated[
        bool,
        typer.Option("--informal", help="Everyday pronunciation (چارده، می‌خوام، خوبه)."),
    ] = False,
) -> None:
    """Speak Persian text into a WAV file.

    Example: parsi say "سلام دنیا" -o salam.wav
    The voice model (60-80 MB) is downloaded on first use.
    """
    from parsi_speech.tts.pipeline import default_synthesizer

    source = _read_input(text, file)
    try:
        audio = default_synthesizer().say(
            source,
            voice=voice,
            speed=speed,
            speaker=speaker,
            normalize=normalize_text,
            style="informal" if informal else "formal",
        )
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    audio.save(output)
    typer.echo(f"{output} ({audio.duration:.1f} s)", err=True)


@app.command()
def listen(
    audio: Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="Audio file.")],
    output: Annotated[
        Path | None,
        typer.Option(
            "--output", "-o", help="Write to a file: .srt, .vtt, .json or .txt (by extension)."
        ),
    ] = None,
    format: Annotated[
        str, typer.Option("--format", help="What to print without -o: text, srt, vtt or json.")
    ] = "text",
    model: Annotated[
        str,
        typer.Option(
            "--model", "-m", help="default (Shenava) or nava (needs parsi-speech[whisper])."
        ),
    ] = "default",
) -> None:
    """Transcribe Persian speech from an audio file.

    Example: parsi listen talk.mp3 -o talk.srt
    The model (232 MB) is downloaded on first use. WAV works out of the box;
    mp3, m4a, ogg ... need ffmpeg or `pip install parsi-speech[audio]`.
    """
    from parsi_speech.asr.pipeline import default_recognizer

    if format not in ("text", "srt", "vtt", "json"):
        raise typer.BadParameter("--format must be text, srt, vtt or json")
    try:
        transcript = default_recognizer(model).transcribe(audio)
    except (RuntimeError, ValueError) as exc:  # no decoder for the format, unknown model
        raise typer.BadParameter(str(exc)) from exc
    if output is not None:
        transcript.save(output)
        typer.echo(f"{output} ({len(transcript.segments)} segments)", err=True)
        return
    if format == "srt":
        typer.echo(transcript.to_srt(), nl=False)
    elif format == "vtt":
        typer.echo(transcript.to_vtt(), nl=False)
    elif format == "json":
        typer.echo(transcript.to_json(), nl=False)
    else:
        typer.echo(transcript.text)


@app.command()
def voices() -> None:
    """List the voices `parsi say --voice` accepts, with licenses and speakers."""
    from parsi_speech.tts.pipeline import DEFAULT_VOICE, VOICES

    for info in VOICES.values():
        mark = " (default)" if info.name == DEFAULT_VOICE else ""
        typer.echo(f"{info.name}{mark}	{info.license}")
        if info.speakers:
            typer.echo(f"  speakers: {', '.join(info.speakers)} (default {info.default_speaker})")
        if info.attribution:
            typer.echo(f"  {info.attribution}")


def main() -> None:
    """Entry point for the ``parsi`` console script."""
    _utf8_stdio()
    app()


if __name__ == "__main__":
    main()
