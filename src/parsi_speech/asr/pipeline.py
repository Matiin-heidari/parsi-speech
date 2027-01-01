"""The speech-recognition pipeline behind ``ps.transcribe()``.

read the file -> mono 16 kHz -> cut long audio at pauses into pieces of at
most ~19 s (the model's window) -> recognize each piece with word times ->
clean the text -> group words into subtitle-sized segments.
"""

from __future__ import annotations

import itertools
import json
import shutil
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from parsi_speech.asr.base import Segment, Word
from parsi_speech.audio import Audio, load_wav

Floats = npt.NDArray[np.float32]
SAMPLE_RATE = 16000
MAX_PIECE = 19.0  # seconds; the model window is 20.04 s
#: Speech recognition models: the default, then the ``[whisper]`` extra.
ASR_MODELS = ("shenava-fa-115m", "nava")


# ------------------------------------------------------------------ reading files


#: ffmpeg demuxers allowed for files from strangers: no playlists, which could
#: make ffmpeg open other files on this computer.
_SAFE_FORMATS = "wav,mp3,mov,mp4,m4a,ogg,flac,aac,matroska,webm,amr,aiff,asf,avi,mpeg,mpegts"


def load_audio(path: str | Path, *, trusted: bool = True) -> Audio:
    """Read an audio file as mono float32.

    WAV is read with the standard library. Other formats (mp3, m4a, ogg, flac,
    opus, video files ...) need ffmpeg on the PATH or ``pip install soundfile``.
    Pass ``trusted=False`` for a file someone else sent you (``parsi serve``
    does): ffmpeg then opens plain media files only, never playlists.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(path)
    if path.suffix.lower() == ".wav":
        try:
            return load_wav(path)
        except Exception:
            pass
    try:
        import soundfile
    except ImportError:
        soundfile = None
    if soundfile is not None:
        try:
            data, rate = soundfile.read(str(path), dtype="float32", always_2d=True)
            return Audio(data.mean(axis=1).astype(np.float32), int(rate))
        except Exception:
            pass
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        raise RuntimeError(
            f"cannot read {path.name}: install ffmpeg (https://ffmpeg.org) or run "
            "`pip install parsi-speech[audio]`, or convert it to WAV first"
        )
    cmd = [ffmpeg, "-nostdin", "-v", "error"]
    if not trusted:
        cmd += ["-format_whitelist", _SAFE_FORMATS, "-protocol_whitelist", "file"]
    cmd += ["-i", str(path), "-ac", "1"]
    cmd += ["-ar", str(SAMPLE_RATE), "-f", "f32le", "-"]
    done = subprocess.run(cmd, capture_output=True, check=False)
    if done.returncode != 0:
        lines = done.stderr.decode(errors="replace").strip().splitlines()
        raise RuntimeError(f"ffmpeg cannot read {path.name}: {lines[-1] if lines else 'no audio'}")
    return Audio(np.frombuffer(done.stdout, dtype="<f4").astype(np.float32), SAMPLE_RATE)


# ------------------------------------------------------------------ cutting at pauses


def speech_pieces(
    x: Floats,
    sample_rate: int,
    *,
    max_seconds: float = MAX_PIECE,
) -> list[tuple[int, int]]:
    """Cut audio into pieces the model can take, at the quietest moments.

    Nothing is thrown away except stretches of near silence: a recording
    shorter than ``max_seconds`` is one piece, and a longer one is cut at the
    quietest 0.3 s within the second half of each window, which is almost
    always a pause between words. Returns (start, end) sample indices.

    >>> rate = 16000
    >>> tone = np.sin(np.arange(rate * 15) / 3).astype(np.float32)
    >>> x = np.concatenate([tone, np.zeros(rate, dtype=np.float32), tone])
    >>> [(round(s / rate), round(e / rate)) for s, e in speech_pieces(x, rate)]
    [(0, 15), (15, 31)]
    """
    hop = int(0.03 * sample_rate)
    n = len(x) // hop
    if n == 0:
        return [(0, len(x))] if np.max(np.abs(x), initial=0.0) > 1e-3 else []
    frames = x[: n * hop].reshape(n, hop)
    power = np.empty(n)
    for i in range(0, n, 20_000):  # in blocks: an hour in float64 would take ~1 GB
        block = frames[i : i + 20_000].astype(np.float64)
        power[i : i + 20_000] = (block * block).mean(axis=1)
    db = 10 * np.log10(power + 1e-10)
    smooth = np.convolve(db, np.ones(10) / 10, mode="same")  # 0.3 s
    limit = int(max_seconds / 0.03)
    cuts = [0]
    while n - cuts[-1] > limit:
        lo, hi = cuts[-1] + limit // 2, cuts[-1] + limit
        cuts.append(lo + int(np.argmin(smooth[lo:hi])))
    cuts.append(n)
    pieces = []
    for a, b in itertools.pairwise(cuts):
        if np.max(db[a:b]) > -60:  # skip pieces of pure silence
            pieces.append((a * hop, len(x) if b == n else b * hop))
    return pieces


# ------------------------------------------------------------------ results


def _timestamp(seconds: float, sep: str) -> str:
    ms = round(seconds * 1000)
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d}{sep}{ms:03d}"


@dataclass
class Transcript:
    """What ``ps.transcribe()`` returns.

    >>> t = Transcript([Segment(0.0, 1.5, "سلام دنیا")])
    >>> t.text
    'سلام دنیا'
    >>> print(t.to_srt())
    1
    00:00:00,000 --> 00:00:01,500
    سلام دنیا
    <BLANKLINE>
    """

    segments: list[Segment]
    words: list[Word] = field(default_factory=list)
    duration: float = 0.0

    @property
    def text(self) -> str:
        """The whole transcript as one string."""
        return " ".join(s.text for s in self.segments)

    def __str__(self) -> str:
        return self.text

    def to_srt(self, path: str | Path | None = None) -> str:
        """SubRip subtitles; also written to ``path`` if given."""
        blocks = [
            f"{i}\n{_timestamp(s.start, ',')} --> {_timestamp(s.end, ',')}\n{s.text}\n"
            for i, s in enumerate(self.segments, 1)
        ]
        return _write("\n".join(blocks), path)

    def to_vtt(self, path: str | Path | None = None) -> str:
        """WebVTT subtitles; also written to ``path`` if given."""
        blocks = [
            f"{_timestamp(s.start, '.')} --> {_timestamp(s.end, '.')}\n{s.text}\n"
            for s in self.segments
        ]
        return _write("WEBVTT\n\n" + "\n".join(blocks), path)

    def to_json(self, path: str | Path | None = None) -> str:
        """Segments and words with times, as JSON."""
        data = {
            "text": self.text,
            "duration": self.duration,
            "segments": [s._asdict() for s in self.segments],
            "words": [w._asdict() for w in self.words],
        }
        return _write(json.dumps(data, ensure_ascii=False, indent=2) + "\n", path)

    def save(self, path: str | Path) -> Path:
        """Write by extension: .srt, .vtt, .json, or plain text for anything else."""
        path = Path(path)
        suffix = path.suffix.lower()
        if suffix == ".srt":
            self.to_srt(path)
        elif suffix == ".vtt":
            self.to_vtt(path)
        elif suffix == ".json":
            self.to_json(path)
        else:
            _write(self.text + "\n", path)
        return path


def _write(text: str, path: str | Path | None) -> str:
    if path is not None:
        Path(path).write_text(text, encoding="utf-8")
    return text


#: Suffixes the model writes as separate words; never start a line with one.
_SUFFIXES = frozenset({"ها", "های", "هایی", "اش", "ام", "ات", "ای", "اند", "ایم", "تر", "ترین"})


def group_words(
    words: list[Word], *, max_seconds: float = 6.0, max_chars: int = 60, max_gap: float = 0.4
) -> list[Segment]:
    """Group words into subtitle lines: a new line after a pause or when one is full.

    >>> ws = [Word(0, 0.5, "سلام"), Word(0.6, 1.0, "دنیا"), Word(3.0, 3.4, "خوبی")]
    >>> [s.text for s in group_words(ws)]
    ['سلام دنیا', 'خوبی']
    """
    out: list[Segment] = []
    current: list[Word] = []
    for w in words:
        if current and w.text not in _SUFFIXES:
            text = " ".join(c.text for c in current)
            if (
                w.start - current[-1].end > max_gap
                or w.end - current[0].start > max_seconds
                or len(text) + 1 + len(w.text) > max_chars
            ):
                out.append(Segment(current[0].start, current[-1].end, text))
                current = []
        current.append(w)
    if current:
        out.append(Segment(current[0].start, current[-1].end, " ".join(c.text for c in current)))
    return out


# ------------------------------------------------------------------ recognizer


class Recognizer:
    """Turns audio into a :class:`Transcript`. Thread-safe; reuse one instance."""

    def __init__(self, model: str = "default") -> None:
        if model in ("default", "shenava-fa-115m"):
            from parsi_speech.asr.shenava import Shenava

            self.backend: Any = Shenava()
        elif model == "nava":
            from parsi_speech.asr.nava import Nava

            self.backend = Nava()
        else:
            raise ValueError(f"unknown ASR model {model!r} (available: {', '.join(ASR_MODELS)})")
        self._lock = threading.Lock()

    def transcribe(
        self, audio: str | Path | Audio | Floats, sample_rate: int | None = None
    ) -> Transcript:
        """See :func:`parsi_speech.transcribe`."""
        from parsi_speech.frontend import Normalizer

        clip = _as_audio(audio, sample_rate).resample(SAMPLE_RATE)
        x = clip.samples
        clean = Normalizer(verbalize=False, english=False, finglish=False, punctuation=False)
        words: list[Word] = []
        with self._lock:
            longest = getattr(self.backend, "max_seconds", MAX_PIECE)
            for start, end in speech_pieces(x, SAMPLE_RATE, max_seconds=longest):
                words += self.backend.words(x[start:end], offset=start / SAMPLE_RATE)
        # Clean whole lines, so half-spaces are repaired across words (سال ها -> سال‌ها).
        segments = [Segment(s.start, s.end, clean(s.text)) for s in group_words(words)]
        segments = [s for s in segments if s.text]
        return Transcript(segments, words, duration=round(clip.duration, 2))


def _as_audio(audio: Any, sample_rate: int | None) -> Audio:
    if isinstance(audio, Audio):
        return audio
    if isinstance(audio, (str, Path)):
        return load_audio(audio)
    if sample_rate is None:
        raise ValueError("pass sample_rate=... with a numpy array")
    samples = np.asarray(audio, dtype=np.float32)
    if samples.ndim == 2:  # (frames, channels) or (channels, frames)
        samples = samples.mean(axis=1 if samples.shape[0] > samples.shape[1] else 0)
    return Audio(samples, sample_rate)


_RECOGNIZERS: dict[str, Recognizer] = {}
_DEFAULT_LOCK = threading.Lock()


def default_recognizer(model: str = "default") -> Recognizer:
    """The shared recognizer for ``model`` (one per process), used by ``ps.transcribe``."""
    key = "shenava-fa-115m" if model == "default" else model
    with _DEFAULT_LOCK:
        if key not in _RECOGNIZERS:
            _RECOGNIZERS[key] = Recognizer(key)
        return _RECOGNIZERS[key]
