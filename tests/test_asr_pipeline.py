from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from parsi_speech.asr.base import Segment, Word
from parsi_speech.asr.pipeline import (
    Transcript,
    group_words,
    load_audio,
    speech_pieces,
)
from parsi_speech.audio import Audio
from parsi_speech.cli import app
from tests.conftest import require_model

RATE = 16000


def _tone(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return (0.3 * np.sin(2 * np.pi * 220 * t)).astype(np.float32)


def test_pieces_cover_the_audio_and_respect_the_limit() -> None:
    silence = np.zeros(RATE, dtype=np.float32)
    short = np.concatenate([_tone(2), silence, _tone(3)])
    assert speech_pieces(short, RATE) == [(0, len(short))]  # fits: one piece
    x = np.concatenate([_tone(15), silence, _tone(15)])
    pieces = speech_pieces(x, RATE)
    assert len(pieces) == 2
    assert 15 * RATE <= pieces[0][1] <= 16 * RATE  # cut inside the pause
    assert pieces[0][1] == pieces[1][0]  # nothing lost
    long = speech_pieces(_tone(50), RATE, max_seconds=19)
    assert all((e - s) / RATE <= 19.01 for s, e in long)
    assert long[-1][1] == 50 * RATE
    assert speech_pieces(np.zeros(RATE, dtype=np.float32), RATE) == []


def test_group_words_breaks_at_pauses_and_keeps_suffixes() -> None:
    words = [Word(0, 0.4, "سال"), Word(0.4, 0.6, "ها"), Word(2.0, 2.5, "گذشت")]
    assert [s.text for s in group_words(words)] == ["سال ها", "گذشت"]
    many = [Word(i * 0.3, i * 0.3 + 0.25, "کلمه") for i in range(40)]
    lines = group_words(many, max_chars=30)
    assert all(len(s.text) <= 30 for s in lines)
    assert sum(len(s.text.split()) for s in lines) == 40


def test_transcript_formats(tmp_path: Path) -> None:
    t = Transcript([Segment(0, 1.25, "سلام"), Segment(61.5, 3725.1, "خداحافظ")], duration=3726)
    assert t.text == "سلام خداحافظ"
    srt = t.to_srt()
    assert "00:01:01,500 --> 01:02:05,100" in srt
    assert srt.startswith("1\n00:00:00,000 --> 00:00:01,250\nسلام\n")
    assert t.to_vtt().startswith("WEBVTT\n\n00:00:00.000 --> 00:00:01.250\n")
    assert json.loads(t.to_json())["segments"][1]["text"] == "خداحافظ"
    for ext in ("srt", "vtt", "json", "txt"):
        assert t.save(tmp_path / f"a.{ext}").stat().st_size > 0
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == "سلام خداحافظ\n"


def test_load_audio_wav_and_errors(tmp_path: Path) -> None:
    path = Audio(_tone(0.5), RATE).save(tmp_path / "a.wav")
    assert load_audio(path).sample_rate == RATE
    with pytest.raises(FileNotFoundError):
        load_audio(tmp_path / "missing.wav")


@pytest.mark.model
def test_transcribe_speech(tmp_path: Path) -> None:
    for name in ("persian-g2p-tiny", "persian-tts", "shenava-fa-115m"):
        require_model(name)
    import parsi_speech as ps

    audio = ps.say("امروز هوا خیلی خوب است. فردا به کتاب‌خانه می‌رویم.")
    transcript = ps.transcribe(audio)
    assert "هوا" in transcript.text
    assert len(transcript.segments) >= 2  # split at the sentence pause
    assert transcript.words[0].start < 1.0
    wav = audio.save(tmp_path / "x.wav")
    result = CliRunner().invoke(app, ["listen", str(wav), "-o", str(tmp_path / "x.srt")])
    assert result.exit_code == 0, result.output
    assert "-->" in (tmp_path / "x.srt").read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="sample_rate"):
        ps.transcribe(audio.samples)
