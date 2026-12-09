"""The Nava backend (``[whisper]`` extra): wiring without the model, then the model if cached."""

from __future__ import annotations

import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

import parsi_speech as ps
from parsi_speech import download, registry
from parsi_speech.asr.base import Word
from parsi_speech.asr.nava import Nava
from parsi_speech.asr.pipeline import Recognizer, default_recognizer


class FakeWhisper:
    """Stands in for faster_whisper.WhisperModel: one real segment, then made-up ones."""

    def __init__(self) -> None:
        self.kwargs: dict[str, Any] = {}

    def transcribe(self, audio: Any, **kwargs: Any) -> tuple[Any, None]:
        self.kwargs = kwargs
        words = [
            SimpleNamespace(word=" سلام", start=np.float32(0.1), end=np.float32(0.5)),
            SimpleNamespace(word=" دنیا", start=np.float32(0.5), end=np.float32(1.0)),
        ]

        def segments() -> Any:
            yield SimpleNamespace(text="سلام دنیا", words=words)
            raise AssertionError("decoded past the first segment")

        return segments(), None


def test_recognizer_picks_nava_without_loading_it() -> None:
    recognizer = Recognizer("nava")
    assert isinstance(recognizer.backend, Nava)
    assert recognizer.backend._model is None  # nothing downloaded yet
    assert recognizer.backend.max_seconds == 28.0
    assert default_recognizer("nava") is default_recognizer("nava")


def test_unknown_model_lists_the_choices() -> None:
    with pytest.raises(ValueError, match="shenava-fa-115m, nava"):
        Recognizer("whisper-large")


def test_words_stop_after_the_first_segment() -> None:
    nava = Nava()
    nava._model = FakeWhisper()
    words = nava.words(np.zeros(16000, dtype=np.float32), offset=2.0)
    assert words == [Word(2.1, 2.5, "سلام"), Word(2.5, 3.0, "دنیا")]
    assert all(type(w.start) is float for w in words)
    kwargs = nava._model.kwargs
    assert kwargs["language"] == "fa"
    assert kwargs["without_timestamps"] is True


def test_missing_extra_explains_the_install(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    with pytest.raises(RuntimeError, match=r"parsi-speech\[whisper\]"):
        Nava().load()


def test_registry_entry() -> None:
    info = registry.get("nava")
    assert info.extra == "whisper"
    assert info.license == "mit"
    assert info.commercial_ok


def test_transcribe_with_nava() -> None:
    pytest.importorskip("faster_whisper")
    info = registry.get("nava")
    if not all((download.model_dir(info) / path).exists() for path, _ in info.files):
        pytest.skip("nava (1.5 GB) not downloaded; never fetched by the tests")
    audio = ps.say("سلام دنیا", voice="persian-tts")
    transcript = ps.transcribe(audio, model="nava")
    assert "سلام" in transcript.text
    assert transcript.words
    assert transcript.words[0].start < transcript.words[-1].end
