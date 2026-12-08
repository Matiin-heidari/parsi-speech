from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from parsi_speech import registry
from parsi_speech.asr import ASRBackend, Segment
from parsi_speech.registry import ModelInfo, cache_dir, register
from parsi_speech.tts import TTSBackend


def _info(name: str, license: str, extra: str | None = None) -> ModelInfo:
    return ModelInfo(
        name=name,
        kind="tts",
        repo="x/y",
        revision="0" * 40,
        license=license,
        input_type="script",
        sample_rate=22050,
        size_mb=60,
        extra=extra,
    )


def test_register_enforces_license_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(registry, "REGISTRY", {})
    assert register(_info("ok", "Apache-2.0")).commercial_ok
    with pytest.raises(ValueError, match="optional extra"):
        register(_info("nc", "cc-by-nc-4.0"))
    assert not register(_info("nc", "cc-by-nc-4.0", extra="pocket")).commercial_ok
    with pytest.raises(ValueError, match="already registered"):
        register(_info("ok", "mit"))


def test_cache_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("PARSI_SPEECH_HOME", str(tmp_path))
    assert cache_dir() == tmp_path
    monkeypatch.delenv("PARSI_SPEECH_HOME")
    assert cache_dir().name == "parsi-speech"


class _FakeTTS:
    name = "fake"
    input_type = "script"
    supports_cloning = False
    sample_rate = 16000

    def load(self, device: str = "cpu") -> None:
        pass

    def synthesize(self, text, voice, speed, reference):  # type: ignore[no-untyped-def]
        return np.zeros(10, dtype=np.float32)


class _FakeASR:
    name = "fake"

    def load(self, device: str = "cpu") -> None:
        pass

    def transcribe(self, audio, sample_rate):  # type: ignore[no-untyped-def]
        return [Segment(0.0, 1.0, "سلام")]


def test_protocols_are_runtime_checkable() -> None:
    assert isinstance(_FakeTTS(), TTSBackend)
    assert isinstance(_FakeASR(), ASRBackend)
    assert not isinstance(object(), TTSBackend)
