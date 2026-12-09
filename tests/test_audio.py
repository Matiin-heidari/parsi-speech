from __future__ import annotations

from pathlib import Path

import numpy as np

from parsi_speech.audio import Audio, join, load_wav, resample, trim_silence


def test_save_and_load_roundtrip(tmp_path: Path) -> None:
    t = np.arange(16000) / 16000
    a = Audio((0.5 * np.sin(2 * np.pi * 440 * t)).astype(np.float32), 16000)
    back = load_wav(a.save(tmp_path / "x.wav"))
    assert back.sample_rate == 16000
    assert np.max(np.abs(back.samples - a.samples)) < 1e-4


def test_resample_keeps_a_low_tone() -> None:
    t = np.arange(22050) / 22050
    x = np.sin(2 * np.pi * 300 * t).astype(np.float32)
    y = resample(x, 22050, 16000)
    assert len(y) == 16000
    ref = np.sin(2 * np.pi * 300 * np.arange(16000) / 16000)
    assert np.max(np.abs(y[200:-200] - ref[200:-200])) < 0.01


def test_trim_and_join() -> None:
    x = np.concatenate([np.zeros(500), np.ones(100), np.zeros(500)]).astype(np.float32)
    assert len(trim_silence(x, 1000)) == 100 + 2 * 10
    assert len(trim_silence(np.zeros(10, dtype=np.float32), 1000)) == 0
    out = join([np.ones(100, dtype=np.float32)] * 3, 1000)
    assert len(out) == 300 + 2 * 250  # default 0.25 s between chunks, none at the end
    assert out[0] == 0.0  # faded, so no clicks
    assert out[-1] == 0.0
