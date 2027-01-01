from __future__ import annotations

import struct
from pathlib import Path

import numpy as np
import pytest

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


@pytest.mark.parametrize(("tag", "bits"), [(1, 8), (1, 16), (1, 24), (1, 32), (3, 32), (3, 64)])
def test_load_wav_encodings(tmp_path: Path, tag: int, bits: int) -> None:
    x = np.array([0.0, 0.5, -0.5, 0.25] * 100, dtype=np.float64)
    if tag == 3:
        raw = x.astype("<f4" if bits == 32 else "<f8").tobytes()
    elif bits == 8:
        raw = (x * 127 + 128).round().astype(np.uint8).tobytes()
    elif bits == 24:
        ints = (x * 8388607).round().astype("<i4")
        raw = b"".join(int(v).to_bytes(3, "little", signed=True) for v in ints)
    else:
        dtype = "<i2" if bits == 16 else "<i4"
        raw = (x * (2 ** (bits - 1) - 1)).round().astype(dtype).tobytes()
    fmt = struct.pack("<HHIIHH", tag, 1, 8000, 8000 * bits // 8, bits // 8, bits)
    data = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt
    data += b"data" + struct.pack("<I", len(raw)) + raw
    path = tmp_path / "x.wav"
    path.write_bytes(b"RIFF" + struct.pack("<I", len(data)) + data)
    audio = load_wav(path)
    assert audio.sample_rate == 8000
    assert np.allclose(audio.samples, x, atol=0.01)
