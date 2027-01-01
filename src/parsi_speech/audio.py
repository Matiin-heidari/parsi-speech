"""Audio helpers: the ``Audio`` result type, WAV I/O, resampling and joining.

Only numpy and the standard library (``wave``) are used, so writing a WAV needs
no extra package. Samples are mono float32 in [-1, 1].
"""

from __future__ import annotations

import io
import struct
import wave
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import numpy.typing as npt

Samples = npt.NDArray[np.float32]


@dataclass
class Audio:
    """Mono audio: ``samples`` (float32 in [-1, 1]) at ``sample_rate`` Hz.

    >>> a = Audio(np.zeros(22050, dtype=np.float32), 22050)
    >>> a.duration
    1.0
    """

    samples: Samples
    sample_rate: int

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return len(self.samples) / self.sample_rate

    def save(self, path: str | Path) -> Path:
        """Write a 16-bit PCM WAV file and return its path."""
        path = Path(path)
        path.write_bytes(encode(self, "wav"))
        return path

    def resample(self, sample_rate: int) -> Audio:
        """A copy at another sample rate."""
        return Audio(resample(self.samples, self.sample_rate, sample_rate), sample_rate)

    def play(self) -> None:  # pragma: no cover - needs a sound device
        """Play through the default output device (needs ``pip install sounddevice``)."""
        try:
            import sounddevice
        except ImportError as exc:
            raise RuntimeError("Audio.play() needs `pip install sounddevice`") from exc
        sounddevice.play(self.samples, self.sample_rate, blocking=True)


def _pcm16(samples: Samples) -> bytes:
    return (np.clip(samples, -1.0, 1.0) * 32767.0).round().astype("<i2").tobytes()


def encode(audio: Audio, format: str = "wav") -> bytes:
    """Audio as the bytes of a file: wav, pcm, mp3, flac or opus (in Ogg).

    ``pcm`` is raw 16-bit little-endian mono at 24 kHz, as in the OpenAI API.
    mp3, flac and opus need ``pip install parsi-speech[audio]``.

    >>> encode(Audio(np.zeros(100, dtype=np.float32), 22050), "wav")[:4]
    b'RIFF'
    """
    if format == "pcm":
        return _pcm16(audio.resample(24000).samples)
    out = io.BytesIO()
    if format == "wav":
        with wave.open(out, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(2)
            f.setframerate(audio.sample_rate)
            f.writeframes(_pcm16(audio.samples))
        return out.getvalue()
    kinds = {"mp3": ("MP3", None), "flac": ("FLAC", "PCM_16"), "opus": ("OGG", "OPUS")}
    if format not in kinds:
        raise ValueError(f"unknown audio format {format!r} (wav, pcm, {', '.join(kinds)})")
    try:
        import soundfile
    except ImportError as exc:
        raise RuntimeError(f"writing {format} needs `pip install parsi-speech[audio]`") from exc
    if format == "opus":
        audio = audio.resample(24000)  # Opus knows only 8, 12, 16, 24 and 48 kHz
    container, subtype = kinds[format]
    samples = np.clip(audio.samples, -1.0, 1.0)
    with soundfile.SoundFile(
        out, "w", audio.sample_rate, 1, subtype=subtype, format=container
    ) as sf:
        for i in range(0, len(samples), 65536):  # libsndfile can crash on one huge Ogg write
            sf.write(samples[i : i + 65536])
    return out.getvalue()


_PCM, _FLOAT, _EXTENSIBLE = 1, 3, 0xFFFE


def load_wav(path: str | Path | BinaryIO) -> Audio:
    """Read a WAV file or file object: 8/16/24/32-bit PCM or 32/64-bit float.

    Channels are averaged to mono.
    """
    file_bytes = path.read() if not isinstance(path, (str, Path)) else Path(path).read_bytes()
    data = memoryview(file_bytes)  # slices of a memoryview are not copies
    if bytes(data[:4]) != b"RIFF" or bytes(data[8:12]) != b"WAVE":
        raise ValueError("not a WAV file")
    fmt: tuple[int, int, int, int] | None = None
    raw = data[0:0]
    pos = 12
    while pos + 8 <= len(data):
        chunk, size = bytes(data[pos : pos + 4]), struct.unpack("<I", data[pos + 4 : pos + 8])[0]
        body = data[pos + 8 : pos + 8 + size]
        if chunk == b"fmt ":
            tag, channels, rate = struct.unpack("<HHI", body[:8])
            bits = struct.unpack("<H", body[14:16])[0]
            if tag == _EXTENSIBLE and len(body) >= 26:
                tag = struct.unpack("<H", body[24:26])[0]
            fmt = (tag, channels, rate, bits)
        elif chunk == b"data":
            raw = body
        pos += 8 + size + (size & 1)
    if fmt is None:
        raise ValueError("WAV file has no fmt chunk")
    tag, channels, rate, bits = fmt
    x = _decode_samples(raw, tag, bits)
    if channels > 1:
        x = x[: len(x) - len(x) % channels].reshape(-1, channels).mean(axis=1)
    return Audio(x.astype(np.float32, copy=False), rate)


def _scaled(ints: npt.NDArray[Any], scale: float) -> Samples:
    """Integers to float32 in [-1, 1), without a second full-size copy."""
    out = ints.astype(np.float32)
    out *= np.float32(1.0 / scale)
    return out


def _decode_samples(raw: memoryview, tag: int, bits: int) -> Samples:
    size = bits // 8
    raw = raw[: len(raw) - len(raw) % size] if size else raw
    if tag == _FLOAT and bits in (32, 64):
        return np.frombuffer(raw, dtype="<f4" if bits == 32 else "<f8").astype(np.float32)
    if tag != _PCM:
        raise ValueError(f"unsupported WAV encoding {tag} (convert to PCM or float)")
    if bits == 8:
        out = _scaled(np.frombuffer(raw, dtype=np.uint8), 128.0)
        out -= np.float32(1.0)
        return out
    if bits == 16:
        return _scaled(np.frombuffer(raw, dtype="<i2"), 32768.0)
    if bits == 24:
        b = np.frombuffer(raw, dtype=np.uint8).reshape(-1, 3)
        ints = (b[:, 0].astype(np.int32) | (b[:, 1].astype(np.int32) << 8)) | (
            b[:, 2].astype(np.int8).astype(np.int32) << 16
        )
        return _scaled(ints, 8388608.0)
    if bits == 32:
        return _scaled(np.frombuffer(raw, dtype="<i4"), 2147483648.0)
    raise ValueError(f"unsupported WAV sample size {bits} bits")


def resample(x: Samples, src_rate: int, dst_rate: int) -> Samples:
    """Band-limited resampling with a windowed-sinc filter.

    >>> y = resample(np.ones(22050, dtype=np.float32), 22050, 16000)
    >>> len(y), round(float(y[8000]), 3)
    (16000, 1.0)
    """
    if src_rate == dst_rate or len(x) == 0:
        return x.astype(np.float32)
    ratio = dst_rate / src_rate
    n_out = round(len(x) * ratio)
    cutoff = min(1.0, ratio)  # low-pass at the lower Nyquist
    half = 16  # filter half-width in input samples (scaled when downsampling)
    width = half / cutoff
    t = np.arange(n_out) / ratio  # output instants in input-sample units
    out = np.zeros(n_out, dtype=np.float64)
    start = np.floor(t - width).astype(np.int64)
    taps = int(2 * np.ceil(width)) + 2
    padded = np.concatenate([np.zeros(taps), x.astype(np.float64), np.zeros(taps)])
    for k in range(taps):
        idx = start + k
        d = t - idx
        w = np.where(np.abs(d) < width, 0.5 + 0.5 * np.cos(np.pi * d / width), 0.0)
        out += padded[idx + taps] * cutoff * np.sinc(cutoff * d) * w
    return out.astype(np.float32)


def trim_silence(x: Samples, sample_rate: int, *, threshold: float = 0.01) -> Samples:
    """Cut leading and trailing near-silence, keeping 10 ms of margin."""
    loud = np.flatnonzero(np.abs(x) > threshold)
    if len(loud) == 0:
        return x[:0]
    margin = sample_rate // 100
    return x[max(0, loud[0] - margin) : loud[-1] + margin + 1]


def join(
    chunks: Sequence[Samples],
    sample_rate: int,
    *,
    pauses: Sequence[float] | None = None,
    fade: float = 0.01,
) -> Samples:
    """Join chunks with a short fade in and out on each and a pause after each.

    The fades (``fade`` seconds) remove clicks at the boundaries; ``pauses[i]``
    is the silence in seconds after chunk ``i`` (default 0.25 s, none after the last).

    >>> a = np.ones(1000, dtype=np.float32)
    >>> out = join([a, a], 1000, pauses=[0.5, 0.0], fade=0.01)
    >>> len(out), float(out[0]), float(out[500])
    (2500, 0.0, 1.0)
    """
    n_fade = max(1, int(fade * sample_rate))
    ramp = np.linspace(0.0, 1.0, n_fade, dtype=np.float32)
    parts: list[Samples] = []
    for i, chunk in enumerate(chunks):
        c = np.array(chunk, dtype=np.float32, copy=True)
        k = min(n_fade, len(c) // 2)
        if k:
            c[:k] *= ramp[:k]
            c[-k:] *= ramp[:k][::-1]
        parts.append(c)
        pause = pauses[i] if pauses is not None else (0.25 if i < len(chunks) - 1 else 0.0)
        if pause > 0:
            parts.append(np.zeros(int(pause * sample_rate), dtype=np.float32))
    return np.concatenate(parts) if parts else np.zeros(0, dtype=np.float32)
