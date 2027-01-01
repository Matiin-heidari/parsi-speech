"""Shenava FastConformer-115M CTC (Apache-2.0) run with onnxruntime.

The ONNX file takes NeMo-style log-mel features over a fixed 20.05 s window,
which are computed here in numpy (the model card ships the filter bank and
the preprocessor settings). Longer audio is cut into windows and the text is
joined. M3 uses this backend to score TTS intelligibility; M4 builds
``ps.transcribe`` on it.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from parsi_speech.asr.base import Segment, Word
from parsi_speech.audio import resample

SAMPLE_RATE = 16000
N_FFT, WIN, HOP, N_MELS = 512, 400, 160, 80
FIXED_FRAMES = 2005
STRIDE = 8
LOG_GUARD = 5.960464477539063e-08
WINDOW_SECONDS = (FIXED_FRAMES - 1) * HOP / SAMPLE_RATE  # 20.04 s
STEP_SECONDS = STRIDE * HOP / SAMPLE_RATE  # one CTC output step: 0.08 s


def _window() -> npt.NDArray[np.float64]:
    i = np.arange(WIN)
    w = 0.5 - 0.5 * np.cos(2 * np.pi * i / (WIN - 1))
    left = (N_FFT - WIN) // 2
    return np.pad(w, (left, N_FFT - WIN - left))


Floats = npt.NDArray[np.float32]


def log_mel(x: Floats, filters: Floats) -> Floats:
    """NeMo-compatible log-mel features (80, frames) for 16 kHz mono audio."""
    pad = N_FFT // 2
    mode = "reflect" if len(x) > pad else "constant"
    padded = np.pad(x.astype(np.float64), (pad, pad), mode=mode)  # type: ignore[call-overload]
    n_frames = 1 + len(x) // HOP
    idx = np.arange(N_FFT)[None, :] + HOP * np.arange(n_frames)[:, None]
    frames = padded[np.minimum(idx, len(padded) - 1)] * _window()
    power = np.abs(np.fft.rfft(frames, n=N_FFT, axis=1)) ** 2  # (frames, 257)
    mel = power @ filters.T.astype(np.float64)
    features: Floats = np.log(mel + LOG_GUARD).T.astype(np.float32)
    return features


def normalize_features(feats: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
    """Per-mel-bin mean/variance normalization over the valid frames (NeMo ``per_feature``)."""
    n = feats.shape[1]
    mean = feats.mean(axis=1, keepdims=True)
    std = np.sqrt(((feats - mean) ** 2).sum(axis=1, keepdims=True) / max(n - 1, 1)) + 1e-5
    out: Floats = ((feats - mean) / std).astype(np.float32)
    return out


class Shenava:
    """The default ASR backend (``shenava-fa-115m``)."""

    name = "shenava-fa-115m"

    def __init__(self) -> None:
        self._session: Any = None
        self._filters: npt.NDArray[np.float32] | None = None
        self._tokens: list[str] = []
        self._blank = 1024
        self._dtype: type = np.float16

    def load(self, device: str = "cpu") -> None:
        """Download (first use) and open the model."""
        if self._session is not None:
            return
        import onnxruntime as ort  # type: ignore[import-untyped]

        from parsi_speech import download, registry

        folder = download.fetch(registry.get(self.name))
        self._filters = np.asarray(
            json.loads((folder / "115m_mel_filters.json").read_text()), dtype=np.float32
        )
        vocab = json.loads((folder / "115m_tokens.json").read_text(encoding="utf-8"))
        self._tokens, self._blank = vocab["tokens"], int(vocab["blank_id"])
        options = ort.SessionOptions()
        options.log_severity_level = 3
        model = folder / "fastconformer_v4_ctc_fixed2005_len_fp16_ingraphnorm_embedded.onnx"
        self._session = ort.InferenceSession(
            str(model), options, providers=["CPUExecutionProvider"]
        )
        kind = self._session.get_inputs()[0].type
        self._dtype = np.float16 if "float16" in kind else np.float32

    def _decode(self, ids: list[int]) -> str:
        pieces, prev = [], -1
        for i in ids:
            if i not in (prev, self._blank):
                piece = self._tokens[i] if i < len(self._tokens) else ""
                if piece and not piece.startswith("<"):
                    pieces.append(piece)
            prev = i
        return "".join(pieces).replace("▁", " ").strip()

    def _words(self, ids: list[int], offset: float) -> list[Word]:
        """Group CTC tokens into words with start and end times."""
        words: list[Word] = []
        text, start, end, prev = "", 0.0, 0.0, -1
        for step, i in enumerate(ids):
            if i not in (prev, self._blank):
                piece = self._tokens[i] if i < len(self._tokens) else ""
                if piece and not piece.startswith("<"):
                    t = offset + step * STEP_SECONDS
                    if piece.startswith("▁") and text:
                        words.append(Word(round(start, 2), round(end, 2), text))
                        text = ""
                    if not text:
                        start = t
                    text += piece.lstrip("▁")
                    end = t + STEP_SECONDS
            prev = i
        if text:
            words.append(Word(round(start, 2), round(end, 2), text))
        return words

    def _logits_ids(self, x: npt.NDArray[np.float32]) -> list[int]:
        assert self._filters is not None
        feats = normalize_features(log_mel(x, self._filters))
        n = min(feats.shape[1], FIXED_FRAMES)
        batch: npt.NDArray[np.floating[Any]] = np.zeros(
            (1, N_MELS, FIXED_FRAMES), dtype=self._dtype
        )
        batch[0, :, :n] = feats[:, :n]
        logits, lengths = self._session.run(
            ["logits", "encoded_lengths"],
            {"processed_signal": batch, "processed_signal_length": np.array([n], dtype=np.int64)},
        )
        steps = min(int(lengths[0]), math.ceil(n / STRIDE), logits.shape[1])
        ids: list[int] = np.argmax(logits[0, :steps], axis=-1).tolist()
        return ids

    def _window(self, x: npt.NDArray[np.float32]) -> str:
        return self._decode(self._logits_ids(x))

    def words(self, audio: npt.NDArray[np.float32], offset: float = 0.0) -> list[Word]:
        """Words with times for at most 20 s of 16 kHz audio starting at ``offset`` s."""
        self.load()
        return self._words(self._logits_ids(audio[: int(WINDOW_SECONDS * SAMPLE_RATE)]), offset)

    def transcribe(self, audio: npt.NDArray[np.float32], sample_rate: int) -> list[Segment]:
        """Transcribe mono audio; one segment per 20 s window."""
        self.load()
        x = resample(audio, sample_rate, SAMPLE_RATE)
        size = int(WINDOW_SECONDS * SAMPLE_RATE)
        out = []
        for start in range(0, max(len(x), 1), size):
            text = self._window(x[start : start + size])
            if text:
                end = min(len(x), start + size) / SAMPLE_RATE
                out.append(Segment(start / SAMPLE_RATE, end, text))
        return out

    def transcribe_text(self, audio: npt.NDArray[np.float32], sample_rate: int) -> str:
        """The whole transcript as one string."""
        return " ".join(s.text for s in self.transcribe(audio, sample_rate))


def default_folder() -> Path:
    """Where the model files are cached."""
    from parsi_speech import download, registry

    return download.model_dir(registry.get(Shenava.name))
