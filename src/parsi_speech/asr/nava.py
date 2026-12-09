"""Nava (Whisper large-v3-turbo fine-tuned for Persian) through faster-whisper.

The ``[whisper]`` extra: ``pip install parsi-speech[whisper]``. The model is
1.5 GB (MIT, https://huggingface.co/Nimruz/Nava-ct2) and runs on CPU through
CTranslate2, without PyTorch; on CPU the weights are quantized to int8 when
loaded, so it needs about 1 GB of memory.

Nava was fine-tuned without Whisper's timestamp tokens, so it must get pieces
of at most 30 s (the pipeline cuts audio into 19 s pieces) and is always run
with ``without_timestamps=True``. Word times come from the model's
cross-attention (faster-whisper's ``word_timestamps``).
"""

from __future__ import annotations

import os
from typing import Any

import numpy as np
import numpy.typing as npt

from parsi_speech.asr.base import Segment, Word
from parsi_speech.audio import resample

SAMPLE_RATE = 16000
MAX_SECONDS = 30.0


class Nava:
    """The ``nava`` ASR backend (``[whisper]`` extra)."""

    name = "nava"
    #: Pieces the pipeline cuts for this model. The encoder costs the same for
    #: every 30 s window however much of it is speech, so pieces are long.
    max_seconds = 28.0

    def __init__(self, compute_type: str | None = None, beam_size: int = 1) -> None:
        self._model: Any = None
        self._compute_type = compute_type
        self.beam_size = beam_size

    def load(self, device: str = "cpu") -> None:
        """Download (first use, 1.5 GB) and open the model."""
        if self._model is not None:
            return
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError("the nava model needs `pip install parsi-speech[whisper]`") from exc

        from parsi_speech import download, registry

        folder = download.fetch(registry.get(self.name))
        compute = self._compute_type or ("int8" if device == "cpu" else "float16")
        threads = min(8, os.cpu_count() or 4)  # more threads did not help (measured)
        self._model = WhisperModel(
            str(folder), device=device, compute_type=compute, cpu_threads=threads
        )

    def words(self, audio: npt.NDArray[np.float32], offset: float = 0.0) -> list[Word]:
        """Words with times for at most 30 s of 16 kHz audio starting at ``offset`` s."""
        self.load()
        piece = np.ascontiguousarray(audio[: int(MAX_SECONDS * SAMPLE_RATE)], dtype=np.float32)
        segments, _ = self._model.transcribe(
            piece,
            language="fa",
            beam_size=self.beam_size,
            without_timestamps=True,
            condition_on_previous_text=False,
            word_timestamps=True,
            vad_filter=False,
        )
        # Without timestamp tokens the whole piece is one segment. Stop there:
        # faster-whisper would go on decoding the silent padding and make up
        # words («می‌دونم»).
        first = next(iter(segments), None)
        out: list[Word] = []
        for w in (first.words or ()) if first is not None else ():
            text = w.word.strip()
            if text:
                out.append(
                    Word(round(offset + float(w.start), 2), round(offset + float(w.end), 2), text)
                )
        return out

    def transcribe(self, audio: npt.NDArray[np.float32], sample_rate: int) -> list[Segment]:
        """Transcribe mono audio of at most 30 s as one segment."""
        x = resample(audio, sample_rate, SAMPLE_RATE)
        words = self.words(x)
        if not words:
            return []
        return [Segment(words[0].start, words[-1].end, " ".join(w.text for w in words))]
