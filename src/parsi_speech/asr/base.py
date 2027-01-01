"""The protocol every ASR backend implements."""

from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np


class Segment(NamedTuple):
    """One recognized stretch of speech, with times in seconds."""

    start: float
    end: float
    text: str


class Word(NamedTuple):
    """One recognized word, with times in seconds."""

    start: float
    end: float
    text: str


@runtime_checkable
class ASRBackend(Protocol):
    """A speech-recognition model behind one small interface."""

    name: str

    def load(self, device: str = "cpu") -> None:
        """Download (if needed) and load the model. Called once, lazily."""
        ...

    def transcribe(self, audio: np.ndarray, sample_rate: int) -> list[Segment]:
        """Transcribe mono float32 audio. Output text is normalized by the pipeline."""
        ...
