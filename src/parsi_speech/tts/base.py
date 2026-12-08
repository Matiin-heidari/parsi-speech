"""The protocol every TTS backend implements."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol, runtime_checkable

if TYPE_CHECKING:
    import numpy as np

#: What a backend accepts. The pipeline feeds each backend the matching form, so
#: a phoneme-only model can never silently receive Persian script.
InputType = Literal["script", "phonemes"]


@runtime_checkable
class TTSBackend(Protocol):
    """A text-to-speech model behind one small interface.

    Backends never see more than one sentence: the pipeline normalizes, splits
    and (for ``input_type == "phonemes"``) phonemizes before calling them.
    """

    name: str
    input_type: InputType
    supports_cloning: bool
    sample_rate: int

    def load(self, device: str = "cpu") -> None:
        """Download (if needed) and load the model. Called once, lazily."""
        ...

    def synthesize(
        self,
        text: str,
        voice: str | None,
        speed: float,
        reference: Path | None,
    ) -> np.ndarray:
        """Return mono float32 samples in [-1, 1] at ``sample_rate``."""
        ...
