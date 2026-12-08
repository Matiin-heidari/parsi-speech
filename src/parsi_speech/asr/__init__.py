"""Speech-recognition backends. Each backend lives in its own module and is lazy-imported."""

from parsi_speech.asr.base import ASRBackend, Segment

__all__ = ["ASRBackend", "Segment"]
