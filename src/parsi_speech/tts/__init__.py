"""Text-to-speech backends. Each backend lives in its own module and is lazy-imported."""

from parsi_speech.tts.base import InputType, TTSBackend

__all__ = ["InputType", "TTSBackend"]
