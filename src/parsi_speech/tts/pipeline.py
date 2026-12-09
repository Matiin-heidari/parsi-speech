"""The text-to-speech pipeline behind ``ps.say()``.

normalize -> split into sentences -> G2P (Ezafe marked) -> voice phonemes ->
synthesize each sentence -> trim -> join with natural pauses and short fades,
so long texts become one clean file with no clicks.
"""

from __future__ import annotations

import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from parsi_speech.audio import Audio, join, trim_silence
from parsi_speech.frontend import normalize as _normalize
from parsi_speech.frontend import split_sentences
from parsi_speech.frontend.colloquial import contract_copula, to_informal
from parsi_speech.g2p import G2P
from parsi_speech.tts.espeak_style import to_espeak

DEFAULT_VOICE = "persian-tts"

#: Pause after a sentence, by its final mark (seconds).
_PAUSES = {"?": 0.45, "؟": 0.45, "!": 0.4, ".": 0.4, "؛": 0.3, ";": 0.3, "،": 0.2, ",": 0.2}
_PARAGRAPH_PAUSE = 0.7


_TIME_WORDS = "امروز|امشب|دیروز|دیشب|فردا|پریروز|پس‌فردا|امسال|پارسال"
_NUMBER_WORDS = (
    "یک|دو|سه|چهار|پنج|شش|هفت|هشت|نه|ده|یازده|دوازده|سیزده|چهارده|پانزده|شانزده|"
    "هفده|هجده|نوزده|بیست|سی"
)
_TIME_THEN_DATE = re.compile(rf"^((?:{_TIME_WORDS})) (?=(?:{_NUMBER_WORDS})(?:\s|$))")


def phrase_breaks(sentence: str) -> str:
    """Add the short pause a reader makes, so words do not run together.

    A time word that opens a sentence is set off from the date after it;
    without the pause the voice glides into the number and «امروز» sounds
    like «امروزِ».

    >>> phrase_breaks("امروز هجده آذر است.")
    'امروز، هجده آذر است.'
    >>> phrase_breaks("امروز هوا خوب است.")
    'امروز هوا خوب است.'
    """
    return _TIME_THEN_DATE.sub(lambda m: m.group(1) + "، ", sentence)


@dataclass(frozen=True)
class VoiceInfo:
    """A voice ``ps.say(voice=...)`` accepts."""

    name: str
    backend: str
    license: str
    speakers: tuple[str, ...] = ()
    default_speaker: str | None = None
    attribution: str | None = None


def _piper_factory(
    name: str, onnx_file: str, speaker: str | None = None, *, glottal_onset: bool = True
) -> Callable[[], Any]:
    def make() -> Any:
        from parsi_speech import registry
        from parsi_speech.tts.piper import PiperVoice

        return PiperVoice(
            registry.get(name),
            onnx_file,
            onnx_file + ".json",
            speaker=speaker,
            glottal_onset=glottal_onset,
        )

    return make


def _piper_path(voice: str) -> str:
    return f"fa/fa_IR/{voice}/medium/fa_IR-{voice}-medium.onnx"


_FACTORIES: dict[str, Callable[[], Any]] = {
    # Measured: a word-initial glottal stop makes this voice less clear (see espeak_style).
    "persian-tts": _piper_factory(
        "persian-tts", "onnx/model.onnx", speaker="mana", glottal_onset=False
    ),
    "amir": _piper_factory("amir", _piper_path("amir")),
    "ganji": _piper_factory("ganji", _piper_path("ganji")),
    "ganji-adabi": _piper_factory("ganji-adabi", _piper_path("ganji_adabi")),
}

VOICES: dict[str, VoiceInfo] = {
    "persian-tts": VoiceInfo(
        "persian-tts",
        "piper",
        "CC-BY-4.0",
        speakers=("fleurs", "gptinformal", "mana", "psd_M04", "psd_M12", "psd_M27", "psd_M40"),
        default_speaker="mana",
        attribution="Persian VITS TTS — created by Ali Fathi (https://github.com/alifthi)",
    ),
    "amir": VoiceInfo("amir", "piper", "MIT"),
    "ganji": VoiceInfo("ganji", "piper", "MIT"),
    "ganji-adabi": VoiceInfo("ganji-adabi", "piper", "MIT"),
}


def register_voice(info: VoiceInfo, factory: Callable[[], Any]) -> None:
    """Add a voice (for plugins and tests)."""
    VOICES[info.name] = info
    _FACTORIES[info.name] = factory


class Synthesizer:
    """Turns text into audio with one G2P and any number of voices. Thread-safe."""

    def __init__(self, g2p: G2P | None = None) -> None:
        self.g2p = g2p or G2P()
        self._voices: dict[str, Any] = {}
        self._lock = threading.Lock()

    def voice(self, name: str) -> Any:
        """The loaded voice object called ``name``."""
        if name == "default":
            name = DEFAULT_VOICE
        with self._lock:
            if name not in self._voices:
                if name in _FACTORIES:
                    self._voices[name] = _FACTORIES[name]()
                else:
                    known = ", ".join(sorted(VOICES))
                    raise ValueError(f"unknown voice {name!r} (available: {known})")
            return self._voices[name]

    def phonemes(
        self,
        sentence: str,
        *,
        input_type: str = "phonemes",
        glottal: bool = True,
        informal: bool = False,
    ) -> str:
        """What the voice reads for one normalized sentence.

        ``informal``: shorten «است» (``sAf ?ast`` -> ``sAfe``) after the G2P,
        for sentences from ``to_informal(..., copula=False)``.
        """
        repr1 = self.g2p(phrase_breaks(sentence), normalize=False)
        if informal:
            repr1 = contract_copula(repr1)
        return to_espeak(repr1, glottal=glottal) if input_type == "phonemes" else repr1

    def say(
        self,
        text: str,
        *,
        voice: str = "default",
        speed: float = 1.0,
        speaker: str | None = None,
        reference: str | Path | None = None,
        normalize: bool = True,
        style: str = "formal",
        max_chars: int = 200,
    ) -> Audio:
        """See :func:`parsi_speech.say`."""
        backend = self.voice(voice)
        chunks: list[np.ndarray] = []
        pauses: list[float] = []
        for paragraph in _paragraphs(text):
            if style not in ("formal", "informal"):
                raise ValueError(f"style must be 'formal' or 'informal', not {style!r}")
            source = _normalize(paragraph) if normalize else paragraph
            if normalize and style == "informal":
                # «است» stays a word for the G2P; contract_copula shortens it later.
                source = to_informal(source, copula=False)
            sentences = split_sentences(source, max_chars=max_chars) if source else []
            for sentence in sentences:
                if not re.search(r"\w", sentence):
                    continue
                samples = _synthesize(
                    self, backend, sentence, speed, speaker, reference, informal=style == "informal"
                )
                samples = trim_silence(samples, backend.sample_rate)
                if not len(samples):
                    continue
                chunks.append(samples)
                pauses.append(_PAUSES.get(sentence.rstrip()[-1], 0.25))
            if pauses:
                pauses[-1] = max(pauses[-1], _PARAGRAPH_PAUSE)
        if pauses:
            pauses[-1] = 0.0
        rate = backend.sample_rate
        return Audio(join(chunks, rate, pauses=pauses), rate)


def _synthesize(
    synth: Synthesizer,
    backend: Any,
    sentence: str,
    speed: float,
    speaker: str | None,
    reference: str | Path | None,
    *,
    informal: bool = False,
) -> np.ndarray:
    if backend.input_type == "phonemes":
        glottal = getattr(backend, "glottal_onset", True)
        text = synth.phonemes(sentence, glottal=glottal, informal=informal)
    elif backend.input_type == "repr1":
        text = synth.phonemes(sentence, input_type="repr1", informal=informal)
    else:
        text = sentence
    ref = Path(reference) if reference is not None else None
    if ref is not None and not backend.supports_cloning:
        raise ValueError(f"voice {backend.name!r} does not support cloning (reference=...)")
    if speaker is not None and hasattr(backend, "synthesize_phonemes"):
        return np.asarray(backend.synthesize_phonemes(text, speed=speed, speaker=speaker))
    return np.asarray(backend.synthesize(text, None, speed, ref), dtype=np.float32)


def _paragraphs(text: str) -> list[str]:
    return [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]


_DEFAULT: Synthesizer | None = None
_DEFAULT_LOCK = threading.Lock()


def default_synthesizer() -> Synthesizer:
    """The shared synthesizer used by ``ps.say``."""
    global _DEFAULT  # noqa: PLW0603 - one lazily built instance per process
    with _DEFAULT_LOCK:
        if _DEFAULT is None:
            _DEFAULT = Synthesizer()
        return _DEFAULT
