"""parsi-speech: Persian speech in three lines of Python.

Text front-end (``normalize``), G2P with Ezafe (``phonemize``) and
text-to-speech (``say``) and speech recognition (``transcribe``).

>>> import parsi_speech as ps
>>> ps.normalize("مي شود 25% تخفيف")
'می\u200cشود بیست و پنج درصد تخفیف'
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from parsi_speech.frontend import Normalizer, normalize, number_to_words, split_sentences
from parsi_speech.g2p import G2P, phonemize

if TYPE_CHECKING:
    import numpy as np

    from parsi_speech.asr.pipeline import Transcript
    from parsi_speech.audio import Audio

__version__ = "0.4.0.dev0"


def say(
    text: str,
    *,
    voice: str = "default",
    speed: float = 1.0,
    speaker: str | None = None,
    normalize: bool = True,
    style: str = "formal",
) -> Audio:
    """Speak Persian text and return the audio (``.save(path)``, ``.samples``, ``.sample_rate``).

    The text is normalized (numbers, dates, Finglish ...), split into sentences,
    phonemized with Ezafe marked, synthesized and joined into one clip. Long
    texts are fine. The voice model is downloaded on first use.

    Args:
        text: Persian text, any length. Blank lines start a new paragraph.
        voice: ``"default"`` (``persian-tts``), ``"amir"``, ``"ganji"`` or ``"ganji-adabi"``.
        speed: 1.0 is normal; 1.2 is 20% faster.
        speaker: Speaker of a multi-speaker voice (see ``parsi voices``).
        normalize: Run the text front-end first.
        style: ``"formal"`` reads like a newsreader or audiobook, as written;
            ``"informal"`` uses everyday pronunciation («چارده»، «می‌خوام»، «خوبه»)
            without rewriting the grammar.

    >>> import parsi_speech as ps
    >>> audio = ps.say("سلام، حال شما چطور است؟")  # doctest: +SKIP
    >>> audio.save("salam.wav")  # doctest: +SKIP
    """
    from parsi_speech.tts.pipeline import default_synthesizer

    return default_synthesizer().say(
        text, voice=voice, speed=speed, speaker=speaker, normalize=normalize, style=style
    )


def transcribe(
    audio: str | Path | Audio | np.ndarray,
    *,
    sample_rate: int | None = None,
    model: str = "default",
) -> Transcript:
    """Transcribe Persian speech.

    Any length works: the audio is cut at pauses and each piece is recognized
    on the CPU. The model is downloaded on first use (232 MB; Nava 1.5 GB).

    Args:
        audio: A file path (WAV; mp3, m4a, ogg ... need ffmpeg or the
            ``[audio]`` extra), an :class:`~parsi_speech.audio.Audio`, or a
            numpy array of samples (then pass ``sample_rate``).
        sample_rate: Sample rate of a numpy array.
        model: ``"default"`` (Shenava FastConformer 115M, Apache-2.0, fast)
            or ``"nava"`` (Whisper fine-tune, MIT; more accurate on
            conversational speech, about 5x slower; needs
            ``pip install parsi-speech[whisper]``).

    Returns:
        A :class:`~parsi_speech.asr.pipeline.Transcript`: ``.text``,
        ``.segments`` and ``.words`` with times, ``.to_srt()``, ``.to_vtt()``,
        ``.to_json()`` and ``.save(path)``.

    >>> import parsi_speech as ps
    >>> ps.transcribe("talk.mp3").to_srt("talk.srt")  # doctest: +SKIP
    """
    from parsi_speech.asr.pipeline import default_recognizer

    return default_recognizer(model).transcribe(audio, sample_rate)


def voices() -> list[str]:
    """Names accepted by ``say(voice=...)``.

    >>> "persian-tts" in voices()
    True
    """
    from parsi_speech.tts.voices import VOICE_NAMES

    return list(VOICE_NAMES)


__all__ = [
    "G2P",
    "Normalizer",
    "__version__",
    "normalize",
    "number_to_words",
    "phonemize",
    "say",
    "split_sentences",
    "transcribe",
    "voices",
]
