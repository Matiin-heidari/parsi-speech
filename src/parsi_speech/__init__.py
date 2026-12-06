"""parsi-speech: Persian speech in three lines of Python.

v0.1 ships the text front-end. Text-to-speech (``say``), speech recognition
(``transcribe``) and G2P (``phonemize``) arrive in later releases.

>>> import parsi_speech as ps
>>> ps.normalize("مي شود 25% تخفيف")
'می\u200cشود بیست و پنج درصد تخفیف'
"""

from __future__ import annotations

from parsi_speech.frontend import Normalizer, normalize, number_to_words, split_sentences

__version__ = "0.1.0.dev0"

__all__ = [
    "Normalizer",
    "__version__",
    "normalize",
    "number_to_words",
    "split_sentences",
]
