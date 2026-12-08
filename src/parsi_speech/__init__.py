"""parsi-speech: Persian speech in three lines of Python.

v0.1 ships the text front-end. Text-to-speech (``say``), speech recognition
(``transcribe``) and G2P (``phonemize``) arrive in later releases.

>>> import parsi_speech as ps
>>> ps.normalize("مي شود 25% تخفيف")
'می\u200cشود بیست و پنج درصد تخفیف'
"""

from __future__ import annotations

from parsi_speech.frontend import Normalizer, normalize, number_to_words, split_sentences
from parsi_speech.g2p import G2P, phonemize

__version__ = "0.2.0.dev0"

__all__ = [
    "G2P",
    "Normalizer",
    "__version__",
    "normalize",
    "number_to_words",
    "phonemize",
    "split_sentences",
]
