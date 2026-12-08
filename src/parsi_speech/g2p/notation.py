"""The phoneme notation used by the G2P model ("Repr. 1") and conversions from it.

Repr. 1 writes one ASCII letter per phoneme. Long vowels are ``A i u``, short
vowels ``a e o``; ``S C Z x q ?`` stand for ش چ ژ خ ق/غ and the glottal stop.
Ezafe is a separate suffix on the word it follows: ``ketAb-e xub``,
``xAne-ye man``. The verbal prefix is joined the same way: ``mi-dAnam``.
"""

from __future__ import annotations

import re

#: Repr. 1 symbol -> IPA (from the persian-g2p-tiny and SentenceBench cards).
REPR1_TO_IPA: dict[str, str] = {
    "a": "æ",
    "A": "ɒː",
    "e": "e",
    "o": "o",
    "i": "iː",
    "u": "uː",
    "p": "p",
    "b": "b",
    "t": "t",
    "d": "d",
    "k": "k",
    "g": "ɡ",
    "q": "q",
    "?": "ʔ",
    "f": "f",
    "v": "v",
    "s": "s",
    "z": "z",
    "S": "ʃ",
    "Z": "ʒ",
    "x": "x",
    "h": "h",
    "C": "tʃ",
    "j": "dʒ",
    "m": "m",
    "n": "n",
    "l": "l",
    "r": "ɾ",
    "y": "j",
}

PHONEMES = frozenset(REPR1_TO_IPA)
_EZAFE = re.compile(r"-(y?e)$")


def split_ezafe(word: str) -> tuple[str, str]:
    """Split a Repr. 1 word into its stem and its Ezafe suffix ("", "e" or "ye").

    >>> split_ezafe("ketAb-e"), split_ezafe("xAne-ye"), split_ezafe("mi-dAnam")
    (('ketAb', 'e'), ('xAne', 'ye'), ('mi-dAnam', ''))
    """
    m = _EZAFE.search(word)
    if m is None:
        return word, ""
    return word[: m.start()], m.group(1)


def has_ezafe(word: str) -> bool:
    """True when a Repr. 1 word carries an Ezafe suffix.

    >>> has_ezafe("ketAb-e"), has_ezafe("dast-o")
    (True, False)
    """
    return bool(split_ezafe(word)[1])


def flatten(phonemes: str) -> str:
    """Drop the hyphens, so Ezafe and prefixes join their word: what a voice reads.

    >>> flatten("ketAb-e xub mi-xAnam")
    'ketAbe xub mixAnam'
    """
    return phonemes.replace("-", "")


#: Persian punctuation (as :func:`parsi_speech.phonemize` writes it) -> ASCII.
PUNCT_TO_ASCII = {"،": ",", "؛": ";", "؟": "?"}


def to_ipa(phonemes: str) -> str:
    """Convert Repr. 1 to IPA, keeping spaces; Persian punctuation becomes ASCII.

    >>> to_ipa("ketAb-e xub")
    'ketɒːbe xuːb'
    >>> to_ipa("?ast؟")
    'ʔæst?'
    """
    return "".join(REPR1_TO_IPA.get(ch) or PUNCT_TO_ASCII.get(ch, ch) for ch in flatten(phonemes))
