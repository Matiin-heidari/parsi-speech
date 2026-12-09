"""Repr. 1 phonemes -> the espeak-ng style IPA that Piper-type Persian voices expect.

The default voices (alifthi/persian-TTS, Piper fa_IR amir/ganji) were trained on
espeak-ng's ``fa`` output. espeak-ng is GPL, so parsi-speech never runs it;
instead our own G2P output is rewritten in the same symbol set and with the
same conventions, which were measured on espeak-ng output (see
``tools/espeak_compare.py``; espeak-ng is used there only, as a reference):

- symbols: ``A -> ɑ``, ``S -> ʃ``, ``Z -> ʒ``, ``C -> tʃ``, ``j -> dʒ``,
  ``y -> j``, ``? -> ʔ``, ``g -> ɡ``, ``q -> q1`` (espeak-ng's phoneme name);
- one primary stress ``ˈ`` per word, written right before the stressed vowel,
  on the next-to-last vowel of the stem (the only vowel in one-syllable words);
  the Ezafe vowel is never stressed (espeak-ng writes no Ezafe at all, but
  stresses the stem the same way);
- no stress on common function words (را، به، از، با ...);
- a word-final ``e`` is long (``eː``), as is ``u`` in a stressed syllable;
- a glottal stop starts every vowel-initial word (``?ast`` -> ``ʔˈast``)
  except «و», if ``glottal=True``. espeak-ng leaves it out, but Persian
  speakers say it and it keeps words from running together (owner's
  listening review). It lowers the ASR error rate of the Piper voices by
  about 2 points but raises it for persian-tts, so it is set per voice;
- words are separated by a slightly longer gap (:data:`WORD_GAP`) than
  espeak-ng's, for the same reason.

Ezafe and the verbal prefixes join their word, so ``ketAb-e`` -> ``kˈetɑbe``.
"""

from __future__ import annotations

import re

_SYMBOLS = {
    "A": "ɑ",
    "S": "ʃ",
    "Z": "ʒ",
    "C": "tʃ",
    "j": "dʒ",
    "y": "j",
    "?": "ʔ",
    "g": "ɡ",
    "q": "q1",
}
_VOWELS = frozenset("aeiouA")
#: Function words espeak-ng leaves unstressed (most frequent first).
UNSTRESSED = frozenset(
    {
        "be", "rA", "?az", "?in", "bA", "man", "?An", "har", "xod", "tA", "yA", "mA",
        "bar", "Ce", "?ey", "?AnhA", "xodeSAn", "xodetAn", "xodemAn",
    }
)  # fmt: skip
#: Words whose espeak-ng form does not follow the rules above.
SPECIAL = {"?o": "o", "?in": "ʔiːn", "tA": "tɑː", "yA": "jɑː", "?ey": "ʔej"}
#: What goes between words: two spaces give a short (about 70 ms) break.
WORD_GAP = "  "
_PUNCT = {"،": ",", "؛": ";", "؟": "?", ".": ".", "!": "!", ":": ":"}
_WORD = re.compile(r"([^\s،؛؟.!:]+)|([،؛؟.!:]+)|(\s+)")


def word_to_espeak(word: str, *, glottal: bool = True) -> str:
    """One Repr. 1 word in espeak-ng style.

    >>> word_to_espeak("ketAb-e"), word_to_espeak("xub"), word_to_espeak("xAne")
    ('kˈetɑbe', 'xˈuːb', 'xˈɑneː')
    >>> word_to_espeak("rA"), word_to_espeak("qazA"), word_to_espeak("?ast")
    ('rɑ', 'q1ˈazɑ', 'ʔˈast')
    """
    if word in SPECIAL:
        return SPECIAL[word] if glottal else SPECIAL[word].removeprefix("ʔ")
    has_ezafe = word.endswith(("-e", "-ye"))
    stem = word[: word.rfind("-")] if has_ezafe else word
    plain = word.replace("-", "")
    onset = ""
    skip = 0
    if plain.startswith("?"):  # written as ʔ before the stress mark: ʔˈast
        onset, skip = ("ʔ" if glottal else ""), 1
    plain = plain[skip:]
    # Stress the stem as if it stood alone; the Ezafe vowel is never stressed.
    vowel_idx = [i for i, ch in enumerate(stem.replace("-", "")[skip:]) if ch in _VOWELS]
    stressed = -1
    if vowel_idx and stem not in UNSTRESSED:
        stressed = vowel_idx[-2] if len(vowel_idx) >= 2 else vowel_idx[-1]
    out: list[str] = []
    last = len(plain) - 1
    for i, ch in enumerate(plain):
        if i == stressed:
            out.append("ˈ")
        out.append(_SYMBOLS.get(ch, ch))
        if (ch == "e" and i == last and not has_ezafe) or (ch == "u" and i == stressed):
            out.append("ː")
    return onset + "".join(out)


def to_espeak(phonemes: str, *, glottal: bool = True) -> str:
    """A whole Repr. 1 clause or sentence, with Persian punctuation made ASCII.

    >>> to_espeak("ketAb-e xub ?ast، na؟").replace(WORD_GAP, " ")
    'kˈetɑbe xˈuːb ʔˈast, nˈa?'
    """
    out: list[str] = []
    for m in _WORD.finditer(phonemes):
        word, punct, space = m.groups()
        if word:
            out.append(word_to_espeak(word, glottal=glottal))
        elif punct:
            out.append("".join(_PUNCT.get(ch, ch) for ch in punct))
        elif space:
            out.append(WORD_GAP)
    return "".join(out).strip()
