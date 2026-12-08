"""The Persian text front-end: a fixed, deterministic pipeline of stages.

Each stage can be turned off on its own:

1. ``chars``     character normalization (always on; see :mod:`.chars`)
2. ``zwnj``      half-space repair (:mod:`.zwnj`)
3. ``verbalize`` numbers, dates, times, money, units, abbreviations (:mod:`.numbers`)
4. ``english`` / ``finglish``  Latin-script words (:mod:`.mixed`)
5. ``punctuation``  punctuation and spacing (:mod:`.punctuation`)

Sentence splitting (:func:`split_sentences`) is separate, because it returns
a list rather than text.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from parsi_speech.frontend.chars import normalize_chars, to_latin_digits, to_persian_digits
from parsi_speech.frontend.mixed import convert_latin
from parsi_speech.frontend.numbers import number_to_words, verbalize
from parsi_speech.frontend.punctuation import clean_spaces, fix_punctuation
from parsi_speech.frontend.split import split_sentences
from parsi_speech.frontend.zwnj import fix_zwnj

__all__ = [
    "Normalizer",
    "normalize",
    "number_to_words",
    "split_sentences",
]

Digits = Literal["fa", "latin"]


@dataclass(frozen=True)
class Normalizer:
    """A configured normalization pipeline. Reuse one instance for many texts.

    >>> Normalizer(verbalize=False)("مي شود 25% تخفيف")
    'می\u200cشود ۲۵% تخفیف'
    """

    zwnj: bool = True
    verbalize: bool = True
    english: bool = True
    finglish: bool = True
    punctuation: bool = True
    keep_diacritics: bool = True
    digits: Digits = "fa"

    def __call__(self, text: str) -> str:
        text = normalize_chars(text, keep_diacritics=self.keep_diacritics)
        if self.zwnj:
            text = fix_zwnj(text)
        if self.verbalize:
            text = verbalize(text)
        if self.english or self.finglish:
            text = convert_latin(text, english=self.english, finglish=self.finglish)
        text = fix_punctuation(text) if self.punctuation else clean_spaces(text)
        return to_persian_digits(text) if self.digits == "fa" else to_latin_digits(text)


_DEFAULT = Normalizer()


def normalize(
    text: str,
    *,
    zwnj: bool = True,
    verbalize: bool = True,
    english: bool = True,
    finglish: bool = True,
    punctuation: bool = True,
    keep_diacritics: bool = True,
    digits: Digits = "fa",
) -> str:
    """Normalize Persian text so a TTS voice reads it correctly.

    Args:
        text: Any Persian text, possibly with digits, English or Finglish.
        zwnj: Repair half-spaces («می شود» -> «می\u200cشود»).
        verbalize: Write numbers, dates, times, money and units as words.
        english: Rewrite English words in Persian script («Google» -> «گوگل»).
        finglish: Convert Finglish runs («salam khubi») to Persian.
        punctuation: Normalize punctuation marks and spacing.
        keep_diacritics: Keep fatha, kasra, damma, tanwin and shadda.
        digits: Script for any digits left in the output ("fa" or "latin").

    Returns:
        The normalized text.

    >>> normalize("مي شود 25% تخفيف")
    'می\u200cشود بیست و پنج درصد تخفیف'
    >>> normalize("امروز ۱۲ آذر ۱۴۰۵ است.")
    'امروز دوازده آذر هزار و چهارصد و پنج است.'
    """
    options = (zwnj, verbalize, english, finglish, punctuation, keep_diacritics, digits)
    if options == (True, True, True, True, True, True, "fa"):
        return _DEFAULT(text)
    return Normalizer(*options)(text)
