"""Stage 1: character normalization.

Maps every look-alike character to one canonical Persian form, so the later
stages only ever see one spelling of each letter, digit and half-space.

Digits are converted to ASCII here because the verbalizer parses them; the
pipeline converts any digits left at the end back to Persian digits.
"""

from __future__ import annotations

import re
import unicodedata

ZWNJ = "\u200c"

#: Persian (and Arabic) letters, after normalization. Used by several stages.
FA_LETTERS = (
    "ء-غ"  # ء .. غ  (includes آ أ ؤ إ ئ ا ب ة ت ث ج ح خ د ذ ر ز س ش ص ض ط ظ ع غ)
    "ف-ي"  # ف .. ي
    "پچژکگیۀ"  # پ چ ژ ک گ ی ۀ
)
FA_LETTER = f"[{FA_LETTERS}]"

#: Letters that never join to the letter after them. A ZWNJ after one of these
#: changes nothing visually.
NON_JOINING = frozenset("اآأإدذرزژوؤءة")

# Harakat Persian text actually uses: fatha, damma, kasra, tanwin, shadda,
# sukun. They carry pronunciation (اصلاً، کتابِ من) and are kept by default.
_KEPT_MARKS = "\u064bٌٍَُِّْ"
_KEPT_MARKS_SET = frozenset(_KEPT_MARKS)
# Marks that are noise for speech: Quranic annotation, superscript alef,
# small high letters, maddah/hamza combining forms left after NFC.
_DROPPED_MARKS = "\u0610-\u061aٓ-\u065fٰۖ-\u06dc۟-\u06e8۪-\u06ed"

_TRANSLATE = str.maketrans(
    {
        # Arabic letter variants -> Persian
        "ك": "ک",  # ك -> ک
        "ي": "ی",  # ي -> ی
        "ى": "ی",  # ى -> ی
        "ۍ": "ی",  # ۍ -> ی
        "ې": "ی",  # ې -> ی
        "ە": "ه",  # ە -> ه
        "ھ": "ه",  # ھ -> ه
        "ہ": "ه",  # ہ -> ه
        "أ": "ا",  # أ -> ا
        "إ": "ا",  # إ -> ا
        "ٱ": "ا",  # ٱ -> ا
        # digits -> ASCII (restored to Persian at the end of the pipeline)
        **{chr(0x06F0 + i): str(i) for i in range(10)},
        **{chr(0x0660 + i): str(i) for i in range(10)},
        "٪": "%",  # ٪
        "٫": ".",  # ٫ Arabic decimal separator
        "٬": ",",  # ٬ Arabic thousands separator
        # tatweel and invisible formatting characters
        "ـ": None,  # ـ
        "\u200d": None,  # ZWJ
        "\u200e": None,  # LRM
        "\u200f": None,  # RLM
        "\u061c": None,  # ALM
        "\u202a": None,
        "\u202b": None,
        "\u202c": None,
        "\u202d": None,
        "\u202e": None,
        "\u2066": None,
        "\u2067": None,
        "\u2068": None,
        "\u2069": None,
        "\ufeff": None,  # BOM / ZWNBSP
        # half-space look-alikes
        "\u200b": ZWNJ,  # zero-width space, almost always a mistyped half-space
        # space variants
        "\u00a0": " ",
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
        "\t": " ",
        "\r": None,
    }
)

_PRESENTATION_FORMS = re.compile("[ﭐ-﷿ﹰ-﻾]")
# ¬ and the soft hyphen are typed as half-spaces by some keyboard layouts.
_ZWNJ_LOOKALIKE = re.compile(f"(?<={FA_LETTER})[¬\u00ad](?={FA_LETTER})")
_SOFT_HYPHEN = re.compile("\u00ad")
# ۀ (heh with hamza, the written Ezafe) -> ه + ZWNJ + ی, the form G2P reads.
_HEH_HAMZA = re.compile("\u06c0|\u0647\u0654")
_DROPPED = re.compile(f"[{_DROPPED_MARKS}]")
# A kept mark is "stray" when it does not follow a letter or another kept mark.
_STRAY_MARK = re.compile(f"(?<![{FA_LETTERS}{_KEPT_MARKS}])[{_KEPT_MARKS}]+")
_REPEATED_MARK = re.compile(f"([{_KEPT_MARKS}])\\1+")
_ALL_MARKS = re.compile(f"[{_KEPT_MARKS}]")
_NON_ASCII = re.compile("[^\x00-\x7f]")


def _nfkc(match: re.Match[str]) -> str:
    return unicodedata.normalize("NFKC", match.group())


def normalize_chars(text: str, *, keep_diacritics: bool = True) -> str:
    """Map look-alike characters to canonical Persian.

    - Arabic ي / ك / ى and other variants become Persian ی / ک.
    - Persian and Arabic-Indic digits become ASCII digits (the pipeline turns
      leftover digits back into Persian digits at the end).
    - Tatweel, bidi marks and other invisible characters are removed.
    - Zero-width spaces, and ¬ or soft hyphens between letters, become ZWNJ.
    - Presentation forms (ﻻ, ﮐ ...) are decomposed into normal letters.
    - Quranic marks are dropped. Fatha, kasra, damma, tanwin and shadda are
      kept (they help pronunciation) unless ``keep_diacritics`` is False.

    >>> normalize_chars("كتاب ۱۲۳ ـ علي")
    'کتاب 123  علی'
    """
    if not _NON_ASCII.search(text):
        return text.replace("\t", " ").replace("\r", "")
    text = _PRESENTATION_FORMS.sub(_nfkc, text)
    text = unicodedata.normalize("NFC", text)  # ا + \u0653 -> آ, ه + \u0654 -> ۀ
    text = _HEH_HAMZA.sub("ه" + ZWNJ + "ی", text)
    text = _ZWNJ_LOOKALIKE.sub(ZWNJ, text)
    text = _SOFT_HYPHEN.sub("", text)
    text = text.translate(_TRANSLATE)
    text = _DROPPED.sub("", text)
    if keep_diacritics:
        text = _STRAY_MARK.sub("", text)
        text = _REPEATED_MARK.sub(r"\1", text)
    else:
        text = _ALL_MARKS.sub("", text)
    return text


def strip_diacritics(text: str) -> str:
    """Remove all Arabic-script diacritics (harakat, tanwin, shadda).

    >>> strip_diacritics("کتابِ مَن")
    'کتاب من'
    """
    return _ALL_MARKS.sub("", _DROPPED.sub("", text))


_TO_FA_DIGITS = str.maketrans({str(i): chr(0x06F0 + i) for i in range(10)})
_TO_LATIN_DIGITS = str.maketrans(
    {**{chr(0x06F0 + i): str(i) for i in range(10)}, **{chr(0x0660 + i): str(i) for i in range(10)}}
)


def to_persian_digits(text: str) -> str:
    """Write ASCII digits as Persian digits.

    >>> to_persian_digits("1405")
    '۱۴۰۵'
    """
    return text.translate(_TO_FA_DIGITS)


def to_latin_digits(text: str) -> str:
    """Write Persian and Arabic-Indic digits as ASCII digits.

    >>> to_latin_digits("۱۴۰۵")
    '1405'
    """
    return text.translate(_TO_LATIN_DIGITS)


def is_persian_letter(char: str) -> bool:
    """True for a Persian or Arabic letter.

    >>> is_persian_letter("ک"), is_persian_letter("k")
    (True, False)
    """
    return bool(char) and re.fullmatch(FA_LETTER, char) is not None
