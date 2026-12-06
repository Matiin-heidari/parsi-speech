"""Punctuation and spacing cleanup, run as the last normalization step."""

from __future__ import annotations

import re

from parsi_speech.frontend.chars import FA_LETTER, FA_LETTERS, ZWNJ

_FA_CONTEXT = f"[{FA_LETTERS}۰-۹]"

# Latin , ; ? next to Persian text become their Persian forms. Not between two
# digits, so "1,000" and "3;4" survive when verbalization is turned off.
_LATIN_COMMA = re.compile(f"(?<={_FA_CONTEXT}) *,|,(?= *{_FA_CONTEXT})")
_LATIN_SEMI = re.compile(f"(?<={_FA_CONTEXT}) *;|;(?= *{_FA_CONTEXT})")
_LATIN_QMARK = re.compile(f"(?<={_FA_CONTEXT}) *\\?|\\?(?= *{_FA_CONTEXT})")

_SPACE_BEFORE = re.compile(r" +(?=[.،,؛;؟?!:)\]}»…])")
_SPACE_AFTER_OPEN = re.compile(r"(?<=[(\[{«]) +")
# Exactly one space after sentence punctuation that is followed by a letter.
_MISSING_SPACE = re.compile(f"([،؛؟!])(?=[{FA_LETTERS}A-Za-z(«])")
_MISSING_SPACE_DOT = re.compile(f"(?<={FA_LETTER})([.:])(?={FA_LETTER})")
_REPEATED = re.compile(r"([؟?!،؛])\1+")
_MULTI_SPACE = re.compile(r" {2,}")
_SPACE_NEWLINE = re.compile(r" *\n *")
_MULTI_NEWLINE = re.compile(r"\n{3,}")
# ZWNJ next to anything that is not a letter, or doubled, is meaningless.
_ZWNJ_RUN = re.compile(ZWNJ + "{2,}")
_ZWNJ_EDGE = re.compile(f"(?<!{FA_LETTER})(?<![\u064b-\u0652]){ZWNJ}|{ZWNJ}(?!{FA_LETTER})")
# A hyphen joining two Persian words is read as a pause, not a minus sign.
_FA_HYPHEN = re.compile(f"(?<={FA_LETTER})\\s*-\\s*(?={FA_LETTER})")


def fix_punctuation(text: str) -> str:
    """Normalize punctuation marks and the spacing around them.

    >>> fix_punctuation("سلام ,  خوبی ?")
    'سلام، خوبی؟'
    """
    if "," in text:
        text = _LATIN_COMMA.sub("،", text)
    if ";" in text:
        text = _LATIN_SEMI.sub("؛", text)
    if "?" in text:
        text = _LATIN_QMARK.sub("؟", text)
    text = _REPEATED.sub(r"\1", text)
    if "-" in text:
        text = _FA_HYPHEN.sub(" ", text)
    text = _SPACE_BEFORE.sub("", text)
    text = _SPACE_AFTER_OPEN.sub("", text)
    text = _MISSING_SPACE.sub(r"\1 ", text)
    text = _MISSING_SPACE_DOT.sub(r"\1 ", text)
    return clean_spaces(text)


def clean_spaces(text: str) -> str:
    """Collapse repeated spaces, newlines and half-spaces; strip the ends.

    >>> clean_spaces("  سلام   دنیا\u200c ")
    'سلام دنیا'
    """
    if ZWNJ in text:
        text = _ZWNJ_RUN.sub(ZWNJ, text)
        text = _ZWNJ_EDGE.sub("", text)
    text = _MULTI_SPACE.sub(" ", text)
    if "\n" in text:
        text = _SPACE_NEWLINE.sub("\n", text)
        text = _MULTI_NEWLINE.sub("\n\n", text)
    return text.strip()
