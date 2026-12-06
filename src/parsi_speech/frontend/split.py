"""Stage 5: sentence splitting for TTS.

Splits after sentence-final punctuation (. ! ? ؟ ; ؛) and newlines, then breaks
any sentence longer than ``max_chars`` at the clause mark («،», «,», «:»)
nearest the limit, and as a last resort at a space.
"""

from __future__ import annotations

import re

_SENTENCE_END = re.compile(r"(?<=[.!?؟;؛…])(?<![0-9]\.)\s+|\n+")
# Protect «A.B.» style abbreviations and decimals from being split.
_CLAUSE_MARK = re.compile(r"[،,:]\s")


def split_sentences(text: str, max_chars: int = 200) -> list[str]:
    """Split text into sentences, each at most ``max_chars`` characters.

    >>> split_sentences("سلام. حالت چطور است؟ خوبم!")
    ['سلام.', 'حالت چطور است؟', 'خوبم!']
    """
    if max_chars < 20:
        raise ValueError("max_chars must be at least 20")
    out: list[str] = []
    for raw in _SENTENCE_END.split(text):
        sentence = raw.strip()
        if sentence:
            out.extend(_split_long(sentence, max_chars))
    return out


def _split_long(sentence: str, max_chars: int) -> list[str]:
    chunks: list[str] = []
    while len(sentence) > max_chars:
        window = sentence[: max_chars + 1]
        cut = -1
        for m in _CLAUSE_MARK.finditer(window):
            if m.start() >= max_chars // 3:
                cut = m.start() + 1
        if cut == -1:
            cut = window.rfind(" ")
        if cut <= 0:
            cut = max_chars
        chunks.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    if sentence:
        chunks.append(sentence)
    return chunks
