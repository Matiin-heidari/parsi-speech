"""Stage 2: half-space (ZWNJ) repair.

Persian joins some prefixes and suffixes to their word with a zero-width
non-joiner (U+200C): «می\u200cشود», «کتاب\u200cها», «بزرگ\u200cتر». People type a space, or
nothing, instead. Both break lexicon lookup in G2P, and a space can make a TTS
voice pause in the middle of a word.

Every rule is checked against word lists in ``frontend/data`` so real words are
not split: «میز» is not «می\u200cز», «تنها» is not «تن\u200cها», «دختر» is not «دخ\u200cتر».
"""

from __future__ import annotations

import re
from functools import cache

from parsi_speech.frontend.chars import FA_LETTERS, NON_JOINING, ZWNJ
from parsi_speech.frontend.lexicon import pair_list, word_set

_MARKS = "\u064b-\u0652"
_WORD_CHARS = f"{FA_LETTERS}{_MARKS}"
_WORD = re.compile(f"[{_WORD_CHARS}]+")
_STRIP_MARKS = re.compile(f"[{_MARKS}]")

_PRESENT_ENDINGS = ("م", "ی", "د", "یم", "ید", "ند", "ه", "ن", "ین")
_PAST_ENDINGS = ("", "م", "ی", "یم", "ید", "ند", "ین", "ن", "ه")
_PLURAL_SUFFIXES = (
    "هایشان",
    "هایتان",
    "هایمان",
    "هایش",
    "هایت",
    "هایم",
    "هایی",
    "های",
    "ها",
)  # longest first
_COMPARATIVE_SUFFIXES = ("ترین", "تری", "تر")
_HEH_SUFFIXES = "ای|ی|ام|ات|اش|ایم|اید|اند"

# «می شود» -> «می‌شود»
_SPACED_PREFIX = re.compile(f"(?<![{_WORD_CHARS}{ZWNJ}])(ن?می) +(?=[{FA_LETTERS}])")
# «کتاب ها» -> «کتاب‌ها», «مهم ترین» -> «مهم‌ترین»
_SPACED_PLURAL = re.compile(
    f"(?<=[{_WORD_CHARS}]) +(ها|های|هایی|هایم|هایت|هایش|هایمان|هایتان|هایشان|ترین)"
    f"(?![{_WORD_CHARS}])"
)
# «بزرگ تر» -> «بزرگ‌تر» (only after a known adjective: «لباس تر» is «wet clothes»)
_SPACED_COMPARATIVE = re.compile(f"([{_WORD_CHARS}]+) +(تر|تری)(?![{_WORD_CHARS}])")
# «خانه ای» -> «خانه‌ای», «رفته اند» -> «رفته‌اند» (word of 3+ letters ending in ه)
_SPACED_AFTER_HEH = re.compile(
    f"(?<![{_WORD_CHARS}{ZWNJ}])([{_WORD_CHARS}]{{2,}}ه) +({_HEH_SUFFIXES})"
    f"(?![{_WORD_CHARS}{ZWNJ}])"
)


@cache
def _verb_remainders() -> frozenset[str]:
    """Every inflected verb form that can follow «می» (without the «می»)."""
    forms: set[str] = set()
    for past, present in pair_list("verbs.tsv") + pair_list("verbs_colloquial.tsv"):
        forms.update(past + ending for ending in _PAST_ENDINGS)
        for ending in _PRESENT_ENDINGS:
            forms.add(present + ending)
            if present[-1] in "واآ" and ending:
                forms.add(present + "ی" + ending)  # می\u200cگویم، می\u200cآیند
    forms.discard("")
    return frozenset(forms)


def _is_verb_after_mi(rest: str) -> bool:
    return _STRIP_MARKS.sub("", rest) in _verb_remainders()


def _fix_word(match: re.Match[str]) -> str:
    word = match.group()
    bare = _STRIP_MARKS.sub("", word)

    # Attached prefix: «میشود» -> «می‌شود»
    if bare.startswith(("می", "نمی")) and bare not in word_set("mi_words.txt"):
        cut = 3 if bare.startswith("نمی") else 2
        if len(bare) > cut and _is_verb_after_mi(bare[cut:]):
            # Keep any diacritics: split at the same letter in the original.
            idx = _letter_index(word, cut)
            return word[:idx] + ZWNJ + _fix_suffix(word[idx:])

    return _fix_suffix(word)


def _letter_index(word: str, n_letters: int) -> int:
    """Index in ``word`` just after its first ``n_letters`` base letters."""
    seen = 0
    for i, ch in enumerate(word):
        if not _STRIP_MARKS.match(ch):
            if seen == n_letters:
                return i
            seen += 1
    return len(word)


def _fix_suffix(word: str) -> str:
    bare = _STRIP_MARKS.sub("", word)
    if len(bare) < 4:
        return word
    exceptions = word_set("ha_exceptions.txt")
    for suffix in _PLURAL_SUFFIXES:
        if bare.endswith(suffix):
            stem = bare[: -len(suffix)]
            if (
                len(stem) >= 2
                and stem[-1] not in NON_JOINING
                and stem + "ها" not in exceptions
                and bare not in exceptions
            ):
                return _split_tail(word, len(suffix))
            break
    for suffix in _COMPARATIVE_SUFFIXES:
        if bare.endswith(suffix):
            stem = bare[: -len(suffix)]
            if stem in word_set("adjectives.txt") and bare not in word_set("keep_attached.txt"):
                return _split_tail(word, len(suffix))
            break
    return word


def _split_tail(word: str, n_letters: int) -> str:
    letters = [i for i, ch in enumerate(word) if not _STRIP_MARKS.match(ch)]
    idx = letters[-n_letters]
    return word[:idx] + ZWNJ + word[idx:]


def _join_comparative(match: re.Match[str]) -> str:
    adjective = match.group(1)
    if _STRIP_MARKS.sub("", adjective) in word_set("adjectives.txt"):
        return adjective + ZWNJ + match.group(2)
    return match.group()


def fix_zwnj(text: str) -> str:
    """Insert half-spaces where Persian morphology requires them.

    >>> fix_zwnj("کتاب ها را نمی دانم")
    'کتاب\u200cها را نمی\u200cدانم'
    >>> fix_zwnj("میخوام برم") == "می\u200cخوام برم"
    True
    >>> fix_zwnj("میز تنها")
    'میز تنها'
    """
    text = _SPACED_PREFIX.sub(r"\1" + ZWNJ, text)
    text = _SPACED_PLURAL.sub(ZWNJ + r"\1", text)
    if "تر" in text:
        text = _SPACED_COMPARATIVE.sub(_join_comparative, text)
    text = _SPACED_AFTER_HEH.sub(r"\1" + ZWNJ + r"\2", text)
    return _WORD.sub(_fix_word, text)
