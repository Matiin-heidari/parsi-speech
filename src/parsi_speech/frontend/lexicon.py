"""Loaders for the word lists in ``frontend/data``. Each list loads once."""

from __future__ import annotations

from functools import cache
from importlib import resources


def _lines(name: str) -> list[str]:
    text = resources.files("parsi_speech.frontend.data").joinpath(name).read_text("utf-8")
    return [
        line.strip()
        for line in text.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]


@cache
def word_set(name: str) -> frozenset[str]:
    """Load a one-word-per-line list (``#`` starts a comment).

    >>> "میز" in word_set("mi_words.txt")
    True
    """
    return frozenset(_lines(name))


@cache
def word_map(name: str) -> dict[str, str]:
    """Load a two-column tab-separated list into a dict.

    Keys are lower-cased, so lookups are case-insensitive.

    >>> word_map("english.tsv")["google"]
    'گوگل'
    """
    out: dict[str, str] = {}
    for line in _lines(name):
        key, _, value = line.partition("\t")
        if value:
            out[key.strip().lower()] = value.strip()
    return out


@cache
def pair_list(name: str) -> tuple[tuple[str, str], ...]:
    """Load a two-column tab-separated list as ordered pairs.

    >>> pair_list("verbs.tsv")[0]
    ('رفت', 'رو')
    """
    pairs = []
    for line in _lines(name):
        a, _, b = line.partition("\t")
        pairs.append((a.strip(), b.strip()))
    return tuple(pairs)
