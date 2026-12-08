from __future__ import annotations

import pytest

from parsi_speech.frontend.chars import ZWNJ
from parsi_speech.frontend.zwnj import fix_zwnj


def z(text: str) -> str:
    return text.replace("|", ZWNJ)


@pytest.mark.parametrize(
    ("src", "expected"),
    [
        ("میرفت", "می|رفت"),
        ("میروید", "می|روید"),
        ("میگوییم", "می|گوییم"),
        ("مینشینند", "می|نشینند"),
        ("نمیتوانستند", "نمی|توانستند"),
        ("میشدند", "می|شدند"),
        ("کتابهایشان", "کتاب|هایشان"),
        ("سالهای", "سال|های"),
        ("تنهاییم", "تنهاییم"),
        ("دشوارترین", "دشوار|ترین"),
        ("دخترها", "دخترها"),
    ],
)
def test_attached_affixes(src: str, expected: str) -> None:
    assert fix_zwnj(src) == z(expected)


def test_diacritics_survive_the_split() -> None:
    assert fix_zwnj("میرَوَم") == z("می|رَوَم")


def test_words_after_non_joining_letters_keep_their_spelling() -> None:
    assert fix_zwnj("رودها") == "رودها"


def test_short_words_after_heh_are_not_joined() -> None:
    # «که» and «چه» are too short to be «noun + ای»
    assert fix_zwnj("که ای") == "که ای"


def test_comparative_needs_a_known_adjective() -> None:
    assert fix_zwnj("کار تر") == "کار تر"
    assert fix_zwnj("ساده تر") == z("ساده|تر")
