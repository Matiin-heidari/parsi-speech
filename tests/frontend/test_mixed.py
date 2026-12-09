from __future__ import annotations

import pytest

from parsi_speech.frontend.chars import ZWNJ
from parsi_speech.frontend.mixed import (
    convert_latin,
    english_to_persian,
    finglish_to_persian,
    is_finglish,
    spell_acronym,
)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("time", "تایم"),
        ("name", "نیم"),
        ("home", "هوم"),
        ("nice", "نایس"),
        ("smoke", "اسموک"),
        ("Zara", "زارا"),
        ("sport", "اسپورت"),
        ("Python's", "پایتون"),
        ("X", "ایکس"),
        ("Wi-Fi", "وای‌فای"),
        ("Mac-Book", "ماک بوک"),
        ("A4", "ای چهار"),
    ],
)
def test_english_to_persian(word: str, expected: str) -> None:
    assert english_to_persian(word) == expected


def test_spell_acronym() -> None:
    assert spell_acronym("UN") == f"یو{ZWNJ}ان"


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("salam", "سلام"),
        ("ketab", "کتاب"),
        ("dorost", "درست"),
        ("aab", "آب"),
        ("khoobam", "خوبم"),  # known word + ending
        ("sheer", "شیر"),  # two-letter vowel
    ],
)
def test_finglish_to_persian(word: str, expected: str) -> None:
    assert finglish_to_persian(word) == expected


def test_finglish_detection() -> None:
    assert is_finglish(["mikham", "beram"])
    assert is_finglish(["khastam"])
    assert not is_finglish(["the", "book"])
    assert not is_finglish(["thinking"])


def test_latin_conversion_can_be_turned_off() -> None:
    assert convert_latin("salam Google", english=False, finglish=False) == "salam Google"
    assert convert_latin("Google", english=False) == "Google"
    assert convert_latin("salam khubi", finglish=False) != "سلام خوبی"
