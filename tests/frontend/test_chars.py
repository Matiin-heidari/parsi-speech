from __future__ import annotations

from parsi_speech.frontend.chars import (
    ZWNJ,
    is_persian_letter,
    normalize_chars,
    strip_diacritics,
    to_latin_digits,
    to_persian_digits,
)


def test_ascii_fast_path() -> None:
    assert normalize_chars("hello\tworld\r") == "hello world"


def test_strip_diacritics_option() -> None:
    assert normalize_chars("کتابِ مَن", keep_diacritics=False) == "کتاب من"
    assert strip_diacritics("اصلاً") == "اصلا"


def test_stray_marks_are_removed() -> None:
    assert normalize_chars("َِسلام") == "سلام"


def test_quranic_marks_are_dropped() -> None:
    assert normalize_chars("الرَّحْمٰنِ") == "الرَّحْمنِ"


def test_zwnj_lookalikes_only_between_letters() -> None:
    assert normalize_chars("می¬شود") == "می" + ZWNJ + "شود"
    assert normalize_chars("a¬b") == "a¬b"
    assert normalize_chars("ab­") == "ab"


def test_digit_helpers() -> None:
    assert to_persian_digits("2026") == "۲۰۲۶"
    assert to_latin_digits("۲۰٢٦") == "2026"
    assert normalize_chars("٢٫٥") == "2.5"


def test_is_persian_letter() -> None:
    assert is_persian_letter("ژ")
    assert not is_persian_letter("z")
    assert not is_persian_letter("")
