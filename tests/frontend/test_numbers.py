from __future__ import annotations

import pytest

from parsi_speech.frontend.numbers import (
    decimal_to_words,
    digits_to_words,
    number_to_words,
    ordinal_words,
    phone_to_words,
    verbalize,
)


@pytest.mark.parametrize(
    ("n", "words"),
    [
        (0, "صفر"),
        (9, "نه"),
        (10, "ده"),
        (19, "نوزده"),
        (20, "بیست"),
        (99, "نود و نه"),
        (100, "صد"),
        (110, "صد و ده"),
        (999, "نهصد و نود و نه"),
        (1000, "هزار"),
        (1001, "هزار و یک"),
        (2000, "دو هزار"),
        (11000, "یازده هزار"),
        (101000, "صد و یک هزار"),
        (1_000_000, "یک میلیون"),
        (1_001_000, "یک میلیون و هزار"),
        (1_000_000_000, "یک میلیارد"),
        (1_000_000_000_000, "یک تریلیون"),
        (-15, "منفی پانزده"),
    ],
)
def test_number_to_words(n: int, words: str) -> None:
    assert number_to_words(n) == words


def test_huge_numbers_fall_back_to_digits() -> None:
    assert number_to_words(10**18) == " ".join(["یک"] + ["صفر"] * 18)


@pytest.mark.parametrize(
    ("n", "suffix", "words"),
    [
        (1, "م", "یکم"),
        (2, "م", "دوم"),
        (3, "م", "سوم"),
        (13, "م", "سیزدهم"),
        (23, "مین", "بیست و سومین"),
        (30, "م", "سی‌ام"),
        (1, "مین", "اولین"),
        (100, "مین", "صدمین"),
        (1000, "م", "هزارم"),
    ],
)
def test_ordinal_words(n: int, suffix: str, words: str) -> None:
    assert ordinal_words(n, suffix=suffix) == words


def test_digits_and_decimals() -> None:
    assert digits_to_words("007") == "صفر صفر هفت"
    assert decimal_to_words("1", "0") == "یک"
    assert decimal_to_words("2", "125") == "دو و صد و بیست و پنج هزارم"
    assert decimal_to_words("", "5") == "نیم"
    assert decimal_to_words("", "2") == "دو دهم"


@pytest.mark.parametrize(
    ("number", "country", "words"),
    [
        ("09121234567", "", "صفر نهصد و دوازده صد و بیست و سه چهل و پنج شصت و هفت"),
        ("0912 123 4567", "", "صفر نهصد و دوازده صد و بیست و سه چهل و پنج شصت و هفت"),
        ("02188776655", "", "صفر بیست و یک هشتاد و هشت هفتاد و هفت شصت و شش پنجاه و پنج"),
        ("09120501234", "", "صفر نهصد و دوازده صفر پنج صفر دوازده سی و چهار"),
        ("9121234567", "98", "مثبت نود و هشت نهصد و دوازده صد و بیست و سه چهل و پنج شصت و هفت"),
    ],
)
def test_phone_to_words(number: str, country: str, words: str) -> None:
    assert phone_to_words(number, country=country) == words


@pytest.mark.parametrize(
    ("text", "words"),
    [
        ("$1.5", "یک دلار و پنجاه سنت"),
        ("$2.05", "دو دلار و پنج سنت"),
        ("$3.00", "سه دلار"),
        ("€4.25", "چهار یورو و بیست و پنج سنت"),
        ("12.5 USD", "دوازده دلار و پنجاه سنت"),
        ("۹۹.۹۹ دلار", "نود و نه دلار و نود و نه سنت"),
        ("1.5 تومان", "یک و نیم تومان"),
    ],
)
def test_money_with_cents(text: str, words: str) -> None:
    from parsi_speech import normalize

    assert normalize(text) == words


@pytest.mark.parametrize(
    "text",
    [
        "1405/13/01",  # month 13: not a date
        "1405/12/40",  # day 40: not a date
        "0999/01/01",  # year out of range
        "25:99",  # not a time
    ],
)
def test_invalid_dates_and_times_are_not_read_as_dates(text: str) -> None:
    out = verbalize(text)
    for month in ("فروردین", "اسفند", "ژانویه", "دقیقه"):
        assert month not in out


def test_hour_above_24_is_not_a_time() -> None:
    assert "دقیقه" not in verbalize("30:15")


def test_text_without_digits_is_unchanged() -> None:
    assert verbalize("سلام دنیا") == "سلام دنیا"


def test_digits_inside_latin_words_are_left_for_the_mixed_stage() -> None:
    assert verbalize("MP3") == "MP3"


def test_card_number_groups_are_not_ranges() -> None:
    out = verbalize("6037-9911-1234-5678")
    assert " تا " not in out
