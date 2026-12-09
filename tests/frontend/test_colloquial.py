from __future__ import annotations

import pytest

from parsi_speech.frontend.colloquial import contract_copula, to_informal


@pytest.mark.parametrize(
    ("formal", "spoken"),
    [
        ("چهارده", "چارده"),
        ("دویست و پنجاه هزار تومان", "دویست و پنجا هزار تومن"),
        ("شش", "شیش"),
        ("می‌خواهم", "می‌خوام"),
        ("می‌خواهد", "می‌خواد"),
        ("نمی‌دانم", "نمی‌دونم"),
        ("می‌رود", "می‌ره"),
        ("می‌گوید", "می‌گه"),
        ("می‌آید", "میاد"),
        ("می‌کنید", "می‌کنین"),
        ("می‌کنند", "می‌کنن"),
        ("بروند", "برن"),
        ("رفتند", "رفتن"),
        ("آمدند", "اومدن"),
        ("خوب است", "خوبه"),
        ("خسته است", "خسته\u200cست"),
        ("اینجا است", "اینجاست"),
        ("آن کتاب را", "اون کتاب رو"),
        ("خانه", "خونه"),
    ],
)
def test_spoken_forms(formal: str, spoken: str) -> None:
    assert to_informal(formal) == spoken


@pytest.mark.parametrize(
    "word",
    ["میلیارد", "بلند", "نمونه", "تهدید", "تردید", "شدید", "استفاده", "دانشمند", "نوید", "میز"],
)
def test_lookalikes_are_untouched(word: str) -> None:
    assert to_informal(word) == word


def test_grammar_is_not_rewritten() -> None:
    # Only pronunciation changes; «کتاب جدید من» is not turned into «کتاب جدیدم».
    assert to_informal("کتاب جدید من روی میز است.") == "کتاب جدید من روی میزه."


def test_informal_text_passes_through() -> None:
    text = "می‌خوام برم خونه، خیلی خسته‌ام."
    assert to_informal(text) == text


def test_copula_can_wait_for_the_phonemes() -> None:
    # Speech keeps «است» for the G2P (no Ezafe on آسمان), then shortens it.
    assert to_informal("آسمان صاف است.", copula=False) == "آسمان صاف است."
    assert contract_copula("?AsemAn sAf ?ast.") == "?AsemAn sAfe."
