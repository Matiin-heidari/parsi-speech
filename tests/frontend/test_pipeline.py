from __future__ import annotations

from parsi_speech import Normalizer, normalize


def test_stages_can_be_turned_off() -> None:
    text = "مي شود 25% تخفيف در Google"
    assert normalize(text, verbalize=False) == "می‌شود ۲۵% تخفیف در گوگل"
    assert normalize(text, zwnj=False) == "می شود بیست و پنج درصد تخفیف در گوگل"
    assert normalize(text, english=False) == "می‌شود بیست و پنج درصد تخفیف در Google"
    assert normalize(text, verbalize=False, digits="latin").startswith("می‌شود 25%")


def test_punctuation_off_still_cleans_spaces() -> None:
    assert normalize("سلام  ,  دنیا", punctuation=False) == "سلام , دنیا"


def test_normalizer_is_reusable_and_hashable() -> None:
    n = Normalizer(finglish=False)
    assert n("salam") == "سالام"
    assert hash(n) == hash(Normalizer(finglish=False))


def test_empty_input() -> None:
    assert normalize("") == ""
    assert normalize("   ") == ""
