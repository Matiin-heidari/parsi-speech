from __future__ import annotations

import pytest

from parsi_speech.frontend.split import split_sentences


def test_splits_on_persian_and_latin_marks() -> None:
    text = "اول. دوم؟ سوم! چهارم؛ پنجم\nششم"
    assert split_sentences(text) == ["اول.", "دوم؟", "سوم!", "چهارم؛", "پنجم", "ششم"]


def test_decimals_are_not_split() -> None:
    assert split_sentences("عدد 2. 5 است") == ["عدد 2. 5 است"]


def test_long_sentences_split_at_clauses() -> None:
    clause = "این یک جمله طولانی است"
    text = "، ".join([clause] * 12) + "."
    chunks = split_sentences(text, max_chars=60)
    assert all(len(c) <= 60 for c in chunks)
    assert " ".join(chunks).replace("، ", "، ") == text
    assert all(c.endswith(("،", ".")) for c in chunks)


def test_long_sentences_without_clauses_split_at_spaces() -> None:
    text = " ".join(["کلمه"] * 100)
    chunks = split_sentences(text, max_chars=50)
    assert all(len(c) <= 50 for c in chunks)
    assert " ".join(chunks) == text


def test_a_single_huge_word_is_cut() -> None:
    chunks = split_sentences("ا" * 120, max_chars=50)
    assert [len(c) for c in chunks] == [50, 50, 20]


def test_empty_and_bad_limits() -> None:
    assert split_sentences("  \n ") == []
    with pytest.raises(ValueError, match="max_chars"):
        split_sentences("سلام", max_chars=5)
