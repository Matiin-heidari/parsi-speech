from __future__ import annotations

from parsi_speech.frontend.punctuation import clean_spaces, fix_punctuation


def test_latin_punctuation_between_digits_is_kept() -> None:
    assert fix_punctuation("1,000 و 3;4") == "1,000 و 3;4"


def test_semicolon_next_to_persian() -> None:
    assert fix_punctuation("اول; دوم") == "اول؛ دوم"


def test_newlines_are_kept_but_collapsed() -> None:
    assert clean_spaces("الف  \n\n\n\n  ب") == "الف\n\nب"


def test_zwnj_runs_and_edges() -> None:
    assert clean_spaces("‌کتاب‌‌ها‌") == "کتاب‌ها"
