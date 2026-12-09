from __future__ import annotations

import pytest

from parsi_speech.tts.espeak_style import to_espeak, word_to_espeak


@pytest.mark.parametrize(
    ("repr1", "expected"),
    [
        ("ketAb", "kˈetɑb"),  # stress on the next-to-last vowel, as espeak-ng does
        ("ketAb-e", "kˈetɑbe"),  # Ezafe joins the word and is never stressed
        ("xAne", "xˈɑneː"),  # word-final e is long
        ("xAne-ye", "xˈɑneje"),
        ("Cetor", "tʃˈetor"),
        ("jadid", "dʒˈadid"),
        ("qazA", "q1ˈazɑ"),
        ("?ast", "ʔˈast"),  # glottal onset keeps words apart
        ("so?Al", "sˈoʔɑl"),
        ("rA", "rɑ"),  # function word: unstressed
        ("?o", "o"),  # "و" as spoken: devist-o panjAh, not devist va
        ("Zarf", "ʒˈarf"),
    ],
)
def test_words(repr1: str, expected: str) -> None:
    assert word_to_espeak(repr1) == expected


def test_glottal_onset_can_be_turned_off() -> None:
    assert word_to_espeak("?ast", glottal=False) == "ˈast"
    assert word_to_espeak("?in", glottal=False) == "iːn"
    assert to_espeak("?ast", glottal=False) == "ˈast"


def test_sentence_punctuation_is_ascii() -> None:
    assert to_espeak("salAm، xubi؟") == "sˈalɑm,  xˈuːbi?"  # two spaces: a short break
