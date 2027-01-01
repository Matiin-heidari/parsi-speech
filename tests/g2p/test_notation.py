from __future__ import annotations

import pytest

from parsi_speech.g2p.notation import REPR1_TO_IPA, flatten, has_ezafe, split_ezafe, to_ipa


@pytest.mark.parametrize(
    ("word", "stem", "ezafe"),
    [
        ("ketAb-e", "ketAb", "e"),
        ("xAne-ye", "xAne", "ye"),
        ("ru-ye", "ru", "ye"),
        ("mi-dAnam", "mi-dAnam", ""),
        ("dast-o", "dast-o", ""),
        ("xAne", "xAne", ""),
    ],
)
def test_split_ezafe(word: str, stem: str, ezafe: str) -> None:
    assert split_ezafe(word) == (stem, ezafe)
    assert has_ezafe(word) == bool(ezafe)


def test_flatten_and_ipa() -> None:
    assert flatten("ketAb-e jadid-e man") == "ketAbe jadide man"
    assert to_ipa("Sir-e ?ast، CerA؟") == "ʃiːɾe ʔæst, tʃeɾɒː?"
    assert set(REPR1_TO_IPA) >= set("aAeoiuSCZxq?")
