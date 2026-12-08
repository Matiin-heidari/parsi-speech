"""End-to-end G2P with the real model (downloaded once, 33 MB)."""

from __future__ import annotations

import pytest
from typer.testing import CliRunner

import parsi_speech as ps
from parsi_speech.cli import app
from parsi_speech.g2p import G2P

pytestmark = [pytest.mark.model, pytest.mark.usefixtures("g2p_model_available")]


@pytest.mark.parametrize(
    ("text", "phonemes"),
    [
        ("کتاب خوب", "ketAb-e xub"),
        ("کتابِ جدیدِ من روی میز است", "ketAb-e jadid-e man ru-ye miz ?ast"),
        ("من قدر تو را می‌دانم", "man qadr-e to rA midAnam"),
    ],
)
def test_phonemize_marks_ezafe(text: str, phonemes: str) -> None:
    assert ps.phonemize(text) == phonemes


def test_formats_and_punctuation() -> None:
    assert ps.phonemize("کتاب خوب.", format="flat") == "ketAbe xub."
    assert ps.phonemize("کتاب خوب", format="ipa") == "ketɒːbe xuːb"
    out = ps.phonemize("سلام، خوبی؟")
    assert "،" in out
    assert out.endswith("؟")


def test_normalizes_numbers_first() -> None:
    assert ps.phonemize("۲ کتاب").startswith("do ketAb")


def test_beam_search_agrees_on_easy_input() -> None:
    assert G2P(beams=4)("کتاب خوب") == "ketAb-e xub"


def test_lexicon_overrides_word_and_keeps_ezafe() -> None:
    g2p = G2P(lexicon={"کتاب": "kitAb"})
    assert g2p("کتاب خوب") == "kitAb-e xub"


def test_cli_phonemize() -> None:
    result = CliRunner().invoke(app, ["phonemize", "--format", "flat", "کتاب خوب"])
    assert result.exit_code == 0, result.output
    assert result.output == "ketAbe xub\n"
    bad = CliRunner().invoke(app, ["phonemize", "--format", "x", "کتاب"])
    assert bad.exit_code != 0
