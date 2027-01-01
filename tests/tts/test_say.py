from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

import parsi_speech as ps
from parsi_speech.cli import app
from parsi_speech.tts.pipeline import VOICES, Synthesizer
from parsi_speech.tts.voices import VOICE_NAMES
from tests.conftest import require_model

pytestmark = pytest.mark.model


@pytest.fixture(scope="module")
def synth() -> Synthesizer:
    require_model("persian-g2p-tiny")
    require_model("persian-tts")
    return Synthesizer()


def test_voice_lists_agree() -> None:
    assert set(VOICE_NAMES) == set(VOICES)
    assert ps.voices()[0] == "persian-tts"


def test_phonemes_for_a_sentence(synth: Synthesizer) -> None:
    assert synth.phonemes("کتاب خوب") == "kˈetɑbe  xˈuːb"


def test_say_returns_clean_audio(synth: Synthesizer, tmp_path: Path) -> None:
    audio = synth.say("سلام. امروز ۱۲ آذر است؟")
    assert audio.sample_rate == 22050
    assert 1.5 < audio.duration < 10
    assert audio.samples.dtype == np.float32
    assert np.max(np.abs(audio.samples)) <= 1.0
    assert audio.samples[0] == 0.0
    assert audio.samples[-1] == 0.0
    assert audio.save(tmp_path / "a.wav").stat().st_size > 44


def test_long_text_is_one_clip(synth: Synthesizer) -> None:
    text = "این یک جمله است. " * 30 + "\n\n" + "پاراگراف دوم."
    audio = synth.say(text)
    assert audio.duration > 30


def test_speed_and_speaker(synth: Synthesizer) -> None:
    normal = synth.say("کتاب خوب").duration
    assert synth.say("کتاب خوب", speed=1.5).duration < normal
    assert synth.say("کتاب خوب", speaker="psd_M04").duration > 0
    with pytest.raises(ValueError, match="unknown speaker"):
        synth.say("کتاب", speaker="nobody")


def test_unknown_voice(synth: Synthesizer) -> None:
    with pytest.raises(ValueError, match="unknown voice"):
        synth.say("سلام", voice="nobody")


def test_cli_say(synth: Synthesizer, tmp_path: Path) -> None:
    out = tmp_path / "o.wav"
    result = CliRunner().invoke(app, ["say", "سلام دنیا", "-o", str(out)])
    assert result.exit_code == 0, result.output
    assert out.stat().st_size > 1000


def test_cli_voices() -> None:
    result = CliRunner().invoke(app, ["voices"])
    assert result.exit_code == 0
    assert "persian-tts (default)" in result.output
    assert "Ali Fathi" in result.output


def test_informal_style(synth: Synthesizer) -> None:
    assert synth.say("ساعت ۱۴ است.", style="informal").duration > 0
    with pytest.raises(ValueError, match="style"):
        synth.say("سلام", style="casual")
