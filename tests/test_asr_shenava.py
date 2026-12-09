from __future__ import annotations

import numpy as np
import pytest

from parsi_speech.asr.shenava import N_MELS, Shenava, log_mel, normalize_features
from tests.conftest import require_model


def test_features_shape_and_normalization() -> None:
    filters = np.random.default_rng(0).random((N_MELS, 257)).astype(np.float32)
    x = np.random.default_rng(1).standard_normal(16000).astype(np.float32)
    feats = log_mel(x, filters)
    assert feats.shape == (N_MELS, 101)
    norm = normalize_features(feats)
    assert np.allclose(norm.mean(axis=1), 0, atol=1e-4)


@pytest.mark.model
def test_round_trip_tts_to_asr() -> None:
    require_model("persian-g2p-tiny")
    require_model("persian-tts")
    require_model("shenava-fa-115m")
    import parsi_speech as ps

    audio = ps.say("سلام به دنیای گفتار فارسی خوش آمدید")
    text = Shenava().transcribe_text(audio.samples, audio.sample_rate)
    assert "سلام" in text
    assert "فارسی" in text
