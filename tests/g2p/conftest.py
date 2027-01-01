from __future__ import annotations

import os

import pytest

from parsi_speech import download, registry


@pytest.fixture(scope="session")
def g2p_model_available() -> None:
    """Skip when the G2P model is neither cached nor downloadable."""
    info = registry.get("persian-g2p-tiny")
    if (
        os.environ.get("PARSI_SPEECH_OFFLINE")
        and not (download.model_dir(info) / "model.safetensors").exists()
    ):
        pytest.skip("G2P model not cached and PARSI_SPEECH_OFFLINE is set")
    try:
        download.fetch(info, quiet=True)
    except OSError as exc:  # no network
        pytest.skip(f"cannot download the G2P model: {exc}")
