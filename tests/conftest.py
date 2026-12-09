"""Shared fixtures: model availability."""

from __future__ import annotations

import os

import pytest

from parsi_speech import download, registry


def require_model(name: str) -> None:
    """Skip the test when model ``name`` is neither cached nor downloadable."""
    info = registry.get(name)
    folder = download.model_dir(info)
    cached = all((folder / path).exists() for path, _ in info.files)
    if os.environ.get("PARSI_SPEECH_OFFLINE") and not cached:
        pytest.skip(f"{name} not cached and PARSI_SPEECH_OFFLINE is set")
    try:
        download.fetch(info, quiet=True)
    except OSError as exc:  # no network
        pytest.skip(f"cannot download {name}: {exc}")
