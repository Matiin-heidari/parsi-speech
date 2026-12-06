"""Model metadata, cache location and license policy.

Every backend registers a :class:`ModelInfo` here with a pinned revision. The
verified details for each candidate model live in ``MODELS.md``.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

#: Licenses allowed in the default install (commercial use permitted).
COMMERCIAL_LICENSES = frozenset(
    {"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0", "cc0-1.0"}
)

Kind = Literal["tts", "asr", "g2p"]


@dataclass(frozen=True)
class ModelInfo:
    """What parsi-speech needs to know about one model before loading it."""

    name: str
    kind: Kind
    repo: str
    revision: str
    license: str
    input_type: Literal["script", "phonemes", "audio"]
    sample_rate: int
    size_mb: int
    extra: str | None = None
    attribution: str | None = None

    @property
    def commercial_ok(self) -> bool:
        """True when the license allows commercial use."""
        return self.license.lower() in COMMERCIAL_LICENSES


#: name -> model. Filled in by the milestones that add backends.
REGISTRY: dict[str, ModelInfo] = {}


def register(info: ModelInfo) -> ModelInfo:
    """Add a model to the registry. Non-commercial models must declare an extra."""
    if not info.commercial_ok and info.extra is None:
        raise ValueError(
            f"{info.name}: license {info.license!r} is not commercial-friendly, "
            "so the model must sit behind an optional extra"
        )
    if info.name in REGISTRY:
        raise ValueError(f"{info.name} is already registered")
    REGISTRY[info.name] = info
    return info


def cache_dir() -> Path:
    """Where models are downloaded: ``$PARSI_SPEECH_HOME`` or ``~/.cache/parsi-speech``."""
    env = os.environ.get("PARSI_SPEECH_HOME")
    return Path(env).expanduser() if env else Path.home() / ".cache" / "parsi-speech"
