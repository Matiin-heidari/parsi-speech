"""The core package must stay light and free of GPL code."""

from __future__ import annotations

import subprocess
import sys

FORBIDDEN = (
    "espeak",
    "espeakng",
    "phonemizer",
    "piper",
    "torch",
    "numpy",
    "onnxruntime",
    "transformers",
    "faster_whisper",
    "ctranslate2",
    "fastapi",
    "uvicorn",
    "soundfile",
)


def test_core_import_pulls_in_no_heavy_or_gpl_modules() -> None:
    code = (
        "import sys, parsi_speech, parsi_speech.cli, parsi_speech.registry, "
        "parsi_speech.tts, parsi_speech.asr, parsi_speech.g2p, parsi_speech.download;"
        "parsi_speech.normalize('سلام ۱۲');"
        f"bad = [m for m in sys.modules if m.split('.')[0] in {FORBIDDEN!r}];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""
