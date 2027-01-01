"""Piper-format VITS voices (ONNX), run with onnxruntime and no espeak-ng.

A voice is an ``.onnx`` file plus its ``.onnx.json`` config (phoneme table,
sample rate, default scales). Input is espeak-ng style IPA, which
:mod:`parsi_speech.tts.espeak_style` produces from our own G2P output.

Phoneme ids follow piper-phonemize: ``^``, then each phoneme followed by the
pad ``_``, then ``$``. The model input is (ids, lengths, scales[, speaker id]).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from parsi_speech.registry import ModelInfo

BOS, EOS, PAD = "^", "$", "_"


@dataclass
class PiperVoice:
    """One Piper/VITS voice model.

    Args:
        info: The registered model (repo, revision, files).
        onnx_file: Path of the ``.onnx`` file inside the repo.
        config_file: Path of the ``.onnx.json`` file inside the repo.
        speaker: Default speaker name for multi-speaker models.
        glottal_onset: Start vowel-initial words with ``ʔ`` (clearer for some voices).
    """

    info: ModelInfo
    onnx_file: str
    config_file: str
    speaker: str | None = None
    glottal_onset: bool = True
    input_type: str = "phonemes"
    supports_cloning: bool = False
    _session: Any = field(default=None, repr=False)
    _config: dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def name(self) -> str:
        """The voice name, as used by ``ps.say(voice=...)``."""
        return self.info.name

    @property
    def sample_rate(self) -> int:
        """Output sample rate in Hz."""
        return self.info.sample_rate

    def load(self, device: str = "cpu") -> None:
        """Download (first use) and open the ONNX model."""
        if self._session is not None:
            return
        import onnxruntime as ort  # type: ignore[import-untyped]

        from parsi_speech import download

        folder = download.fetch(self.info)
        self._config = json.loads((folder / self.config_file).read_text(encoding="utf-8"))
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(
            str(folder / self.onnx_file), options, providers=["CPUExecutionProvider"]
        )

    @property
    def speakers(self) -> list[str]:
        """Speaker names of a multi-speaker voice (empty for single-speaker)."""
        self.load()
        return list(self._config.get("speaker_id_map", {}))

    def phoneme_ids(self, phonemes: str) -> list[int]:
        """Model input ids for an espeak-style IPA string (unknown symbols are skipped).

        Multi-character entries of the table (such as ``q1`` is not; ``aɪ`` is) are
        never produced by our mapping, so symbols are looked up one by one.
        """
        self.load()
        table: dict[str, list[int]] = self._config["phoneme_id_map"]
        ids = [*table[BOS], *table[PAD]]
        for ch in phonemes:
            if ch in table:
                ids += [*table[ch], *table[PAD]]
        ids += table[EOS]
        return ids

    def synthesize_phonemes(
        self,
        phonemes: str,
        *,
        speed: float = 1.0,
        speaker: str | None = None,
        noise_scale: float | None = None,
        noise_w: float | None = None,
    ) -> npt.NDArray[np.float32]:
        """Audio for one sentence of espeak-style IPA, float32 mono at ``sample_rate``."""
        self.load()
        inference = self._config.get("inference", {})
        ids = np.array([self.phoneme_ids(phonemes)], dtype=np.int64)
        scales = np.array(
            [
                inference.get("noise_scale", 0.667) if noise_scale is None else noise_scale,
                inference.get("length_scale", 1.0) / max(speed, 0.1),
                inference.get("noise_w", 0.8) if noise_w is None else noise_w,
            ],
            dtype=np.float32,
        )
        feeds: dict[str, Any] = {
            "input": ids,
            "input_lengths": np.array([ids.shape[1]], dtype=np.int64),
            "scales": scales,
        }
        names = {i.name for i in self._session.get_inputs()}
        if "sid" in names:
            speaker_map: dict[str, int] = self._config.get("speaker_id_map", {})
            name = speaker or self.speaker
            if name is not None and name not in speaker_map:
                known = ", ".join(speaker_map)
                raise ValueError(f"{self.name}: unknown speaker {name!r} (have {known})")
            feeds["sid"] = np.array([speaker_map[name] if name else 0], dtype=np.int64)
        audio = self._session.run(None, feeds)[0]
        return np.asarray(audio, dtype=np.float32).reshape(-1)

    def synthesize(
        self, text: str, voice: str | None, speed: float, reference: Path | None
    ) -> npt.NDArray[np.float32]:
        """The :class:`~parsi_speech.tts.base.TTSBackend` entry point: ``text`` is IPA."""
        if reference is not None:
            raise ValueError(f"{self.name} does not support voice cloning")
        return self.synthesize_phonemes(text, speed=speed, speaker=voice)
