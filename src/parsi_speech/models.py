"""The built-in model list. Every entry is checked against its Hugging Face
page and recorded in ``MODELS.md`` (license, input format, inference).
"""

from __future__ import annotations

from parsi_speech.registry import ModelInfo, register

G2P_TINY = register(
    ModelInfo(
        name="persian-g2p-tiny",
        kind="g2p",
        repo="mehdi-hf/persian-g2p-tiny",
        revision="3f6994c82e52628fe948102a7009d281fc9aa99d",
        license="mit",
        input_type="script",
        sample_rate=0,
        size_mb=33,
        attribution=(
            "persian-g2p-tiny by mehdi-hf (MIT), fine-tuned from Homo-GE2PE "
            "(Rahmati, Fetrat Qharabagh et al.) on HomoRich (CC0)"
        ),
        files=(
            (
                "model.safetensors",
                "ae2161d5062610ad9d12071cb6fc98c54c92703c31944fce04e0a3cea0a8158f",
            ),
        ),
    )
)
