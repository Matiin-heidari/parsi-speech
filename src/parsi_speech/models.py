"""The built-in model list. Every entry is checked against its Hugging Face
page and recorded in ``MODELS.md`` (license, input format, inference).
"""

from __future__ import annotations

from parsi_speech.registry import ModelInfo, register

#: What `parsi models pull` fetches: enough for phonemize, say and listen.
DEFAULT_MODELS = ("persian-g2p-tiny", "persian-tts", "shenava-fa-115m")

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

ASR_SHENAVA = register(
    ModelInfo(
        name="shenava-fa-115m",
        kind="asr",
        repo="Reza2kn/shenava-fa-fastconformer-115m-onnx-fp16",
        revision="47e57bd80785316bf420a210a07d339adaa785c1",
        license="apache-2.0",
        input_type="audio",
        sample_rate=16000,
        size_mb=232,
        files=(
            (
                "fastconformer_v4_ctc_fixed2005_len_fp16_ingraphnorm_embedded.onnx",
                "14d93edf183f417e473ff75cd569f32061d7624271d1efd20317841f2511780b",
            ),
            (
                "115m_mel_filters.json",
                "c1f46163cb3e4b04c00b7905659afec2cecb3f9118667831f70739d92b317645",
            ),
            (
                "115m_tokens.json",
                "895dc224c2b726fa988bdb9f4bd61a5334d594d9f37174399a2f97e68cad91ff",
            ),
        ),
    )
)

ASR_NAVA = register(
    ModelInfo(
        name="nava",
        kind="asr",
        repo="Nimruz/Nava-ct2",
        revision="f13b8604be2e0776b5015a4b8ccb3b6ea1dfa99c",
        license="mit",
        input_type="audio",
        sample_rate=16000,
        size_mb=1547,
        extra="whisper",
        files=(
            ("model.bin", "ced47a50241dbec7eef02464aa9a3acb525d197d95f2961bc22974f9f2ba93f9"),
            ("config.json", "b0253ea6c0d3bea6b1e19e91a02acfd3b53f4467362efcb5a3e6b16c9b3a9b7e"),
            ("tokenizer.json", "297b13372ac43916285644fb9687add3cc62ee2a1adb60da3dc25cc94c1871fd"),
            ("vocabulary.json", "c69260f2ab26d659b7c398f9a2b2b48ed0df16c3b47d7326782fd9cba71690c1"),
            (
                "preprocessor_config.json",
                "7ccc62c6f2765af1f3b46c00c9b5894426835a05021c8b9c01eecb6dfb542711",
            ),
        ),
    )
)

PIPER_REPO = "rhasspy/piper-voices"
PIPER_REVISION = "b9110752e0ab85cfcf6fc4606b9a08df4c5c1c25"

TTS_PERSIAN = register(
    ModelInfo(
        name="persian-tts",
        kind="tts",
        repo="alifthi/persian-TTS",
        revision="6187d7638c4f22ec8b1ab79a07f7f369ffd94661",
        license="cc-by-4.0",
        input_type="phonemes",
        sample_rate=22050,
        size_mb=76,
        attribution="Persian VITS TTS — created by Ali Fathi (https://github.com/alifthi)",
        files=(
            ("onnx/model.onnx", "1485d0360f92045b8a682cdfefa9d072cec604399f9e4585edaa2dcf5b77130b"),
            (
                "onnx/model.onnx.json",
                "7fd9193e5e1cc80d998535cee64b053e930f5cd28237bbcf9de9c9a7638b07c4",
            ),
        ),
    )
)


def _piper(voice: str, onnx_sha: str, json_sha: str) -> ModelInfo:
    base = f"fa/fa_IR/{voice}/medium/fa_IR-{voice}-medium"
    return register(
        ModelInfo(
            name=voice.replace("_", "-"),
            kind="tts",
            repo=PIPER_REPO,
            revision=PIPER_REVISION,
            license="mit",  # weights MIT, datacula dataset CC0
            input_type="phonemes",
            sample_rate=22050,
            size_mb=63,
            files=((f"{base}.onnx", onnx_sha), (f"{base}.onnx.json", json_sha)),
        )
    )


TTS_AMIR = _piper(
    "amir",
    "e8c2f4c8381bec787bec81cedf6d0b32ddeb5eaeb136cc1c554014614eefe443",
    "fd8f253ea8b1233416d13fecc224ac72aede19e6eaf10a8ec9002dae46969130",
)
TTS_GANJI = _piper(
    "ganji",
    "6a98504bb77dc2fd3a863c977d37e67a6a525fdf661917385d569a3ff78e6cae",
    "9d3e0c0cf00156d8bf38fb7f96bdfbcb21911b37e062a328da0632e3c2cbc465",
)
TTS_GANJI_ADABI = _piper(
    "ganji_adabi",
    "e9073b41ae65759dcf95778e569c8f3780406dac99549436f6ab8e7d2336ed72",
    "aa430ceebaa7c96d9cd6b1e73231a393901cabb23a1b7f53e8d85178a5ae70c9",
)
