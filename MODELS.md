# Models

Every model parsi-speech can download, checked against its Hugging Face page.
A model joins the default install only if its license allows commercial use
(MIT, Apache-2.0, BSD, CC-BY, CC0) **and** it runs on CPU without PyTorch.
Everything else is an optional extra or rejected, with the reason.

- **Checked:** 2026-12-06, from each model card and the Hugging Face API.
- **Revision:** the commit hash the registry will pin. Re-check the license
  whenever a revision is bumped.
- **Run locally:** persian-g2p-tiny (M2), the four TTS voices and Shenava
  ASR (M3). Other rows are from the model cards.

Status: **default** (core install) · **extra** (`pip install parsi-speech[name]`) ·
**later** (worth adding after v1) · **rejected**.

## Text-to-speech

| Model | License | Input | Size | Runtime | Status |
|---|---|---|---|---|---|
| [alifthi/persian-TTS](https://huggingface.co/alifthi/persian-TTS) `6187d76` | CC-BY-4.0 (attribution required) | espeak-ng `fa` IPA phonemes | 76 MB ONNX | onnxruntime, 22.05 kHz, 7 speakers | **default** |
| [rhasspy/piper-voices](https://huggingface.co/rhasspy/piper-voices) `fa_IR-amir-medium` `b911075` | MIT weights, CC0 dataset | espeak-ng IPA phonemes (Piper table) | 63 MB | onnxruntime, 22.05 kHz | **default** (second voice) |
| Piper `fa_IR-ganji`, `fa_IR-ganji_adabi` | MIT weights, CC0 dataset | espeak-ng IPA phonemes | 64 MB each | onnxruntime | **default** (extra voices) |
| Piper `fa_IR-reza_ibrahim` | CC0 dataset, but fine-tuned from *lessac* | espeak-ng IPA phonemes | 64 MB | onnxruntime | **rejected**: the lessac base voice has a research-only (Blizzard 2013) license |
| Piper `fa_IR-gyro` | dataset license "see URL", not stated | espeak-ng IPA phonemes | 63 MB | onnxruntime | **rejected** until the dataset license is confirmed |
| Piper `fa_IR-magnoliasis` | none: the model card says no rights were granted | espeak-ng IPA phonemes | 63 MB | onnxruntime | **rejected** |
| [mehdi-hf/pocket-tts-farsi-v2](https://huggingface.co/mehdi-hf/pocket-tts-farsi-v2) `134cad1` | CC-BY-NC-4.0 | **romanized phonemes only** (Persian script gives silence) | 440 MB | PyTorch, and an unreleased `pocket-tts` fork from GitHub (the PyPI package rejects its config) | **extra** `[pocket]`, non-commercial; not built in M3, see below |
| [nimaaaAI/MOSS-TTS-Nano-Persian](https://huggingface.co/nimaaaAI/MOSS-TTS-Nano-Persian) `dcfd7f2` | Apache-2.0 | Persian script, voice cloning | 576 MB | PyTorch, `trust_remote_code` | **later**: utterances capped at about 5 s |
| [ArminRahimi/Audio8-TTS-Persian](https://huggingface.co/ArminRahimi/Audio8-TTS-Persian) `ef86d94` | Apache-2.0 | Persian script (digits must be spelled out) | 2.6 GB | PyTorch, `trust_remote_code`, GPU preferred | **extra** `[audio8]`, cloning |
| [MohammadJRanjbar/ParsVoice-XTTS](https://huggingface.co/MohammadJRanjbar/ParsVoice-XTTS) `e52f823` | card says MIT, but the base XTTS-v2 weights are CPML (non-commercial); gated | Persian script, cloning | 5.7 GB | PyTorch, Coqui TTS | **extra** `[xtts]`, treated as non-commercial |
| [mehdi-hf/chatterbox-farsi](https://huggingface.co/mehdi-hf/chatterbox-farsi) `532f660` | custom non-commercial license; gated | Persian script, cloning | 2.2 GB | PyTorch, GPU preferred | **extra** `[chatterbox]`, non-commercial |
| [C1Tech/OmniVoice_Persian_TTS](https://huggingface.co/C1Tech/OmniVoice_Persian_TTS) `a8e8cd4` | Apache-2.0; gated (manual approval) | Persian script | 3.3 GB | PyTorch | **later**: gated download breaks `pip install` then run |

**What this means for M2/M3.** Both default voices were trained on espeak-ng
IPA. espeak-ng is GPL-3.0 and so is the current Piper runtime
(`OHF-Voice/piper1-gpl`), so parsi-speech runs the ONNX files directly with
onnxruntime and produces the IPA itself: our G2P output, mapped to the
voice's `phoneme_id_map`. espeak-ng is used only in the test suite, as a
reference to check the mapping, and is never imported by the package.

**How the mapping was built (M3).** `src/parsi_speech/tts/espeak_style.py`
rewrites Repr. 1 in espeak-ng's symbols (`A→ɑ`, `C→tʃ`, `q→q1` …) and copies
its conventions, measured over 2,911 SentenceBench words: stress on the
next-to-last vowel of the stem, no stress on function words, a long final
`eː`, no word-initial glottal stop. «و» is read `o` (espeak-ng says `vˈa`,
which sounds wrong, e.g. in numbers). Each choice was checked by
the ASR error rate of the synthesized speech; dropping stress costs about 4
CER points, final-syllable stress about 3. `tools/espeak_compare.py`
compares word by word with espeak-ng (61% identical words; most differences
are where our G2P reads a word differently from espeak-ng, e.g. Ezafe).

**Voice cloning (planned extra, not in M3).** Every Persian cloning model
needs PyTorch and none is commercially licensed and small: pocket-tts-farsi-v2
needs an unreleased fork, ParsVoice-XTTS and chatterbox-farsi are gated and
non-commercial, Audio8 is 2.6 GB. Which one to wrap is left to the owner.

## Speech recognition

| Model | License | Size | Runtime | Reported accuracy (from the card) | Status |
|---|---|---|---|---|---|
| [Reza2kn/shenava-fa-fastconformer-115m-onnx-fp16](https://huggingface.co/Reza2kn/shenava-fa-fastconformer-115m-onnx-fp16) `47e57bd` | Apache-2.0 | 232 MB (single-file export) | onnxruntime, CTC, 20 s windows | 7.9% WER on its own "Golden6669" set | **default**: the only strong ASR model that fits the 300 MB core budget without PyTorch |
| [Nimruz/Nava](https://huggingface.co/Nimruz/Nava) `77bb7ce` (+ [Nava-ct2](https://huggingface.co/Nimruz/Nava-ct2) `f13b860`, [Nava-ggml](https://huggingface.co/Nimruz/Nava-ggml) `b4cc11c`) | MIT | 1.6 GB (ct2), 574 MB (ggml q5_0) | faster-whisper or whisper.cpp; 16 kHz; must cut audio into ≤30 s pieces (trained without timestamps) | FLEURS 8.7%, CV22 13.2%, C1Tech 11.7% WER | **extra** `[whisper]`: most accurate on conversational speech |
| [BuzzASR/persian](https://huggingface.co/BuzzASR/persian) `3903cb8` | MIT | 3.1 GB | transformers, GPU recommended | FLEURS 15.7%, CV25 12.7% WER | **later**: larger and not better than Nava |
| [mehdi-hf/nemotron-asr-streaming-farsi](https://huggingface.co/mehdi-hf/nemotron-asr-streaming-farsi) `b70aff5` | OpenMDW-1.1 (permissive) | 2.5 GB | NeMo or transformers ≥ 5.18 | FLEURS 8.8%, CV22 19.1% WER | **later**: live streaming is out of v1 scope |
| [Reza2kn/Shenava-Koochik-v1.0](https://huggingface.co/Reza2kn/Shenava-Koochik-v1.0) `45b4912` | Apache-2.0 | 460 MB | NeMo only | not stated on card | **rejected**: needs NeMo; the ONNX 115M model above covers the same niche |

**Change from the original plan:** the plan made Nava the default ASR. At
574 MB (smallest file) it would break the "core install under ~300 MB" rule, so
it becomes the `[whisper]` extra and Shenava-115M ONNX is the default. Our own
benchmark (M4) decides whether to keep that split.

**ASR benchmark (M4).** Both sides normalized with `ps.normalize`,
punctuation dropped (`benchmarks/asr_bench.py`), Shenava 115M:

| Test set | Model | Clips (minutes) | Word error | Character error | Word error without normalizing | Speed (× real time) |
|---|---|---|---|---|---|---|
| [FLEURS](https://huggingface.co/datasets/google/fleurs) fa_ir test, read Wikipedia sentences | Shenava 115M (default) | 300 (78) | **12.0%** | 4.6% | 13.6% | 34× |
| [FLEURS](https://huggingface.co/datasets/google/fleurs) fa_ir test, read Wikipedia sentences | Nava (`[whisper]` extra) | 300 (78) | **8.6%** | 2.4% | 13.3% | 2.2× |
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) fa test, crowd-sourced, informal spellings | Shenava 115M (default) | 500 (42) | **14.2%** | 3.1% | 26.5% | 15× |
| [Common Voice 22](https://huggingface.co/datasets/fsicoli/common_voice_22_0) fa test, crowd-sourced, informal spellings | Nava (`[whisper]` extra) | 500 (42) | **13.7%** | 2.9% | 26.4% | 0.8× |

Common Voice left Hugging Face in October 2025 for the Mozilla Data
Collective (account required); the benchmark reads the CC0 v22.0 copy at
fsicoli/common_voice_22_0, pinned to `ae911de`. Shenava's card does not say
what it was trained on, so overlap with these test sets cannot be ruled out.
A 1-hour file: 1.5 min on a laptop CPU, peak memory 1.1 GB (model load and
onnxruntime's working memory; only the audio itself, 230 MB per hour, grows
with length). Long audio is cut at the quietest moment into
≤19 s pieces with nothing dropped; an energy voice-activity detector we tried
first cut off quiet word endings and cost 4.6 WER points. Nava (`[whisper]`
extra, faster-whisper, int8 on CPU) is in the table above; on CPU every
piece costs a full 30 s Whisper encoder pass (about 6 s here) however short,
so it gets 28 s pieces.

## G2P (grapheme-to-phoneme)

| Model | License | Size | Output | Status |
|---|---|---|---|---|
| [mehdi-hf/persian-g2p-tiny](https://huggingface.co/mehdi-hf/persian-g2p-tiny) `3f6994c` | MIT | 33 MB (8.3M params, ByT5, fp32 safetensors, sha256 `ae2161d5…`) | Romanized "Repr. 1" with explicit Ezafe: `ketAb-e jadid-e man` | **default**: run in numpy (M2, see below) |
| [mehdi-hf/persian-g2p-0.6b](https://huggingface.co/mehdi-hf/persian-g2p-0.6b) `5111863` | Apache-2.0 | 1.2 GB (Qwen3-0.6B) | same notation, better Ezafe F1 (88.9 vs 87.1) | **extra** `[g2p-large]` |
| [mehdi-hf/Homo-GE2PE-Persian-HF](https://huggingface.co/mehdi-hf/Homo-GE2PE-Persian-HF) `333a361` | MIT | 33 MB | internal notation (needs remapping, `1` marks Ezafe) | **rejected** as a backend: persian-g2p-tiny is its improved, leak-free successor. Used as the **baseline** in `benchmarks/g2p_baseline.py` |
| [MahtaFetrat/Homo-GE2PE-Persian](https://huggingface.co/MahtaFetrat/Homo-GE2PE-Persian) | MIT, but bundles Parsivar | zip archives | same as above | **rejected**: superseded; bundled code |
| [Neurai/Persian_G2P](https://huggingface.co/Neurai/Persian_G2P) `2bd9669` | **no license stated** | 2.5 GB | unspecified | **rejected**: no license means no permission |

**Change from the original plan (M2): numpy instead of ONNX.** The plan was to
export the G2P model to ONNX. The model is so small (2 encoder + 2 decoder
layers) that a numpy implementation (`src/parsi_speech/g2p/byt5.py`) runs a
sentence in about 0.08 s greedy / 0.2 s with 4 beams on a laptop CPU. It loads
the upstream `.safetensors` file directly, so there is no converted file to
host and no onnxruntime needed for G2P. Its output is identical to
`transformers` on the first 40 SentenceBench sentences, greedy and beam search
(`tools/check_g2p_parity.py`).

**G2P benchmark (SentenceBench, 400 sentences, our metric for both models):**

| Model | PER ↓ | PER incl. glottal ↓ | WER ↓ | Ezafe F1 ↑ | Homograph acc. ↑ | s / sentence (CPU) |
|---|---|---|---|---|---|---|
| Homo-GE2PE baseline (beams=5, transformers) | 3.23% | 3.44% | 16.81% | 81.13% | **69.34%** | 0.20 |
| persian-g2p-tiny, numpy, beams=4 | **3.21%** | **3.35%** | **15.62%** | **81.44%** | 68.40% | 0.22 |
| persian-g2p-tiny, numpy, greedy (default) | 3.27% | 3.40% | 15.69% | 81.15% | 67.92% | 0.08 |

PER and PER-with-glottal match the model card (3.23% / 3.35%). Our Ezafe F1 is
lower than the card's 87.1% for both models because SentenceBench often writes
Ezafe without a hyphen (`ruye`, `sobhAneye`), which a strict per-word metric
counts against a correct `ru-ye`; the comparison between models is like for
like. Reproduce with `python benchmarks/g2p_bench.py` and
`python benchmarks/g2p_baseline.py` (the latter needs torch + transformers).

## Data and lexicons

| Resource | License | Use | Status |
|---|---|---|---|
| [MahtaFetrat/HomoRich-G2P-Persian](https://huggingface.co/datasets/MahtaFetrat/HomoRich-G2P-Persian) `21b189a` | CC0-1.0 | Training data of persian-g2p-tiny, so not used as a separate lexicon (it would add nothing the model has not seen); users add their own words through `G2P(lexicon=...)` | **use** (via the model) |
| [MahtaFetrat/KaamelDict](https://huggingface.co/datasets/MahtaFetrat/KaamelDict) | GPL | Pronunciation lexicon | **rejected** for shipping (GPL); may be used offline for evaluation only |
| [MahtaFetrat/SentenceBench](https://huggingface.co/datasets/MahtaFetrat/SentenceBench) `7662d42` | GPL | G2P benchmark (400 sentences: homographs, ManaTTS, Common Voice) | **evaluation only**: downloaded by `benchmarks/g2p_bench.py` at run time, never committed or shipped |
| [Hazm](https://pypi.org/project/hazm/) 0.12.1 | MIT | Normalizer used as the baseline in the front-end benchmark | **use** (benchmark only, not a dependency) |
| [Parsivar](https://pypi.org/project/parsivar/) 0.2.3.1 | not stated on PyPI | Second normalizer baseline | **later**: confirm license before running it in CI |
| [google/fleurs](https://huggingface.co/datasets/google/fleurs) `fa_ir` | CC-BY-4.0 | ASR benchmark (M4) | **use** |
| [fsicoli/common_voice_22_0](https://huggingface.co/datasets/fsicoli/common_voice_22_0) `fa` | CC0-1.0 | ASR benchmark (M4) | **use** |
| [C1Tech/Persian-ASR-Benchmark](https://huggingface.co/datasets/C1Tech/Persian-ASR-Benchmark) | **no license stated** | Conversational ASR benchmark | **ask the authors** before publishing numbers from it |
| [PartAI/PSRB](https://huggingface.co/datasets/PartAI/PSRB) (1-hour sample) | research and educational use only | Noisy, mixed ASR benchmark | **evaluation only**: run it, never redistribute it |

**TTS benchmark (M3).** 100 sentences from the front-end fixtures,
synthesized and transcribed with Shenava 115M; character error rate, spaces
and punctuation ignored (`benchmarks/tts_bench.py`):

| Voice | espeak-ng on raw text (what Piper does) | espeak-ng on our normalized text | parsi-speech (no espeak-ng) |
|---|---|---|---|
| `persian-tts` | 45.1% | 13.0% | **12.8%** |
| `amir` | 50.7% | 22.2% | **22.0%** |

The voices were trained on espeak-ng, so espeak-ng on normalized text is the
natural ceiling for our GPL-free phonemes; after the first listening review
(glottal onset for the Piper voices, «و» as `o`, Ezafe repairs) we are level
with it. Runs vary by about 1 point (VITS samples noise). Synthesis is 30-40x faster than real
time on a laptop CPU.

## Attribution required by default models

- **persian-g2p-tiny** (MIT): by mehdi-hf, fine-tuned from Homo-GE2PE
  (Elnaz Rahmati, Mahta Fetrat Qharabagh et al., "Fast, Not Fancy",
  arXiv:2505.12973) on HomoRich (CC0).

- **alifthi/persian-TTS** (CC-BY-4.0): "Persian VITS TTS — created by Ali Fathi
  (https://github.com/alifthi)", plus LibriTTS-R (Zen et al., Koizumi et al.)
  and FLEURS (Conneau et al.). Printed by `parsi models list` and shown in the
  demo's credits.
