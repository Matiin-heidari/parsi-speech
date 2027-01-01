# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- M5, `parsi serve` (`pip install parsi-speech[serve]`): an HTTP server with the
  OpenAI audio API, `/v1/audio/speech` (mp3, opus, flac, wav, pcm) and
  `/v1/audio/transcriptions` (json, text, srt, vtt, verbose_json). Listens on
  this computer only by default; optional API key and upload limit.
- `parsi models list` and `parsi models pull` to see and pre-download models.
- `parsi_speech.audio.encode()`: audio as wav, pcm, mp3, flac or opus bytes.
- Dockerfile for the server, a Gradio demo (`demo/`), and a docs site (`docs/`).
- A file ffmpeg cannot read now gives a clear error instead of a traceback.
- M4, speech recognition: `ps.transcribe()` and `parsi listen`. Shenava
  FastConformer 115M (Apache-2.0) in onnxruntime, any length (cut at the
  quietest moments into 19 s pieces, nothing dropped), word times, and a
  `Transcript` with `.text`, `.segments`, `.words`, `.to_srt()`,
  `.to_vtt()`, `.to_json()` and `.save()`. Half-spaces are repaired in the
  output.
- WAV reading for 8/16/24/32-bit PCM and 32/64-bit float; other formats via
  ffmpeg or the new `[audio]` extra (soundfile).
- Second speech recognition model: Nava (Whisper fine-tune, MIT) through
  faster-whisper, `pip install parsi-speech[whisper]`, then
  `ps.transcribe(..., model="nava")` or `parsi listen -m nava`. Word times from
  cross-attention; FLEURS 8.6% WER, Common Voice 13.7%.
- ASR benchmark (`benchmarks/asr_bench.py`, streamed): FLEURS 12.0% WER,
  Common Voice 22 14.2% WER, both also scored without normalization.
- A 1-hour file transcribes in 1.5 minutes in 1.1 GB; WAV reading and cutting
  no longer make full-size copies of the audio.
- M3, text-to-speech: `ps.say()`, `ps.voices()` and `parsi say` / `parsi voices`.
  Four CPU voices run with onnxruntime: persian-tts (alifthi, CC-BY-4.0,
  7 speakers, the default), and Piper amir, ganji and ganji-adabi (MIT).
  They were trained on espeak-ng phonemes; parsi-speech produces the same
  symbols from its own G2P (`tts/espeak_style.py`), so espeak-ng (GPL) is
  never needed. Text of any length is split into sentences, synthesized,
  trimmed and joined with natural pauses and fades into one clip.
- `ps.audio.Audio` (`.save()`, `.samples`, `.sample_rate`, `.duration`),
  WAV writing and resampling with no extra dependency.
- Shenava FastConformer ASR (Apache-2.0) in onnxruntime, used by the TTS
  benchmark (`benchmarks/tts_bench.py`): ASR character error rate on 100
  fixture sentences, with espeak-ng as the baseline front-end.
- `tools/espeak_compare.py`: our espeak-style phonemes against espeak-ng.
- G2P fixes from the first listening review: a built-in list of known model
  mistakes (`frontend/data/g2p_corrections.tsv`: صفر، رفتم، می‌خوام …), the
  Ezafe hyphen restored where the model leaves it out (`sA?ate` → `sA?at-e`,
  `kuCehAye` → `kuCehA-ye`), «و» read `o`, and a pause after a time word
  before a date («امروز، هجده آذر»).
- Informal style: `ps.say(text, style="informal")`, `parsi say --informal`,
  `ps.normalize(text, style="informal")`. Everyday pronunciation (چارده،
  پنجا، می‌خوام، می‌دونم، خوبه، اون، خونه) without rewriting the grammar.
  Formal (newsreader / audiobook) stays the default.
- Numbers no longer take a stray Ezafe (`SiS-e gigAbAyt`), except before a
  month name (`hejdah-e ?Azar`).
- Listening review round 1: vowel-initial words start with a glottal stop for
  the Piper voices (clearer, and words no longer run together), a short break
  between words, Ezafe after fractions («دو دهمِ درصد»), and corrections for
  سرانجام and گوگل. Our phonemes now match espeak-ng's intelligibility.
- Finglish: two-letter vowels (khoob, sheer) and personal endings (khoobam → خوبم).
- M2, G2P with Ezafe: `ps.phonemize()`, `ps.G2P` and `parsi phonemize`.
  The default model, persian-g2p-tiny (MIT, 33 MB), is downloaded on first use
  (pinned revision, sha256-checked) and runs in numpy: no PyTorch, no
  onnxruntime, no espeak-ng. Output formats: Repr. 1 (`ketAb-e xub`), flat,
  IPA. Per-word user lexicon. Clauses are converted one by one and pause
  punctuation is kept for TTS.
- G2P benchmark on SentenceBench (`benchmarks/g2p_bench.py`) and a baseline
  script for Homo-GE2PE (`benchmarks/g2p_baseline.py`).
- Model download helper with `PARSI_SPEECH_OFFLINE` and `HF_ENDPOINT`.

### Changed
- Phone numbers are read in spoken groups, «۲٫۵» as «دو و نیم», and dollar and
  euro amounts with cents (owner's fixture review).
- numpy and onnxruntime are now core dependencies (imported only when a model
  is used).

- M1, front-end v0.1: `ps.normalize()`, `ps.split_sentences()`, `ps.Normalizer`
  and `parsi normalize`. Stages: character normalization, half-space repair,
  verbalization of numbers / dates / times / money / units / abbreviations,
  English and Finglish handling, punctuation, sentence splitting.
- 260 hand-written fixture sentences in 12 categories.
- Front-end benchmark against Hazm (`benchmarks/frontend_bench.py`).
- M0, skeleton: package layout, TTS/ASR backend protocols, model registry with
  license policy, CI on Linux / macOS / Windows, release workflow, `MODELS.md`
  with every candidate model's license checked.
