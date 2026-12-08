# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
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
- numpy is now a core dependency (imported only when a model is used).

- M1, front-end v0.1: `ps.normalize()`, `ps.split_sentences()`, `ps.Normalizer`
  and `parsi normalize`. Stages: character normalization, half-space repair,
  verbalization of numbers / dates / times / money / units / abbreviations,
  English and Finglish handling, punctuation, sentence splitting.
- 260 hand-written fixture sentences in 12 categories.
- Front-end benchmark against Hazm (`benchmarks/frontend_bench.py`).
- M0, skeleton: package layout, TTS/ASR backend protocols, model registry with
  license policy, CI on Linux / macOS / Windows, release workflow, `MODELS.md`
  with every candidate model's license checked.
