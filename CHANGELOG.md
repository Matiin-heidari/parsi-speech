# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and the project uses
[Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- M1, front-end v0.1: `ps.normalize()`, `ps.split_sentences()`, `ps.Normalizer`
  and `parsi normalize`. Stages: character normalization, half-space repair,
  verbalization of numbers / dates / times / money / units / abbreviations,
  English and Finglish handling, punctuation, sentence splitting.
- 260 hand-written fixture sentences in 12 categories.
- Front-end benchmark against Hazm (`benchmarks/frontend_bench.py`).
- M0, skeleton: package layout, TTS/ASR backend protocols, model registry with
  license policy, CI on Linux / macOS / Windows, release workflow, `MODELS.md`
  with every candidate model's license checked.
