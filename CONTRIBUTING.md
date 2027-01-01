# Contributing to parsi-speech

Thanks for helping. Persian speech gets better one sentence at a time.

## Good first issue: add fixture rows

The front-end's behaviour is pinned by tab-separated files in
[`tests/frontend/fixtures/`](tests/frontend/fixtures), one per category:

```
input	expected_normalized	expected_phonemes	category	review
۲۵٪ تخفیف	بیست و پنج درصد تخفیف		numbers
```

- `input`: text as people really write it.
- `expected_normalized`: what `ps.normalize()` must return.
- `expected_phonemes`: leave empty until G2P lands (v0.2).
- `category`: must match the file name.
- `review`: write `needs_review` if you are not sure the expected text is how
  a native speaker would read it. A reviewer will confirm or fix it.

Use a real half-space (U+200C) where Persian needs one, not a space. A tab
inside a field is written as `\t`.

Then run the tests. If your new row fails, that is a bug report with a
ready-made test: open a pull request anyway and say so.

## Development setup

```bash
git clone https://github.com/OWNER/parsi-speech
cd parsi-speech
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
pre-commit install

pytest tests src --doctest-modules   # tests + doctests
ruff check src tests benchmarks tools demo && ruff format --check src tests benchmarks tools demo && mypy
```

## Rules for code

- Every public function has type hints, a docstring with a Persian example
  (a doctest), and a test.
- The core package must not import PyTorch, NumPy, espeak-ng or anything GPL
  (`tests/test_imports.py` enforces this). Heavy backends go behind extras and
  are imported lazily.
- Word lists live in `src/parsi_speech/frontend/data/`, one entry per line.
  Adding a word there is often the whole fix.

## Adding a model backend

1. Check the model's Hugging Face page: license, input format (Persian script
   or phonemes), inference steps. Add or update its row in [MODELS.md](MODELS.md).
   Never guess a model ID.
2. One file in `src/parsi_speech/tts/` or `src/parsi_speech/asr/` implementing
   the protocol in `base.py`.
3. A `ModelInfo` entry in `registry.py` with the pinned revision hash.
4. A smoke test that synthesizes or transcribes one fixed sentence.

Non-commercial models (CC-BY-NC, CPML, …) are allowed only as optional extras.

## Releasing (maintainers)

Releases go to PyPI through GitHub Actions trusted publishing, so no token is
stored anywhere.

1. One-time setup on https://pypi.org/manage/account/publishing/: add a
   pending publisher with project `parsi-speech`, this repository's owner and
   name, workflow `release.yml`, environment `pypi`. In the GitHub repository
   settings, create an environment called `pypi`.
2. Bump `__version__` in `src/parsi_speech/__init__.py` and update
   `CHANGELOG.md`, merge, then tag: `git tag v0.1.0 && git push origin v0.1.0`.
   The tag also publishes the Docker image to ghcr.io.
3. Docs: run the "Publish docs" workflow (GitHub Pages must be set to "GitHub Actions").
