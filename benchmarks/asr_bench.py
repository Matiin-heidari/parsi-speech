"""ASR benchmark: word and character error rate on Persian test sets.

- ``fleurs``: FLEURS fa_ir test (google/fleurs, CC-BY-4.0), read Wikipedia
  sentences, 657 MB archive.
- ``common-voice``: Common Voice 22.0 fa test (CC0-1.0), crowd-sourced read
  speech, 409 MB archive of MP3s (needs ``pip install parsi-speech[audio]``
  or ffmpeg). Mozilla moved Common Voice off Hugging Face in October 2025 to
  the Mozilla Data Collective, which needs an account; this script reads the
  unmodified v22.0 copy at fsicoli/common_voice_22_0 (the data is CC0, so the
  copy is allowed), pinned to a revision.

The archives are streamed and the script stops after ``--limit`` utterances;
nothing is stored.

Scores are given twice. ``wer``/``cer``: both sides normalized with
``ps.normalize`` (numbers written as words, Arabic letters unified,
half-spaces repaired), so only the recognized words count. ``wer_raw``: only
punctuation dropped and half-spaces made spaces; the gap is what the
normalization removes (digit vs word numbers, ي/ی and the like).

Usage:
    python benchmarks/asr_bench.py [--dataset fleurs common-voice] [--limit 300]
                                   [--json benchmarks/results/asr.json]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import platform
import re
import sys
import tarfile
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from g2p_bench import edit_distance

import parsi_speech
from parsi_speech.asr.pipeline import ASR_MODELS, default_recognizer
from parsi_speech.audio import Audio, load_wav

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/{rev}/data/fa_ir/{path}"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
CV = "https://huggingface.co/datasets/fsicoli/common_voice_22_0/resolve/{rev}/{path}"
CV_REVISION = "ae911de250fe9375d08e2daa2105b671d659d446"
DATASETS = ("fleurs", "common-voice")
_PUNCT = re.compile(r"[.,،؛;:!?؟«»\"'()\[\]\-–—…]")


def clean(text: str) -> list[str]:
    """Normalized words, for scoring."""
    return raw_words(parsi_speech.normalize(text))


def raw_words(text: str) -> list[str]:
    """Words with only punctuation dropped and half-spaces made spaces."""
    return _PUNCT.sub(" ", text.replace("‌", " ")).split()


def _tsv(url: str) -> list[list[str]]:
    with urllib.request.urlopen(url) as response:
        text = response.read().decode("utf-8")
    return list(csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE))


def transcripts(dataset: str) -> dict[str, str]:
    """File name -> reference text."""
    if dataset == "fleurs":
        rows = _tsv(FLEURS.format(rev=FLEURS_REVISION, path="test.tsv"))
        return {row[1]: row[2] for row in rows if len(row) > 2}
    rows = _tsv(CV.format(rev=CV_REVISION, path="transcript/fa/test.tsv"))
    col = {name: i for i, name in enumerate(rows[0])}
    return {row[col["path"]]: row[col["sentence"]] for row in rows[1:] if len(row) == len(col)}


def utterances(dataset: str, limit: int):  # type: ignore[no-untyped-def]
    """Yield (file name, audio bytes) from the streamed test archive."""
    if dataset == "fleurs":
        url = FLEURS.format(rev=FLEURS_REVISION, path="audio/test.tar.gz")
        mode, ext = "r|gz", ".wav"
    else:
        url = CV.format(rev=CV_REVISION, path="audio/fa/test/fa_test_0.tar")
        mode, ext = "r|", ".mp3"
    with (
        urllib.request.urlopen(url) as response,
        tarfile.open(fileobj=response, mode=mode) as archive,
    ):
        count = 0
        for member in archive:
            if not member.isfile() or not member.name.endswith(ext):
                continue
            data = archive.extractfile(member)
            if data is None:
                continue
            yield Path(member.name).name, data.read()
            count += 1
            if count >= limit:
                return


def decode(name: str, data: bytes) -> Audio:
    """WAV with our reader; anything else (MP3) through soundfile."""
    if name.endswith(".wav"):
        return load_wav(io.BytesIO(data))
    import soundfile

    samples, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    return Audio(samples.mean(axis=1), int(rate)).resample(16000)


def run(dataset: str, limit: int, show: int, model: str) -> dict[str, object]:
    refs = transcripts(dataset)
    recognizer = default_recognizer(model)
    word_err = word_total = char_err = char_total = raw_err = raw_total = 0
    audio_s = asr_s = 0.0
    worst: list[tuple[float, str, str]] = []
    n = 0
    # Download first: a slow model would leave the stream idle long enough for
    # the server to drop it.
    clips = list(utterances(dataset, limit))
    for name, data in clips:
        if name not in refs:
            continue
        audio = decode(name, data)
        start = time.perf_counter()
        hyp = recognizer.transcribe(audio).text
        asr_s += time.perf_counter() - start
        audio_s += audio.duration
        ref_words, hyp_words = clean(refs[name]), clean(hyp)
        we = edit_distance(ref_words, hyp_words)
        ce = edit_distance("".join(ref_words), "".join(hyp_words))
        word_err, word_total = word_err + we, word_total + len(ref_words)
        char_err, char_total = char_err + ce, char_total + len("".join(ref_words))
        raw_ref = raw_words(refs[name])
        raw_err += edit_distance(raw_ref, raw_words(hyp))
        raw_total += len(raw_ref)
        worst.append((we / max(len(ref_words), 1), " ".join(ref_words), " ".join(hyp_words)))
        n += 1
        if n % 50 == 0:
            print(f"{model} {dataset} {n}: WER {100 * word_err / word_total:.2f}", file=sys.stderr)

    for rate, ref, hyp in sorted(worst, reverse=True)[:show]:
        print(f"WER {100 * rate:.0f}%\n  ref: {ref}\n  hyp: {hyp}", file=sys.stderr)
    rev = FLEURS_REVISION if dataset == "fleurs" else CV_REVISION
    title = "FLEURS fa_ir test" if dataset == "fleurs" else "Common Voice 22.0 fa test"
    return {
        "set": f"{title}, first {n} utterances (rev {rev[:7]})",
        model: {
            "utterances": n,
            "wer": round(100 * word_err / word_total, 2),
            "cer": round(100 * char_err / char_total, 2),
            "wer_raw": round(100 * raw_err / raw_total, 2),
            "real_time_factor": round(asr_s / audio_s, 4),
            "audio_minutes": round(audio_s / 60, 1),
        },
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dataset", nargs="+", choices=DATASETS, default=list(DATASETS), help="Test sets to run."
    )
    parser.add_argument(
        "--model", nargs="+", choices=ASR_MODELS, default=[ASR_MODELS[0]], help="Models to score."
    )
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--json", type=Path, help="Results file; other test sets in it are kept.")
    parser.add_argument("--show", type=int, default=5, help="Print the N worst utterances.")
    args = parser.parse_args(argv)

    old: dict[str, object] = {}
    if args.json and args.json.exists():
        old = json.loads(args.json.read_text(encoding="utf-8")).get("results", {})
        old = {k: v for k, v in old.items() if k in DATASETS}  # drop the old one-set layout
    results: dict[str, Any] = dict(old)
    for name in args.dataset:
        for model in args.model:
            new = run(name, args.limit, args.show, model)
            entry = dict(results.get(name, {}))
            if entry.get("set") != new["set"]:  # other clips: older scores are not comparable
                entry = {}
            results[name] = {**entry, **new}
    out = {
        "benchmark": "Persian ASR, word/character error rate after ps.normalize on both sides",
        "results": results,
        "environment": {
            "parsi-speech": parsi_speech.__version__,
            "python": platform.python_version(),
            "platform": platform.platform(),
            "processor": platform.processor(),
        },
    }
    text = json.dumps(out, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
