"""ASR benchmark: word and character error rate on FLEURS Persian (test split).

FLEURS (google/fleurs, CC-BY-4.0) is read speech of Wikipedia sentences by
several speakers. The test archive is 657 MB, so this script streams it and
stops after ``--limit`` utterances; nothing is stored.

Both sides are normalized with ``ps.normalize`` (numbers written as words,
Arabic letters unified, half-spaces repaired), then punctuation is dropped and
half-spaces become spaces, so only the recognized words count.

Usage:
    python benchmarks/asr_bench.py [--limit 300] [--json benchmarks/results/asr.json]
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

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))

from g2p_bench import edit_distance

import parsi_speech
from parsi_speech.asr.pipeline import default_recognizer
from parsi_speech.audio import load_wav

FLEURS = "https://huggingface.co/datasets/google/fleurs/resolve/{rev}/data/fa_ir/{path}"
FLEURS_REVISION = "70bb2e84b976b7e960aa89f1c648e09c59f894dd"
_PUNCT = re.compile(r"[.,،؛;:!?؟«»\"'()\[\]\-–—…]")


def clean(text: str) -> list[str]:
    """Normalized words, for scoring."""
    text = parsi_speech.normalize(text).replace("‌", " ")
    return _PUNCT.sub(" ", text).split()


def transcripts() -> dict[str, str]:
    url = FLEURS.format(rev=FLEURS_REVISION, path="test.tsv")
    with urllib.request.urlopen(url) as response:
        text = response.read().decode("utf-8")
    rows = csv.reader(io.StringIO(text), delimiter="\t", quoting=csv.QUOTE_NONE)
    return {row[1]: row[2] for row in rows if len(row) > 2}


def utterances(limit: int):  # type: ignore[no-untyped-def]
    """Yield (file name, WAV bytes) from the streamed test archive."""
    url = FLEURS.format(rev=FLEURS_REVISION, path="audio/test.tar.gz")
    with (
        urllib.request.urlopen(url) as response,
        tarfile.open(fileobj=response, mode="r|gz") as archive,
    ):
        count = 0
        for member in archive:
            if not member.isfile() or not member.name.endswith(".wav"):
                continue
            data = archive.extractfile(member)
            if data is None:
                continue
            yield Path(member.name).name, data.read()
            count += 1
            if count >= limit:
                return


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=300)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--show", type=int, default=5, help="Print the N worst utterances.")
    args = parser.parse_args(argv)

    refs = transcripts()
    recognizer = default_recognizer()
    word_err = word_total = char_err = char_total = 0
    audio_s = asr_s = 0.0
    worst: list[tuple[float, str, str]] = []
    n = 0
    for name, wav in utterances(args.limit):
        if name not in refs:
            continue
        audio = load_wav(io.BytesIO(wav))
        start = time.perf_counter()
        hyp = recognizer.transcribe(audio).text
        asr_s += time.perf_counter() - start
        audio_s += audio.duration
        ref_words, hyp_words = clean(refs[name]), clean(hyp)
        we = edit_distance(ref_words, hyp_words)
        ce = edit_distance("".join(ref_words), "".join(hyp_words))
        word_err, word_total = word_err + we, word_total + len(ref_words)
        char_err, char_total = char_err + ce, char_total + len("".join(ref_words))
        worst.append((we / max(len(ref_words), 1), " ".join(ref_words), " ".join(hyp_words)))
        n += 1
        if n % 50 == 0:
            print(f"{n}: WER {100 * word_err / word_total:.2f}", file=sys.stderr)

    for rate, ref, hyp in sorted(worst, reverse=True)[: args.show]:
        print(f"WER {100 * rate:.0f}%\n  ref: {ref}\n  hyp: {hyp}", file=sys.stderr)
    out = {
        "benchmark": f"FLEURS fa_ir test, first {n} utterances (rev {FLEURS_REVISION[:7]})",
        "results": {
            "shenava-fa-115m": {
                "utterances": n,
                "wer": round(100 * word_err / word_total, 2),
                "cer": round(100 * char_err / char_total, 2),
                "real_time_factor": round(asr_s / audio_s, 4),
                "audio_minutes": round(audio_s / 60, 1),
            }
        },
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
