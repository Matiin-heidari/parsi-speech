"""G2P benchmark: Phoneme Error Rate, Ezafe F1 and homograph accuracy on SentenceBench.

SentenceBench (400 sentences, MahtaFetrat/SentenceBench) is GPL-licensed, so it
is downloaded at run time to the cache folder and never shipped or committed.

Metrics, following the persian-g2p-tiny model card:

- PER: character edit distance between predicted and reference phonemes, with
  spaces, hyphens and the glottal stop «?» removed, over the reference length.
- PER (glottal): the same with «?» kept.
- WER: word edit distance (Ezafe and prefixes joined to their word).
- Ezafe precision/recall/F1: per word, after aligning predicted and reference words.
- Homograph accuracy: the reference reading of the sentence's homograph appears
  among the predicted words (homograph part only).

Usage:
    python benchmarks/g2p_bench.py [--beams 1 4] [--limit N] [--json benchmarks/results/g2p.json]
"""

from __future__ import annotations

import argparse
import csv
import difflib
import io
import json
import platform
import sys
import time
import urllib.request
from collections.abc import Callable, Sequence
from pathlib import Path

import parsi_speech
from parsi_speech.g2p import G2P
from parsi_speech.g2p.notation import split_ezafe
from parsi_speech.registry import cache_dir

SENTENCEBENCH = (
    "https://huggingface.co/datasets/MahtaFetrat/SentenceBench/resolve/"
    "7662d421ac3ba5b63952c74df70332dfc98095a6/SentenceBench.csv"
)
_STRIP = str.maketrans("", "", '،؛؟.!:,;"«»()')


def load_sentencebench() -> list[dict[str, str]]:
    path = cache_dir() / "benchmarks" / "SentenceBench.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(SENTENCEBENCH, timeout=60) as resp:
            path.write_bytes(resp.read())
    return list(csv.DictReader(io.StringIO(path.read_text(encoding="utf-8"))))


def edit_distance(a: Sequence[str], b: Sequence[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def _phones(text: str, *, glottal: bool) -> str:
    out = text.replace(" ", "").replace("-", "")
    return out if glottal else out.replace("?", "")


def _ezafe_counts(ref: list[str], hyp: list[str]) -> tuple[int, int, int]:
    """(true positives, false positives, false negatives) for Ezafe on aligned words."""
    ref_stems = [split_ezafe(w)[0].replace("-", "") for w in ref]
    hyp_stems = [split_ezafe(w)[0].replace("-", "") for w in hyp]
    tp = fp = fn = 0
    matcher = difflib.SequenceMatcher(a=ref_stems, b=hyp_stems, autojunk=False)
    for op, i1, i2, j1, j2 in matcher.get_opcodes():
        r = [bool(split_ezafe(w)[1]) for w in ref[i1:i2]]
        h = [bool(split_ezafe(w)[1]) for w in hyp[j1:j2]]
        if op in ("equal", "replace") and len(r) == len(h):
            for x, y in zip(r, h, strict=True):
                tp += x and y
                fp += y and not x
                fn += x and not y
        else:
            fn += sum(r)
            fp += sum(h)
    return tp, fp, fn


def score(rows: list[dict[str, str]], predict: Callable[[str], str]) -> dict[str, float]:
    err = err_g = ref_len = ref_len_g = werr = words = 0
    tp = fp = fn = 0
    homo_ok = homo_total = 0
    start = time.perf_counter()
    for row in rows:
        hyp_text = " ".join(predict(row["grapheme"]).translate(_STRIP).split())
        ref_text = row["phoneme"].translate(_STRIP)
        ref_w, hyp_w = ref_text.split(), hyp_text.split()
        err += edit_distance(_phones(ref_text, glottal=False), _phones(hyp_text, glottal=False))
        ref_len += len(_phones(ref_text, glottal=False))
        err_g += edit_distance(_phones(ref_text, glottal=True), _phones(hyp_text, glottal=True))
        ref_len_g += len(_phones(ref_text, glottal=True))
        werr += edit_distance(
            [w.replace("-", "") for w in ref_w], [w.replace("-", "") for w in hyp_w]
        )
        words += len(ref_w)
        a, b, c = _ezafe_counts(ref_w, hyp_w)
        tp, fp, fn = tp + a, fp + b, fn + c
        if row["dataset"] == "homograph" and row["pronunciation"]:
            homo_total += 1
            stems = {split_ezafe(w)[0].replace("-", "") for w in hyp_w}
            homo_ok += row["pronunciation"].replace("-", "") in stems
    seconds = time.perf_counter() - start
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "sentences": len(rows),
        "per": round(100 * err / ref_len, 2),
        "per_glottal": round(100 * err_g / ref_len_g, 2),
        "wer": round(100 * werr / words, 2),
        "ezafe_precision": round(100 * precision, 2),
        "ezafe_recall": round(100 * recall, 2),
        "ezafe_f1": round(100 * f1, 2),
        "homograph_accuracy": round(100 * homo_ok / homo_total, 2) if homo_total else 0.0,
        "homograph_sentences": homo_total,
        "seconds_per_sentence": round(seconds / len(rows), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--beams", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--limit", type=int, default=0, help="Only the first N sentences.")
    parser.add_argument("--json", type=Path, help="Write results to this file.")
    args = parser.parse_args(argv)

    rows = load_sentencebench()
    if args.limit:
        rows = rows[: args.limit]
    results: dict[str, object] = {}
    for beams in args.beams:
        g2p = G2P(beams=beams)
        results[f"persian-g2p-tiny (numpy, beams={beams})"] = score(
            rows, lambda s, g=g2p: g(s, normalize=False)
        )
    out = {
        "benchmark": "SentenceBench (MahtaFetrat/SentenceBench @ 7662d42)",
        "results": results,
        "reported_by_model_card": {
            "persian-g2p-tiny": {"per": 3.23, "per_glottal": 3.35, "wer": 15.37, "ezafe_f1": 87.10},
            "Homo-GE2PE (baseline)": {
                "per": 3.21,
                "per_glottal": 3.39,
                "wer": 16.04,
                "ezafe_f1": 86.76,
            },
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
