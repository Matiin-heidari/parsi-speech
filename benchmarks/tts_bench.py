"""TTS benchmark: intelligibility (ASR character error rate) and speed.

Each sentence in ``benchmarks/tts_sentences.tsv`` is synthesized, transcribed
with the default ASR model (Shenava 115M), and compared with the reference
reading. Three front-ends feed the same voices:

- ``parsi-speech``: our normalizer + G2P with Ezafe + espeak-style phonemes;
- ``espeak-ng (raw)``: espeak-ng on the raw text, what Piper does by default;
- ``espeak-ng + normalize``: espeak-ng on text normalized by parsi-speech.

The espeak-ng rows need ``pip install espeakng-loader phonemizer-fork``
(espeak-ng is GPL and only used here, as the baseline). Without it, only the
parsi-speech row is produced.

CER ignores spaces, half-spaces and punctuation, and both sides are
normalized first, so only what was *said* counts.

Usage:
    python benchmarks/tts_bench.py [--voices persian-tts amir] [--limit N]
                                   [--json benchmarks/results/tts.json] [--make-sentences]
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import re
import sys
import time
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "benchmarks"))
sys.path.insert(0, str(ROOT / "tests"))

from g2p_bench import edit_distance

import parsi_speech
from parsi_speech.asr.shenava import Shenava
from parsi_speech.audio import trim_silence
from parsi_speech.tts.pipeline import Synthesizer

SENTENCES = ROOT / "benchmarks" / "tts_sentences.tsv"
_DROP = re.compile(r"[\s‌.,،؛;:!?؟«»\"()\-]")


def make_sentences(n: int = 100) -> None:
    """Pick ``n`` multi-word fixture rows, spread evenly over the categories."""
    from frontend.conftest import load_rows

    by_cat: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for row in load_rows():
        if len(row.expected_normalized.split()) >= 2 and not row.review.startswith("needs"):
            by_cat[row.category].append((row.input, row.expected_normalized))
    picked: list[tuple[str, str, str]] = []
    while len(picked) < n and any(by_cat.values()):
        for cat in sorted(by_cat):
            if by_cat[cat] and len(picked) < n:
                text, ref = by_cat[cat].pop(0)
                picked.append((cat, text, ref))
    with SENTENCES.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n")
        w.writerow(["category", "text", "reference"])
        w.writerows(picked)


def load_sentences() -> list[dict[str, str]]:
    with SENTENCES.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def cer(reference: str, hypothesis: str) -> tuple[int, int]:
    ref = _DROP.sub("", parsi_speech.normalize(reference))
    hyp = _DROP.sub("", parsi_speech.normalize(hypothesis))
    return edit_distance(ref, hyp), len(ref)


def _espeak() -> Callable[[str], str] | None:
    try:
        import espeakng_loader
        from phonemizer.backend import EspeakBackend
        from phonemizer.backend.espeak.wrapper import EspeakWrapper
    except ImportError:
        print("espeak-ng not installed: skipping the baselines", file=sys.stderr)
        return None
    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    backend = EspeakBackend("fa", preserve_punctuation=True, with_stress=True)
    return lambda text: backend.phonemize([text])[0].strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--voices", nargs="+", default=["persian-tts", "amir"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--json", type=Path)
    parser.add_argument("--make-sentences", action="store_true")
    args = parser.parse_args(argv)
    if args.make_sentences or not SENTENCES.exists():
        make_sentences()
    rows = load_sentences()[: args.limit or None]

    synth = Synthesizer()
    asr = Shenava()
    espeak = _espeak()
    frontends: dict[str, Callable[[str], str]] = {
        "parsi-speech": lambda t: synth.phonemes(parsi_speech.normalize(t))
    }
    if espeak is not None:
        frontends["espeak-ng (raw)"] = espeak
        frontends["espeak-ng + normalize"] = lambda t: espeak(parsi_speech.normalize(t))

    results: dict[str, dict[str, object]] = {}
    for voice_name in args.voices:
        voice = synth.voice(voice_name)
        glottal = getattr(voice, "glottal_onset", True)
        frontends["parsi-speech"] = lambda t, g=glottal: synth.phonemes(
            parsi_speech.normalize(t), glottal=g
        )
        for fe_name, frontend in frontends.items():
            errors = total = 0
            audio_s = synth_s = 0.0
            per_cat: dict[str, list[int]] = defaultdict(lambda: [0, 0])
            for row in rows:
                phonemes = frontend(row["text"])
                start = time.perf_counter()
                samples = voice.synthesize_phonemes(phonemes)
                synth_s += time.perf_counter() - start
                samples = trim_silence(samples, voice.sample_rate)
                audio_s += len(samples) / voice.sample_rate
                heard = asr.transcribe_text(samples, voice.sample_rate) if len(samples) else ""
                e, n = cer(row["reference"], heard)
                errors, total = errors + e, total + n
                per_cat[row["category"]][0] += e
                per_cat[row["category"]][1] += n
            results[f"{voice_name} / {fe_name}"] = {
                "cer": round(100 * errors / total, 2),
                "cer_by_category": {
                    c: round(100 * e / n, 1) for c, (e, n) in sorted(per_cat.items())
                },
                "real_time_factor": round(synth_s / audio_s, 4) if audio_s else None,
            }
            print(voice_name, fe_name, results[f"{voice_name} / {fe_name}"]["cer"], file=sys.stderr)

    out = {
        "benchmark": f"{len(rows)} sentences from benchmarks/tts_sentences.tsv, ASR: Shenava 115M",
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
