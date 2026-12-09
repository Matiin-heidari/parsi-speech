"""Compare our espeak-style phonemes with real espeak-ng output, word by word.

espeak-ng is GPL and is never used by the package. This dev tool needs it as a
reference only:
    pip install espeakng-loader phonemizer-fork
    python tools/espeak_compare.py [--limit 400] [--show 30]

It phonemizes SentenceBench sentences with our G2P + ``tts.espeak_style`` and
with espeak-ng, aligns the words (sentences with equal word counts) and
reports exact-match and character error rates, plus the most common mismatches.
"""

from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from g2p_bench import edit_distance, load_sentencebench

from parsi_speech.g2p import G2P
from parsi_speech.tts.espeak_style import word_to_espeak


def espeak_backend():  # type: ignore[no-untyped-def]
    import espeakng_loader
    from phonemizer.backend import EspeakBackend
    from phonemizer.backend.espeak.wrapper import EspeakWrapper

    EspeakWrapper.set_library(espeakng_loader.get_library_path())
    EspeakWrapper.set_data_path(espeakng_loader.get_data_path())
    return EspeakBackend("fa", preserve_punctuation=False, with_stress=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=400)
    parser.add_argument("--show", type=int, default=30)
    args = parser.parse_args()

    espeak = espeak_backend()
    g2p = G2P()
    strip = str.maketrans("", "", "،؛؟.!:")
    words = exact = errors = chars = 0
    mismatches: collections.Counter[tuple[str, str, str]] = collections.Counter()
    for row in load_sentencebench()[: args.limit]:
        ours = g2p(row["grapheme"], normalize=False).translate(strip).split()
        ref = espeak.phonemize([row["grapheme"]])[0].replace("ˌ", "").split()
        if len(ours) != len(ref):
            continue
        for o, r in zip(ours, ref, strict=True):
            mine = word_to_espeak(o)
            words += 1
            exact += mine == r
            errors += edit_distance(mine, r)
            chars += len(r)
            if mine != r:
                mismatches[(o, mine, r)] += 1
    print(f"words {words}, exact {100 * exact / words:.1f}%, ", end="")
    print(f"char error {100 * errors / chars:.1f}%")
    for (o, mine, r), n in mismatches.most_common(args.show):
        print(f"{n:3d}  {o:14s} ours {mine:16s} espeak {r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
