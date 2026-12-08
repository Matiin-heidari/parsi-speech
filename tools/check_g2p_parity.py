"""Check that the numpy ByT5 gives the same output as transformers.

Needs PyTorch and transformers (dev-only, never a dependency):
    pip install torch transformers
    python tools/check_g2p_parity.py [--limit 40]

Runs the first N SentenceBench sentences through both implementations, greedy
and with 4 beams, and exits non-zero on any difference.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "benchmarks"))

from g2p_bench import load_sentencebench

from parsi_speech import download, registry
from parsi_speech.g2p.byt5 import ByT5, ByT5Config, decode_bytes, encode_bytes
from parsi_speech.g2p.safetensors import load_safetensors


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=40)
    args = parser.parse_args()

    import torch
    from transformers import T5ForConditionalGeneration

    info = registry.get("persian-g2p-tiny")
    ref = T5ForConditionalGeneration.from_pretrained(info.repo, revision=info.revision).eval()
    ours = ByT5(load_safetensors(download.fetch(info) / "model.safetensors"), ByT5Config())

    diffs = 0
    rows = load_sentencebench()[: args.limit]
    for row in rows:
        ids = encode_bytes(row["grapheme"])
        for beams in (1, 4):
            with torch.no_grad():
                out = ref.generate(torch.tensor([ids]), num_beams=beams, max_new_tokens=384)
            want = decode_bytes(out[0].tolist()).strip()
            got = decode_bytes(ours.generate(ids, beams=beams)).strip()
            if got != want:
                diffs += 1
                print(f"beams={beams}: {row['grapheme']}")
                print(f"  transformers: {want}\n  numpy:        {got}")
    print(f"{2 * len(rows) - diffs}/{2 * len(rows)} identical")
    return 1 if diffs else 0


if __name__ == "__main__":
    sys.exit(main())
