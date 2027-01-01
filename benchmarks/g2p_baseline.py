"""Score the Homo-GE2PE baseline on SentenceBench with the same metrics as g2p_bench.py.

Needs PyTorch and transformers (not dependencies of parsi-speech):
    pip install torch transformers
    python benchmarks/g2p_baseline.py [--json benchmarks/results/g2p_baseline.json]

The model emits GE2PE's internal notation; it is mapped to Repr. 1 as its model
card describes, with the «1» Ezafe flag written as ``-e`` / ``-ye``.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from g2p_bench import load_sentencebench, score

REPO = "mehdi-hf/Homo-GE2PE-Persian-HF"
REVISION = "333a361068c01cf649877574d8b8b809a7834251"
_TO_REF = str.maketrans({"/": "a", "a": "A", "@": "?", "$": "S", "c": "C"})


def to_repr1(word: str) -> str:
    word = word.translate(_TO_REF)
    if word.endswith("ye1"):
        return word[:-3] + "-ye"
    if word.endswith("e1"):
        return word[:-2] + "-e"
    return word.replace("1", "")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()

    import torch
    from transformers import AutoTokenizer, T5ForConditionalGeneration

    tok = AutoTokenizer.from_pretrained(REPO, revision=REVISION)
    model = T5ForConditionalGeneration.from_pretrained(REPO, revision=REVISION).eval()

    def predict(sentence: str) -> str:
        enc = tok([sentence], add_special_tokens=False, return_tensors="pt")
        with torch.no_grad():
            out = model.generate(
                enc["input_ids"], num_beams=5, min_length=1, max_length=512, early_stopping=True
            )
        return " ".join(to_repr1(w) for w in tok.decode(out[0], skip_special_tokens=True).split())

    result = {
        f"Homo-GE2PE ({REPO} @ {REVISION[:7]}, beams=5)": score(load_sentencebench(), predict)
    }
    text = json.dumps(result, ensure_ascii=False, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
