"""Front-end benchmark: exact-match accuracy per fixture category.

Compares parsi-speech with Hazm's Normalizer (an optional baseline: install it
with `pip install hazm`). Hazm does not verbalize numbers or convert Latin
script, so those categories are reported for completeness but are not a
like-for-like comparison.

Usage:
    python benchmarks/frontend_bench.py [--json benchmarks/results/frontend.json]
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

import parsi_speech
from frontend.conftest import load_rows

# Categories where every system is trying to do the same job.
LIKE_FOR_LIKE = {"chars", "zwnj", "informal", "punctuation"}


def _systems() -> dict[str, Callable[[str], str]]:
    systems: dict[str, Callable[[str], str]] = {"parsi-speech": parsi_speech.normalize}
    try:
        from hazm import Normalizer  # type: ignore[import-not-found]
    except ImportError:
        print("hazm not installed: skipping the baseline (pip install hazm)", file=sys.stderr)
    else:
        systems["hazm"] = Normalizer().normalize
    return systems


def run() -> dict[str, object]:
    rows = load_rows()
    results: dict[str, dict[str, dict[str, int]]] = {}
    for name, fn in _systems().items():
        per_cat: dict[str, dict[str, int]] = defaultdict(lambda: {"correct": 0, "total": 0})
        for row in rows:
            cell = per_cat[row.category]
            cell["total"] += 1
            try:
                ok = fn(row.input).strip() == row.expected_normalized
            except Exception:
                ok = False
            cell["correct"] += int(ok)
        results[name] = dict(per_cat)
    versions = {"parsi-speech": parsi_speech.__version__}
    try:
        import hazm  # type: ignore[import-not-found]

        versions["hazm"] = getattr(hazm, "__version__", "unknown")
    except ImportError:
        pass
    return {
        "rows": len(rows),
        "python": platform.python_version(),
        "versions": versions,
        "like_for_like": sorted(LIKE_FOR_LIKE),
        "results": results,
    }


def to_markdown(report: dict[str, object]) -> str:
    results = report["results"]
    assert isinstance(results, dict)
    names = list(results)
    cats = sorted(next(iter(results.values())))
    lines = [
        "| Category | Rows | " + " | ".join(names) + " |",
        "|---|---|" + "---|" * len(names),
    ]
    for cat in cats:
        total = results[names[0]][cat]["total"]
        cells = [f"{100 * results[n][cat]['correct'] / total:.0f}%" for n in names]
        mark = "" if cat in LIKE_FOR_LIKE else " \\*"
        lines.append(f"| {cat}{mark} | {total} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append("\\* parsi-speech-only features (verbalization, Latin script).")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, help="Also write the results to this JSON file.")
    args = parser.parse_args()
    report = run()
    print(to_markdown(report))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
