"""Load the hand-checked front-end fixtures from ``fixtures/*.tsv``."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

FIXTURES = Path(__file__).parent / "fixtures"
COLUMNS = ["input", "expected_normalized", "expected_phonemes", "category", "review"]


@dataclass(frozen=True)
class Row:
    file: str
    line: int
    input: str
    expected_normalized: str
    expected_phonemes: str
    category: str
    review: str

    @property
    def id(self) -> str:
        return f"{self.file}:{self.line}"


def _unescape(field: str) -> str:
    return field.replace("\\t", "\t")


def load_rows() -> list[Row]:
    rows: list[Row] = []
    for path in sorted(FIXTURES.glob("*.tsv")):
        with path.open(encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE)
            header = next(reader)
            assert header == COLUMNS, f"{path.name}: bad header {header}"
            for line_no, fields in enumerate(reader, start=2):
                if not fields or not "".join(fields).strip():
                    continue
                assert len(fields) == len(COLUMNS), f"{path.name}:{line_no}: {fields}"
                rows.append(Row(path.name, line_no, *(_unescape(f) for f in fields)))
    return rows
