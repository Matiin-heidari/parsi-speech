"""Every hand-checked fixture row must normalize to its expected text."""

from __future__ import annotations

import pytest

from parsi_speech import normalize

from .conftest import load_rows

ROWS = load_rows()


def test_enough_fixture_rows() -> None:
    assert len(ROWS) >= 200


def test_fixture_categories_match_file_names() -> None:
    for row in ROWS:
        assert row.file == f"{row.category}.tsv", row.id


@pytest.mark.parametrize("row", ROWS, ids=[r.id for r in ROWS])
def test_normalize_fixture(row) -> None:  # type: ignore[no-untyped-def]
    assert normalize(row.input) == row.expected_normalized


def test_normalize_is_idempotent() -> None:
    for row in ROWS:
        once = normalize(row.input)
        assert normalize(once) == once, row.id
