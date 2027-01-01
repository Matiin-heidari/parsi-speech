"""The examples in the documentation must stay true."""

from __future__ import annotations

import doctest
from pathlib import Path

DOCS = Path(__file__).parent.parent / "docs"


def test_frontend_page_examples() -> None:
    result = doctest.testfile(str(DOCS / "frontend.md"), module_relative=False, encoding="utf-8")
    assert result.attempted > 10
    assert result.failed == 0
