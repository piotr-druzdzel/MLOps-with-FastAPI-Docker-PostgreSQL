"""Cursors survive the way to the caller and back."""

from __future__ import annotations

from datetime import UTC, datetime
from uuid import UUID, uuid4

import pytest

from papershelf.api.problems import Problem
from papershelf.api.schemas import from_cursor, to_cursor


def test_a_cursor_keeps_every_digit() -> None:
    moment, number = datetime(2026, 12, 1, 23, 59, 59, 123456, tzinfo=UTC), uuid4()
    cursor = to_cursor(moment, number)
    assert cursor.replace("-", "").replace("_", "").isalnum()  # safe in a URL as it is
    assert from_cursor(cursor, tuple[datetime, UUID]) == (moment, number)
    assert from_cursor(to_cursor(moment, "hep-ex/0307015"), tuple[datetime, str]) == (
        moment,
        "hep-ex/0307015",
    )
    assert from_cursor(None, tuple[int]) is None


def test_a_cursor_of_another_list_is_refused() -> None:
    with pytest.raises(Problem, match="does not come from this service"):
        from_cursor(to_cursor(20), tuple[datetime, UUID])
