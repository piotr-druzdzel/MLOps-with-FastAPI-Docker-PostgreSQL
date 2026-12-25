"""The sample that the model learns from: whole weeks, each of them once."""

from __future__ import annotations

from dataclasses import replace
from datetime import date, timedelta

import pytest
from sqlalchemy import func, select, update

from papershelf.categories import CATEGORIES
from papershelf.collect import collect, question
from papershelf.config import Settings
from papershelf.db.engine import Database
from papershelf.db.searches import ask
from papershelf.db.tables import Search

MONDAY = date(2026, 12, 14)


@pytest.mark.parametrize("day", range(7))
async def test_only_weeks_that_are_over(database: Database, settings: Settings, day: int) -> None:
    today = MONDAY + timedelta(days=7 + day)
    assert await collect(database, settings, weeks=1, today=today) == {MONDAY: 10}
    async with database.session() as session:
        queued = (await session.scalars(select(Search))).all()
    assert {search.sample_of for search in queued} == set(CATEGORIES)
    for search in queued:
        period = "[202612140000 TO 202612202359]"
        assert search.query == f"cat:{search.sample_of} AND submittedDate:{period}"
        assert (search.sort_by, search.sort_order) == ("submittedDate", "ascending")


async def test_a_week_is_collected_once_and_a_gap_is_filled(
    database: Database, settings: Settings
) -> None:
    async def run(weeks: int) -> list[int]:
        today = MONDAY + timedelta(days=9)
        return list((await collect(database, settings, weeks=weeks, today=today)).values())

    assert await run(1) == [10]
    assert await run(3) == [10, 10, 0]
    async with database.session.begin() as session:  # months ago, and one of them went wrong
        done = Search.sample_of != "cs.RO"
        ago = func.now() - timedelta(days=90)
        counted = {"total_results": 0, "papers_found": 0, "papers_new": 0}
        await session.execute(
            update(Search).where(done).values(status="succeeded", finished_at=ago, **counted)
        )
        await session.execute(
            update(Search)
            .where(~done)
            .values(status="failed", finished_at=ago, error_code="arxiv-unavailable")
        )
    assert await run(3) == [1, 1, 1]


async def test_a_user_with_the_same_question_leaves_no_gap(
    database: Database, settings: Settings
) -> None:
    """What a user finds does not go into the sample, so that search is no replacement."""
    asked = replace(question("cs.RO", MONDAY, MONDAY + timedelta(days=6)), sample_of=None)
    async with database.session.begin() as session:
        await ask(session, asked, fresh_for=timedelta(days=1), queue_limit=100)
    today = MONDAY + timedelta(days=7)
    assert await collect(database, settings, weeks=1, today=today) == {MONDAY: 10}
