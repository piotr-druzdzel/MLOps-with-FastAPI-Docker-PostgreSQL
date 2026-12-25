"""Storing papers: once each, always the newest version, also with several writers."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from sqlalchemy.exc import IntegrityError

from invented import paper, papers
from papershelf.categories import CATEGORIES
from papershelf.db.engine import Database
from papershelf.db.papers import (
    Stored,
    add_to_sample,
    count_papers,
    newest_papers,
    sampled_papers,
    store_papers,
)
from papershelf.db.tables import Paper


async def test_storing_twice_changes_nothing(database: Database) -> None:
    some = papers(50)
    async with database.session.begin() as session:
        assert await store_papers(session, some) == Stored(new=50)
    async with database.session.begin() as session:
        assert await store_papers(session, some) == Stored()
        assert await count_papers(session) == 50


async def test_the_newest_version_wins(database: Database) -> None:
    async with database.session.begin() as session:
        await store_papers(session, [paper(1, version=2, title="Second")])
        assert await store_papers(session, [paper(1, version=1, title="First")]) == Stored()
        kept = await session.get_one(Paper, "2401.00001")
        assert (kept.version, kept.title) == (2, "Second")

    async with database.session.begin() as session:
        changed = paper(1, version=3, title="Third", category="cs.CR")
        assert await store_papers(session, [changed]) == Stored(updated=1)
    async with database.session() as session:
        kept = await session.get_one(Paper, "2401.00001")
        assert (kept.version, kept.title, kept.categories) == (3, "Third", ["cs.CR"])


async def test_the_same_paper_twice_in_one_batch(database: Database) -> None:
    """PostgreSQL refuses to update a row twice in one statement, so this is sorted out before."""
    async with database.session.begin() as session:
        both = [paper(1, version=2), paper(1, version=1), paper(2)]
        assert await store_papers(session, both) == Stored(new=2)
        assert (await session.get_one(Paper, "2401.00001")).version == 2


async def test_writers_with_the_same_papers_do_not_block_each_other(database: Database) -> None:
    """Rows locked in different orders are the usual way into a deadlock."""
    some = papers(300)

    async def write(number: int) -> Stored:
        mine = some if number % 2 else some[::-1]
        newer = [paper(i, version=number + 1) for i in range(300)]
        async with database.session.begin() as session:
            await store_papers(session, mine)
            return await store_papers(session, newer if number % 2 else newer[::-1])

    await asyncio.gather(*(write(number) for number in range(5)))
    async with database.session() as session:
        assert await count_papers(session) == 300
        assert (await session.get_one(Paper, "2401.00007")).version == 5


@pytest.mark.parametrize(
    "broken",
    [
        {"version": 0},
        {"title": ""},
        {"abstract": ""},
        {"category": "cs.RO", "categories": ("cs.CR",)},
    ],
)
async def test_the_database_refuses_nonsense(database: Database, broken: dict[str, object]) -> None:
    with pytest.raises(IntegrityError):
        async with database.session.begin() as session:
            await store_papers(session, [paper(1, **broken)])  # type: ignore[arg-type]


async def test_pages_neither_skip_nor_repeat_while_papers_arrive(database: Database) -> None:
    """New papers are inserted between two pages, at the top of the list."""
    some = papers(30)
    async with database.session.begin() as session:
        await store_papers(session, some)

    seen: list[str] = []
    after = None
    for round_ in range(3):
        async with database.session.begin() as session:
            page = (await session.scalars(newest_papers(after=after, limit=10))).all()
            await store_papers(
                session, papers(5, first=100 * (round_ + 1), start=some[-1].published_at)
            )
        seen += [p.arxiv_id for p in page]
        after = (page[-1].published_at, page[-1].arxiv_id)
    assert seen == [p.arxiv_id for p in reversed(some)]


async def test_papers_of_the_same_second_are_all_shown(database: Database) -> None:
    """The time alone is no unique position, the pair of time and id is."""
    moment = paper(0).published_at
    async with database.session.begin() as session:
        await store_papers(session, [paper(i, published=moment) for i in range(7)])
        first = (await session.scalars(newest_papers(limit=4))).all()
        rest = (
            await session.scalars(newest_papers(after=(moment, first[-1].arxiv_id), limit=4))
        ).all()
    assert len({p.arxiv_id for p in [*first, *rest]}) == 7


async def test_the_sample_is_a_part_of_the_papers(database: Database) -> None:
    async with database.session.begin() as session:
        await store_papers(session, papers(10))
        await add_to_sample(session, ["2401.00007", "2401.00003"])
        await add_to_sample(session, ["2401.00003", "2401.00005"])
        await store_papers(session, [paper(3, version=2)])  # a new version stays in the sample
    async with database.session() as session:
        sample = await sampled_papers(session, list(CATEGORIES))
    assert [p.arxiv_id for p in sample] == ["2401.00003", "2401.00005", "2401.00007"]
    assert sample[0].version == 2


async def test_filters(database: Database) -> None:
    async with database.session.begin() as session:
        await store_papers(session, [paper(1), paper(2, category="cs.CR"), paper(3)])
        robots = (await session.scalars(newest_papers(category="cs.RO", limit=9))).all()
        assert [p.arxiv_id for p in robots] == ["2401.00003", "2401.00001"]
        moment = paper(2).published_at
        window = newest_papers(
            published_from=moment, published_until=moment + timedelta(hours=1), limit=9
        )
        assert [p.arxiv_id for p in await session.scalars(window)] == ["2401.00002"]
