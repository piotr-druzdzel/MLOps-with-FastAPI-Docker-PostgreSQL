"""The queue: a question is asked once, a search is done by one worker, nothing gets lost."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from sqlalchemy import func, select, text
from sqlalchemy.exc import IntegrityError

from invented import papers
from papershelf.db import searches
from papershelf.db.engine import Database
from papershelf.db.searches import LeaseLost, Question, QueueFull
from papershelf.db.tables import Search, SearchPaper

ROBOTS = Question("cat:cs.RO", max_results=50)


async def ask(
    database: Database, question: Question, *, hours: float = 24, queue: int = 100
) -> tuple[Search, bool]:
    async with database.session.begin() as session:
        return await searches.ask(
            session, question, fresh_for=timedelta(hours=hours), queue_limit=queue
        )


async def claim(database: Database) -> Search | None:
    async with database.session.begin() as session:
        return await searches.claim(session)


async def finish(database: Database, search: Search, count: int = 3) -> None:
    async with database.session.begin() as session:
        await searches.succeed(session, search, papers(count), total=count)


async def test_twenty_people_ask_the_same_at_once(database: Database) -> None:
    answers = await asyncio.gather(*(ask(database, ROBOTS) for _ in range(20)))
    assert len({search.id for search, _ in answers}) == 1
    assert sum(new for _, new in answers) == 1


async def test_a_question_is_not_repeated_while_the_answer_is_fresh(database: Database) -> None:
    first, _ = await ask(database, ROBOTS)
    running = await claim(database)
    assert running is not None
    assert (await ask(database, ROBOTS))[0].id == first.id  # while it runs
    await finish(database, running)
    assert (await ask(database, ROBOTS))[0].id == first.id  # and when it is done

    again, new = await ask(database, ROBOTS, hours=0)
    assert new
    assert again.id != first.id


async def test_only_the_layout_of_a_query_is_ignored(database: Database) -> None:
    first, _ = await ask(database, Question("cat:cs.RO AND ti:arm"))
    for query, same in (("cat:cs.RO  AND\tti:arm ", True), ("cat:cs.RO AND ti:arms", False)):
        assert ((await ask(database, Question(query)))[0].id == first.id) is same
    for other in (
        Question("cat:cs.RO AND ti:arm", max_results=5),
        Question("cat:cs.RO AND ti:arm", sort_by="relevance"),
        Question("cat:cs.RO AND ti:arm", sort_order="ascending"),
    ):
        assert (await ask(database, other))[0].id != first.id


async def test_a_failed_search_can_be_asked_again(database: Database) -> None:
    first, _ = await ask(database, ROBOTS)
    running = await claim(database)
    assert running is not None
    async with database.session.begin() as session:
        await searches.fail(session, running, code="arxiv-unavailable", detail="timeout")
    again, new = await ask(database, ROBOTS)
    assert new
    assert again.id != first.id


async def test_the_index_stops_a_duplicate_even_without_the_application(database: Database) -> None:
    await ask(database, ROBOTS)
    with pytest.raises(IntegrityError, match="uq_searches_in_flight"):
        async with database.session.begin() as session:
            session.add(
                Search(
                    query="cat:cs.RO",
                    max_results=50,
                    sort_by="submittedDate",
                    sort_order="descending",
                    request_key=ROBOTS.key,
                )
            )


async def test_the_queue_has_an_end(database: Database) -> None:
    for number in range(3):
        await ask(database, Question(f"ti:{number}"), queue=3)
    with pytest.raises(QueueFull):
        await ask(database, Question("ti:one more"), queue=3)
    assert not (await ask(database, Question("ti:1"), queue=3))[1]  # a known one is no burden


async def test_every_worker_gets_another_search(database: Database) -> None:
    asked = [(await ask(database, Question(f"ti:{number}")))[0].id for number in range(5)]
    taken = await asyncio.gather(*(claim(database) for _ in range(5)))
    assert sorted(str(s.id) for s in taken if s) == sorted(str(i) for i in asked)
    assert await claim(database) is None


async def test_first_come_first_served(database: Database) -> None:
    asked = [(await ask(database, Question(f"ti:{number}")))[0].id for number in range(3)]
    assert [s.id for _ in range(3) if (s := await claim(database))] == asked


async def _expire_leases(database: Database) -> None:
    async with database.session.begin() as session:
        await session.execute(
            text("UPDATE searches SET lease_expires_at = now() WHERE status = 'running'")
        )


async def test_the_search_of_a_dead_worker_is_done_by_another(database: Database) -> None:
    await ask(database, ROBOTS)
    dead = await claim(database)
    assert dead is not None
    assert await claim(database) is None  # not before the lease has run out
    await _expire_leases(database)

    heir = await claim(database)
    assert heir is not None
    assert (heir.id, heir.attempts) == (dead.id, 2)

    # The first worker was not dead but slow. Its answer comes too late and changes nothing.
    with pytest.raises(LeaseLost):
        await finish(database, dead)
    async with database.session.begin() as session:
        with pytest.raises(LeaseLost):
            await searches.keep(session, dead)
    async with database.session() as session:
        assert await session.scalar(select(func.count()).select_from(SearchPaper)) == 0

    await finish(database, heir)
    async with database.session() as session:
        assert (await session.get_one(Search, heir.id)).status == "succeeded"


async def test_a_search_that_kills_workers_is_given_up(database: Database) -> None:
    await ask(database, ROBOTS)
    for _ in range(searches.MAX_STARTS):
        assert await claim(database) is not None
        await _expire_leases(database)
    assert await claim(database) is None
    async with database.session() as session:
        search = (await session.scalars(select(Search))).one()
        assert (search.status, search.error_code) == ("failed", "worker-lost")


async def test_a_paper_that_two_searches_find_is_stored_once(database: Database) -> None:
    for query in ("ti:one", "ti:two"):
        await ask(database, Question(query))
        search = await claim(database)
        assert search is not None
        await finish(database, search, count=4)
    async with database.session() as session:
        done = (await session.scalars(select(Search).order_by(Search.created_at))).all()
        assert [(s.papers_found, s.papers_new) for s in done] == [(4, 4), (4, 0)]
        assert await session.scalar(select(func.count()).select_from(SearchPaper)) == 8
        order = [
            row.position
            for row in await session.execute(searches.papers_of_search(done[1].id, limit=10))
        ]
        assert order == [1, 2, 3, 4]


async def test_a_paper_on_two_pages_keeps_its_first_place(database: Database) -> None:
    """arXiv's list can move between two requests of one search."""
    await ask(database, ROBOTS)
    search = await claim(database)
    assert search is not None
    a, b, c = papers(3)
    async with database.session.begin() as session:
        await searches.succeed(session, search, [a, b, a, c], total=3)
    async with database.session() as session:
        found = await session.execute(searches.papers_of_search(search.id, limit=10))
        assert [p.arxiv_id for _, p in found] == [a.arxiv_id, b.arxiv_id, c.arxiv_id]
