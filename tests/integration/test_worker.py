"""From the queue through (a stand-in for) arXiv into the tables."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from datetime import timedelta
from uuid import UUID

import pytest
from sqlalchemy import func, select, update

from conftest import background, outage
from fake_arxiv import FakeArxiv, invented_papers
from papershelf.categories import CATEGORIES
from papershelf.config import Settings
from papershelf.db import searches
from papershelf.db.engine import Database
from papershelf.db.papers import count_papers, sampled_papers
from papershelf.db.searches import Question
from papershelf.db.tables import ArxivRequest, Search
from papershelf.worker import Worker, http_client

type Do = Callable[..., Awaitable[Search]]


@pytest.fixture
async def worker(settings: Settings, database: Database) -> AsyncIterator[Worker]:
    async with http_client(settings) as http:
        yield Worker(settings, database, http)


@pytest.fixture
def do(worker: Worker, database: Database) -> Do:
    """Ask a question, let the worker do it, return the search."""

    async def run(query: str, max_results: int = 50) -> Search:
        search = await queue(database, query, max_results)
        assert await worker.step()
        return await read(database, search)

    return run


async def queue(database: Database, query: str, max_results: int = 50) -> UUID:
    async with database.session.begin() as session:
        search, _ = await searches.ask(
            session, Question(query, max_results), fresh_for=timedelta(), queue_limit=100
        )
        return search.id


async def read(database: Database, search_id: UUID) -> Search:
    async with database.session() as session:
        return await session.get_one(Search, search_id)


async def test_a_search_of_several_pages(do: Do, database: Database, arxiv: FakeArxiv) -> None:
    search = await do("all:robot", 50)
    assert (search.status, search.total_results) == ("succeeded", 60)
    assert (search.papers_found, search.papers_new) == (50, 50)
    pages = [(r.parameters["start"], r.parameters["max_results"]) for r in arxiv.log]
    assert pages == [("0", "20"), ("20", "20"), ("40", "10")]
    async with database.session() as session:
        assert await count_papers(session) == 50


async def test_a_sample_is_the_first_papers_of_its_category(
    worker: Worker, database: Database, arxiv: FakeArxiv
) -> None:
    arxiv.papers = invented_papers(240)
    question = Question("all:robot", 200, sample_of="cs.CR")
    async with database.session.begin() as session:
        search, _ = await searches.ask(session, question, fresh_for=timedelta(), queue_limit=9)
    assert await worker.step()
    async with database.session() as session:
        assert await count_papers(session) == 200
        found = await session.execute(searches.papers_of_search(search.id, limit=200))
        own = [p.arxiv_id for _, p in found if p.primary_category == "cs.CR"]
        sample = await sampled_papers(session, list(CATEGORIES))
    assert len(own) == 50
    assert {p.arxiv_id for p in sample} == set(own[: searches.SAMPLE_SIZE])


async def test_a_search_somebody_asked_for_is_no_sample(do: Do, database: Database) -> None:
    assert (await do("cat:cs.RO")).papers_found == 15
    async with database.session() as session:
        assert await sampled_papers(session, list(CATEGORIES)) == []


async def test_it_stops_at_the_last_result(do: Do, arxiv: FakeArxiv) -> None:
    search = await do("cat:cs.RO", 1000)
    assert (search.status, search.papers_found, search.total_results) == ("succeeded", 15, 15)
    assert len(arxiv.log) == 1


async def test_nothing_found_is_a_success(do: Do) -> None:
    search = await do("abs:nothing")
    assert (search.status, search.papers_found, search.total_results) == ("succeeded", 0, 0)


async def test_arxiv_explains_a_bad_query(do: Do) -> None:
    search = await do("cat:cs.RO AND (abs:robot")
    assert (search.status, search.error_code) == ("failed", "arxiv-refused")
    assert search.error_detail == "Invalid query string: 'cat:cs.RO AND (abs:robot'"


async def test_a_bad_day_at_arxiv(do: Do, database: Database, arxiv: FakeArxiv) -> None:
    """A 429, a page that is empty by mistake and half an answer: the search still succeeds."""
    arxiv.script.extend(["429", "empty", "ok", "cut"])
    arxiv.retry_after = "0"
    search = await do("all:robot", 40)
    assert (search.status, search.papers_found) == ("succeeded", 40)
    async with database.session() as session:
        outcomes = (
            await session.scalars(select(ArxivRequest.outcome).order_by(ArxivRequest.id))
        ).all()
    assert outcomes == ["http_429", "empty_page", "ok", "not_atom", "ok"]


async def test_nothing_is_stored_unless_the_search_is_complete(
    do: Do, database: Database, arxiv: FakeArxiv
) -> None:
    arxiv.script.extend(["ok", "500", "500", "500", "500"])
    search = await do("all:robot", 40)
    assert (search.status, search.error_code) == ("failed", "arxiv-unavailable")
    async with database.session() as session:
        assert await count_papers(session) == 0


async def test_during_a_ban_searches_wait_in_the_queue(
    do: Do, worker: Worker, database: Database, arxiv: FakeArxiv
) -> None:
    arxiv.script.append("429")
    arxiv.retry_after = "600"
    assert (await do("ti:first")).error_code == "arxiv-unavailable"

    second = await queue(database, "ti:second")
    assert not await worker.step()
    assert (await read(database, second)).status == "queued"
    assert len(arxiv.log) == 1


async def test_a_stopped_worker_returns_its_search(
    worker: Worker, database: Database, arxiv: FakeArxiv
) -> None:
    """``docker stop`` in the middle of a request."""
    arxiv.delay = 1.0
    search = await queue(database, "all:robot")
    async with background(worker.run()):
        await asyncio.to_thread(arxiv.first_request.wait, 10)
    returned = await read(database, search)
    assert (returned.status, returned.lease_expires_at) == ("queued", None)

    arxiv.delay = 0.0
    assert await worker.step()
    assert (await read(database, search)).status == "succeeded"


async def test_it_outlives_the_loss_of_the_database(
    worker: Worker, database: Database, settings: Settings, caplog: pytest.LogCaptureFixture
) -> None:
    search = await queue(database, "cat:cs.RO")
    async with background(worker.run()) as running:
        with outage(settings):
            await asyncio.sleep(0.3)
            assert "the database does not answer" in caplog.text
            assert not running.done()
        async with asyncio.timeout(10):
            while (await read(database, search)).status != "succeeded":  # noqa: ASYNC110
                await asyncio.sleep(0.05)


async def test_a_crash_in_one_search_does_not_stop_the_next(
    do: Do, worker: Worker, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def broken(search: Search) -> None:
        raise RuntimeError("a bug")

    with monkeypatch.context() as patch:
        patch.setattr(worker, "_fetch", broken)
        assert (await do("ti:first")).error_code == "internal-error"
    assert (await do("ti:second")).status == "succeeded"


async def test_the_lease_is_renewed_while_arxiv_is_slow(
    worker: Worker, database: Database, arxiv: FakeArxiv, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(searches, "LEASE", timedelta(seconds=0.4))
    arxiv.delay = 1.0
    search = await queue(database, "cat:cs.RO")
    step = asyncio.create_task(worker.step())
    await asyncio.sleep(0.8)  # twice as long as the lease
    async with database.session.begin() as session:
        assert await searches.claim(session) is None
    assert await step
    done = await read(database, search)
    assert (done.status, done.attempts) == ("succeeded", 1)


async def test_a_worker_that_lost_its_search_stores_nothing(
    worker: Worker,
    database: Database,
    arxiv: FakeArxiv,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A machine that was asleep wakes up, and another worker is doing its search by now."""
    monkeypatch.setattr(searches, "LEASE", timedelta(seconds=0.4))
    arxiv.delay = 1.0
    search = await queue(database, "cat:cs.RO")
    step = asyncio.create_task(worker.step())
    await asyncio.to_thread(arxiv.first_request.wait, 10)
    async with database.session.begin() as session:
        expired = func.now() - timedelta(seconds=1)
        await session.execute(update(Search).values(lease_expires_at=expired))
        assert await searches.claim(session) is not None
    assert await step
    assert "lease not renewed" in caplog.text
    assert "another worker has taken over" in caplog.text
    taken = await read(database, search)
    assert (taken.status, taken.attempts) == ("running", 2)
    async with database.session() as session:
        assert await count_papers(session) == 0
