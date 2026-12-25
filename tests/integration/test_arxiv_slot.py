"""arXiv's limit, one request every few seconds and one connection, must hold across processes.

The judge is the server: it records when each request started and ended and how many were open
at the same time.
"""

from __future__ import annotations

import subprocess
import sys
import time
from collections.abc import Iterator
from itertools import pairwise

import psycopg
import pytest
from psycopg.rows import TupleRow

from fake_arxiv import FakeArxiv
from papershelf.config import Settings
from papershelf.db.engine import psycopg_dsn

WORKERS, REQUESTS_EACH, INTERVAL = 4, 3, 0.4

# What each process runs. The second version is the usual limiter in memory.
SHARED = """
import asyncio, sys
from papershelf.arxiv.client import ArxivClient
from papershelf.arxiv.slot import RequestSlot
from papershelf.config import Settings
from papershelf.worker import http_client

async def main(requests):
    settings = Settings()
    async with http_client(settings) as http:
        client = ArxivClient(settings, RequestSlot(settings), http)
        for _ in range(requests):
            await client.page("cat:cs.RO", sort_by="relevance", sort_order="descending",
                              start=0, size=5)

asyncio.run(main(int(sys.argv[1])))
"""
IN_MEMORY = """
import asyncio, sys
from papershelf.config import Settings
from papershelf.worker import http_client

async def main(requests):
    settings = Settings()
    async with http_client(settings) as http:
        for _ in range(requests):
            await http.get(settings.arxiv_url)
            await asyncio.sleep(settings.arxiv_interval_seconds)

asyncio.run(main(int(sys.argv[1])))
"""


@pytest.fixture
def connection(settings: Settings) -> Iterator[psycopg.Connection[TupleRow]]:
    """To look into the database from outside."""
    with psycopg.connect(psycopg_dsn(settings.sqlalchemy_url), autocommit=True) as opened:
        yield opened


def _start(program: str, settings: Settings, requests: int) -> subprocess.Popen[bytes]:
    environment = {
        "PAPERSHELF_DATABASE_URL": settings.database_url,
        "PAPERSHELF_ARXIV_URL": settings.arxiv_url,
        "PAPERSHELF_ARXIV_INTERVAL_SECONDS": str(INTERVAL),
    }
    return subprocess.Popen([sys.executable, "-c", program, str(requests)], env=environment)


def _run_together(program: str, settings: Settings) -> None:
    workers = [_start(program, settings, REQUESTS_EACH) for _ in range(WORKERS)]
    assert [worker.wait(timeout=60) for worker in workers] == [0] * WORKERS


def _pauses(arxiv: FakeArxiv) -> list[float]:
    """Seconds between the end of one request and the start of the next."""
    log = sorted(arxiv.log, key=lambda request: request.started)
    return [later.started - earlier.finished for earlier, later in pairwise(log)]


def test_the_limit_holds_across_processes(settings: Settings, arxiv: FakeArxiv) -> None:
    arxiv.delay = 0.05
    _run_together(SHARED, settings)

    assert len(arxiv.log) == WORKERS * REQUESTS_EACH
    assert max(request.open_connections for request in arxiv.log) == 1
    assert min(_pauses(arxiv)) >= INTERVAL


def test_a_limiter_in_memory_would_not_be_enough(settings: Settings, arxiv: FakeArxiv) -> None:
    """The counter-check: the same measurement does catch processes that do not share a slot."""
    arxiv.delay = 0.05
    _run_together(IN_MEMORY, settings)

    assert len(arxiv.log) == WORKERS * REQUESTS_EACH
    assert min(_pauses(arxiv)) < INTERVAL


def _until_another_waits(connection: psycopg.Connection[TupleRow]) -> None:
    """Until a second process stands in the queue for the slot."""
    waiting = """
        SELECT count(*) FROM pg_locks JOIN pg_database ON pg_database.oid = database
        WHERE datname = current_database() AND locktype = 'advisory' AND NOT granted
    """
    until = time.monotonic() + 30
    while connection.execute(waiting).fetchone() != (1,):
        assert time.monotonic() < until
        time.sleep(0.02)


def _on_record(connection: psycopg.Connection[TupleRow]) -> list[tuple[str, float]]:
    """What came of each request, and the seconds of silence after it."""
    rows = connection.execute(
        "SELECT outcome, extract(epoch FROM next_allowed_at - finished_at)::float8"
        " FROM arxiv_requests ORDER BY id"
    ).fetchall()
    return [(outcome, round(pause, 1)) for outcome, pause in rows]


def test_a_killed_process_frees_the_slot(
    settings: Settings, arxiv: FakeArxiv, connection: psycopg.Connection[TupleRow]
) -> None:
    """``kill -9`` during a long request: the next in the queue is served, after a full pause."""
    arxiv.delay = 20.0
    victim = _start(SHARED, settings, 1)
    assert arxiv.first_request.wait(timeout=30)
    heir = _start(SHARED, settings, 1)
    _until_another_waits(connection)
    time.sleep(INTERVAL)  # a pause that began with the request would be over now
    arxiv.delay = 0.0
    killed = time.monotonic() - arxiv.born
    victim.kill()

    assert heir.wait(timeout=30) == 0
    assert victim.wait() != 0
    _, served = arxiv.log
    assert INTERVAL <= served.started - killed < 15.0
    assert _on_record(connection) == [("lost", INTERVAL), ("ok", INTERVAL)]


def test_every_request_is_on_record(
    settings: Settings, arxiv: FakeArxiv, connection: psycopg.Connection[TupleRow]
) -> None:
    arxiv.script.extend(["429"])
    arxiv.retry_after = "1"
    assert _start(SHARED, settings, 2).wait(timeout=30) == 0
    # arXiv asked for one second of silence after the 429, more than the usual interval.
    assert _on_record(connection) == [("http_429", 1.0), ("ok", INTERVAL), ("ok", INTERVAL)]
