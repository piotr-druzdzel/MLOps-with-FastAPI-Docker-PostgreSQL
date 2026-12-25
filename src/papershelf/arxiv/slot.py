"""One request to arXiv at a time, for every process that shares the database.

arXiv allows one request every three seconds over one connection, and counts "all of the
machines under your control as a whole". A limiter in memory cannot promise that: two workers
have two memories. Here the turn to speak is a PostgreSQL advisory lock, and the time of the
last request is a row, so the limit holds for any number of workers, containers and hosts.

The lock belongs to a database connection that is opened for one turn and closed after it. If
the process dies in between, the connection breaks and PostgreSQL gives the lock to the next
process in the queue. That one finds a request without an end, and starts the pause anew.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass

from sqlalchemy import NullPool, text
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncSession, create_async_engine

from papershelf.config import Settings
from papershelf.db.locks import ARXIV_LOCK

# Times are the database's (`clock_timestamp()`), not the workers': their clocks may differ.
_PAUSE_LEFT = text("""
    SELECT extract(epoch FROM next_allowed_at - clock_timestamp())::float8
    FROM arxiv_requests ORDER BY id DESC LIMIT 1
""")
# Only the holder of the lock talks to arXiv, so a request that is still open when the next holder
# arrives was cut off. Nobody knows when it reached arXiv: the pause has to begin now.
_CLOSE_LOST = text("""
    UPDATE arxiv_requests
    SET finished_at = clock_timestamp(),
        next_allowed_at = clock_timestamp() + make_interval(secs => :pause),
        outcome = 'lost'
    WHERE id = (SELECT id FROM arxiv_requests ORDER BY id DESC LIMIT 1) AND finished_at IS NULL
""")
# Written before the request is sent, so that it is on record even if the process dies.
_START = text("""
    INSERT INTO arxiv_requests (started_at, next_allowed_at)
    SELECT now, now + make_interval(secs => :pause) FROM clock_timestamp() AS now
    RETURNING id
""")
_FINISH = text("""
    UPDATE arxiv_requests
    SET finished_at = clock_timestamp(),
        next_allowed_at = clock_timestamp() + make_interval(secs => :pause),
        outcome = :outcome
    WHERE id = :id
""")


@dataclass(slots=True)
class Turn:
    """Filled in by the client while it holds the slot."""

    pause: float
    """Seconds nobody may ask arXiv anything after this request has ended."""
    outcome: str = "aborted"


class RequestSlot:
    """Hands out turns to talk to arXiv, one after the other."""

    def __init__(self, settings: Settings) -> None:
        self._interval = settings.arxiv_interval_seconds
        self._engine = create_async_engine(
            settings.sqlalchemy_url,
            poolclass=NullPool,
            isolation_level="AUTOCOMMIT",
            connect_args={
                "connect_timeout": 5,
                "application_name": "papershelf arxiv slot",
                # A host that vanishes sends no goodbye. With these the server notices within
                # half a minute; its default is two hours, and the lock would be held that long.
                "options": "-c tcp_keepalives_idle=15 -c tcp_keepalives_interval=5"
                " -c tcp_keepalives_count=3",
            },
        )

    @asynccontextmanager
    async def turn(self) -> AsyncIterator[Turn]:
        """Wait for the slot and for the pause after the last request, then hold the slot."""
        async with self._engine.connect() as connection:
            await connection.execute(text("SELECT pg_advisory_lock(:key)"), {"key": ARXIV_LOCK})
            await connection.execute(_CLOSE_LOST, {"pause": self._interval})
            # The database's clock decides when the pause is over, so ask it again after sleeping.
            while (wait := await pause_left(connection)) > 0:  # noqa: ASYNC110
                await asyncio.sleep(wait)
            turn = Turn(pause=self._interval)
            request_id = await connection.scalar(_START, {"pause": turn.pause})
            try:
                yield turn
            finally:
                await connection.execute(
                    _FINISH,
                    {
                        "id": request_id,
                        "pause": max(turn.pause, self._interval),
                        "outcome": turn.outcome,
                    },
                )


async def pause_left(connection: AsyncConnection | AsyncSession) -> float:
    """Seconds until arXiv may be asked again, as the last answer left it."""
    return max(0.0, await connection.scalar(_PAUSE_LEFT) or 0.0)
