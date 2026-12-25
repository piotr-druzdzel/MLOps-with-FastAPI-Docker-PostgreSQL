"""The worker: takes searches from the queue, asks arXiv, stores the answers.

It runs next to the API and not inside it, because a search can take a minute: it waits for its
turn, and arXiv may need several requests. Any number of workers may run. They share the queue
(``SKIP LOCKED``) and the slot that keeps them polite.
"""

from __future__ import annotations

import asyncio
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path

import httpx
from sqlalchemy.exc import SQLAlchemyError

from papershelf.arxiv.atom import PaperRecord
from papershelf.arxiv.client import ArxivClient, ArxivRefused, ArxivUnavailable
from papershelf.arxiv.slot import RequestSlot, pause_left
from papershelf.config import Settings
from papershelf.db import searches
from papershelf.db.engine import Database
from papershelf.db.tables import Search

logger = logging.getLogger(__name__)

ALIVE_FILE = Path(tempfile.gettempdir()) / "papershelf-worker.alive"
"""Touched whenever the worker has just talked to the database. The health check reads its age."""

LONG_BREAK = 10.0
"""If arXiv is closed to us for longer than this, searches stay in the queue meanwhile."""


class Worker:
    """Does one search at a time."""

    def __init__(self, settings: Settings, database: Database, http: httpx.AsyncClient) -> None:
        self._poll = settings.worker_poll_seconds
        self._page_size = settings.arxiv_page_size
        self._database = database
        self._client = ArxivClient(settings, RequestSlot(settings), http)

    async def run(self) -> None:
        """Work until cancelled."""
        logger.info("worker started")
        while True:
            try:
                busy = await self.step()
            except SQLAlchemyError as error:
                logger.error("the database does not answer", extra={"error": str(error)})
                busy = False
            if not busy:
                await asyncio.sleep(self._poll)

    async def step(self) -> bool:
        """Do the next search. Returns false if there was nothing to do."""
        async with self._database.session.begin() as session:
            closed = await pause_left(session) > LONG_BREAK
            search = None if closed else await searches.claim(session)
        ALIVE_FILE.touch()
        if search is None:
            return False
        await self._do(search)
        return True

    async def _do(self, search: Search) -> None:
        note = {"search": str(search.id), "query": search.query}
        try:
            async with self._heartbeat(search):
                papers, total = await self._fetch(search)
            async with self._database.session.begin() as session:
                await searches.succeed(session, search, papers, total=total)
            logger.info("search done", extra=note | {"papers": len(papers), "total": total})
        except ArxivRefused as error:
            await self._fail(search, "arxiv-refused", str(error))
        except ArxivUnavailable as error:
            await self._fail(search, "arxiv-unavailable", str(error))
        except searches.LeaseLost:
            logger.warning("another worker has taken over", extra=note)
        except asyncio.CancelledError:
            # Being stopped is not a failure of the search: the next worker starts it again.
            async with self._database.session.begin() as session:
                await searches.give_back(session, search)
            logger.info("search returned to the queue", extra=note)
            raise
        except SQLAlchemyError:
            raise  # The lease runs out, and the search is done again when the database is back.
        except Exception:
            # One search that breaks the code must not stop the others.
            logger.exception("search crashed", extra=note)
            await self._fail(search, "internal-error", "the worker could not process the answer")

    async def _fetch(self, search: Search) -> tuple[list[PaperRecord], int]:
        papers: list[PaperRecord] = []
        total = start = 0
        while start < search.max_results:
            size = min(self._page_size, search.max_results - start)
            page = await self._client.page(
                search.query,
                sort_by=search.sort_by,
                sort_order=search.sort_order,
                start=start,
                size=size,
            )
            if page.unreadable:
                logger.warning(
                    "entries without the required fields",
                    extra={"search": str(search.id), "entries": page.unreadable},
                )
            papers += page.papers
            total = page.total
            start += size
            if start >= total:
                break
        return papers, total

    async def _fail(self, search: Search, code: str, detail: str) -> None:
        logger.warning("search failed", extra={"search": str(search.id), "code": code})
        with suppress(searches.LeaseLost):
            async with self._database.session.begin() as session:
                await searches.fail(session, search, code=code, detail=detail)

    @asynccontextmanager
    async def _heartbeat(self, search: Search) -> AsyncIterator[None]:
        """Renew the lease while the search runs. If this process dies, the lease runs out."""

        async def beat() -> None:
            while True:
                await asyncio.sleep(searches.LEASE.total_seconds() / 4)
                try:
                    async with self._database.session.begin() as session:
                        await searches.keep(session, search)
                    ALIVE_FILE.touch()
                except (SQLAlchemyError, searches.LeaseLost) as error:
                    # Whether the lease is still ours is checked again before anything is stored.
                    logger.warning("lease not renewed", extra={"error": str(error)})

        task = asyncio.create_task(beat())
        try:
            yield
        finally:
            task.cancel()
            with suppress(asyncio.CancelledError):
                await task


def http_client(settings: Settings) -> httpx.AsyncClient:
    """One connection, a name, a time limit."""
    return httpx.AsyncClient(
        headers={"User-Agent": settings.arxiv_user_agent},
        timeout=httpx.Timeout(settings.arxiv_timeout_seconds, connect=10.0),
        limits=httpx.Limits(max_connections=1),
        follow_redirects=True,
    )
