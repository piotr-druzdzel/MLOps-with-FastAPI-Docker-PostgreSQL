"""Searches: asked once, queued in PostgreSQL, done by any free worker."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime, timedelta
from uuid import UUID

from sqlalchemy import Select, delete, func, insert, select, text, tuple_, update
from sqlalchemy.ext.asyncio import AsyncSession

from papershelf.arxiv.atom import PaperRecord
from papershelf.db.locks import SEARCH_LOCK_SPACE
from papershelf.db.papers import add_to_sample, store_papers
from papershelf.db.tables import IN_FLIGHT, SUCCEEDED, Paper, Search, SearchPaper
from papershelf.errors import NotPossible

LEASE = timedelta(seconds=60)
"""A worker that has not been heard of for this long has lost its search."""

SAMPLE_SIZE = 25
"""How many papers a search for a sample adds to it at most. The smallest of the ten categories,
``cs.DB``, has hardly more of its own in a week."""

MAX_STARTS = 3
"""A search that took this many workers down with it is not tried again."""


class QueueFull(NotPossible):
    """More searches are waiting than can be done soon."""

    def __init__(self, waiting: int) -> None:
        super().__init__(f"{waiting} searches are waiting")
        self.waiting = waiting


class LeaseLost(Exception):
    """Another worker has taken over this search. Whatever this one found must not be stored."""


@dataclass(frozen=True, slots=True)
class Question:
    """What to ask arXiv, in its own query language."""

    query: str
    max_results: int = 100
    sort_by: str = "submittedDate"
    sort_order: str = "descending"
    sample_of: str | None = None
    """If set, the first papers of this primary category become part of the sample."""

    @property
    def key(self) -> str:
        """The same for two questions if the search for one also does the work of the other."""
        text = " ".join(self.query.split())
        parts = [text, self.max_results, self.sort_by, self.sort_order, self.sample_of]
        return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


async def ask(
    session: AsyncSession, question: Question, *, fresh_for: timedelta, queue_limit: int
) -> tuple[Search, bool]:
    """Return the search that answers this question, and whether it is new.

    A question that is already waiting or running, or was answered less than ``fresh_for`` ago,
    is not asked again. The lock makes two identical requests at the same moment take turns, so
    the second one sees the search of the first. Without it the unique index would still stop
    the duplicate, but only while the first search is unfinished.
    """
    key = question.key
    lock = func.pg_advisory_xact_lock(SEARCH_LOCK_SPACE, func.hashtext(key))
    await session.execute(select(lock))
    known = await session.scalar(select(Search).where(Search.request_key == key, IN_FLIGHT))
    if known is None:
        known = await session.scalar(
            select(Search)
            .where(
                Search.request_key == key, SUCCEEDED, Search.finished_at > func.now() - fresh_for
            )
            .order_by(Search.finished_at.desc())
            .limit(1)
        )
    if known is not None:
        return known, False

    waiting = await session.scalar(select(func.count()).select_from(Search).where(IN_FLIGHT)) or 0
    if waiting >= queue_limit:
        raise QueueFull(waiting)
    search = await session.scalar(
        insert(Search)
        .values(
            query=" ".join(question.query.split()),
            max_results=question.max_results,
            sort_by=question.sort_by,
            sort_order=question.sort_order,
            sample_of=question.sample_of,
            request_key=key,
        )
        .returning(Search)
    )
    assert search is not None  # noqa: S101 - INSERT ... RETURNING gives the row or raises
    return search, True


def next_in_queue() -> Select[UUID]:
    """The oldest search that waits or has lost its worker, and that nobody else is taking.

    ``IN_FLIGHT`` is redundant and lets PostgreSQL use the partial index of the queue.
    """
    return (
        select(Search.id)
        .where(IN_FLIGHT, text("(status = 'queued' OR lease_expires_at < now())"))
        .order_by(Search.created_at)
        .limit(1)
        .with_for_update(skip_locked=True)
    )


async def claim(session: AsyncSession) -> Search | None:
    """Take the oldest search that waits, or whose worker has disappeared.

    ``SKIP LOCKED`` lets several workers ask at the same time and each get a different search.
    """
    orphaned = text("status = 'running' AND lease_expires_at < now()")
    await session.execute(
        update(Search)
        .where(orphaned, Search.attempts >= MAX_STARTS)
        .values(
            status="failed",
            finished_at=func.now(),
            lease_expires_at=None,
            error_code="worker-lost",
            error_detail=f"the worker disappeared {MAX_STARTS} times while doing this search",
        )
    )
    return await session.scalar(
        update(Search)
        .where(Search.id == next_in_queue().scalar_subquery())
        .values(
            status="running",
            started_at=func.now(),
            lease_expires_at=func.now() + LEASE,
            attempts=Search.attempts + 1,
        )
        .returning(Search)
    )


async def _update_own(session: AsyncSession, search: Search, **values: object) -> None:
    """Change a search only while this worker still holds it.

    ``attempts`` grows with every claim, so it tells an old holder from the present one.
    """
    changed = await session.scalar(
        update(Search)
        .where(
            Search.id == search.id, Search.status == "running", Search.attempts == search.attempts
        )
        .values(**values)
        .returning(Search.id)
    )
    if changed is None:
        raise LeaseLost(f"search {search.id} belongs to another worker now")


async def keep(session: AsyncSession, search: Search) -> None:
    """Tell the others that this worker is alive."""
    await _update_own(session, search, lease_expires_at=func.now() + LEASE)


async def give_back(session: AsyncSession, search: Search) -> None:
    """Put a search back into the queue, for a worker that is being stopped."""
    await _update_own(session, search, status="queued", started_at=None, lease_expires_at=None)


async def fail(session: AsyncSession, search: Search, *, code: str, detail: str) -> None:
    await _update_own(
        session,
        search,
        status="failed",
        finished_at=func.now(),
        lease_expires_at=None,
        error_code=code,
        error_detail=detail,
    )


async def succeed(
    session: AsyncSession, search: Search, papers: Sequence[PaperRecord], *, total: int
) -> None:
    """Store the papers, link them to the search and close it: all of it or nothing."""
    # A paper that moved between two pages while they were read appears twice. Keep the first.
    ranked = list(dict.fromkeys(paper.arxiv_id for paper in papers))
    stored = await store_papers(session, papers)
    if search.sample_of is not None:
        own = {p.arxiv_id for p in papers if p.primary_category == search.sample_of}
        await add_to_sample(session, [i for i in ranked if i in own][:SAMPLE_SIZE])
    await session.execute(delete(SearchPaper).where(SearchPaper.search_id == search.id))
    if ranked:
        await session.execute(
            insert(SearchPaper),
            [
                {"search_id": search.id, "position": place, "arxiv_id": arxiv_id}
                for place, arxiv_id in enumerate(ranked, start=1)
            ],
        )
    await _update_own(
        session,
        search,
        status="succeeded",
        finished_at=func.now(),
        lease_expires_at=None,
        total_results=total,
        papers_found=len(ranked),
        papers_new=stored.new,
    )


def newest_searches(
    *,
    created_from: datetime | None = None,
    created_until: datetime | None = None,
    after: tuple[datetime, UUID] | None = None,
    limit: int,
) -> Select[Search]:
    """One page of the searches made within a period, newest first."""
    query = select(Search).order_by(Search.created_at.desc(), Search.id.desc()).limit(limit)
    if created_from is not None:
        query = query.where(Search.created_at >= created_from)
    if created_until is not None:
        query = query.where(Search.created_at < created_until)
    if after is not None:
        query = query.where(tuple_(Search.created_at, Search.id) < after)
    return query


def papers_of_search(search_id: UUID, *, after: int = 0, limit: int) -> Select[int, Paper]:
    """What a search found, in arXiv's order."""
    return (
        select(SearchPaper.position, Paper)
        .join(Paper, Paper.arxiv_id == SearchPaper.arxiv_id)
        .where(SearchPaper.search_id == search_id, SearchPaper.position > after)
        .order_by(SearchPaper.position)
        .limit(limit)
    )
