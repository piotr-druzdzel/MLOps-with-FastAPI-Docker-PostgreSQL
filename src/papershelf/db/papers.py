"""Store papers and read them back."""

from __future__ import annotations

from collections.abc import Collection, Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime

from sqlalchemy import Boolean, Select, func, literal_column, select, tuple_, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncSession

from papershelf.arxiv.atom import PaperRecord
from papershelf.db.tables import Paper


@dataclass(frozen=True, slots=True)
class Stored:
    """What an upsert changed."""

    new: int = 0
    updated: int = 0


async def store_papers(session: AsyncSession, records: Iterable[PaperRecord]) -> Stored:
    """Insert papers, or update them when a newer version arrives. Running it twice is harmless.

    An older version never overwrites a newer one, and a paper that has not changed is not
    rewritten.
    """
    # Every writer takes the row locks in the same order, so two of them cannot deadlock.
    newest: dict[str, PaperRecord] = {}
    for record in sorted(records, key=lambda r: (r.arxiv_id, r.version)):
        newest[record.arxiv_id] = record
    if not newest:
        return Stored()

    statement = insert(Paper)
    incoming = statement.excluded
    changed = ("version", "title", "abstract", "primary_category", "categories", "updated_at")
    upsert = statement.on_conflict_do_update(
        index_elements=[Paper.arxiv_id],
        set_={column: incoming[column] for column in changed},
        where=tuple_(incoming.version, incoming.updated_at)
        > tuple_(Paper.version, Paper.updated_at),
    ).returning(literal_column("xmax = 0", Boolean))  # true: inserted, false: updated

    inserted = await session.scalars(
        upsert, [asdict(r) | {"categories": list(r.categories)} for r in newest.values()]
    )
    flags = inserted.all()
    return Stored(new=sum(flags), updated=len(flags) - sum(flags))


async def add_to_sample(session: AsyncSession, arxiv_ids: Collection[str]) -> None:
    """Let the model learn from these papers. Whoever calls this must not have read them."""
    await session.execute(
        update(Paper).where(Paper.arxiv_id.in_(arxiv_ids), ~Paper.sampled).values(sampled=True)
    )


def newest_papers(
    *,
    category: str | None = None,
    published_from: datetime | None = None,
    published_until: datetime | None = None,
    after: tuple[datetime, str] | None = None,
    limit: int,
) -> Select[Paper]:
    """One page of papers, newest first, after the last paper of the previous page.

    Papers are added all the time. With ``OFFSET`` they would push rows onto the next page while
    somebody reads, and every page would cost more than the one before it. The pair of time and
    id is unique and never changes, so "older than the last one I saw" has neither problem.
    """
    query = select(Paper).order_by(Paper.published_at.desc(), Paper.arxiv_id.desc()).limit(limit)
    if category is not None:
        query = query.where(Paper.primary_category == category)
    if published_from is not None:
        query = query.where(Paper.published_at >= published_from)
    if published_until is not None:
        query = query.where(Paper.published_at < published_until)
    if after is not None:
        query = query.where(tuple_(Paper.published_at, Paper.arxiv_id) < after)
    return query


async def count_papers(session: AsyncSession) -> int:
    return await session.scalar(select(func.count()).select_from(Paper)) or 0


async def sampled_papers(
    session: AsyncSession,
    categories: Sequence[str],
    *,
    after: datetime | None = None,
    before: datetime | None = None,
) -> Sequence[Paper]:
    """The sample of these primary categories, oldest first: material to learn from.

    Both limits are exclusive. "After the last paper of the test period" must not return it again.
    """
    query = (
        select(Paper)
        .where(Paper.sampled, Paper.primary_category.in_(categories))
        .order_by(Paper.published_at, Paper.arxiv_id)
    )
    if after is not None:
        query = query.where(Paper.published_at > after)
    if before is not None:
        query = query.where(Paper.published_at < before)
    return (await session.scalars(query)).all()
