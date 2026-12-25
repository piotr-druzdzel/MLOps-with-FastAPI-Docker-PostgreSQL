"""Collect the papers of ``data/seed`` from arXiv: 25 per category and quarter since 2017.

    uv run papershelf migrate
    uv run python scripts/build_seed.py

It uses the queue and the worker of the service, so arXiv's limit holds: 440 requests, at least
three seconds apart, which takes about half an hour. It can be stopped and started again at any
time, because searches that are done are not repeated.

To find 25 papers of a category it has to read more. Those that are left over go to ``.cache``,
where ``experiments.py others`` uses them as a second opinion.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import fields
from datetime import UTC, date, timedelta

from sqlalchemy import func, select

from common import CACHE, OTHERS, SEED
from papershelf.arxiv.atom import PaperRecord
from papershelf.categories import CATEGORIES
from papershelf.collect import question
from papershelf.config import Settings
from papershelf.db.engine import Database, connect
from papershelf.db.searches import ask, papers_of_search
from papershelf.db.tables import IN_FLIGHT, Search
from papershelf.seed import write_seed
from papershelf.worker import Worker, http_client

PER_QUARTER = 25
YEARS = range(2017, 2027)
# How many results to read to find 25 papers with this primary category. Most papers that are
# listed under cs.AI belong somewhere else in the first place.
RESULTS = {"cs.AI": 400}
E_MAIL = re.compile(r"[\w.+-]+@[\w-]+(\.[\w-]+)*\.[A-Za-z]{2,}")


def quarters() -> Iterator[tuple[date, date]]:
    """The first and the last day of every quarter."""
    for year in YEARS:
        for month in (1, 4, 7, 10):
            first = date(year, month, 1)
            yield first, (first + timedelta(days=92)).replace(day=1) - timedelta(days=1)


async def ask_everything(database: Database) -> dict[str, list[Search]]:
    """Put one search per quarter and category into the queue, unless it is there already."""
    asked: dict[str, list[Search]] = {category: [] for category in CATEGORIES}
    for first, last in quarters():
        for category in CATEGORIES:
            what = question(category, first, last, results=RESULTS.get(category, 100))
            async with database.session.begin() as session:
                search, _ = await ask(
                    session, what, fresh_for=timedelta(days=365), queue_limit=10_000
                )
            asked[category].append(search)
    return asked


async def work_through(database: Database, settings: Settings) -> None:
    """Be a worker until the queue is empty."""
    async with http_client(settings) as http:
        worker = Worker(settings, database, http)
        while waiting := await _waiting(database):
            print(f"\r{waiting} searches to do ", end="", flush=True)
            if not await worker.step():
                await asyncio.sleep(settings.worker_poll_seconds)
    print()


async def _waiting(database: Database) -> int:
    async with database.session() as session:
        return await session.scalar(select(func.count()).select_from(Search).where(IN_FLIGHT)) or 0


async def choose(
    database: Database, asked: dict[str, list[Search]]
) -> tuple[list[PaperRecord], list[PaperRecord]]:
    """The first papers of each search whose primary category it is, and those left over.

    Texts with an e-mail address in them are in neither list.
    """
    chosen: list[PaperRecord] = []
    others: list[PaperRecord] = []
    async with database.session() as session:
        for category, searches in asked.items():
            for search in searches:
                rows = (await session.execute(papers_of_search(search.id, limit=1000))).all()
                if not rows:
                    raise SystemExit(f"nothing found by {search.query!r}: run the script again")
                usable = [
                    PaperRecord(**{f.name: getattr(paper, f.name) for f in fields(PaperRecord)})
                    for _, paper in rows
                    if paper.primary_category == category
                    and not E_MAIL.search(f"{paper.title} {paper.abstract}")
                ]
                chosen += usable[:PER_QUARTER]
                others += usable[PER_QUARTER:]
    return chosen, others


async def collect(settings: Settings) -> tuple[list[PaperRecord], list[PaperRecord], date]:
    """Ask, work, choose. Also returns the day on which arXiv gave the last answer."""
    database = connect(settings, program="papershelf seed", statement_seconds=60)
    try:
        asked = await ask_everything(database)
        await work_through(database, settings)
        papers, others = await choose(database, asked)
        async with database.session() as session:
            finished = await session.scalar(select(func.max(Search.finished_at)))
    finally:
        await database.close()
    assert finished is not None
    return papers, others, finished.astimezone(UTC).date()


def main() -> None:
    papers, others, retrieved = asyncio.run(collect(Settings()))
    SEED.parent.mkdir(parents=True, exist_ok=True)
    write_seed(SEED, papers)
    CACHE.mkdir(exist_ok=True)
    write_seed(OTHERS, others)
    moments = [paper.published_at.astimezone(UTC).isoformat() for paper in papers]
    manifest = {
        "file": SEED.name,
        "sha256": hashlib.sha256(SEED.read_bytes()).hexdigest(),
        "papers": len(papers),
        "per_category": dict(sorted(Counter(paper.primary_category for paper in papers).items())),
        "published_from": min(moments),
        "published_until": max(moments),
        "rule": f"for each category, the first {PER_QUARTER} papers of every quarter from"
        f" {YEARS[0]} to {YEARS[-1]} that have it as their primary category; without texts that"
        " contain an e-mail address, and without author names",
        "source": "https://export.arxiv.org/api/query",
        "retrieved": retrieved.isoformat(),
        "licence": "CC0-1.0",
        "licence_stated_at": "https://info.arxiv.org/help/api/tou.html",
    }
    SEED.with_name("manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"{len(papers)} papers, {SEED.stat().st_size / 1e6:.2f} MB in {SEED}")
    print(f"{len(others)} others in {OTHERS}")


if __name__ == "__main__":
    main()
