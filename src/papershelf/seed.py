"""The papers that come with the project, so that it works before the first search.

``data/seed`` holds titles, abstracts, categories and dates of papers from arXiv, which arXiv
offers under CC0. Author names are left out.
"""

from __future__ import annotations

import json
import lzma
from collections.abc import Iterable, Iterator
from dataclasses import asdict
from datetime import UTC, datetime
from itertools import batched
from pathlib import Path

from papershelf.arxiv.atom import PaperRecord
from papershelf.db.engine import Database
from papershelf.db.papers import Stored, add_to_sample, store_papers


def _utc(moment: datetime) -> str:
    return moment.astimezone(UTC).isoformat()


def write_seed(path: Path, papers: Iterable[PaperRecord]) -> int:
    """One JSON object per line, compressed. The same papers always give the same bytes."""
    ordered = sorted(papers, key=lambda paper: (paper.published_at, paper.arxiv_id))
    lines = [
        json.dumps(asdict(paper), ensure_ascii=False, default=_utc) + "\n" for paper in ordered
    ]
    path.write_bytes(lzma.compress("".join(lines).encode(), preset=9))
    return len(lines)


def read_seed(path: Path) -> Iterator[PaperRecord]:
    with lzma.open(path, "rt", encoding="utf-8") as lines:
        for line in lines:
            row = json.loads(line)
            yield PaperRecord(
                **row
                | {
                    "categories": tuple(row["categories"]),
                    "published_at": datetime.fromisoformat(row["published_at"]),
                    "updated_at": datetime.fromisoformat(row["updated_at"]),
                }
            )


async def load_seed(database: Database, path: Path) -> Stored:
    """Store the seed. Papers that are already there in the same or a newer version are kept."""
    new = updated = 0
    async with database.session.begin() as session:
        for part in batched(read_seed(path), 1000):
            stored = await store_papers(session, part)
            await add_to_sample(session, [paper.arxiv_id for paper in part])
            new, updated = new + stored.new, updated + stored.updated
    return Stored(new=new, updated=updated)
