"""Invented papers with a known truth, for tests of training, release and drift."""

from __future__ import annotations

import random
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta

from papershelf.arxiv.atom import PaperRecord
from papershelf.db.engine import Database
from papershelf.db.papers import add_to_sample, store_papers

# Words that point to a category. Everything else in an abstract is noise shared by all.
WORDS = {
    "cs.RO": "robot gripper arm trajectory grasp manipulator locomotion legged motion planner",
    "cs.CR": "attacker malware encryption cipher vulnerability exploit signature privacy threat",
    "cs.DB": "query database index transaction join schema tuple storage relational optimizer",
    "quant-ph": "qubit entanglement quantum circuit decoherence photon hamiltonian gate spin",
}
NOISE = [
    "we",
    "propose",
    "a",
    "method",
    "that",
    "improves",
    "results",
    "on",
    "several",
    "problems",
    "and",
    "study",
    "its",
    "limits",
    "with",
    "experiments",
    "the",
    "approach",
    "is",
    "simple",
    "general",
    "and",
    "works",
    "in",
    "practice",
    "for",
    "large",
    "inputs",
    "while",
    "earlier",
    "work",
    "needs",
    "more",
    "time",
    "our",
    "analysis",
    "shows",
    "when",
    "it",
    "helps",
    "and",
    "when",
    "it",
    "does",
    "not",
]
START = datetime(2024, 1, 1, tzinfo=UTC)


async def store(database: Database, some: Sequence[PaperRecord]) -> None:
    """Store papers as the seed does: the model may learn from them."""
    async with database.session.begin() as session:
        await store_papers(session, some)
        await add_to_sample(session, [paper.arxiv_id for paper in some])


def paper(
    number: int,
    *,
    category: str = "cs.RO",
    version: int = 1,
    title: str = "A robot that sorts parcels",
    abstract: str = "We present a robot arm with a gripper that sorts parcels.",
    categories: tuple[str, ...] | None = None,
    published: datetime | None = None,
) -> PaperRecord:
    """One paper, with only the interesting part spelled out."""
    published = published or START + timedelta(hours=number)
    return PaperRecord(
        arxiv_id=f"2401.{number:05d}",
        version=version,
        title=title,
        abstract=abstract,
        primary_category=category,
        categories=categories or (category,),
        published_at=published,
        updated_at=published + timedelta(days=version - 1),
    )


def papers(
    count: int,
    *,
    first: int = 0,
    start: datetime = START,
    signal: float = 0.15,
    jargon: float = 0.0,
    seed: int = 0,
) -> list[PaperRecord]:
    """Papers of four categories, one per hour.

    ``signal`` is the share of telling words. ``jargon`` is the share of them that are replaced by
    words nobody has used before, which is how a field changes.
    """
    rng = random.Random(seed)  # noqa: S311 - not for secrets
    result = []
    for number in range(first, first + count):
        category = rng.choice(list(WORDS))
        telling = WORDS[category].split()

        def text(length: int, telling: list[str] = telling, category: str = category) -> str:
            chosen = []
            for _ in range(length):
                if rng.random() >= signal:
                    chosen.append(rng.choice(NOISE))
                elif rng.random() < jargon:
                    chosen.append(f"{rng.choice('abcdefgh')}{category[-2:].lower()}ium")
                else:
                    chosen.append(rng.choice(telling))
            return " ".join(chosen)

        result.append(
            paper(
                number,
                category=category,
                title=text(8),
                abstract=text(40),
                published=start + timedelta(hours=number - first),
            )
        )
    return result
