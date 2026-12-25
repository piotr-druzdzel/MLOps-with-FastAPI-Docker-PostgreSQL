"""Draw a sample of the new papers: what the model learns from, and what it is tested on.

What people search for says something about them, not about arXiv. If the model learnt from every
stored paper, a popular topic would bend its training and its test alike. So only this sample
counts, and it is chosen without a look at what a paper says: from every week and every category
equally many, the first that were submitted. The seed papers were chosen in the same way.
"""

from __future__ import annotations

from datetime import date, timedelta

from papershelf.categories import CATEGORIES
from papershelf.config import Settings
from papershelf.db.engine import Database
from papershelf.db.searches import Question, ask

RESULTS = 200
"""How many results to read to find enough papers of a category. Many that are listed in it have
another one as their primary category, and count only there."""

NEVER_AGAIN = timedelta(days=3650)
"""The first papers of a week remain the first, so nobody has to ask for them a second time."""


def question(category: str, first: date, last: date, *, results: int = RESULTS) -> Question:
    """The first papers of a category from the first to the last day, both included (UTC)."""
    period = f"{first:%Y%m%d}0000 TO {last:%Y%m%d}2359"
    return Question(
        query=f"cat:{category} AND submittedDate:[{period}]",
        max_results=results,
        sort_order="ascending",
        sample_of=category,
    )


async def collect(
    database: Database, settings: Settings, *, weeks: int, today: date
) -> dict[date, int]:
    """Queue a search per category for each of the last full weeks.

    Returns the Monday of every week with the number of searches that were missing. A week that
    was skipped, or a search that failed, is made up for the next time.
    """
    this_monday = today - timedelta(days=today.weekday())
    missing: dict[date, int] = {}
    for back in range(weeks, 0, -1):
        monday = this_monday - timedelta(weeks=back)
        missing[monday] = 0
        for category in CATEGORIES:
            async with database.session.begin() as session:
                _, new = await ask(
                    session,
                    question(category, monday, monday + timedelta(days=6)),
                    fresh_for=NEVER_AGAIN,
                    queue_limit=settings.search_queue_limit,
                )
            missing[monday] += new
    return missing
