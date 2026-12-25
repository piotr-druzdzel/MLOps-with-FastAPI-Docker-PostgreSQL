"""Watch the active model after its release.

arXiv papers arrive with their category, so the question that matters can be asked directly: is
the model still as good as on the day it was released? The other measures explain a change, or
announce one: how many words are new to it, how sure it is, whether the mix of categories is
different. For texts that people send to the API there is no right answer to compare with, and
these measures are all there is.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Iterable, Sequence
from datetime import datetime

import numpy as np
from sqlalchemy import ARRAY, Double, func, literal, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import InstrumentedAttribute

from papershelf.db.engine import Database
from papershelf.db.papers import sampled_papers
from papershelf.db.tables import DriftReport, Json, Model, Prediction
from papershelf.errors import NotPossible
from papershelf.ml.model import Text, TextModel, best_categories, words
from papershelf.ml.release import load_champion
from papershelf.ml.scores import (
    count,
    f1_change,
    f1_interval,
    f1_scores,
    population_stability_index,
)
from papershelf.ml.training import LabelledPaper

logger = logging.getLogger(__name__)

MIN_PAPERS = 200
"""With fewer, both the score and the PSI move by themselves."""

SHIFT = 0.25
"""The PSI from which a distribution counts as shifted."""


class NoActiveModel(NotPossible):
    """There is nothing to watch yet."""


async def check(
    database: Database, *, after: datetime | None = None, before: datetime | None = None
) -> DriftReport:
    """Compare papers published after the model's test period with that period, and record it.

    ``after`` and ``before`` choose another window.
    """
    async with database.session() as session:
        champion = await load_champion(session)
        if champion is None:
            raise NoActiveModel("no model is active, train one first")
        record = champion.record
        after = after or record.test_until
        papers = await sampled_papers(
            session, champion.model.categories, after=after, before=before
        )
        requests = await _requests(session, record)

    findings = compare(champion.model, record.metrics, record.reference, papers)
    findings["requests"] = requests
    result = DriftReport(
        model_id=record.id,
        window_from=papers[0].published_at if papers else after,
        window_until=papers[-1].published_at if papers else before or after,
        papers=len(papers),
        status=status(findings),
        findings=findings,
    )
    async with database.session.begin() as session:
        session.add(result)
    logger.info("drift checked", extra={"model": record.id, "status": result.status})
    return result


def compare(
    model: TextModel, metrics: Json, reference: Json, papers: Sequence[LabelledPaper]
) -> Json:
    """The numbers of the report. ``metrics`` and ``reference`` were stored at release."""
    if not papers:
        return {"papers": 0}
    truth = [paper.primary_category for paper in papers]
    answers, sure = best_categories(model, papers)
    known = [model.known_words(paper)[1] for paper in papers]
    then = np.array(metrics["confusion"])
    now = count(model.categories, truth, answers)
    mix = Counter(truth)
    return {
        "papers": len(papers),
        "macro_f1_at_release": metrics["macro_f1"],
        "macro_f1_now": f1_interval(now).as_json(),
        "macro_f1_change": f1_change(then, now).as_json(),
        "f1_scores": {
            category: [round(float(score), 4) for score in pair]
            for category, *pair in zip(
                model.categories, f1_scores(then), f1_scores(now), strict=True
            )
            if mix[category]
        },
        "shift": {
            "categories": _shift(
                [reference["categories"].get(c, 0) for c in model.categories],
                [mix[c] for c in model.categories],
            ),
            "known_words": _shift_of_values(reference["known_words"], known),
            "confidence": _shift_of_values(reference["confidence"], sure),
        },
        "mean_known_words": [reference["mean_known_words"], round(float(np.mean(known)), 4)],
        "mean_confidence": [reference["mean_confidence"], round(float(np.mean(sure)), 4)],
        "new_words": new_words(model, papers),
    }


def status(findings: Json) -> str:
    """One word for the scheduler: what should happen now."""
    if findings["papers"] < MIN_PAPERS:
        return "too_few"
    if findings["macro_f1_change"]["high"] < 0:
        return "retrain"
    if max(findings["shift"].values()) >= SHIFT:
        return "watch"
    return "ok"


def new_words(model: TextModel, papers: Iterable[Text], top: int = 10) -> list[tuple[str, int]]:
    """Words the model has never learnt, by the number of papers that use them."""
    seen = Counter(
        word
        for paper in papers
        for word in {*words(paper.title), *words(paper.abstract)}
        if word not in model.vocabulary and not any(letter.isdigit() for letter in word)
    )
    return seen.most_common(top)


async def _requests(session: AsyncSession, record: Model) -> Json:
    """The same measures for the texts sent to the API, which carry no category.

    PostgreSQL does the counting, because there can be millions of them.
    """
    mine = Prediction.model_id == record.id

    async def shift(column: InstrumentedAttribute[float], histogram: Json) -> float:
        edges = literal(histogram["edges"], ARRAY(Double))
        its_bin = func.width_bucket(column, edges).label("bin")
        query = select(its_bin, func.count()).where(mine).group_by("bin")
        counts = [0] * len(histogram["counts"])
        for number, in_it in await session.execute(query):
            counts[number] = in_it
        return _shift(histogram["counts"], counts)

    known, sure = Prediction.known_words, Prediction.probability
    query = select(func.count(), func.avg(known), func.avg(sure)).where(mine)
    texts, mean_known, mean_sure = (await session.execute(query)).one()
    if not texts:
        return {"texts": 0}
    return {
        "texts": texts,
        "shift": {
            "known_words": await shift(known, record.reference["known_words"]),
            "confidence": await shift(sure, record.reference["confidence"]),
        },
        "mean_known_words": round(mean_known, 4),
        "mean_confidence": round(mean_sure, 4),
    }


def _shift(expected: Sequence[int], actual: Sequence[int]) -> float:
    return round(population_stability_index(expected, actual), 4)


def _shift_of_values(histogram: Json, values: Sequence[float] | np.ndarray) -> float:
    counts, _ = np.histogram(values, bins=[-np.inf, *histogram["edges"], np.inf])
    return _shift(histogram["counts"], counts.tolist())


def describe(result: DriftReport) -> str:
    """The report as text, for a terminal or a log."""
    found = result.findings
    lines = [
        f"model {result.model_id}: {result.status}",
        f"  {result.papers} papers published {result.window_from:%Y-%m-%d} to"
        f" {result.window_until:%Y-%m-%d}",
    ]
    if result.papers:
        change, now = found["macro_f1_change"], found["macro_f1_now"]
        shift, scores = found["shift"], found["f1_scores"].items()
        fell = sorted((new - old, f"{c} {old:.2f} to {new:.2f}") for c, (old, new) in scores)
        lines += [
            f"  macro-F1       {found['macro_f1_at_release']['value']:.3f} at release,"
            f" {now['value']:.3f} now, change {change['value']:+.3f}"
            f" ({change['low']:+.3f} to {change['high']:+.3f})",
            "  F1 fell most   "
            + (", ".join(text for fall, text in fell[:3] if fall < 0) or "no category"),
            f"  known words    {found['mean_known_words'][0]:.1%} at release,"
            f" {found['mean_known_words'][1]:.1%} now, PSI {shift['known_words']:.2f}",
            f"  confidence     {found['mean_confidence'][0]:.2f} at release,"
            f" {found['mean_confidence'][1]:.2f} now, PSI {shift['confidence']:.2f}",
            f"  category mix   PSI {shift['categories']:.2f} against the training papers",
            "  new words      "
            + ", ".join(f"{word} ({papers})" for word, papers in found["new_words"][:6]),
        ]
    if requests := found["requests"]["texts"]:
        shift = found["requests"]["shift"]
        lines.append(
            f"  API requests   {requests} texts, known words PSI {shift['known_words']:.2f},"
            f" confidence PSI {shift['confidence']:.2f}"
        )
    return "\n".join(lines)
