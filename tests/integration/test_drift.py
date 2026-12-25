"""Watching a released model: quiet when nothing has changed, loud when something has."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import func, select

from invented import START, WORDS, papers, store
from papershelf.categories import CATEGORIES
from papershelf.db.engine import Database
from papershelf.db.papers import sampled_papers
from papershelf.db.tables import DriftReport, Prediction
from papershelf.ml.drift import NoActiveModel, check, describe
from papershelf.ml.release import load_champion, train_and_release

LATER = START + timedelta(days=365)


async def after(database: Database, count: int, **changes: Any) -> DriftReport:
    """Release a model, let ``count`` papers arrive a year later, check."""
    await store(database, papers(1200))
    await train_and_release(database)
    await store(database, papers(count, first=5000, start=LATER, seed=9, **changes))
    return await check(database)


async def test_more_of_the_same(database: Database) -> None:
    report = await after(database, 600)
    assert (report.status, report.papers) == ("ok", 600)
    assert report.window_from == LATER
    change = report.findings["macro_f1_change"]
    assert change["low"] <= 0 <= change["high"]
    assert max(report.findings["shift"].values()) < 0.1
    async with database.session() as session:
        assert await session.scalar(select(func.count()).select_from(DriftReport)) == 1


async def test_the_fields_have_found_new_words(database: Database) -> None:
    report = await after(database, 600, jargon=0.8)
    assert report.status == "retrain"
    assert report.findings["macro_f1_change"]["high"] < 0
    assert report.findings["shift"]["known_words"] > 0.25
    then, now = report.findings["mean_known_words"]
    assert now < then
    words = [word for word, _ in report.findings["new_words"]]
    assert words
    assert all(word.endswith("ium") for word in words)
    text = describe(report)
    assert text.startswith("model 1: retrain")
    assert words[0] in text
    scores = report.findings["f1_scores"]
    assert set(scores) == set(WORDS)
    worst = min(scores, key=lambda category: scores[category][1] - scores[category][0])
    assert f"F1 fell most   {worst} " in text


async def test_a_shift_that_does_no_harm_yet(database: Database) -> None:
    """Many new words, but enough old ones left to get every paper right."""
    report = await after(database, 600, signal=0.6, jargon=0.5)
    assert report.status == "watch"
    assert report.findings["macro_f1_change"]["value"] >= 0


async def test_a_handful_of_papers_proves_nothing(database: Database) -> None:
    assert (await after(database, 50, jargon=0.9)).status == "too_few"


async def test_no_papers_at_all(database: Database) -> None:
    report = await after(database, 0)
    assert (report.status, report.papers) == ("too_few", 0)
    assert describe(report).startswith("model 1: too_few")


async def test_texts_sent_to_the_api_are_watched_too(database: Database) -> None:
    await after(database, 300)
    async with database.session.begin() as session:
        session.add_all(
            Prediction(
                model_id=1,
                text_sha256="0" * 64,
                words=10,
                known_words=0.1,
                category="cs.RO",
                probability=0.3,
            )
            for _ in range(100)
        )
    report = await check(database)
    assert report.findings["requests"]["texts"] == 100
    assert report.findings["requests"]["shift"]["known_words"] > 0.25
    assert "100 texts" in describe(report)


async def test_texts_like_the_test_papers_are_no_shift(database: Database) -> None:
    """PostgreSQL has to put them into the same bins as NumPy did at the release."""
    await after(database, 0)
    async with database.session.begin() as session:
        champion = await load_champion(session)
        assert champion is not None
        trained_until = champion.record.train_until
        for paper in await sampled_papers(session, list(CATEGORIES), after=trained_until):
            answer = champion.model.predict(paper)
            session.add(
                Prediction(
                    model_id=1,
                    text_sha256="0" * 64,
                    words=answer.word_count,
                    known_words=answer.known_words,
                    category=answer.category,
                    probability=answer.probability,
                )
            )
    found = (await check(database)).findings["requests"]
    assert (found["texts"], found["shift"]) == (240, {"known_words": 0.0, "confidence": 0.0})


async def test_nothing_to_watch(database: Database) -> None:
    with pytest.raises(NoActiveModel):
        await check(database)
