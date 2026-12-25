"""Which model answers: the rule for a release, the registry, and the way back.

The registry is two tables. ``models`` keeps every training run, released or not, together with
the model file. ``activations`` is a list that only grows: its newest row names the model that
answers. A release and a roll-back both add a row, so the history is never lost, and "the active
model" cannot be ambiguous.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import datetime

import numpy as np
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import undefer

from papershelf.categories import CATEGORIES
from papershelf.db.engine import Database
from papershelf.db.locks import RELEASE_LOCK
from papershelf.db.papers import sampled_papers
from papershelf.db.tables import Activation, Json, Model
from papershelf.errors import NotPossible
from papershelf.ml import training
from papershelf.ml.model import BrokenModel, TextModel, best_categories
from papershelf.ml.scores import count, f1_gain
from papershelf.ml.training import LabelledPaper, NotEnoughPapers, Recipe

logger = logging.getLogger(__name__)

MIN_TEST_PAPERS = 200
"""With fewer papers, even a large difference between two models would not be visible."""


class NothingToRollBackTo(NotPossible):
    """The active model is the first one, or there is none."""


@dataclass(frozen=True, slots=True)
class Verdict:
    """The outcome of the comparison, in numbers and in one sentence."""

    promote: bool
    reason: str
    compared_with: int | None = None
    comparison: Json | None = None


@dataclass(frozen=True, slots=True)
class Champion:
    """The active model, unpacked, with its record."""

    record: Model
    activation_id: int
    model: TextModel


def judge(
    challenger: TextModel,
    trained_on: Sequence[LabelledPaper],
    tested_on: Sequence[LabelledPaper],
    champion: Champion | None,
) -> Verdict:
    """Compare a new model with the active one on papers that neither has been trained on.

    It is promoted only if the whole 95% interval of the gain lies above zero. "A higher score"
    is not enough: two equally good models never score exactly the same, so that rule would
    release every second model for no reason, and each release has a cost and a risk.
    """
    if champion is None:
        # The first model has to beat random guesses. Always giving the largest category would be
        # too easy an opponent: its macro-F1 is close to zero, so a model that has learnt nothing
        # would pass.
        papers = list(tested_on)
        mix = [p.primary_category for p in trained_on]
        before = np.random.default_rng(0).choice(mix, size=len(papers)).tolist()
        opponent = "random guesses"
    else:
        # The active model may have been trained on newer papers than this one.
        papers = [p for p in tested_on if p.published_at > champion.record.train_until]
        before = best_categories(champion.model, papers)[0] if papers else []
        opponent = f"model {champion.record.id}"

    number = champion.record.id if champion else None
    if len(papers) < MIN_TEST_PAPERS:
        return Verdict(
            promote=False,
            reason=f"only {len(papers)} test papers are new to both models,"
            f" {MIN_TEST_PAPERS} are needed",
            compared_with=number,
        )
    truth = [p.primary_category for p in papers]
    after = best_categories(challenger, papers)[0]
    gain = f1_gain(count(sorted({*truth, *before, *after}), truth, before, after))
    numbers = (
        f"macro-F1 {gain.value:+.3f} against {opponent}, 95% interval {gain.low:+.3f} to"
        f" {gain.high:+.3f}, on {len(papers)} papers"
    )
    outcome = "better" if gain.low > 0 else "worse" if gain.high < 0 else "no more than noise"
    return Verdict(
        promote=gain.low > 0,
        reason=f"{outcome}: {numbers}",
        compared_with=number,
        comparison={"opponent": opponent, "papers": len(papers), "macro_f1_gain": gain.as_json()},
    )


async def newest_activation(session: AsyncSession) -> Activation | None:
    """Which model is active, and since when. Cheap enough to ask every few seconds."""
    return await session.scalar(select(Activation).order_by(Activation.id.desc()).limit(1))


async def load_champion(session: AsyncSession) -> Champion | None:
    """The active model, checked against its checksum and unpacked."""
    row = (
        await session.execute(
            select(Activation.id, Model)
            .join(Model, Model.id == Activation.model_id)
            .options(undefer(Model.artifact))
            .order_by(Activation.id.desc())
            .limit(1)
        )
    ).one_or_none()
    if row is None:
        return None
    activation_id, record = row
    if hashlib.sha256(record.artifact).hexdigest() != record.artifact_sha256:
        raise BrokenModel(f"model {record.id} does not match its checksum")
    return Champion(record, activation_id, TextModel.from_bytes(record.artifact))


async def train_and_release(
    database: Database,
    *,
    recipe: Recipe | None = None,
    before: datetime | None = None,
) -> Model:
    """Train on the sample, compare with the active model, record the run, and promote.

    With ``before``, only papers published before that moment are used, to train as of an earlier
    day.

    Nothing is locked while the model learns. If another one was activated in that time, this one
    was compared with the wrong opponent: it is recorded, but not released.
    """
    recipe = recipe or Recipe()
    async with database.session() as session:
        papers = await sampled_papers(session, list(CATEGORIES), before=before)
        champion = await load_champion(session)

    older, newer = training.split_by_date(papers, recipe.test_papers)
    if not older:
        raise NotEnoughPapers("the papers do not cover enough time to train and to test")
    challenger = training.fit(older, recipe)
    verdict = judge(challenger, older, newer, champion)
    artifact = challenger.to_bytes()
    run = Model(
        code_version=training.code_version(),
        parameters=recipe.as_json(),
        train_from=older[0].published_at,
        train_until=older[-1].published_at,
        train_papers=len(older),
        train_fingerprint=training.fingerprint(older),
        test_from=newer[0].published_at,
        test_until=newer[-1].published_at,
        test_papers=len(newer),
        metrics=training.evaluate(challenger, newer),
        reference=training.reference(challenger, older, newer),
        artifact=artifact,
        artifact_sha256=hashlib.sha256(artifact).hexdigest(),
    )

    async with database.session.begin() as session:
        await session.execute(select(func.pg_advisory_xact_lock(RELEASE_LOCK)))
        newest = await newest_activation(session)
        if (newest and newest.id) != (champion and champion.activation_id):
            reason = "another model was activated meanwhile, train again"
            verdict = replace(verdict, promote=False, reason=reason, comparison=None)
        run.decision = "promoted" if verdict.promote else "rejected"
        run.decision_reason = verdict.reason
        run.compared_with = verdict.compared_with
        run.comparison = verdict.comparison
        session.add(run)
        await session.flush()
        if verdict.promote:
            session.add(
                Activation(
                    model_id=run.id,
                    kind="promotion",
                    reason=verdict.reason,
                    previous_id=newest.id if newest else None,
                )
            )
    logger.info("model trained", extra={"model": run.id, "decision": verdict.reason})
    return run


async def roll_back(database: Database, *, reason: str) -> Activation:
    """Activate the model that answered before the active one was promoted."""
    async with database.session.begin() as session:
        await session.execute(select(func.pg_advisory_xact_lock(RELEASE_LOCK)))
        newest = await newest_activation(session)
        if newest is None or newest.previous_id is None:
            raise NothingToRollBackTo("there is no earlier model to return to")
        previous = await session.get_one(Activation, newest.previous_id)
        back = Activation(
            model_id=previous.model_id,
            kind="rollback",
            reason=reason,
            # Not the model just left: a second roll-back goes one release further back.
            previous_id=previous.previous_id,
        )
        session.add(back)
    logger.warning("model rolled back", extra={"model": back.model_id, "reason": reason})
    return back


async def all_models(session: AsyncSession) -> Sequence[Model]:
    """Every training run, the newest first, without the model files."""
    return (await session.scalars(select(Model).order_by(Model.id.desc()))).all()


async def all_activations(session: AsyncSession) -> Sequence[Activation]:
    """Every release and every roll-back, the newest first."""
    return (await session.scalars(select(Activation).order_by(Activation.id.desc()))).all()
