"""The life of a model: released only if better, replaced while running, and rolled back."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest
from prometheus_client import REGISTRY
from sqlalchemy import text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from conftest import background
from invented import START, papers, store
from papershelf.api.serving import Serving
from papershelf.db.engine import Database
from papershelf.db.papers import store_papers
from papershelf.db.tables import Activation, Model
from papershelf.ml import release
from papershelf.ml.model import BrokenModel
from papershelf.ml.release import (
    Champion,
    NothingToRollBackTo,
    load_champion,
    newest_activation,
    roll_back,
    train_and_release,
)
from papershelf.ml.training import NotEnoughPapers, Recipe

OLD = papers(1200)
# A year later the four fields talk differently: most of their words are new.
NEW = papers(1500, first=2000, start=START + timedelta(days=365), jargon=0.8, seed=1)


async def active(database: Database) -> int | None:
    async with database.session() as session:
        newest = await newest_activation(session)
    return newest.model_id if newest else None


async def test_the_first_model_must_beat_guessing(database: Database) -> None:
    await store(database, OLD)
    model = await train_and_release(database)
    assert model.decision == "promoted"
    assert model.decision_reason.startswith("better: macro-F1")
    assert "random guesses" in model.decision_reason
    assert await active(database) == model.id

    assert (model.train_papers, model.test_papers) == (960, 240)
    assert model.train_until < model.test_from
    assert len(model.artifact_sha256) == len(model.train_fingerprint) == 64
    assert model.parameters == Recipe().as_json()
    assert model.metrics["papers"] == 240


async def test_labels_without_meaning_are_not_released(database: Database) -> None:
    """The words say nothing about the category here, so the model has nothing to offer."""
    await store(database, papers(1200, signal=0.0))
    model = await train_and_release(database)
    assert model.decision == "rejected"
    assert await active(database) is None


async def test_training_again_on_the_same_papers_releases_nothing(database: Database) -> None:
    await store(database, OLD)
    first = await train_and_release(database)
    second = await train_and_release(database)
    assert second.decision == "rejected"
    assert second.decision_reason.startswith("no more than noise")
    assert (second.compared_with, second.artifact_sha256) == (first.id, first.artifact_sha256)
    assert await active(database) == first.id


async def test_a_better_model_replaces_the_old_one(database: Database) -> None:
    await store(database, OLD)
    old = await train_and_release(database)
    await store(database, NEW)
    new = await train_and_release(database)
    assert (new.decision, new.compared_with) == ("promoted", old.id)
    assert new.comparison is not None
    assert new.comparison["macro_f1_gain"]["low"] > 0
    assert await active(database) == new.id


async def test_a_worse_model_is_kept_on_record_but_not_released(database: Database) -> None:
    await store(database, [*OLD, *NEW])
    good = await train_and_release(database)
    bad = await train_and_release(database, recipe=Recipe(alpha=1000.0, min_papers=300))
    assert (bad.decision, bad.decision_reason[:6]) == ("rejected", "worse:")
    assert await active(database) == good.id


async def test_no_verdict_without_papers_that_are_new_to_both(database: Database) -> None:
    """The active model has seen everything until now, so an earlier test period proves nothing."""
    await store(database, [*OLD, *NEW])
    await train_and_release(database)
    earlier = await train_and_release(database, before=START + timedelta(days=45))
    assert earlier.decision == "rejected"
    assert earlier.decision_reason.startswith("only 0 test papers are new to both models")


async def test_an_empty_shelf(database: Database) -> None:
    with pytest.raises(NotEnoughPapers):
        await train_and_release(database)


async def test_what_people_search_for_is_no_training_material(database: Database) -> None:
    async with database.session.begin() as session:
        await store_papers(session, OLD)  # found, stored, but not part of the sample
    with pytest.raises(NotEnoughPapers):
        await train_and_release(database)


async def test_rolling_back_twice_goes_back_two_releases(database: Database) -> None:
    await store(database, OLD)
    first = await train_and_release(database)
    async with database.session.begin() as session:  # two more releases, without the training
        for _ in range(2):
            previous = await newest_activation(session)
            assert previous is not None
            session.add(
                Activation(
                    model_id=first.id, kind="promotion", reason="test", previous_id=previous.id
                )
            )
            await session.flush()

    one = await roll_back(database, reason="first doubt")
    two = await roll_back(database, reason="second doubt")
    assert (one.kind, one.reason) == ("rollback", "first doubt")
    assert (one.previous_id, two.previous_id) == (1, None)
    with pytest.raises(NothingToRollBackTo):
        await roll_back(database, reason="nothing left")
    async with database.session() as session:
        assert len(await release.all_activations(session)) == 5  # nothing was erased


async def test_two_releases_at_once(database: Database, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both are compared with "no model yet". Only one may act on it, but both are recorded."""
    await store(database, OLD)
    both_have_looked = asyncio.Barrier(2)

    async def look_and_wait(session: AsyncSession) -> Champion | None:
        found = await load_champion(session)
        await both_have_looked.wait()
        return found

    monkeypatch.setattr(release, "load_champion", look_and_wait)
    runs = await asyncio.gather(train_and_release(database), train_and_release(database))
    winner, loser = sorted(runs, key=lambda run: run.decision)
    assert (winner.decision, loser.decision) == ("promoted", "rejected")
    assert loser.decision_reason == "another model was activated meanwhile, train again"
    assert await active(database) == winner.id
    async with database.session() as session:
        assert len(await release.all_models(session)) == 2
        assert len(await release.all_activations(session)) == 1


async def test_the_registry_refuses_a_wrong_checksum(database: Database) -> None:
    await store(database, OLD)
    model = await train_and_release(database)
    with pytest.raises(IntegrityError, match="checksum_right"):
        async with database.session.begin() as session:
            await session.execute(
                update(Model).where(Model.id == model.id).values(artifact=b"something else")
            )


async def _damage(database: Database, model: int) -> None:
    """What a broken disk could do: the constraint is not asked when a file rots."""
    async with database.session.begin() as session:
        await session.execute(text("ALTER TABLE models DROP CONSTRAINT ck_models_checksum_right"))
        await session.execute(update(Model).where(Model.id == model).values(artifact=b"rotten"))


async def test_a_damaged_model_is_not_loaded(database: Database) -> None:
    await store(database, OLD)
    model = await train_and_release(database)
    await _damage(database, model.id)
    async with database.session() as session:
        with pytest.raises(BrokenModel, match="checksum"):
            await load_champion(session)


def answering(serving: Serving) -> int | None:
    return serving.champion.record.id if serving.champion else None


async def test_a_running_service_changes_its_model(database: Database) -> None:
    serving = Serving(database)
    await serving.refresh()
    assert answering(serving) is None

    await store(database, OLD)
    first = await train_and_release(database)
    await serving.refresh()
    assert answering(serving) == first.id
    loaded = serving.champion
    await serving.refresh()
    assert serving.champion is loaded  # nothing new, so nothing was loaded

    await store(database, NEW)
    second = await train_and_release(database)
    await serving.refresh()
    assert answering(serving) == second.id

    await roll_back(database, reason="test")
    await serving.refresh()
    assert answering(serving) == first.id


async def test_the_first_model_does_not_wait_for_the_next_look(database: Database) -> None:
    """A new installation cannot answer until it has one, so it looks every second."""
    await store(database, OLD)
    serving = Serving(database)
    async with background(serving.watch(60.0)):
        await asyncio.sleep(0.2)
        assert answering(serving) is None
        first = await train_and_release(database)
        async with asyncio.timeout(20):  # far less than the minute between two looks
            while answering(serving) is None:  # noqa: ASYNC110
                await asyncio.sleep(0.05)
        assert answering(serving) == first.id


async def test_a_release_undone_at_once_is_noticed_too(database: Database) -> None:
    """The same model as before, but the service has to say why it answers now."""
    serving = Serving(database)
    await store(database, OLD)
    first = await train_and_release(database)
    await serving.refresh()
    await store(database, NEW)
    await train_and_release(database)
    back = await roll_back(database, reason="test")
    await serving.refresh()
    assert serving.champion is not None
    assert (serving.champion.record.id, serving.champion.activation_id) == (first.id, back.id)


async def test_a_model_that_cannot_be_loaded_leaves_the_old_one_in_service(
    database: Database,
) -> None:
    serving = Serving(database)
    await store(database, OLD)
    first = await train_and_release(database)
    await serving.refresh()
    await store(database, NEW)
    second = await train_and_release(database)
    await _damage(database, second.id)

    failures = _failed_loads()
    async with background(serving.watch(0.01)):
        await asyncio.sleep(0.2)
    assert answering(serving) == first.id
    assert _failed_loads() > failures


async def test_the_service_keeps_looking_after_a_failure(
    database: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    await store(database, OLD)
    model = await train_and_release(database)
    looks = 0

    async def fails_twice(session: AsyncSession) -> Champion | None:
        nonlocal looks
        looks += 1
        if looks < 3:
            raise RuntimeError("something nobody has thought of")
        return await load_champion(session)

    monkeypatch.setattr("papershelf.api.serving.load_champion", fails_twice)
    serving, failures = Serving(database), _failed_loads()
    async with background(serving.watch(0.01)):
        await asyncio.sleep(0.2)
    assert answering(serving) == model.id
    assert _failed_loads() == failures + 2


def _failed_loads() -> float:
    value = REGISTRY.get_sample_value("papershelf_model_load_failures_total")
    assert value is not None
    return value
