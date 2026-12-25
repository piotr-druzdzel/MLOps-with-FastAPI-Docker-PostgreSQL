"""Does the service keep the promises of its own OpenAPI document?

Schemathesis reads the document and invents requests from it, valid and invalid ones, with the
odd values nobody thinks of. The service must never fail with an unplanned error, must refuse
what the document forbids, and may only send what the document describes.
"""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from typing import Any

import pytest
import schemathesis
from hypothesis import HealthCheck, settings
from schemathesis import GenerationMode
from schemathesis.specs.openapi.checks import positive_data_acceptance
from schemathesis.specs.openapi.schemas import OpenApiSchema
from sqlalchemy import URL

from conftest import fresh_database, local_settings, running_service
from fake_arxiv import FakeArxiv
from invented import papers, store
from papershelf.collect import collect
from papershelf.config import Settings
from papershelf.db.engine import connect
from papershelf.ml.release import train_and_release


async def fill(settings: Settings) -> None:
    """Papers, a model and a few searches: a service with nothing in it would only say 404."""
    from datetime import date

    database = connect(settings, program="tests")
    await store(database, papers(1200))
    await train_and_release(database)
    await collect(database, settings, weeks=1, today=date(2026, 12, 1))
    await database.close()


@pytest.fixture(scope="module")
def document(server: URL, template: str) -> Iterator[OpenApiSchema]:
    with FakeArxiv() as arxiv, fresh_database(server, template) as url:
        configuration = local_settings(url, arxiv.url)
        configuration.search_queue_limit = 100_000
        asyncio.run(fill(configuration))
        with running_service(configuration) as address:
            yield schemathesis.openapi.from_url(f"{address}/openapi.json")


api = schemathesis.pytest.from_fixture("document")


@api.parametrize()
@settings(
    max_examples=60,
    derandomize=True,
    deadline=None,
    suppress_health_check=[HealthCheck.too_slow, HealthCheck.filter_too_much],
)
def test_every_operation_keeps_its_promises(case: schemathesis.Case[Any]) -> None:
    answer = case.call_and_validate(excluded_checks=[positive_data_acceptance])
    valid = case.meta is not None and case.meta.generation.mode == GenerationMode.POSITIVE
    if valid and answer.status_code == 422:
        # Two things OpenAPI cannot say: a cursor must come from the page before, and a text
        # must contain a word that the model knows.
        problem = answer.json()
        assert problem["type"] == "/problems/unreadable-text" or "cursor" in problem["detail"]
