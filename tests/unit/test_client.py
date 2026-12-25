"""Which failures are worth another attempt, and how long to wait before it."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from email.utils import format_datetime

import pytest

from fake_arxiv import FakeArxiv
from papershelf.arxiv.client import ArxivClient, ArxivRefused, ArxivUnavailable
from papershelf.arxiv.slot import RequestSlot, Turn
from papershelf.config import Settings
from papershelf.worker import http_client


class NoWaiting(RequestSlot):
    """Lets everyone through at once and remembers what each turn was used for."""

    def __init__(self) -> None:
        self.turns: list[Turn] = []

    @asynccontextmanager
    async def turn(self) -> AsyncIterator[Turn]:
        self.turns.append(Turn(pause=3.0))
        yield self.turns[-1]


@pytest.fixture
def slot() -> NoWaiting:
    return NoWaiting()


@pytest.fixture
async def client(arxiv: FakeArxiv, slot: NoWaiting) -> AsyncIterator[ArxivClient]:
    settings = Settings(arxiv_url=arxiv.url, arxiv_interval_seconds=3, arxiv_timeout_seconds=0.3)
    async with http_client(settings) as http:
        yield ArxivClient(settings, slot, http)


async def ask(client: ArxivClient, query: str = "cat:cs.RO", start: int = 0) -> int:
    page = await client.page(
        query, sort_by="submittedDate", sort_order="descending", start=start, size=5
    )
    return len(page.papers)


async def test_the_question_arrives_as_asked(client: ArxivClient, arxiv: FakeArxiv) -> None:
    assert await ask(client, "cat:cs.RO AND abs:robot", start=5) == 5
    (request,) = arxiv.log
    assert request.parameters == {
        "search_query": "cat:cs.RO AND abs:robot",
        "start": "5",
        "max_results": "5",
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }
    assert request.user_agent == "papershelf/1.0"


@pytest.mark.parametrize("trick", ["500", "empty", "html", "cut", "drop"])
async def test_a_passing_failure_is_tried_again(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting, trick: str
) -> None:
    arxiv.script.append(trick)
    assert await ask(client) == 5
    assert [turn.outcome == "ok" for turn in slot.turns] == [False, True]


async def test_a_slow_answer_is_tried_again(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting
) -> None:
    arxiv.delay = 1.0
    with pytest.raises(ArxivUnavailable, match="timeout"):
        await ask(client)
    assert [turn.outcome for turn in slot.turns] == ["timeout"] * 4


async def test_the_pause_doubles_with_every_failure(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting
) -> None:
    arxiv.script.extend(["500"] * 4)
    with pytest.raises(ArxivUnavailable, match="http_500"):
        await ask(client)
    assert [turn.pause for turn in slot.turns] == [6, 12, 24, 48]


@pytest.mark.parametrize("trick", ["429", "503"])
async def test_arxiv_can_set_the_pause(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting, trick: str
) -> None:
    arxiv.retry_after = "17"
    arxiv.script.append(trick)
    assert await ask(client) == 5
    assert (slot.turns[0].outcome, slot.turns[0].pause) == (f"http_{trick}", 17)


async def test_the_pause_can_be_a_date(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting
) -> None:
    arxiv.retry_after = format_datetime(datetime.now(UTC) + timedelta(seconds=30), usegmt=True)
    arxiv.script.append("429")
    await ask(client)
    assert 28 < slot.turns[0].pause <= 30


async def test_a_429_without_a_time_still_slows_us_down(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting
) -> None:
    arxiv.retry_after = "soon"
    arxiv.script.append("429")
    await ask(client)
    assert slot.turns[0].pause == 6


async def test_a_long_ban_is_not_waited_for(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting
) -> None:
    arxiv.retry_after = "3600"
    arxiv.script.append("429")
    with pytest.raises(ArxivUnavailable):
        await ask(client)
    assert [turn.pause for turn in slot.turns] == [3600]


async def test_a_refusal_is_final(client: ArxivClient, slot: NoWaiting) -> None:
    with pytest.raises(ArxivRefused, match="Invalid query string"):
        await ask(client, "cat:cs.RO AND (abs:robot")
    assert [turn.outcome for turn in slot.turns] == ["refused"]


async def test_a_refusal_without_a_reason(
    client: ArxivClient, arxiv: FakeArxiv, slot: NoWaiting
) -> None:
    arxiv.script.append("403")
    with pytest.raises(ArxivRefused, match="HTTP 403"):
        await ask(client)
    assert len(slot.turns) == 1


async def test_no_results_are_an_answer(client: ArxivClient, slot: NoWaiting) -> None:
    assert await ask(client, "abs:nothing") == 0
    assert [turn.outcome for turn in slot.turns] == ["ok"]


async def test_a_page_after_the_last_is_empty(client: ArxivClient, slot: NoWaiting) -> None:
    """Empty because the list has ended, which is not the failure tested above."""
    assert await ask(client, start=500) == 0
    assert len(slot.turns) == 1
