"""The API from outside: what a caller sends, what comes back, and what is then in the database."""

from __future__ import annotations

import asyncio
import logging
from datetime import timedelta
from typing import Any

import httpx
import pytest
from sqlalchemy import select, text

from conftest import outage, running_service
from fake_arxiv import FakeArxiv, invented_papers
from invented import START, paper, papers, store
from papershelf import __version__
from papershelf.api import app as service
from papershelf.api.problems import KINDS
from papershelf.api.schemas import to_cursor
from papershelf.config import Settings
from papershelf.db.engine import Database
from papershelf.db.tables import Prediction
from papershelf.ml import drift
from papershelf.ml.release import train_and_release
from papershelf.worker import Worker, http_client

ROBOTS = {
    "title": "A gripper for a legged robot",
    "abstract": "The arm of the robot plans a trajectory, and its gripper can grasp in motion.",
}


async def work(database: Database, settings: Settings) -> None:
    """Let a worker answer one search."""
    async with http_client(settings) as http:
        assert await Worker(settings, database, http).step()


def problem(response: httpx.Response, code: str) -> dict[str, Any]:
    """Every error has this shape, whoever raises it."""
    body: dict[str, Any] = response.json()
    assert response.headers["content-type"] == "application/problem+json"
    assert body["type"] == f"/problems/{code}"
    assert body["status"] == response.status_code == KINDS[code].status
    assert body["title"] == KINDS[code].title
    assert body["request_id"] == response.headers["x-request-id"]
    assert body["instance"] == response.request.url.path
    return body


async def every_page(client: httpx.AsyncClient, url: str, **params: Any) -> list[dict[str, Any]]:
    """Follow the cursor to the end."""
    items: list[dict[str, Any]] = []
    cursor: dict[str, str] = {}
    while True:
        response = await client.get(url, params=params | cursor)
        assert response.status_code == 200, response.text
        page = response.json()
        items += page["items"]
        if page["next_cursor"] is None:
            return items
        assert len(page["items"]) == params["limit"]
        cursor = {"cursor": page["next_cursor"]}


# --- Searches ---------------------------------------------------------------------------------


async def test_a_search_from_the_question_to_the_papers(
    client: httpx.AsyncClient, database: Database, settings: Settings, arxiv: FakeArxiv
) -> None:
    arxiv.papers = invented_papers(240)
    question = {"query": "cat:cs.RO", "max_results": 45}
    asked = await client.post("/v1/searches", json=question)
    assert asked.status_code == 202
    where = asked.headers["location"]
    assert where == f"/v1/searches/{asked.json()['id']}"
    assert asked.json()["status"] == "queued"
    assert (await client.get(f"{where}/papers")).json() == {"items": [], "next_cursor": None}

    waiting = await client.post("/v1/searches", json=question)
    assert (waiting.status_code, waiting.headers["location"]) == (202, where)

    await work(database, settings)
    done = (await client.get(where)).json()
    assert (done["status"], done["papers_found"], done["papers_new"]) == ("succeeded", 45, 45)
    assert done["total_results"] == 60
    assert done["error"] is None

    found = await every_page(client, f"{where}/papers", limit=7)
    assert len({item["arxiv_id"] for item in found}) == 45
    assert [item["published_at"] for item in found] == sorted(
        (item["published_at"] for item in found), reverse=True
    )

    requests = len(arxiv.log)
    again = await client.post("/v1/searches", json=question)
    assert (again.status_code, again.json()["id"]) == (200, done["id"])
    assert len(arxiv.log) == requests == 3  # 45 papers, 20 on a page


async def test_a_search_that_arxiv_refuses(
    client: httpx.AsyncClient, database: Database, settings: Settings
) -> None:
    asked = await client.post("/v1/searches", json={"query": "(cat:cs.RO AND ti:arm"})
    await work(database, settings)
    failed = (await client.get(asked.headers["location"])).json()
    assert failed["status"] == "failed"
    assert failed["error"]["code"] == "arxiv-refused"


async def test_past_searches_within_a_period(client: httpx.AsyncClient, database: Database) -> None:
    for number in range(5):
        await client.post("/v1/searches", json={"query": f"ti:robot{number}"})
    async with database.session.begin() as session:  # one search a day, from 1 to 5 January
        await session.execute(
            text(
                "UPDATE searches SET created_at ="
                " timestamptz '2026-01-01 12:00Z' + right(query, 1)::int * interval '1 day'"
            )
        )
    everything = await every_page(client, "/v1/searches", limit=2)
    assert [item["query"][-1] for item in everything] == ["4", "3", "2", "1", "0"]

    some = await every_page(
        client,
        "/v1/searches",
        limit=2,
        created_from="2026-01-02T12:00:00Z",
        created_until="2026-01-04T12:00:00Z",
    )
    assert [item["query"][-1] for item in some] == ["2", "1"]


async def test_a_full_queue_says_when_to_come_back(
    settings: Settings, client: httpx.AsyncClient
) -> None:
    for number in range(settings.search_queue_limit):
        assert (
            await client.post("/v1/searches", json={"query": f"ti:robot{number}"})
        ).status_code == 202
    refused = await client.post("/v1/searches", json={"query": "ti:one too many"})
    problem(refused, "queue-full")
    assert int(refused.headers["retry-after"]) == round(100 * settings.arxiv_interval_seconds)
    same = await client.post("/v1/searches", json={"query": "ti:robot0"})
    assert same.status_code == 202  # it is waiting already, so it takes no new place


@pytest.mark.parametrize(
    ("body", "where"),
    [
        ({}, "body.query"),
        ({"query": "  "}, "body.query"),
        ({"query": "ti:robot\x00"}, "body.query"),
        ({"query": "ti:robot\nti:arm"}, "body.query"),
        ({"query": "x" * 501}, "body.query"),
        ({"query": "ti:robot", "max_results": 1001}, "body.max_results"),
        ({"query": "ti:robot", "sort_by": "title"}, "body.sort_by"),
        ({"query": "ti:robot", "maxresults": 10}, "body.maxresults"),
    ],
)
async def test_searches_that_make_no_sense(
    client: httpx.AsyncClient, body: dict[str, Any], where: str
) -> None:
    refused = await client.post("/v1/searches", json=body)
    assert [error["where"] for error in problem(refused, "invalid-request")["errors"]] == [where]


# --- Papers -----------------------------------------------------------------------------------


async def test_new_papers_do_not_disturb_a_reader(
    client: httpx.AsyncClient, database: Database
) -> None:
    """With pages counted by OFFSET, the last paper of page one would open page two again."""
    await store(database, papers(30))
    first = (await client.get("/v1/papers", params={"limit": 10})).json()
    await store(database, papers(5, first=30, start=START + timedelta(days=30)))
    rest = await every_page(client, "/v1/papers", limit=10, cursor=first["next_cursor"])
    seen = [item["arxiv_id"] for item in first["items"] + rest]
    assert seen == [f"2401.{number:05d}" for number in reversed(range(30))]


async def test_papers_of_a_category_and_a_period(
    client: httpx.AsyncClient, database: Database
) -> None:
    await store(database, papers(200))
    chosen = await every_page(
        client,
        "/v1/papers",
        limit=9,
        category="cs.CR",
        published_from="2024-01-02",
        published_until="2024-01-05T00:00:00+01:00",
    )
    assert chosen
    assert {item["primary_category"] for item in chosen} == {"cs.CR"}
    assert min(item["published_at"] for item in chosen) >= "2024-01-02T00:00:00Z"
    assert max(item["published_at"] for item in chosen) < "2024-01-04T23:00:00Z"


async def test_one_paper(client: httpx.AsyncClient, database: Database) -> None:
    from dataclasses import replace

    await store(
        database,
        [
            paper(7, category="cs.RO", categories=("cs.RO", "cs.LG")),
            replace(paper(8), arxiv_id="hep-ex/0307015"),
        ],
    )
    found = (await client.get("/v1/papers/2401.00007")).json()
    assert found["categories"] == ["cs.RO", "cs.LG"]
    assert found["url"] == "https://arxiv.org/abs/2401.00007"
    old = await client.get("/v1/papers/hep-ex/0307015")
    assert old.json()["arxiv_id"] == "hep-ex/0307015"

    problem(await client.get("/v1/papers/2401.00009"), "not-found")
    problem(await client.get("/v1/papers/2401.00007v2"), "invalid-request")


FORGED = [
    to_cursor(),
    to_cursor("a", "b"),
    to_cursor(START, "\x00"),
    to_cursor(START, 5),
    to_cursor(0),
    to_cursor(10**30),
]


@pytest.mark.parametrize("cursor", ["nonsense", "é", "A" * 201, *FORGED])
async def test_a_cursor_from_somewhere_else(client: httpx.AsyncClient, cursor: str) -> None:
    search = (await client.post("/v1/searches", json={"query": "ti:robot"})).headers["location"]
    for address in ("/v1/papers", "/v1/searches", f"{search}/papers"):
        problem(await client.get(address, params={"cursor": cursor}), "invalid-request")


# --- Predictions ------------------------------------------------------------------------------


async def test_a_prediction(client: httpx.AsyncClient, database: Database) -> None:
    early = await client.post("/v1/predictions", json=ROBOTS)
    problem(early, "no-active-model")
    assert early.headers["retry-after"] == "10"
    problem(await client.get("/v1/model"), "no-active-model")

    await store(database, papers(1200))
    model = await train_and_release(database)
    await asyncio.sleep(0.2)  # no restart: the service looks for a new model by itself

    answered = await client.post("/v1/predictions", json=ROBOTS)
    assert answered.status_code == 200
    answer = answered.json()
    assert (answer["category"], answer["model"]) == ("cs.RO", model.id)
    assert answer["ranking"][0] == {
        "category": "cs.RO",
        "name": "Robotics",
        "probability": answer["probability"],
    }
    assert {"robot", "gripper"} <= {found["term"] for found in answer["evidence"]}

    async with database.session() as session:
        (entry,) = (await session.scalars(select(Prediction))).all()
    assert str(entry.id) == answer["id"]
    assert (entry.category, entry.model_id) == ("cs.RO", model.id)
    assert "gripper" not in repr(vars(entry))  # the text itself is not kept


async def test_a_text_in_another_language(client: httpx.AsyncClient, database: Database) -> None:
    await store(database, papers(1200))
    await train_and_release(database)
    await asyncio.sleep(0.2)
    polish = {"title": "Robot, który sortuje paczki", "abstract": "Ramię chwyta każdą paczkę."}
    # "robot" is the same word in both languages, so there is something to go by.
    assert (await client.post("/v1/predictions", json=polish)).json()["known_words"] < 0.2
    unknown = {"title": "Ramię", "abstract": "Chwyta każdą paczkę."}
    refused = problem(await client.post("/v1/predictions", json=unknown), "unreadable-text")
    assert refused["detail"] == "None of the 4 words is known"


async def test_the_model_card(client: httpx.AsyncClient, database: Database) -> None:
    await store(database, papers(1200))
    model = await train_and_release(database)
    await asyncio.sleep(0.2)
    card = (await client.get("/v1/model")).json()
    assert (card["model"], card["activated_by"]) == (model.id, "promotion")
    assert card["categories"]["cs.RO"] == "Robotics"
    assert (card["trained_on"]["papers"], card["tested_on"]["papers"]) == (960, 240)
    assert card["trained_on"]["last"] < card["tested_on"]["first"]
    assert card["metrics"]["macro_f1"]["value"] > 0.9
    assert card["artifact_sha256"] == model.artifact_sha256
    assert card["last_drift_check"] is None

    await drift.check(database)
    watched = (await client.get("/v1/model")).json()["last_drift_check"]
    assert (watched["status"], watched["papers"]) == ("too_few", 0)


# --- Operations -------------------------------------------------------------------------------


async def test_health(client: httpx.AsyncClient) -> None:
    assert (await client.get("/health/live")).json() == {"status": "alive"}
    ready = (await client.get("/health/ready")).json()
    assert (ready["status"], ready["schema_revision"], ready["model"]) == ("ready", "0001", None)


async def test_not_ready_without_the_schema(client: httpx.AsyncClient, database: Database) -> None:
    async with database.session.begin() as session:
        await session.execute(text("UPDATE alembic_version SET version_num = '0000'"))
    body = problem(await client.get("/health/ready"), "database-unavailable")
    assert body["detail"] == "The schema is at revision 0000"


async def test_the_database_goes_away_and_comes_back(
    client: httpx.AsyncClient, settings: Settings
) -> None:
    with outage(settings):
        gone = await client.get("/v1/papers")
        problem(gone, "database-unavailable")
        assert gone.headers["retry-after"] == "5"
        problem(await client.get("/health/ready"), "database-unavailable")
        assert (await client.get("/health/live")).status_code == 200
    assert (await client.get("/v1/papers")).status_code == 200


async def test_metrics(client: httpx.AsyncClient, database: Database) -> None:
    await store(database, papers(3))
    await client.post("/v1/searches", json={"query": "ti:robot"})
    for number in range(3):
        await client.get(f"/v1/papers/2401.0000{number}")
    lines = (await client.get("/metrics")).text.splitlines()
    assert "papershelf_papers 3.0" in lines
    assert 'papershelf_searches{status="queued"} 1.0' in lines
    # One series for the route, not one for every paper.
    routes = [line for line in lines if line.startswith("papershelf_http_requests_total{")]
    assert any('route="/v1/papers/{arxiv_id:path}",status="200"' in line for line in routes)
    assert not any("2401.0000" in line for line in routes)


async def test_every_problem_is_explained(client: httpx.AsyncClient) -> None:
    for code, kind in KINDS.items():
        explained = (await client.get(f"/problems/{code}")).json()
        assert (explained["type"], explained["status"]) == (f"/problems/{code}", kind.status)
    problem(await client.get("/problems/unheard-of"), "not-found")


async def test_addresses_and_methods_that_do_not_exist(client: httpx.AsyncClient) -> None:
    problem(await client.get("/v1/authors"), "not-found")
    wrong = await client.delete("/v1/papers")
    problem(wrong, "method-not-allowed")
    assert wrong.headers["allow"] == "GET"
    assert (await client.get("/")).headers["location"] == "/docs"


async def test_the_request_id(client: httpx.AsyncClient) -> None:
    mine = await client.get("/health/live", headers={"X-Request-ID": "order-12345"})
    assert mine.headers["x-request-id"] == "order-12345"
    for bad in ("short", "a b c d e f g h", "x" * 65, 'quote"quote'):
        given = await client.get("/health/live", headers={"X-Request-ID": bad})
        assert len(given.headers["x-request-id"]) == 32


async def test_a_bug_does_not_leak_its_details(
    client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def broken(**_: object) -> None:
        raise RuntimeError("the secret inner state")

    monkeypatch.setattr("papershelf.api.routes.newest_papers", broken)
    with caplog.at_level(logging.INFO, logger="papershelf"):
        answer = await client.get("/v1/papers")
    problem(answer, "internal-error")
    assert "secret" not in answer.text
    assert "the secret inner state" in caplog.text


async def test_nobody_waits_for_ever(settings: Settings, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(service, "REQUEST_SECONDS", 0.2)
    monkeypatch.setattr(
        "papershelf.api.routes.newest_papers", lambda **_: select(text("pg_sleep(3)"))
    )
    with running_service(settings) as address:
        async with httpx.AsyncClient(base_url=address) as http:
            problem(await http.get("/v1/papers"), "timed-out")
            assert (await http.get("/health/ready")).status_code == 200


async def test_large_bodies_are_refused(settings: Settings) -> None:
    """With and without a declared length, before anything is parsed."""

    async def without_length() -> Any:
        for _ in range(200):
            yield b" " * 1024

    with running_service(settings) as address:
        async with httpx.AsyncClient(base_url=address) as http:
            large = {"title": "x", "abstract": "y" * 70_000}
            problem(await http.post("/v1/predictions", json=large), "too-large")
            problem(await http.post("/v1/predictions", content=without_length()), "too-large")


async def test_the_description_of_the_api(client: httpx.AsyncClient) -> None:
    schema = (await client.get("/openapi.json")).json()
    assert schema["info"]["version"] == __version__
    operations = [
        operation for methods in schema["paths"].values() for operation in methods.values()
    ]
    assert len({operation["operationId"] for operation in operations}) == len(operations) == 12
    for operation in operations:
        assert operation["description"], operation["operationId"]
        for status, response in operation["responses"].items():
            if status[0] in "45":
                assert "application/problem+json" in response["content"], operation["operationId"]


@pytest.mark.parametrize("moment", ["2024", "0.5", "1704067200", "yesterday", "2024-13-01"])
async def test_only_written_out_dates_are_understood(
    client: httpx.AsyncClient, moment: str
) -> None:
    """Numbers are often read as seconds since 1970, and "2024" would then return everything."""
    refused = await client.get("/v1/papers", params={"published_from": moment})
    (error,) = problem(refused, "invalid-request")["errors"]
    assert error["where"] == "query.published_from"
