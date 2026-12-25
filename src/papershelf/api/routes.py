"""The routes. Each one reads the request, runs one or two statements and answers."""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from datetime import datetime, timedelta
from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Body, Depends, Path, Query, Request, Response, status
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from papershelf.api import observe
from papershelf.api.problems import KINDS, Problem, ProblemKind, documented
from papershelf.api.schemas import (
    Alive,
    ArxivId,
    CategoryCode,
    ModelOut,
    Moment,
    Page,
    PaperOut,
    Position,
    PredictionOut,
    Ready,
    SearchIn,
    SearchOut,
    TextIn,
    from_cursor,
    to_cursor,
)
from papershelf.api.serving import Serving
from papershelf.config import Settings
from papershelf.db import searches
from papershelf.db.migrate import newest_revision, present_revision
from papershelf.db.papers import newest_papers
from papershelf.db.tables import (
    Activation,
    ArxivRequest,
    DriftReport,
    Paper,
    Prediction,
    Search,
)
from papershelf.ml.release import Champion


def get_settings(request: Request) -> Settings:
    settings: Settings = request.app.state.settings
    return settings


def get_serving(request: Request) -> Serving:
    serving: Serving = request.app.state.serving
    return serving


async def get_session(request: Request) -> AsyncIterator[AsyncSession]:
    """One transaction per request: committed when the route returns, undone when it raises."""
    async with request.app.state.database.session.begin() as session:
        yield session


# "function": the transaction ends before the answer is sent, so a client that gets one can rely
# on what it says being stored.
Db = Annotated[AsyncSession, Depends(get_session, scope="function")]
Config = Annotated[Settings, Depends(get_settings)]
Served = Annotated[Serving, Depends(get_serving)]
Limit = Annotated[int, Query(ge=1, le=100, description="Items on one page")]
Cursor = Annotated[
    str | None, Query(max_length=200, description="`next_cursor` of the page before")
]

OUTCOME = func.coalesce(ArxivRequest.outcome, "running")

v1 = APIRouter(prefix="/v1", responses=documented("invalid-request", "database-unavailable"))
operations = APIRouter(tags=["Operations"])


# --- Searches ---------------------------------------------------------------------------------


@v1.post(
    "/searches",
    tags=["Searches"],
    status_code=status.HTTP_202_ACCEPTED,
    responses={
        200: {"model": SearchOut, "description": "Already answered within the last day"},
        202: {"description": "Queued, or already waiting. `Location` is where to look for it"},
        **documented("queue-full", "database-unavailable"),
    },
)
async def start_search(
    asked: Annotated[
        SearchIn,
        Body(
            openapi_examples={
                "newest": {
                    "summary": "The newest papers of a category",
                    "value": {"query": "cat:cs.CR", "max_results": 50},
                },
                "topic": {
                    "summary": "A topic within a period",
                    "value": {
                        "query": 'abs:"prompt injection" AND'
                        " submittedDate:[202601010000 TO 202612312359]",
                        "max_results": 200,
                        "sort_by": "relevance",
                    },
                },
            }
        ),
    ],
    db: Db,
    settings: Config,
    response: Response,
) -> SearchOut:
    """Search arXiv and store what it finds.

    The answer comes at once, the papers a little later: arXiv allows one request every three
    seconds, so searches wait in a queue. Follow the `Location` header until `status` is
    `succeeded` or `failed`. The same search within a day is not sent to arXiv again.
    """
    question = searches.Question(**asked.model_dump())
    try:
        search, _ = await searches.ask(
            db,
            question,
            fresh_for=timedelta(hours=settings.search_fresh_hours),
            queue_limit=settings.search_queue_limit,
        )
    except searches.QueueFull as full:
        wait = round(full.waiting * settings.arxiv_interval_seconds)
        raise Problem("queue-full", str(full), retry_after=max(wait, 1)) from full
    if search.status == "succeeded":
        response.status_code = status.HTTP_200_OK
    response.headers["Location"] = f"/v1/searches/{search.id}"
    return SearchOut.of(search)


@v1.get("/searches", tags=["Searches"])
async def list_searches(
    db: Db,
    created_from: Annotated[Moment | None, Query(description="At this time or later")] = None,
    created_until: Annotated[Moment | None, Query(description="Before this time")] = None,
    limit: Limit = 20,
    cursor: Cursor = None,
) -> Page[SearchOut]:
    """Past searches within a period, the newest first."""
    rows = (
        await db.scalars(
            searches.newest_searches(
                created_from=created_from,
                created_until=created_until,
                after=from_cursor(cursor, tuple[datetime, UUID]),
                limit=limit + 1,
            )
        )
    ).all()
    last = rows[limit - 1] if len(rows) > limit else None
    return Page(
        items=[SearchOut.of(row) for row in rows[:limit]],
        next_cursor=to_cursor(last.created_at, last.id) if last else None,
    )


@v1.get("/searches/{search_id}", tags=["Searches"], responses=documented("not-found"))
async def get_search(search_id: UUID, db: Db) -> SearchOut:
    """One search and how far it has come."""
    return SearchOut.of(await _search(db, search_id))


@v1.get("/searches/{search_id}/papers", tags=["Searches"], responses=documented("not-found"))
async def list_papers_of_search(
    search_id: UUID, db: Db, limit: Limit = 20, cursor: Cursor = None
) -> Page[PaperOut]:
    """What a search found, in arXiv's order. Empty until the search has succeeded."""
    await _search(db, search_id)
    (after,) = from_cursor(cursor, tuple[Position]) or (0,)
    query = searches.papers_of_search(search_id, after=after, limit=limit + 1)
    rows = (await db.execute(query)).all()
    return Page(
        items=[PaperOut.of(paper) for _, paper in rows[:limit]],
        next_cursor=to_cursor(rows[limit - 1][0]) if len(rows) > limit else None,
    )


async def _search(db: AsyncSession, search_id: UUID) -> Search:
    search = await db.get(Search, search_id)
    if search is None:
        raise Problem("not-found", f"There is no search {search_id}")
    return search


# --- Papers -----------------------------------------------------------------------------------


@v1.get("/papers", tags=["Papers"])
async def list_papers(
    db: Db,
    category: Annotated[CategoryCode | None, Query(description="Primary category")] = None,
    published_from: Annotated[Moment | None, Query(description="At this time or later")] = None,
    published_until: Annotated[Moment | None, Query(description="Before this time")] = None,
    limit: Limit = 20,
    cursor: Cursor = None,
) -> Page[PaperOut]:
    """Stored papers, the newest first."""
    rows = (
        await db.scalars(
            newest_papers(
                category=category,
                published_from=published_from,
                published_until=published_until,
                after=from_cursor(cursor, tuple[datetime, ArxivId]),
                limit=limit + 1,
            )
        )
    ).all()
    last = rows[limit - 1] if len(rows) > limit else None
    return Page(
        items=[PaperOut.of(row) for row in rows[:limit]],
        next_cursor=to_cursor(last.published_at, last.arxiv_id) if last else None,
    )


@v1.get("/papers/{arxiv_id:path}", tags=["Papers"], responses=documented("not-found"))
async def get_paper(
    arxiv_id: Annotated[ArxivId, Path(description="Without a version, old ids with their slash")],
    db: Db,
) -> PaperOut:
    """One stored paper, in the newest version that any search has seen."""
    paper = await db.get(Paper, arxiv_id)
    if paper is None:
        raise Problem("not-found", f"Paper {arxiv_id} is not stored. A search may find it")
    return PaperOut.of(paper)


# --- Predictions ------------------------------------------------------------------------------


@v1.post(
    "/predictions",
    tags=["Predictions"],
    responses=documented(
        "invalid-request", "unreadable-text", "no-active-model", "database-unavailable"
    ),
)
async def predict(
    text: Annotated[
        TextIn,
        Body(
            openapi_examples={
                "robotics": {
                    "summary": "An invented abstract",
                    "value": {
                        "title": "Grasp planning for a two-finger gripper in cluttered bins",
                        "abstract": "We present a planner for robot arms that pick parts from a"
                        " bin. The robot finds collision-free trajectories for its gripper from"
                        " a single depth image and was tested on a real manipulator.",
                    },
                }
            }
        ),
    ],
    db: Db,
    serving: Served,
) -> PredictionOut:
    """The category a paper most likely belongs to, with the words that decided it.

    The model knows ten of arXiv's categories; a text from another field gets the nearest one.
    The text itself is not stored, only its SHA-256 and the answer.
    """
    champion = _champion(serving)
    answer = champion.model.predict(text)
    if answer.known_words == 0:
        raise Problem("unreadable-text", f"None of the {answer.word_count} words is known")
    entry = Prediction(
        model_id=champion.record.id,
        text_sha256=hashlib.sha256(f"{text.title}\n{text.abstract}".encode()).hexdigest(),
        words=answer.word_count,
        known_words=answer.known_words,
        category=answer.category,
        probability=answer.probability,
    )
    db.add(entry)
    await db.flush()
    observe.PREDICTIONS.labels(str(champion.record.id), answer.category).inc()
    return PredictionOut.of(answer, id=entry.id, model=champion.record.id)


@v1.get("/model", tags=["Predictions"], responses=documented("no-active-model"))
async def get_model(db: Db, serving: Served) -> ModelOut:
    """The model that answers now: training data, results, checksum, and the last drift check."""
    champion = _champion(serving)
    activation = await db.get_one(Activation, champion.activation_id)
    drift = await db.scalar(
        select(DriftReport)
        .where(DriftReport.model_id == champion.record.id)
        .order_by(DriftReport.id.desc())
        .limit(1)
    )
    return ModelOut.of(champion, activation, drift)


def _champion(serving: Serving) -> Champion:
    if serving.champion is None:
        raise Problem("no-active-model", "No model is active yet", retry_after=10)
    return serving.champion


# --- Operations -------------------------------------------------------------------------------


@operations.get("/health/live")
async def live() -> Alive:
    """The process answers. If this fails, restart it."""
    return Alive()


@operations.get("/health/ready", responses=documented("database-unavailable"))
async def ready(db: Db, serving: Served) -> Ready:
    """The database answers and has the schema this version needs. If not, send no traffic.

    A missing model does not count: searches and papers work without one.
    """
    present = await present_revision(db)
    if present is None or present != newest_revision():
        raise Problem("database-unavailable", f"The schema is at revision {present}")
    model = serving.champion.record.id if serving.champion else None
    return Ready(schema_revision=present, model=model)


@operations.get("/metrics", response_class=Response, responses=documented("database-unavailable"))
async def metrics(db: Db) -> Response:
    """Counters and timings of this process, and the state of the database, for Prometheus."""
    observe.PAPERS.set(await db.scalar(select(func.count()).select_from(Paper)) or 0)
    for gauge, column in ((observe.SEARCHES, Search.status), (observe.ARXIV_REQUESTS, OUTCOME)):
        gauge.clear()
        for name, number in await db.execute(select(column, func.count()).group_by(column)):
            gauge.labels(name).set(number)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@operations.get("/problems/{code}", responses=documented("not-found", "invalid-request"))
async def explain_problem(code: str) -> ProblemKind:
    """What a problem means. This is where the `type` of an error points."""
    if code not in KINDS:
        raise Problem("not-found", "There is no such kind of problem")
    kind = KINDS[code]
    return ProblemKind(
        type=f"/problems/{code}", title=kind.title, status=kind.status, meaning=kind.meaning
    )
