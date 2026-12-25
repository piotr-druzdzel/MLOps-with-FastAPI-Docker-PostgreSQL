"""What goes in and what comes out."""

from __future__ import annotations

import base64
import re
from datetime import UTC, datetime
from typing import Annotated, Any, Literal, Self
from uuid import UUID

from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    WithJsonSchema,
)

from papershelf.api.problems import Problem
from papershelf.arxiv.atom import ARXIV_ID_REGEX
from papershelf.categories import CATEGORIES
from papershelf.db.tables import DriftReport, Json, Model, Paper, Search
from papershelf.ml.model import Prediction
from papershelf.ml.release import Champion


def _written_out(value: object) -> object:
    """Refuse bare numbers. They would be read as seconds, and ``2024`` would mean 1970."""
    if isinstance(value, str) and not re.match(r"\d{4}-\d{2}-\d{2}", value):
        raise ValueError("should be a date or a time such as 2026-12-01 or 2026-12-01T00:00:00Z")
    return value


def _with_zone(moment: datetime) -> datetime:
    return moment if moment.tzinfo else moment.replace(tzinfo=UTC)


Moment = Annotated[
    datetime,
    BeforeValidator(_written_out),
    AfterValidator(_with_zone),
    WithJsonSchema({"type": "string", "format": "date-time", "examples": ["2026-12-01T00:00:00Z"]}),
]
"""A point in time. Without a time zone it is read as UTC; a date alone is its first moment."""

ArxivId = Annotated[
    str, StringConstraints(pattern=ARXIV_ID_REGEX), Field(examples=["2101.00001", "hep-ex/0307015"])
]
CategoryCode = Annotated[
    str,
    StringConstraints(pattern=r"^[a-z]+(-[a-z]+)*(\.[A-Za-z]+(-[a-z]+)*)?$", max_length=30),
    Field(examples=["cs.CR"]),
]
Position = Annotated[int, Field(ge=1, le=1000)]
"""The place of a paper in the answer to a search."""

# One line without control characters. PostgreSQL cannot store a NUL.
QueryText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True, min_length=1, max_length=500, pattern=r"^[^\x00-\x1f\x7f-\x9f]+$"
    ),
]


class SearchIn(BaseModel):
    """A search on arXiv, in arXiv's own query language."""

    model_config = ConfigDict(extra="forbid")

    query: QueryText = Field(
        description="Field prefixes (`ti:`, `abs:`, `au:`, `cat:`, `all:`), `AND`, `OR`, `ANDNOT`,"
        ' parentheses and "phrases", as in arXiv\'s API manual.',
        examples=["cat:cs.CR AND abs:malware"],
    )
    max_results: int = Field(default=100, ge=1, le=1000, description="How many papers to fetch")
    sort_by: Literal["submittedDate", "lastUpdatedDate", "relevance"] = "submittedDate"
    sort_order: Literal["descending", "ascending"] = "descending"


class SearchError(BaseModel):
    code: str = Field(examples=["arxiv-refused"])
    detail: str


class SearchOut(BaseModel):
    """A search and how far it has come."""

    id: UUID
    query: str
    max_results: int
    sort_by: str
    sort_order: str
    status: Literal["queued", "running", "succeeded", "failed"]
    created_at: datetime
    started_at: datetime | None
    finished_at: datetime | None
    total_results: int | None = Field(description="Papers on arXiv that match the query")
    papers_found: int | None = Field(description="Papers this search fetched")
    papers_new: int | None = Field(description="Papers that were not in the database before")
    error: SearchError | None

    @classmethod
    def of(cls, row: Search) -> Self:
        error = None
        if row.error_code is not None:
            error = SearchError(code=row.error_code, detail=row.error_detail or "")
        fields = {name: getattr(row, name) for name in cls.model_fields if name != "error"}
        return cls(**fields, error=error)


class PaperOut(BaseModel):
    """A paper as arXiv describes it. For the paper itself, follow ``url``."""

    arxiv_id: str = Field(examples=["2101.00001"])
    version: int
    title: str
    abstract: str
    primary_category: str
    categories: list[str]
    published_at: datetime = Field(description="When the first version was submitted")
    updated_at: datetime = Field(description="When the stored version was submitted")
    url: str

    @classmethod
    def of(cls, row: Paper) -> Self:
        fields = {name: getattr(row, name) for name in cls.model_fields if name != "url"}
        return cls(**fields, url=f"https://arxiv.org/abs/{row.arxiv_id}")


class Page[T](BaseModel):
    """One page of a list, and the way to the next."""

    items: list[T]
    next_cursor: str | None = Field(
        description="Pass it as `cursor` to get the next page. Null on the last page."
    )


class TextIn(BaseModel):
    """A paper that wants a category."""

    model_config = ConfigDict(extra="forbid")

    title: str = Field(min_length=1, max_length=500)
    abstract: str = Field(min_length=1, max_length=10_000)


class Guess(BaseModel):
    category: str = Field(examples=["cs.RO"])
    name: str = Field(examples=["Robotics"])
    probability: float = Field(ge=0, le=1)


class Evidence(BaseModel):
    term: str = Field(examples=["robot"])
    weight: float = Field(description="What this term added to the score of the first category")


class PredictionOut(BaseModel):
    """The most probable categories and the words behind the first one."""

    id: UUID = Field(description="The number of this prediction in the log")
    category: str = Field(examples=["cs.RO"])
    probability: float = Field(ge=0, le=1)
    ranking: list[Guess] = Field(description="The three most probable categories")
    evidence: list[Evidence]
    known_words: float = Field(
        ge=0, le=1, description="Share of the words the model has learnt. Low: do not trust it."
    )
    model: int = Field(description="Which model answered")

    @classmethod
    def of(cls, prediction: Prediction, *, id: UUID, model: int) -> Self:
        ranking = [
            Guess(category=c, name=CATEGORIES.get(c, c), probability=round(p, 4))
            for c, p in list(prediction.probabilities.items())[:3]
        ]
        return cls(
            id=id,
            category=ranking[0].category,
            probability=ranking[0].probability,
            ranking=ranking,
            evidence=[Evidence(term=t, weight=round(w, 3)) for t, w in prediction.evidence],
            known_words=round(prediction.known_words, 4),
            model=model,
        )


class Window(BaseModel):
    """Papers published within a period."""

    first: datetime
    last: datetime
    papers: int


class DriftOut(BaseModel):
    status: Literal["ok", "watch", "retrain", "too_few"]
    checked_at: datetime
    papers: int


class ModelOut(BaseModel):
    """The model that answers now: where it comes from and how good it is."""

    model: int
    activated_at: datetime
    activated_by: Literal["promotion", "rollback"]
    reason: str
    trained_at: datetime
    trained_on: Window
    tested_on: Window
    categories: dict[str, str]
    metrics: Json = Field(description="Results on the test papers, all newer than the training")
    parameters: Json
    train_fingerprint: str = Field(description="SHA-256 of the list of training papers")
    code_version: str
    artifact_sha256: str
    last_drift_check: DriftOut | None

    @classmethod
    def of(cls, champion: Champion, activation: Any, drift: DriftReport | None) -> Self:
        row: Model = champion.record
        return cls(
            model=row.id,
            activated_at=activation.activated_at,
            activated_by=activation.kind,
            reason=activation.reason,
            trained_at=row.created_at,
            trained_on=Window(first=row.train_from, last=row.train_until, papers=row.train_papers),
            tested_on=Window(first=row.test_from, last=row.test_until, papers=row.test_papers),
            categories={c: CATEGORIES.get(c, c) for c in champion.model.categories},
            metrics=row.metrics,
            parameters=row.parameters,
            train_fingerprint=row.train_fingerprint,
            code_version=row.code_version,
            artifact_sha256=row.artifact_sha256,
            last_drift_check=drift
            and DriftOut.model_validate(
                {"status": drift.status, "checked_at": drift.created_at, "papers": drift.papers}
            ),
        )


class Alive(BaseModel):
    status: Literal["alive"] = "alive"


class Ready(BaseModel):
    status: Literal["ready"] = "ready"
    schema_revision: str
    model: int | None = Field(description="The active model. The service is ready without one.")


def to_cursor(*position: object) -> str:
    """Where a page ended, as a string that callers pass back and need not understand."""
    return base64.urlsafe_b64encode(TypeAdapter(tuple).dump_json(position)).decode().rstrip("=")


def from_cursor[T](cursor: str | None, kind: type[T]) -> T | None:
    """Read a cursor back. ``kind`` is the tuple that was put in."""
    if cursor is None:
        return None
    try:
        raw = base64.urlsafe_b64decode(cursor + "=" * (-len(cursor) % 4))
        return TypeAdapter(kind).validate_json(raw)
    except (ValueError, ValidationError) as error:
        raise Problem("invalid-request", "The cursor does not come from this service") from error
