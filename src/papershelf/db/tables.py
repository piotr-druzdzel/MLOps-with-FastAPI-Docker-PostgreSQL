"""The tables, their constraints and their indexes.

Rules that must always hold are constraints, not only Python checks: a second service, a
script or a person with ``psql`` cannot break them either.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar
from uuid import UUID

from sqlalchemy import (
    ARRAY,
    CheckConstraint,
    ForeignKey,
    Identity,
    Index,
    LargeBinary,
    MetaData,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, TIMESTAMP
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

IN_FLIGHT = text("status IN ('queued', 'running')")
SUCCEEDED = text("status = 'succeeded'")

type Json = dict[str, Any]


class Base(DeclarativeBase):
    """Names every constraint, so that a migration can refer to it on any installation."""

    metadata = MetaData(
        naming_convention={
            "ix": "ix_%(table_name)s_%(column_0_N_name)s",
            "uq": "uq_%(table_name)s_%(column_0_N_name)s",
            "ck": "ck_%(table_name)s_%(constraint_name)s",
            "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
            "pk": "pk_%(table_name)s",
        }
    )
    type_annotation_map: ClassVar[dict[Any, Any]] = {
        datetime: TIMESTAMP(timezone=True),
        str: Text(),
        Json: JSONB(),
        list[str]: ARRAY(Text()),
    }


class Paper(Base):
    """The newest version of a paper that any search has found."""

    __tablename__ = "papers"

    # Ids are compared byte by byte ("C"): the order is the same on every server.
    arxiv_id: Mapped[str] = mapped_column(Text(collation="C"), primary_key=True)
    version: Mapped[int]
    title: Mapped[str]
    abstract: Mapped[str]
    primary_category: Mapped[str] = mapped_column()
    categories: Mapped[list[str]]
    published_at: Mapped[datetime] = mapped_column()
    updated_at: Mapped[datetime]
    stored_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    # Chosen without a look at what it says, see `collect.py`. The model learns from these alone.
    sampled: Mapped[bool] = mapped_column(server_default=text("false"))

    __table_args__ = (
        CheckConstraint("version >= 1", name="version_positive"),
        CheckConstraint("title <> '' AND abstract <> ''", name="text_not_empty"),
        CheckConstraint("primary_category = ANY (categories)", name="primary_is_listed"),
        # Pages of papers, newest first: all of them, and those of one category.
        Index("ix_papers_newest", published_at.desc(), arxiv_id.desc()),
        Index("ix_papers_category_newest", primary_category, published_at.desc(), arxiv_id.desc()),
    )


class Search(Base):
    """A search on arXiv: a job in the queue first, a record of what was found afterwards."""

    __tablename__ = "searches"

    # Version 7 ids grow with time, so new rows go to the end of the index.
    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=text("uuidv7()"))
    query: Mapped[str]
    sort_by: Mapped[str]
    sort_order: Mapped[str]
    max_results: Mapped[int]
    # The category this search draws a sample of. Nothing for a search somebody has asked for.
    sample_of: Mapped[str | None]
    request_key: Mapped[str] = mapped_column()
    status: Mapped[str] = mapped_column(server_default=text("'queued'"))
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    started_at: Mapped[datetime | None]
    finished_at: Mapped[datetime | None] = mapped_column()
    attempts: Mapped[int] = mapped_column(server_default=text("0"))
    lease_expires_at: Mapped[datetime | None]
    total_results: Mapped[int | None]
    papers_found: Mapped[int | None]
    papers_new: Mapped[int | None]
    error_code: Mapped[str | None]
    error_detail: Mapped[str | None]

    __table_args__ = (
        CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')", name="status_known"
        ),
        CheckConstraint(
            "sort_by IN ('relevance', 'submittedDate', 'lastUpdatedDate')", name="sort_known"
        ),
        CheckConstraint("sort_order IN ('ascending', 'descending')", name="order_known"),
        CheckConstraint("max_results BETWEEN 1 AND 1000", name="max_results_range"),
        CheckConstraint(
            "(status = 'running') = (lease_expires_at IS NOT NULL)", name="running_has_lease"
        ),
        CheckConstraint(
            "(status IN ('succeeded', 'failed')) = (finished_at IS NOT NULL)", name="end_is_dated"
        ),
        CheckConstraint(
            "status <> 'succeeded' OR (total_results IS NOT NULL AND papers_found IS NOT NULL"
            " AND papers_new IS NOT NULL)",
            name="success_is_counted",
        ),
        CheckConstraint(
            "(status = 'failed') = (error_code IS NOT NULL)", name="failure_is_explained"
        ),
        # The same question can wait or run only once, whatever the application does.
        Index("uq_searches_in_flight", request_key, unique=True, postgresql_where=IN_FLIGHT),
        Index("ix_searches_queue", created_at, postgresql_where=IN_FLIGHT),
        Index("ix_searches_fresh", request_key, finished_at.desc(), postgresql_where=SUCCEEDED),
        Index("ix_searches_newest", created_at.desc(), id.desc()),
    )


class SearchPaper(Base):
    """Which search found which paper, and at which place in arXiv's order."""

    __tablename__ = "search_papers"

    search_id: Mapped[UUID] = mapped_column(
        ForeignKey("searches.id", ondelete="CASCADE"), primary_key=True
    )
    position: Mapped[int] = mapped_column(primary_key=True)
    arxiv_id: Mapped[str] = mapped_column(
        Text(collation="C"), ForeignKey("papers.arxiv_id", ondelete="CASCADE")
    )

    __table_args__ = (
        CheckConstraint("position >= 1", name="position_positive"),
        # One paper once per search; read from the other side: the searches that found a paper.
        UniqueConstraint("arxiv_id", "search_id"),
    )


class ArxivRequest(Base):
    """Every request ever sent to arXiv. The newest row says when the next one may start."""

    __tablename__ = "arxiv_requests"

    id: Mapped[int] = mapped_column(Identity(always=True), primary_key=True)
    started_at: Mapped[datetime]
    finished_at: Mapped[datetime | None]
    next_allowed_at: Mapped[datetime]
    outcome: Mapped[str | None]

    __table_args__ = (
        CheckConstraint("next_allowed_at > started_at", name="pause_after_request"),
        CheckConstraint("finished_at >= started_at", name="ends_after_start"),
    )


class Model(Base):
    """One training run and the model it made, released or not."""

    __tablename__ = "models"

    id: Mapped[int] = mapped_column(Identity(always=True), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    code_version: Mapped[str]
    parameters: Mapped[Json]
    train_from: Mapped[datetime]
    train_until: Mapped[datetime]
    train_papers: Mapped[int]
    train_fingerprint: Mapped[str]
    test_from: Mapped[datetime]
    test_until: Mapped[datetime]
    test_papers: Mapped[int]
    metrics: Mapped[Json]
    reference: Mapped[Json]
    artifact: Mapped[bytes] = mapped_column(LargeBinary, deferred=True)
    artifact_sha256: Mapped[str]
    decision: Mapped[str]
    decision_reason: Mapped[str]
    compared_with: Mapped[int | None] = mapped_column(ForeignKey("models.id"))
    comparison: Mapped[Json | None]

    __table_args__ = (
        CheckConstraint("decision IN ('promoted', 'rejected')", name="decision_known"),
        # No model is judged on papers from its own training window.
        CheckConstraint(
            "train_from <= train_until AND train_until <= test_from AND test_from <= test_until",
            name="test_after_training",
        ),
        CheckConstraint("artifact_sha256 = encode(sha256(artifact), 'hex')", name="checksum_right"),
    )


class Activation(Base):
    """The release history. The model of the newest row is the one that answers.

    ``previous_id`` is the activation a roll-back returns to, so that two roll-backs in a row
    go back two releases instead of swapping the last two.
    """

    __tablename__ = "activations"

    id: Mapped[int] = mapped_column(Identity(always=True), primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    kind: Mapped[str]
    reason: Mapped[str]
    activated_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    previous_id: Mapped[int | None] = mapped_column(ForeignKey("activations.id"))

    __table_args__ = (CheckConstraint("kind IN ('promotion', 'rollback')", name="kind_known"),)


class Prediction(Base):
    """What the service answered. The text itself is not kept: it may be unpublished work."""

    __tablename__ = "predictions"

    id: Mapped[UUID] = mapped_column(primary_key=True, server_default=text("uuidv7()"))
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    text_sha256: Mapped[str]
    words: Mapped[int]
    known_words: Mapped[float]
    category: Mapped[str]
    probability: Mapped[float]

    __table_args__ = (
        CheckConstraint("probability BETWEEN 0 AND 1", name="probability_range"),
        CheckConstraint("known_words BETWEEN 0 AND 1", name="known_words_range"),
        Index("ix_predictions_model_time", model_id, created_at),
    )


class DriftReport(Base):
    """A comparison of incoming papers with what the active model was trained and tested on."""

    __tablename__ = "drift_reports"

    id: Mapped[int] = mapped_column(Identity(always=True), primary_key=True)
    created_at: Mapped[datetime] = mapped_column(server_default=text("now()"))
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id"))
    window_from: Mapped[datetime]
    window_until: Mapped[datetime]
    papers: Mapped[int]
    status: Mapped[str]
    findings: Mapped[Json]

    __table_args__ = (
        CheckConstraint("status IN ('ok', 'watch', 'retrain', 'too_few')", name="status_known"),
        Index("ix_drift_reports_model_newest", model_id, id.desc()),
    )
