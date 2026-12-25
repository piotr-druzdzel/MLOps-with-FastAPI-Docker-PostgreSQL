"""Papers, searches, requests to arXiv, models and their history.

Revision ID: 0001
Revises: nothing, it is the first one
Created: 2026-12-25
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "arxiv_requests",
        sa.Column("id", sa.Integer(), sa.Identity(always=True), nullable=False),
        sa.Column("started_at", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("finished_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("next_allowed_at", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("outcome", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "finished_at >= started_at", name=op.f("ck_arxiv_requests_ends_after_start")
        ),
        sa.CheckConstraint(
            "next_allowed_at > started_at", name=op.f("ck_arxiv_requests_pause_after_request")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_arxiv_requests")),
    )
    op.create_table(
        "models",
        sa.Column("id", sa.Integer(), sa.Identity(always=True), nullable=False),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("code_version", sa.Text(), nullable=False),
        sa.Column("parameters", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("train_from", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("train_until", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("train_papers", sa.Integer(), nullable=False),
        sa.Column("train_fingerprint", sa.Text(), nullable=False),
        sa.Column("test_from", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("test_until", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("test_papers", sa.Integer(), nullable=False),
        sa.Column("metrics", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("reference", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.Column("artifact", sa.LargeBinary(), nullable=False),
        sa.Column("artifact_sha256", sa.Text(), nullable=False),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("decision_reason", sa.Text(), nullable=False),
        sa.Column("compared_with", sa.Integer(), nullable=True),
        sa.Column("comparison", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.CheckConstraint(
            "artifact_sha256 = encode(sha256(artifact), 'hex')",
            name=op.f("ck_models_checksum_right"),
        ),
        sa.CheckConstraint(
            "decision IN ('promoted', 'rejected')", name=op.f("ck_models_decision_known")
        ),
        sa.CheckConstraint(
            "train_from <= train_until AND train_until <= test_from AND test_from <= test_until",
            name=op.f("ck_models_test_after_training"),
        ),
        sa.ForeignKeyConstraint(
            ["compared_with"], ["models.id"], name=op.f("fk_models_compared_with_models")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_models")),
    )
    op.create_table(
        "papers",
        sa.Column("arxiv_id", sa.Text(collation="C"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("title", sa.Text(), nullable=False),
        sa.Column("abstract", sa.Text(), nullable=False),
        sa.Column("primary_category", sa.Text(), nullable=False),
        sa.Column("categories", sa.ARRAY(sa.Text()), nullable=False),
        sa.Column("published_at", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("updated_at", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column(
            "stored_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("sampled", sa.Boolean(), server_default=sa.text("false"), nullable=False),
        sa.CheckConstraint("title <> '' AND abstract <> ''", name=op.f("ck_papers_text_not_empty")),
        sa.CheckConstraint(
            "primary_category = ANY (categories)", name=op.f("ck_papers_primary_is_listed")
        ),
        sa.CheckConstraint("version >= 1", name=op.f("ck_papers_version_positive")),
        sa.PrimaryKeyConstraint("arxiv_id", name=op.f("pk_papers")),
    )
    op.create_index(
        "ix_papers_category_newest",
        "papers",
        [
            "primary_category",
            sa.literal_column("published_at DESC"),
            sa.literal_column("arxiv_id DESC"),
        ],
        unique=False,
    )
    op.create_index(
        "ix_papers_newest",
        "papers",
        [sa.literal_column("published_at DESC"), sa.literal_column("arxiv_id DESC")],
        unique=False,
    )
    op.create_table(
        "searches",
        sa.Column("id", sa.Uuid(), server_default=sa.text("uuidv7()"), nullable=False),
        sa.Column("query", sa.Text(), nullable=False),
        sa.Column("sort_by", sa.Text(), nullable=False),
        sa.Column("sort_order", sa.Text(), nullable=False),
        sa.Column("max_results", sa.Integer(), nullable=False),
        sa.Column("sample_of", sa.Text(), nullable=True),
        sa.Column("request_key", sa.Text(), nullable=False),
        sa.Column("status", sa.Text(), server_default=sa.text("'queued'"), nullable=False),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("started_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("finished_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("attempts", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("lease_expires_at", postgresql.TIMESTAMP(timezone=True), nullable=True),
        sa.Column("total_results", sa.Integer(), nullable=True),
        sa.Column("papers_found", sa.Integer(), nullable=True),
        sa.Column("papers_new", sa.Integer(), nullable=True),
        sa.Column("error_code", sa.Text(), nullable=True),
        sa.Column("error_detail", sa.Text(), nullable=True),
        sa.CheckConstraint(
            "(status = 'failed') = (error_code IS NOT NULL)",
            name=op.f("ck_searches_failure_is_explained"),
        ),
        sa.CheckConstraint(
            "(status = 'running') = (lease_expires_at IS NOT NULL)",
            name=op.f("ck_searches_running_has_lease"),
        ),
        sa.CheckConstraint(
            "(status IN ('succeeded', 'failed')) = (finished_at IS NOT NULL)",
            name=op.f("ck_searches_end_is_dated"),
        ),
        sa.CheckConstraint(
            "sort_by IN ('relevance', 'submittedDate', 'lastUpdatedDate')",
            name=op.f("ck_searches_sort_known"),
        ),
        sa.CheckConstraint(
            "sort_order IN ('ascending', 'descending')", name=op.f("ck_searches_order_known")
        ),
        sa.CheckConstraint(
            "status <> 'succeeded' OR (total_results IS NOT NULL AND papers_found IS NOT NULL AND papers_new IS NOT NULL)",
            name=op.f("ck_searches_success_is_counted"),
        ),
        sa.CheckConstraint(
            "status IN ('queued', 'running', 'succeeded', 'failed')",
            name=op.f("ck_searches_status_known"),
        ),
        sa.CheckConstraint(
            "max_results BETWEEN 1 AND 1000", name=op.f("ck_searches_max_results_range")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_searches")),
    )
    op.create_index(
        "ix_searches_fresh",
        "searches",
        ["request_key", sa.literal_column("finished_at DESC")],
        unique=False,
        postgresql_where=sa.text("status = 'succeeded'"),
    )
    op.create_index(
        "ix_searches_newest",
        "searches",
        [sa.literal_column("created_at DESC"), sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_index(
        "ix_searches_queue",
        "searches",
        ["created_at"],
        unique=False,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_index(
        "uq_searches_in_flight",
        "searches",
        ["request_key"],
        unique=True,
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.create_table(
        "activations",
        sa.Column("id", sa.Integer(), sa.Identity(always=True), nullable=False),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("kind", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=False),
        sa.Column(
            "activated_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("previous_id", sa.Integer(), nullable=True),
        sa.CheckConstraint(
            "kind IN ('promotion', 'rollback')", name=op.f("ck_activations_kind_known")
        ),
        sa.ForeignKeyConstraint(
            ["model_id"], ["models.id"], name=op.f("fk_activations_model_id_models")
        ),
        sa.ForeignKeyConstraint(
            ["previous_id"], ["activations.id"], name=op.f("fk_activations_previous_id_activations")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_activations")),
    )
    op.create_table(
        "drift_reports",
        sa.Column("id", sa.Integer(), sa.Identity(always=True), nullable=False),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("window_from", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("window_until", postgresql.TIMESTAMP(timezone=True), nullable=False),
        sa.Column("papers", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), nullable=False),
        sa.Column("findings", postgresql.JSONB(astext_type=sa.Text()), nullable=False),
        sa.CheckConstraint(
            "status IN ('ok', 'watch', 'retrain', 'too_few')",
            name=op.f("ck_drift_reports_status_known"),
        ),
        sa.ForeignKeyConstraint(
            ["model_id"], ["models.id"], name=op.f("fk_drift_reports_model_id_models")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_drift_reports")),
    )
    op.create_index(
        "ix_drift_reports_model_newest",
        "drift_reports",
        ["model_id", sa.literal_column("id DESC")],
        unique=False,
    )
    op.create_table(
        "predictions",
        sa.Column("id", sa.Uuid(), server_default=sa.text("uuidv7()"), nullable=False),
        sa.Column(
            "created_at",
            postgresql.TIMESTAMP(timezone=True),
            server_default=sa.text("now()"),
            nullable=False,
        ),
        sa.Column("model_id", sa.Integer(), nullable=False),
        sa.Column("text_sha256", sa.Text(), nullable=False),
        sa.Column("words", sa.Integer(), nullable=False),
        sa.Column("known_words", sa.Double(), nullable=False),
        sa.Column("category", sa.Text(), nullable=False),
        sa.Column("probability", sa.Double(), nullable=False),
        sa.CheckConstraint(
            "known_words BETWEEN 0 AND 1", name=op.f("ck_predictions_known_words_range")
        ),
        sa.CheckConstraint(
            "probability BETWEEN 0 AND 1", name=op.f("ck_predictions_probability_range")
        ),
        sa.ForeignKeyConstraint(
            ["model_id"], ["models.id"], name=op.f("fk_predictions_model_id_models")
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_predictions")),
    )
    op.create_index(
        "ix_predictions_model_time", "predictions", ["model_id", "created_at"], unique=False
    )
    op.create_table(
        "search_papers",
        sa.Column("search_id", sa.Uuid(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.Column("arxiv_id", sa.Text(collation="C"), nullable=False),
        sa.CheckConstraint("position >= 1", name=op.f("ck_search_papers_position_positive")),
        sa.ForeignKeyConstraint(
            ["arxiv_id"],
            ["papers.arxiv_id"],
            name=op.f("fk_search_papers_arxiv_id_papers"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["search_id"],
            ["searches.id"],
            name=op.f("fk_search_papers_search_id_searches"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("search_id", "position", name=op.f("pk_search_papers")),
        sa.UniqueConstraint(
            "arxiv_id", "search_id", name=op.f("uq_search_papers_arxiv_id_search_id")
        ),
    )


def downgrade() -> None:
    op.drop_table("search_papers")
    op.drop_index("ix_predictions_model_time", table_name="predictions")
    op.drop_table("predictions")
    op.drop_index("ix_drift_reports_model_newest", table_name="drift_reports")
    op.drop_table("drift_reports")
    op.drop_table("activations")
    op.drop_index(
        "uq_searches_in_flight",
        table_name="searches",
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.drop_index(
        "ix_searches_queue",
        table_name="searches",
        postgresql_where=sa.text("status IN ('queued', 'running')"),
    )
    op.drop_index("ix_searches_newest", table_name="searches")
    op.drop_index(
        "ix_searches_fresh", table_name="searches", postgresql_where=sa.text("status = 'succeeded'")
    )
    op.drop_table("searches")
    op.drop_index("ix_papers_newest", table_name="papers")
    op.drop_index("ix_papers_category_newest", table_name="papers")
    op.drop_table("papers")
    op.drop_table("models")
    op.drop_table("arxiv_requests")
