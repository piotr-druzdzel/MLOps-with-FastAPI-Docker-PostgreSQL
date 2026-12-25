"""Every index has a query that needs it, and every query of the API has an index.

The plans are taken from a database with 40,000 papers and 20,000 searches. On a table of ten
rows PostgreSQL rightly ignores every index, so a small test would prove nothing. One category is
rare, as most of arXiv's are here: for a frequent one, walking through all papers is as good.
"""

from __future__ import annotations

from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from typing import Any
from uuid import UUID

import psycopg
import pytest
from sqlalchemy import URL, Select, func, select
from sqlalchemy.dialects import postgresql

from papershelf.db import searches
from papershelf.db.engine import psycopg_dsn
from papershelf.db.papers import newest_papers
from papershelf.db.tables import IN_FLIGHT, SUCCEEDED, Activation, DriftReport, Prediction, Search

type AnySelect = Select[*tuple[Any, ...]]

MIDDLE = datetime(2020, 1, 1, tzinfo=UTC)
SOME_ID = UUID("01900000-0000-7000-8000-000000000000")

FILL = """
INSERT INTO papers (arxiv_id, version, title, abstract, primary_category, categories,
                    published_at, updated_at)
SELECT '2401.' || lpad(n::text, 5, '0'), 1, 'Title', repeat('word ', 40), c, ARRAY[c], t, t
FROM generate_series(1, 40000) AS n,
     LATERAL (SELECT CASE n % 200 WHEN 0 THEN 'cs.CR' ELSE 'cs.LG' END AS c,
                     timestamptz '2015-01-01' + n * interval '2 hours' AS t);
INSERT INTO searches (query, sort_by, sort_order, max_results, request_key, status, created_at,
                      finished_at, total_results, papers_found, papers_new)
SELECT 'ti:' || n, 'relevance', 'descending', 10, md5(n::text), 'succeeded',
       t, t + interval '1 minute', 10, 10, 0
FROM generate_series(1, 20000) AS n,
     LATERAL (SELECT timestamptz '2015-01-01' + n * interval '2 hours' AS t);
INSERT INTO searches (query, sort_by, sort_order, max_results, request_key)
SELECT 'ti:waiting ' || n, 'relevance', 'descending', 10, md5('w' || n)
FROM generate_series(1, 50) AS n;
INSERT INTO search_papers (search_id, position, arxiv_id)
SELECT s.id, p, '2401.' || lpad((1 + (s.n * 7 + p) % 40000)::text, 5, '0')
FROM (SELECT id, row_number() OVER () AS n FROM searches WHERE status = 'succeeded' LIMIT 2000)
     AS s, generate_series(1, 50) AS p;
"""
MODEL = """
INSERT INTO models (code_version, parameters, train_from, train_until, train_papers,
    train_fingerprint, test_from, test_until, test_papers, metrics, reference, artifact,
    artifact_sha256, decision, decision_reason)
SELECT 'x', '{}', now(), now(), 1, 'x', now(), now(), 1, '{}', '{}', '\\x00',
    encode(sha256('\\x00'), 'hex'), 'promoted', 'x' FROM generate_series(1, 200);
INSERT INTO activations (model_id, kind, reason)
SELECT id, 'promotion', 'x' FROM models, generate_series(1, 20);
INSERT INTO predictions (model_id, text_sha256, words, known_words, category, probability)
SELECT id, 'x', 1, 1, 'cs.RO', 1 FROM models, generate_series(1, 100);
INSERT INTO drift_reports (model_id, window_from, window_until, papers, status, findings)
SELECT id, now(), now(), 1, 'ok', '{}' FROM models, generate_series(1, 50);
"""


@pytest.fixture(scope="module")
def filled(server: URL, template: str) -> Iterator[psycopg.Connection[Any]]:
    name = f"{template}_indexes"
    with psycopg.connect(psycopg_dsn(server), autocommit=True) as admin:
        admin.execute(f'CREATE DATABASE "{name}" TEMPLATE "{template}"'.encode())
        with psycopg.connect(psycopg_dsn(server.set(database=name)), autocommit=True) as database:
            database.execute(FILL.encode())
            database.execute(MODEL.encode())
            database.execute("ANALYZE")
            yield database
        admin.execute(f'DROP DATABASE "{name}" WITH (FORCE)'.encode())


def plan(database: psycopg.Connection[Any], query: AnySelect) -> list[dict[str, Any]]:
    """The nodes of the plan PostgreSQL chooses."""
    dialect = postgresql.dialect()  # type: ignore[no-untyped-call]
    sql = query.compile(dialect=dialect, compile_kwargs={"literal_binds": True})
    (row,) = database.execute(f"EXPLAIN (FORMAT JSON) {sql}".encode()).fetchall()
    nodes, waiting = [], [row[0][0]["Plan"]]
    while waiting:
        node = waiting.pop()
        nodes.append(node)
        waiting += node.get("Plans", [])
    return nodes


QUERIES: dict[str, tuple[AnySelect, str]] = {
    "first page of papers": (newest_papers(limit=21), "ix_papers_newest"),
    "a page from the middle": (
        newest_papers(after=(MIDDLE, "2401.00001"), limit=21),
        "ix_papers_newest",
    ),
    "papers of a period": (
        newest_papers(published_from=MIDDLE, published_until=MIDDLE + timedelta(days=30), limit=21),
        "ix_papers_newest",
    ),
    "papers of a category": (
        newest_papers(category="cs.CR", after=(MIDDLE, "2401.00001"), limit=21),
        "ix_papers_category_newest",
    ),
    "searches of a period": (
        searches.newest_searches(
            created_from=MIDDLE - timedelta(days=9), created_until=MIDDLE, limit=21
        ),
        "ix_searches_newest",
    ),
    "a later page of searches": (
        searches.newest_searches(after=(MIDDLE, SOME_ID), limit=21),
        "ix_searches_newest",
    ),
    "papers of a search": (searches.papers_of_search(SOME_ID, limit=21), "pk_search_papers"),
    "is this question waiting": (
        select(Search).where(Search.request_key == "x", IN_FLIGHT),
        "uq_searches_in_flight",
    ),
    "is there a fresh answer": (
        select(Search)
        .where(Search.request_key == "x", SUCCEEDED, Search.finished_at > MIDDLE)
        .order_by(Search.finished_at.desc())
        .limit(1),
        "ix_searches_fresh",
    ),
    "the next search to do": (searches.next_in_queue(), "ix_searches_queue"),
    "how long is the queue": (
        select(func.count()).select_from(Search).where(IN_FLIGHT),
        "ix_searches_queue",
    ),
    "which model is active": (
        select(Activation).order_by(Activation.id.desc()).limit(1),
        "pk_activations",
    ),
    "what did this model answer": (
        select(Prediction.known_words).where(Prediction.model_id == 7),
        "ix_predictions_model_time",
    ),
    "the last drift check": (
        select(DriftReport)
        .where(DriftReport.model_id == 7)
        .order_by(DriftReport.id.desc())
        .limit(1),
        "ix_drift_reports_model_newest",
    ),
}


@pytest.mark.parametrize("name", QUERIES)
def test_the_query_uses_its_index(filled: psycopg.Connection[Any], name: str) -> None:
    query, index = QUERIES[name]
    nodes = plan(filled, query)
    assert index in {node.get("Index Name") for node in nodes}
    # Rows come out of the index in the right order: nothing is read only to be thrown away.
    assert not {"Seq Scan", "Sort"} & {node["Node Type"] for node in nodes}


def test_no_index_is_idle(filled: psycopg.Connection[Any]) -> None:
    """An index that no query needs only slows down writing."""
    rows = filled.execute(
        "SELECT i.relname FROM pg_index x JOIN pg_class i ON i.oid = x.indexrelid"
        " WHERE NOT x.indisprimary AND i.relnamespace = 'public'::regnamespace"
    ).fetchall()
    used = {index for _, index in QUERIES.values()}
    # This one is a rule, "a paper once per search", and serves the foreign key of papers.
    assert {name for (name,) in rows} - used == {"uq_search_papers_arxiv_id_search_id"}
