"""The schema: complete, reversible, and safe to apply from two places at once."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import psycopg
from alembic import command
from sqlalchemy import URL

from papershelf.db.engine import psycopg_dsn
from papershelf.db.migrate import alembic_config, newest_revision, upgrade


def tables(url: URL) -> set[str]:
    with psycopg.connect(psycopg_dsn(url)) as connection:
        rows = connection.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        return {name for (name,) in rows}


def test_the_migrations_and_the_tables_in_the_code_agree(database_url: URL) -> None:
    """Fails when somebody changes ``tables.py`` and forgets the migration."""
    command.check(alembic_config(database_url))


def test_down_and_up_again(database_url: URL) -> None:
    before = tables(database_url)
    command.downgrade(alembic_config(database_url), "base")
    assert tables(database_url) == {"alembic_version"}
    upgrade(database_url)
    assert tables(database_url) == before


def test_migrating_twice_changes_nothing(database_url: URL) -> None:
    before = tables(database_url)
    upgrade(database_url)
    assert tables(database_url) == before


def test_two_migrations_at_once(empty_database_url: URL) -> None:
    """Without the lock, both would create the same tables and one would fail."""
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(upgrade, [empty_database_url] * 4))
    assert "papers" in tables(empty_database_url)
    with psycopg.connect(psycopg_dsn(empty_database_url)) as connection:
        versions = connection.execute("SELECT version_num FROM alembic_version").fetchall()
    assert versions == [(newest_revision(),)]
