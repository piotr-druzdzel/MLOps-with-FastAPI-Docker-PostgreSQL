"""How Alembic connects, and what it compares the database with."""

from __future__ import annotations

from alembic import context
from sqlalchemy import NullPool, create_engine, text

from papershelf.config import get_settings
from papershelf.db.locks import MIGRATION_LOCK
from papershelf.db.tables import Base


def migrate() -> None:
    url = context.config.attributes.get("url") or get_settings().sqlalchemy_url
    with create_engine(url, poolclass=NullPool).connect() as connection:
        context.configure(
            connection=connection, target_metadata=Base.metadata, compare_server_default=True
        )
        # PostgreSQL runs DDL in transactions: either every pending migration is applied or none.
        with context.begin_transaction():
            # If two of these run at once, the second waits and then finds nothing left to do.
            connection.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": MIGRATION_LOCK})
            context.run_migrations()


migrate()
