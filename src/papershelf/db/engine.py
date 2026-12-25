"""Connections: one place that decides how long anything may wait for the database."""

from __future__ import annotations

from dataclasses import dataclass

from sqlalchemy import URL
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from papershelf.config import Settings


@dataclass(frozen=True, slots=True)
class Database:
    """An engine and the factory of its sessions."""

    engine: AsyncEngine
    session: async_sessionmaker[AsyncSession]

    async def close(self) -> None:
        await self.engine.dispose()


def connect(settings: Settings, *, program: str, statement_seconds: float = 5.0) -> Database:
    """A pool of connections that fail fast instead of waiting forever.

    ``program`` shows up in ``pg_stat_activity``, so one can see who runs a query.
    """
    engine = create_async_engine(
        settings.sqlalchemy_url,
        pool_size=settings.database_pool_size,
        max_overflow=0,
        pool_timeout=5,
        pool_pre_ping=True,
        connect_args={
            "connect_timeout": 5,
            "application_name": program,
            "options": f"-c statement_timeout={statement_seconds * 1000:.0f}",
        },
    )
    return Database(engine, async_sessionmaker(engine, expire_on_commit=False))


def psycopg_dsn(url: URL) -> str:
    """The same address in the form that ``psycopg`` itself understands."""
    return url.set(drivername="postgresql").render_as_string(hide_password=False)
