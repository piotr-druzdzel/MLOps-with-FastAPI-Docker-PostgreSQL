"""Bring the schema up to date. Runs once, before the service starts."""

from __future__ import annotations

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncSession


def alembic_config(url: URL | None = None) -> Config:
    config = Config()
    config.set_main_option("script_location", "papershelf:db/migrations")
    config.attributes["url"] = url
    return config


def upgrade(url: URL) -> None:
    """Apply every migration that is missing. Does nothing if there is none."""
    command.upgrade(alembic_config(url), "head")


def newest_revision() -> str | None:
    """The revision this version of the code was written for."""
    return ScriptDirectory.from_config(alembic_config()).get_current_head()


async def present_revision(session: AsyncSession) -> str | None:
    """The revision the database is at, or nothing if it has never been migrated."""
    if await session.scalar(text("SELECT to_regclass('alembic_version')")) is None:
        return None
    revision: str | None = await session.scalar(text("SELECT version_num FROM alembic_version"))
    return revision
