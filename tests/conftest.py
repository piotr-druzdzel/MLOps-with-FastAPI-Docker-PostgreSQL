"""A real PostgreSQL for the tests, and a fresh copy of the schema for each of them."""

from __future__ import annotations

import asyncio
import os
import socket
import threading
import time
import uuid
from collections.abc import AsyncIterator, Coroutine, Iterator
from contextlib import asynccontextmanager, contextmanager, suppress

import httpx
import psycopg
import pytest
import uvicorn
from sqlalchemy import URL, make_url
from testcontainers.community.postgres import PostgresContainer

from fake_arxiv import FakeArxiv
from papershelf.api.app import create_app
from papershelf.config import Settings
from papershelf.db.engine import Database, connect, psycopg_dsn
from papershelf.db.migrate import upgrade

POSTGRES_IMAGE = "postgres:18.7-alpine3.24"  # The same as in compose.yaml


@pytest.fixture(scope="session")
def anyio_backend() -> str:
    return "asyncio"


@pytest.fixture(scope="session")
def server() -> Iterator[URL]:
    """The PostgreSQL of ``PAPERSHELF_TEST_DATABASE_URL`` (CI), or a throw-away container."""
    if given := os.environ.get("PAPERSHELF_TEST_DATABASE_URL"):
        yield make_url(given)
        return
    container = PostgresContainer(POSTGRES_IMAGE, driver="psycopg").with_command(
        "postgres -c fsync=off -c full_page_writes=off"
    )
    with container as running:
        yield make_url(running.get_connection_url())


@pytest.fixture(scope="session")
def template(server: URL) -> str:
    """A database with the migrated schema. Copying it takes a fraction of migrating again."""
    name = f"papershelf_template_{uuid.uuid4().hex[:8]}"
    _admin(server, f'CREATE DATABASE "{name}"')
    upgrade(server.set(database=name))
    return name


@contextmanager
def fresh_database(server: URL, template: str) -> Iterator[URL]:
    name = f"papershelf_test_{uuid.uuid4().hex[:8]}"
    _admin(server, f'CREATE DATABASE "{name}" TEMPLATE "{template}"')
    yield server.set(database=name)
    _admin(server, f'DROP DATABASE "{name}" WITH (FORCE)')


@pytest.fixture
def database_url(server: URL, template: str) -> Iterator[URL]:
    with fresh_database(server, template) as url:
        yield url


def _admin(server: URL, statement: str) -> None:
    with psycopg.connect(psycopg_dsn(server), autocommit=True) as connection:
        connection.execute(statement.encode())


@pytest.fixture
def arxiv() -> Iterator[FakeArxiv]:
    with FakeArxiv() as fake:
        yield fake


@pytest.fixture
def empty_database_url(server: URL) -> Iterator[URL]:
    """A database that has never been migrated."""
    with fresh_database(server, "template1") as url:
        yield url


def local_settings(database_url: URL, arxiv_url: str) -> Settings:
    """Everything as in production, with an arXiv that is local and may be asked more often."""
    return Settings(
        database_url=database_url.render_as_string(hide_password=False),
        database_pool_size=5,
        arxiv_url=arxiv_url,
        arxiv_interval_seconds=0.05,
        arxiv_timeout_seconds=2,
        arxiv_page_size=20,
        worker_poll_seconds=0.02,
        model_refresh_seconds=0.05,
    )


@pytest.fixture
def settings(database_url: URL, arxiv: FakeArxiv) -> Settings:
    return local_settings(database_url, arxiv.url)


@pytest.fixture
async def database(settings: Settings) -> AsyncIterator[Database]:
    db = connect(settings, program="tests")
    yield db
    await db.close()


@pytest.fixture
async def client(settings: Settings) -> AsyncIterator[httpx.AsyncClient]:
    """The service in this process, with everything but the network."""
    app = create_app(settings)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app, raise_app_exceptions=False),
            base_url="http://papershelf",
        ) as http,
    ):
        yield http


@asynccontextmanager
async def background(work: Coroutine[None, None, None]) -> AsyncIterator[asyncio.Task[None]]:
    """Run something next to the test, and wait at the end until it has really stopped.

    A task that is only cancelled may still hold a connection when the test is over.
    """
    task = asyncio.create_task(work)
    yield task
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task


@contextmanager
def outage(settings: Settings) -> Iterator[None]:
    """The database accepts nobody, and everybody who was connected is thrown out."""
    url = settings.sqlalchemy_url
    with psycopg.connect(psycopg_dsn(url.set(database="postgres")), autocommit=True) as admin:
        admin.execute(f'ALTER DATABASE "{url.database}" ALLOW_CONNECTIONS false'.encode())
        admin.execute(
            "SELECT pg_terminate_backend(pid) FROM pg_stat_activity WHERE datname = %s",
            [url.database],
        )
        yield
        admin.execute(f'ALTER DATABASE "{url.database}" ALLOW_CONNECTIONS true'.encode())


@contextmanager
def running_service(settings: Settings) -> Iterator[str]:
    """The service behind uvicorn on a free port, as in a container. Gives its address."""
    listener = socket.create_server(("127.0.0.1", 0))
    server = uvicorn.Server(uvicorn.Config(create_app(settings), log_config=None, lifespan="on"))
    thread = threading.Thread(target=server.run, kwargs={"sockets": [listener]})
    thread.start()
    while not server.started and thread.is_alive():
        time.sleep(0.01)
    try:
        yield f"http://127.0.0.1:{listener.getsockname()[1]}"
    finally:
        server.should_exit = True
        thread.join()
