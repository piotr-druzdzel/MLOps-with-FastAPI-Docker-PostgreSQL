"""Put the service together."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress

from fastapi import FastAPI
from fastapi.exceptions import RequestValidationError
from fastapi.responses import RedirectResponse
from sqlalchemy.exc import InterfaceError, OperationalError
from sqlalchemy.exc import TimeoutError as PoolTimeout
from starlette.exceptions import HTTPException

from papershelf import __version__
from papershelf.api import problems
from papershelf.api.observe import Observe
from papershelf.api.routes import operations, v1
from papershelf.api.serving import Serving
from papershelf.config import Settings, get_settings
from papershelf.db.engine import connect

logger = logging.getLogger(__name__)

MAX_BODY_SIZE = 64 * 1024
REQUEST_SECONDS = 15.0

DESCRIPTION = """
Search arXiv, keep what it finds, and ask a model where a paper belongs.

1. `POST /v1/searches` queues a search. A worker sends it to arXiv, never faster than one request
   every three seconds.
2. `GET /v1/papers` pages through everything stored so far.
3. `POST /v1/predictions` names the category of a title and an abstract, and the words behind it.

Errors are problem details (RFC 9457). Thank you to arXiv for use of its open access
interoperability.
"""


def create_app(settings: Settings | None = None) -> FastAPI:
    """The application. Tests pass their own settings, uvicorn passes none."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        database = connect(settings, program="papershelf api")
        serving = Serving(database)
        app.state.settings, app.state.database, app.state.serving = settings, database, serving
        watcher = asyncio.create_task(serving.watch(settings.model_refresh_seconds))
        yield
        watcher.cancel()
        with suppress(asyncio.CancelledError):
            await watcher
        await database.close()

    app = FastAPI(
        title="Papershelf",
        version=__version__,
        description=DESCRIPTION,
        lifespan=lifespan,
        # The operation id is the name of the function: generated clients get readable methods.
        generate_unique_id_function=lambda route: route.name,
        license_info={"name": "MIT", "identifier": "MIT"},
        openapi_tags=[
            {"name": "Searches", "description": "Ask arXiv, later read the answer"},
            {"name": "Papers", "description": "Everything stored so far"},
            {"name": "Predictions", "description": "The model and its answers"},
            {"name": "Operations", "description": "For the platform, not for users"},
        ],
    )
    app.add_middleware(Observe, seconds=REQUEST_SECONDS, max_body_size=MAX_BODY_SIZE)
    app.add_exception_handler(problems.Problem, problems.on_problem)
    app.add_exception_handler(RequestValidationError, problems.on_invalid_request)
    app.add_exception_handler(HTTPException, problems.on_http_exception)
    # Only what may pass by itself: a lost connection, a statement or a pool that took too long.
    for passing in (OperationalError, InterfaceError, PoolTimeout):
        app.add_exception_handler(passing, problems.on_database_error)
    app.include_router(v1)
    app.include_router(operations)

    @app.get("/", include_in_schema=False)
    async def home() -> RedirectResponse:
        return RedirectResponse("/docs")

    return app
