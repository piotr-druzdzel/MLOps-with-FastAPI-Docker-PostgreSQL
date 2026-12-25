"""Around every request: a limit on its size and time, a line in the log and a count."""

from __future__ import annotations

import asyncio
import logging
import re
import time
import uuid
from http import HTTPStatus

from prometheus_client import Counter, Gauge, Histogram
from starlette.datastructures import Headers, MutableHeaders
from starlette.exceptions import HTTPException
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from papershelf.api import problems
from papershelf.log import request_id as current_request_id

logger = logging.getLogger("papershelf.request")

REQUESTS = Counter("papershelf_http_requests", "Requests", ["method", "route", "status"])
DURATION = Histogram(
    "papershelf_http_request_seconds",
    "Time until the response was sent",
    ["method", "route"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 10),
)
PREDICTIONS = Counter("papershelf_predictions", "Predictions", ["model", "category"])
ACTIVE_MODEL = Gauge("papershelf_active_model", "Number of the model that answers, 0 for none")
MODEL_LOAD_FAILURES = Counter("papershelf_model_load_failures", "Models that could not be loaded")
SEARCHES = Gauge("papershelf_searches", "Searches in the database", ["status"])
ARXIV_REQUESTS = Gauge("papershelf_arxiv_requests", "Requests sent to arXiv", ["outcome"])
PAPERS = Gauge("papershelf_papers", "Papers in the database")

_USABLE_ID = re.compile(r"[A-Za-z0-9._-]{8,64}")
_QUIET = {"/health/live", "/health/ready", "/metrics"}


class Observe:
    """The outermost layer. Whatever happens inside, the caller gets an answer with an id."""

    def __init__(self, app: ASGIApp, *, seconds: float, max_body_size: int) -> None:
        self.app = app
        self.seconds = seconds
        self.max_body_size = max_body_size

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        headers = Headers(scope=scope)
        given = headers.get("x-request-id", "")
        request_id = given if _USABLE_ID.fullmatch(given) else uuid.uuid4().hex
        scope.setdefault("state", {})["request_id"] = request_id
        token = current_request_id.set(request_id)
        started, status, received = time.perf_counter(), 0, 0

        async def receive_within_limit() -> Message:
            nonlocal received
            message = await receive()
            received += len(message.get("body", b""))
            if received > self.max_body_size:
                raise HTTPException(HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
            return message

        async def send_with_id(message: Message) -> None:
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            await send(message)

        code = None
        try:
            declared = headers.get("content-length", "")
            if declared.isdecimal() and int(declared) > self.max_body_size:
                code = "too-large"  # Answered before a byte of it is read
            else:
                async with asyncio.timeout(self.seconds):
                    await self.app(scope, receive_within_limit, send_with_id)
        except TimeoutError:
            code = "timed-out"
        except Exception:
            logger.exception("unhandled error")
            code = "internal-error"
        if code is not None and status == 0:
            answer = problems.response(
                code=code,
                detail=problems.KINDS[code].title,
                path=scope["path"],
                request_id=request_id,
            )
            await answer(scope, receive, send_with_id)

        # The pattern, not the path: one time series per route and not one per paper.
        route = getattr(scope.get("route"), "path", "unknown")
        seconds = time.perf_counter() - started
        REQUESTS.labels(scope["method"], route, str(status)).inc()
        DURATION.labels(scope["method"], route).observe(seconds)
        if route not in _QUIET or status >= 500:
            logger.info(
                "request",
                extra={
                    "method": scope["method"],
                    "path": scope["path"],
                    "route": route,
                    "status": status,
                    "milliseconds": round(seconds * 1000, 1),
                },
            )
        current_request_id.reset(token)
