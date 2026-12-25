"""Every error has the same shape: problem details, RFC 9457.

``type`` is what a program should look at. It is also an address: ``GET`` it, and the service
explains the problem.
"""

from __future__ import annotations

import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from http import HTTPStatus
from typing import Any, Final

from fastapi.exceptions import RequestValidationError
from pydantic import BaseModel, Field
from starlette.exceptions import HTTPException
from starlette.requests import Request
from starlette.responses import JSONResponse

logger = logging.getLogger(__name__)

MEDIA_TYPE = "application/problem+json"


@dataclass(frozen=True, slots=True)
class Kind:
    """A kind of problem: what it is called and what one can do about it."""

    status: HTTPStatus
    title: str
    meaning: str


KINDS: Final[Mapping[str, Kind]] = {
    "invalid-request": Kind(
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "The request is not valid",
        "A field is missing, has the wrong form or is out of range. `errors` says which one.",
    ),
    "unreadable-text": Kind(
        HTTPStatus.UNPROCESSABLE_ENTITY,
        "The model knows none of these words",
        "The model has learnt from English titles and abstracts. It does not guess when it"
        " recognises nothing.",
    ),
    "not-found": Kind(
        HTTPStatus.NOT_FOUND, "Not found", "There is nothing at this address, or not yet."
    ),
    "method-not-allowed": Kind(
        HTTPStatus.METHOD_NOT_ALLOWED,
        "This address does not support the method",
        "The `Allow` header lists the methods it supports.",
    ),
    "too-large": Kind(
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        "The request is too large",
        "A title and an abstract fit into a few kilobytes.",
    ),
    "queue-full": Kind(
        HTTPStatus.SERVICE_UNAVAILABLE,
        "Too many searches are waiting",
        "arXiv allows one request every three seconds, so a long queue takes long to empty."
        " `Retry-After` says when to try again.",
    ),
    "no-active-model": Kind(
        HTTPStatus.SERVICE_UNAVAILABLE,
        "No model has been released yet",
        "This is normal for the first seconds of a new installation, while the first model is"
        " being trained.",
    ),
    "database-unavailable": Kind(
        HTTPStatus.SERVICE_UNAVAILABLE,
        "The database does not answer",
        "Nothing was changed. The same request can be sent again.",
    ),
    "timed-out": Kind(
        HTTPStatus.GATEWAY_TIMEOUT,
        "The request took too long",
        "The service gives up after a fixed time instead of keeping the caller waiting.",
    ),
    "internal-error": Kind(
        HTTPStatus.INTERNAL_SERVER_ERROR,
        "Something went wrong in the service",
        "This is a bug. The log has the details under the `request_id`.",
    ),
}
_BY_STATUS = {404: "not-found", 405: "method-not-allowed", 413: "too-large"}


class FieldError(BaseModel):
    """One thing that is wrong with a request."""

    where: str = Field(examples=["body.max_results"])
    message: str = Field(examples=["Input should be less than or equal to 1000"])


class ProblemOut(BaseModel):
    """Problem details as RFC 9457 defines them, with a request id to search the log for."""

    type: str = Field(examples=["/problems/invalid-request"])
    title: str = Field(examples=["The request is not valid"])
    status: int = Field(examples=[422])
    detail: str = Field(examples=["1 field is not valid"])
    instance: str = Field(examples=["/v1/searches"], description="The path that was requested")
    request_id: str = Field(examples=["0c3f1c1e6a3f4c0e8f6f5f0d3f1b2a4c"])
    errors: list[FieldError] | None = Field(default=None, description="Only for invalid requests")


class ProblemKind(BaseModel):
    """The explanation of a problem type."""

    type: str = Field(examples=["/problems/queue-full"])
    title: str
    status: int
    meaning: str


class Problem(Exception):
    """Raise this anywhere in a request to answer with a problem."""

    def __init__(self, code: str, detail: str, *, retry_after: int | None = None) -> None:
        super().__init__(detail)
        self.code = code
        self.detail = detail
        self.retry_after = retry_after


def response(
    *,
    code: str,
    detail: str,
    path: str,
    request_id: str,
    retry_after: int | None = None,
    errors: Sequence[FieldError] | None = None,
    headers: Mapping[str, str] | None = None,
) -> JSONResponse:
    """The problem as an HTTP response."""
    kind = KINDS[code]
    body = ProblemOut(
        type=f"/problems/{code}",
        title=kind.title,
        status=kind.status,
        detail=detail,
        instance=path,
        request_id=request_id,
        errors=list(errors) if errors else None,
    )
    extra = {"Retry-After": str(retry_after)} if retry_after is not None else {}
    return JSONResponse(
        body.model_dump(exclude_none=True),
        status_code=kind.status,
        media_type=MEDIA_TYPE,
        headers={**(headers or {}), **extra},
    )


async def on_problem(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, Problem)  # noqa: S101 - registered for this class only
    return response(
        code=error.code,
        detail=error.detail,
        retry_after=error.retry_after,
        path=request.url.path,
        request_id=request.state.request_id,
    )


async def on_invalid_request(request: Request, error: Exception) -> JSONResponse:
    assert isinstance(error, RequestValidationError)  # noqa: S101 - registered for it only
    errors = [
        FieldError(where=".".join(str(part) for part in e["loc"]), message=e["msg"])
        for e in error.errors()
    ]
    return response(
        code="invalid-request",
        detail=f"{len(errors)} {'field is' if len(errors) == 1 else 'fields are'} not valid",
        errors=errors,
        path=request.url.path,
        request_id=request.state.request_id,
    )


async def on_http_exception(request: Request, error: Exception) -> JSONResponse:
    """What the framework itself raises: unknown addresses, wrong methods, large bodies."""
    assert isinstance(error, HTTPException)  # noqa: S101 - registered for this class only
    code = _BY_STATUS.get(error.status_code, "invalid-request")
    return response(
        code=code,
        detail=KINDS[code].title if code != "invalid-request" else str(error.detail),
        path=request.url.path,
        request_id=request.state.request_id,
        headers=error.headers,
    )


async def on_database_error(request: Request, error: Exception) -> JSONResponse:
    logger.error("the database does not answer", extra={"error": str(error)})
    return response(
        code="database-unavailable",
        detail="The database did not answer in time",
        retry_after=5,
        path=request.url.path,
        request_id=request.state.request_id,
    )


def documented(*codes: str) -> dict[int | str, dict[str, Any]]:
    """The ``responses`` of a route for OpenAPI, one example for each problem it can answer."""
    result: dict[int | str, dict[str, Any]] = {}
    for code in codes:
        kind = KINDS[code]
        entry = result.setdefault(
            int(kind.status),
            {"model": ProblemOut, "description": kind.title, "content": {MEDIA_TYPE: {}}},
        )
        examples = entry["content"][MEDIA_TYPE].setdefault("examples", {})
        examples[code] = {
            "value": {
                "type": f"/problems/{code}",
                "title": kind.title,
                "status": int(kind.status),
                "detail": kind.meaning,
                "instance": "/v1/...",
                "request_id": "0c3f1c1e6a3f4c0e8f6f5f0d3f1b2a4c",
            }
        }
    return result
