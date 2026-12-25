"""Ask arXiv for one page of results, and keep asking when the failure looks temporary."""

from __future__ import annotations

import logging
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime

import httpx

from papershelf.arxiv.atom import ArxivError, NotAnAtomFeed, Page, parse_feed
from papershelf.arxiv.slot import RequestSlot
from papershelf.config import Settings

logger = logging.getLogger(__name__)

LONGEST_PAUSE = 120.0
"""If arXiv asks for a longer break than this, a search fails instead of waiting for it."""


class ArxivRefused(Exception):
    """arXiv understood the request and rejects it. Asking again would not help."""


class ArxivUnavailable(Exception):
    """arXiv did not give a usable answer, even after several attempts."""


class _TryAgain(Exception):
    """One failed attempt. ``pause`` is how long arXiv asked to be left alone, if it did."""

    def __init__(self, outcome: str, pause: float | None = None) -> None:
        super().__init__(outcome)
        self.outcome = outcome
        self.pause = pause


class ArxivClient:
    """The arXiv API, one page at a time, never faster than its terms of use allow."""

    def __init__(self, settings: Settings, slot: RequestSlot, http: httpx.AsyncClient) -> None:
        self._url = settings.arxiv_url
        self._interval = settings.arxiv_interval_seconds
        self._attempts = settings.arxiv_attempts
        self._slot = slot
        self._http = http

    async def page(
        self, query: str, *, sort_by: str, sort_order: str, start: int, size: int
    ) -> Page:
        """Results ``start`` to ``start + size`` of a query."""
        params: dict[str, str | int] = {
            "search_query": query,
            "start": start,
            "max_results": size,
            "sortBy": sort_by,
            "sortOrder": sort_order,
        }
        outcome = "no attempt"
        for attempt in range(self._attempts):
            async with self._slot.turn() as turn:
                try:
                    page = await self._ask(params)
                    turn.outcome = "ok"
                    return page
                except ArxivRefused:
                    turn.outcome = "refused"
                    raise
                except _TryAgain as failure:
                    # The pause is shared: when arXiv tells one worker to slow down, all of them
                    # do. There is no jitter, because only one of them can be asking anyway.
                    turn.pause = failure.pause or self._interval * 2 ** (attempt + 1)
                    turn.outcome = outcome = failure.outcome
            logger.warning(
                "arXiv gave no usable answer",
                extra={"outcome": outcome, "attempt": attempt + 1, "pause": turn.pause},
            )
            if turn.pause > LONGEST_PAUSE:
                break
        raise ArxivUnavailable(f"arXiv gave no usable answer, last outcome: {outcome}")

    async def _ask(self, params: dict[str, str | int]) -> Page:
        try:
            response = await self._http.get(self._url, params=params)
        except httpx.TimeoutException as error:
            raise _TryAgain("timeout") from error
        except httpx.TransportError as error:
            raise _TryAgain("connection_error") from error

        if response.status_code == httpx.codes.TOO_MANY_REQUESTS or response.is_server_error:
            raise _TryAgain(f"http_{response.status_code}", _retry_after(response))
        try:
            page = parse_feed(response.content)
        except ArxivError as error:
            raise ArxivRefused(str(error)) from error
        except NotAnAtomFeed as error:
            if response.is_client_error:
                raise ArxivRefused(f"arXiv answered with HTTP {response.status_code}") from error
            raise _TryAgain("not_atom") from error

        # Now and then arXiv says there are results and sends none. That is not the end of the
        # list, and must not be stored as one.
        if not page.papers and page.total > int(params["start"]):
            raise _TryAgain("empty_page")
        return page


def _retry_after(response: httpx.Response) -> float | None:
    """The ``Retry-After`` header in seconds. It is either a number or a date."""
    value = response.headers.get("Retry-After", "").strip()
    if value.isdigit():
        return float(value)
    try:
        seconds = (parsedate_to_datetime(value) - datetime.now(UTC)).total_seconds()
    except (TypeError, ValueError):
        return None
    return max(0.0, seconds)
