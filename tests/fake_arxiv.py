"""A small stand-in for the arXiv API, so that no test needs the network.

It answers in arXiv's format from a list of invented papers, misbehaves on demand in the ways
the real one does, and writes down when each request came and how many were open at the same
time. That log is how the tests know whether arXiv's limits are respected: they ask the server,
not the client.

Runs inside a test, or on its own in the compose stack of the end-to-end test:
``python fake_arxiv.py 8080``.
"""

from __future__ import annotations

import json
import re
import sys
import threading
import time
from collections import deque
from contextlib import suppress
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime, timedelta
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlsplit
from xml.sax.saxutils import escape

# Invented papers: (category, cross-lists, title, abstract).
TOPICS = [
    (
        "cs.RO",
        ["cs.AI"],
        "Grasp planning for a two-finger gripper in cluttered bins",
        "We present a grasp planner for robot arms that pick parts from a bin. The robot plans"
        " collision-free trajectories for its gripper and was tested on a real manipulator.",
    ),
    (
        "cs.CR",
        ["cs.SE"],
        "Detecting malware families from the order of system calls",
        "Attackers repack malware to evade signatures. We detect malicious software from the"
        " order of its system calls and measure robustness against an adaptive attacker.",
    ),
    (
        "quant-ph",
        [],
        "Error mitigation for shallow circuits on noisy qubits",
        "We study entanglement and decoherence in circuits of superconducting qubits and give a"
        " protocol that mitigates gate errors without additional quantum hardware.",
    ),
    (
        "cs.DB",
        ["cs.LG"],
        "Learned join ordering for analytical queries",
        "Query optimizers pick join orders from cardinality estimates. We learn join orders from"
        " past SQL workloads and reduce the run time of a relational database benchmark.",
    ),
]


@dataclass(slots=True)
class Request:
    """What the server saw of one request. Times are seconds since the server started."""

    started: float
    finished: float = 0.0
    open_connections: int = 1
    user_agent: str = ""
    parameters: dict[str, str] = field(default_factory=dict)
    trick: str = ""


def invented_papers(count: int) -> list[str]:
    """Entries, newest first, one per hour. Every fifth paper is in its second version."""
    newest = datetime(2026, 12, 1, 12, 0, tzinfo=UTC)
    entries = []
    for number in range(count):
        category, cross, title, abstract = TOPICS[number % len(TOPICS)]
        published = newest - timedelta(hours=number)
        version = 2 if number % 5 == 0 else 1
        entries.append(
            entry(
                arxiv_id=f"2612.{90000 + number}",
                version=version,
                title=f"{title}, part {number + 1}",
                abstract=abstract,
                categories=[category, *cross],
                published=published,
                updated=published + timedelta(minutes=30 * (version - 1)),
            )
        )
    return entries


def entry(
    *,
    arxiv_id: str,
    version: int,
    title: str,
    abstract: str,
    categories: list[str],
    published: datetime,
    updated: datetime,
) -> str:
    listed = "".join(
        f'<category term="{escape(c)}" scheme="http://arxiv.org/schemas/atom"/>' for c in categories
    )
    return f"""  <entry>
    <id>http://arxiv.org/abs/{arxiv_id}v{version}</id>
    <title>{escape(title)}</title>
    <updated>{updated:%Y-%m-%dT%H:%M:%SZ}</updated>
    <summary>  {escape(abstract)}</summary>
    {listed}
    <published>{published:%Y-%m-%dT%H:%M:%SZ}</published>
    <arxiv:primary_category term="{escape(categories[0])}"/>
    <author><name>Ada Example</name></author>
  </entry>
"""


def feed(entries: list[str], *, total: int, start: int = 0) -> bytes:
    return f"""<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns:opensearch="http://a9.com/-/spec/opensearch/1.1/" \
xmlns:arxiv="http://arxiv.org/schemas/atom" xmlns="http://www.w3.org/2005/Atom">
  <id>https://arxiv.org/api/example</id>
  <title>arXiv Query</title>
  <opensearch:itemsPerPage>{len(entries)}</opensearch:itemsPerPage>
  <opensearch:totalResults>{total}</opensearch:totalResults>
  <opensearch:startIndex>{start}</opensearch:startIndex>
{"".join(entries)}</feed>
""".encode()


def error_feed(message: str) -> bytes:
    return feed(
        [
            f"""  <entry>
    <id>https://arxiv.org/api/errors#example</id>
    <title>Error</title>
    <summary>{escape(message)}</summary>
    <author><name>arXiv api core</name></author>
  </entry>
"""
        ],
        total=1,
    )


class FakeArxiv(ThreadingHTTPServer):
    """``script`` holds what to do with the next requests. When it is empty, answers are normal.

    Known tricks: ``429``, ``503`` (both with ``Retry-After``), ``500``, ``403``, ``empty``,
    ``html``, ``cut`` (half an answer), ``drop`` (closes the connection without one). An empty
    string is no trick.
    """

    daemon_threads = False  # so that closing the server waits for the answers still on their way

    def __init__(self, port: int = 0, *, papers: int = 60, delay: float = 0.0) -> None:
        # "" listens on every interface, which the container needs; tests use a random port.
        super().__init__(("", port), _Handler)
        self.papers = invented_papers(papers)
        self.delay = delay
        self.retry_after = "1"
        self.script: deque[str] = deque()
        self.log: list[Request] = []
        self.first_request = threading.Event()
        self.closing = threading.Event()
        self.lock = threading.Lock()
        self.open = 0
        self.born = time.monotonic()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.server_address[1]}/api/query"

    def __enter__(self) -> FakeArxiv:
        # The interval is how long shutdown() may take, not how fast requests are served.
        threading.Thread(target=self.serve_forever, args=(0.01,), daemon=True).start()
        return self

    def __exit__(self, *_: object) -> None:
        self.closing.set()
        self.shutdown()
        self.server_close()


class _Handler(BaseHTTPRequestHandler):
    server: FakeArxiv

    def do_GET(self) -> None:
        address = urlsplit(self.path)
        if address.path == "/log":
            with self.server.lock:
                body = json.dumps([asdict(request) for request in self.server.log]).encode()
            return self._send(200, body, "application/json")
        parameters = {key: values[0] for key, values in parse_qs(address.query).items()}
        with self.server.lock:
            self.server.open += 1
            request = Request(
                started=time.monotonic() - self.server.born,
                open_connections=self.server.open,
                user_agent=self.headers.get("User-Agent", ""),
                parameters=parameters,
            )
            self.server.log.append(request)
            trick = request.trick = self.server.script.popleft() if self.server.script else ""
        self.server.first_request.set()
        try:
            self.server.closing.wait(self.server.delay)
            with suppress(ConnectionError):  # the client may have gone by now
                self._answer(parameters, trick)
        finally:
            with self.server.lock:
                self.server.open -= 1
                request.finished = time.monotonic() - self.server.born

    def _answer(self, parameters: dict[str, str], trick: str) -> None:
        query = parameters.get("search_query", "")
        start, size = int(parameters.get("start", 0)), int(parameters.get("max_results", 10))
        found = [] if "nothing" in query else self.server.papers
        if category := re.search(r"cat:([\w.-]+)", query):
            found = [p for p in found if f'primary_category term="{category[1]}"' in p]
        normal = feed(found[start : start + size], total=len(found), start=start)

        if trick in {"429", "503"}:
            self._send(int(trick), b"Rate exceeded.", "text/plain", self.server.retry_after)
        elif trick == "500":
            self._send(500, error_feed("The server encountered an internal error"))
        elif trick == "403":
            self._send(403, b"<html><body>Forbidden</body></html>", "text/html")
        elif trick == "empty":
            self._send(200, feed([], total=len(found), start=start))
        elif trick == "html":
            self._send(200, b"<html><body>Down for maintenance</body></html>", "text/html")
        elif trick == "cut":
            self._send(200, normal[: len(normal) // 2])
        elif trick == "drop":
            self.connection.close()
        elif query.count("(") != query.count(")"):
            self._send(400, error_feed(f"Invalid query string: '{query}'"))
        else:
            self._send(200, normal)

    def _send(
        self,
        status: int,
        body: bytes,
        content_type: str = "application/atom+xml",
        retry_after: str | None = None,
    ) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        if retry_after is not None:
            self.send_header("Retry-After", retry_after)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: object) -> None:
        """Stay silent: the log above is the one that counts."""


if __name__ == "__main__":
    FakeArxiv(int(sys.argv[1])).serve_forever()
