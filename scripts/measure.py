"""Measurements of the running system for the README. They need Docker.

    uv run python scripts/measure.py stack    # image sizes, start time, requests and answers
    uv run python scripts/measure.py life     # one model after the other, from 2022 to now
    uv run python scripts/measure.py today    # the papers of the last four weeks, from arXiv
    uv run python scripts/measure.py load     # requests per second
    uv run python scripts/measure.py limit    # four workers in front of a stand-in for arXiv
    uv run python scripts/measure.py pages    # keyset against OFFSET in a million papers
    uv run python scripts/measure.py docs     # a picture of the API documentation, needs Chrome

Each one writes a file in ``results/``, except ``docs``. ``stack`` sends one request to arXiv and
``today`` about forty. arXiv asks its users not to repeat a query on the same day.
"""

from __future__ import annotations

import asyncio
import base64
import json
import os
import shlex
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from itertools import islice, pairwise
from pathlib import Path
from typing import Any, NamedTuple

import httpx
import psycopg
from sqlalchemy import make_url
from sqlalchemy.dialects import postgresql

from common import SEED, machine, save, throw_away_postgres
from papershelf.categories import CATEGORIES
from papershelf.config import Settings
from papershelf.db.engine import connect, psycopg_dsn
from papershelf.db.migrate import upgrade
from papershelf.db.papers import newest_papers
from papershelf.db.searches import Question, ask
from papershelf.ml.model import TextModel, best_categories
from papershelf.ml.scores import count, f1_gain
from papershelf.seed import read_seed
from stack import ROOT, Stack, finished_search, wait_for

# --- Images, start, requests ------------------------------------------------------------------

API = "localhost:18000"
STARTS = 3


def _start(stack: Stack) -> dict[str, float]:
    """From empty volumes: seconds until the API is ready, until its first model answers, and
    until ``docker compose up --wait`` returns."""
    stack.remove()
    began = time.perf_counter()

    def passed() -> float:
        return round(time.perf_counter() - began, 1)

    def command() -> float:
        stack.compose("up", "--wait")
        return passed()

    def answers(http: httpx.Client, path: str) -> bool | None:
        try:
            return http.get(path).status_code == 200 or None
        except httpx.TransportError:  # nobody listens yet
            return None

    with ThreadPoolExecutor(1) as other, httpx.Client(base_url=stack.url) as http:
        returned = other.submit(command)
        wait_for(lambda: answers(http, "/health/ready"))
        ready = passed()
        wait_for(lambda: answers(http, "/v1/model"))
        first_model = passed()
        return {"ready": ready, "first_model": first_model, "command": returned.result()}


def _model_answers(stack: Stack, number: int = 1) -> None:
    """Wait until the service has picked up this model."""
    with httpx.Client(base_url=stack.url) as http:
        wait_for(lambda: http.get("/v1/model").json().get("model") == number or None)


def _transcript(command: str) -> dict[str, str]:
    """Run a line in a shell, exactly as a reader would, and keep what it prints."""
    result = subprocess.run(
        ["bash", "-c", command], capture_output=True, text=True, timeout=60, check=True
    )
    print(f"$ {command}\n{result.stdout}")
    return {"command": command, "output": result.stdout.rstrip()}


def _operator(stack: Stack, *arguments: str) -> dict[str, str]:
    result = stack.command(*arguments)
    print(f"$ papershelf {shlex.join(arguments)}\n{result.stdout}{result.stderr}")
    return {
        "command": f"docker compose run --rm ops {shlex.join(arguments)}",
        "output": result.stdout.rstrip(),
    }


def _sizes(image: str) -> dict[str, float]:
    """What a registry transfers, and what lies on the disk afterwards."""
    archive = subprocess.Popen(["docker", "save", image], stdout=subprocess.PIPE)
    assert archive.stdout is not None
    transferred = 0
    while part := archive.stdout.read(1 << 20):
        transferred += len(part)
    unpacked = subprocess.check_output(
        ["docker", "run", "--rm", "--user", "0", "--entrypoint", "du", image, "-sxk", "/"],
        text=True,
    )
    return {
        "compressed_mb": round(transferred / 1e6),
        "unpacked_mb": round(int(unpacked.split()[0]) * 1.024 / 1e3),
    }


def stack() -> None:
    result: dict[str, Any] = {"machine": machine()}
    with Stack("papershelf-measure", port=18000) as running:
        running.compose("--profile", "ops", "build")
        result["images"] = {name: _sizes(name) for name in ("papershelf", "papershelf-train")}
        starts = [_start(running) for _ in range(STARTS)]
        result["seconds_from_empty_volumes"] = {
            name: statistics.median(start[name] for start in starts) for name in starts[0]
        }
        print(result, flush=True)
        lines = [
            _transcript(
                f"curl -s {API}/v1/searches \\\n"
                """    --json '{"query": "cat:cs.RO AND abs:grasping", "max_results": 50}'"""
                " | jq '{id, status}'"
            )
        ]
        address = f"/v1/searches/{json.loads(lines[0]['output'])['id']}"
        with httpx.Client(base_url=running.url) as http:
            wait_for(finished_search(http, address))
        lines += [
            _transcript(
                f"curl -s {API}{address} \\\n    | jq '{{status, total_results, papers_found}}'"
            ),
            _transcript(
                f"curl -s '{API}{address}/papers?limit=3' \\\n"
                "    | jq -c '.items[] | [.arxiv_id, .primary_category, .title[:60]]'"
            ),
            _transcript(
                f"""curl -s {API}/v1/predictions --json '{{
    "title": "Grasp planning for a two-finger gripper in cluttered bins",
    "abstract": "The robot finds a collision-free path for its arm from a single depth image."
  }}' | jq -c '.ranking[], .evidence[]'"""
            ),
            _transcript(f"curl -s '{API}/v1/papers?limit=1000' | jq"),
        ]
        result["requests"] = lines
    save("stack", result)


# --- The life of a model ----------------------------------------------------------------------


def life() -> None:
    """An installation that believes it is the beginning of 2022 meets the present."""
    with Stack("papershelf-life", port=18000) as running:
        running.compose("--profile", "ops", "build")
        running.compose("up", "--wait", "api")
        lines = [
            _operator(running, "bootstrap", "--before", "2022-01-01"),
            _operator(running, "monitor"),
            _operator(running, "train"),
        ]
        _model_answers(running, 2)
        lines += [
            _transcript(f"curl -s {API}/v1/model | jq '{{model, activated_by, reason}}'"),
            _operator(running, "rollback", "--reason", "just to show it"),
            _operator(running, "models"),
        ]
    save("life", {"lines": lines})


def today() -> None:
    """A new installation asks arXiv for the latest papers, then looks at its model."""
    with Stack("papershelf-today", port=18000) as running:
        running.compose("--profile", "ops", "build")
        running.compose("up", "--wait")
        _model_answers(running)
        lines = [_operator(running, "collect")]
        _all_searches_end(running)
        lines += [_operator(running, "monitor"), _operator(running, "train")]
        result = {
            "date": f"{datetime.now(UTC):%Y-%m-%d}",
            "lines": lines,
            "searches": _rows(running, "SELECT status, count(*) FROM searches GROUP BY status"),
            "requests": _rows(
                running,
                """
                SELECT count(*) AS sent,
                       count(*) FILTER (WHERE outcome = 'ok') AS answered,
                       round(extract(epoch FROM max(finished_at) - min(started_at))) AS seconds,
                       round(min(extract(epoch FROM started_at - last_end)), 3) AS shortest_pause
                FROM (SELECT *, lag(finished_at) OVER (ORDER BY id) AS last_end
                      FROM arxiv_requests) AS requests
                """,
            )[0],
            "drift": _rows(running, "SELECT status, papers, findings FROM drift_reports")[0],
            "training": _rows(
                running,
                """
                SELECT decision, comparison, metrics -> 'macro_f1' AS macro_f1,
                       metrics -> 'per_category' AS per_category
                FROM models WHERE id = 2
                """,
            )[0],
            "on_other_papers": _on_other_papers(running),
        }
    save("today", result)


class _Paper(NamedTuple):
    title: str
    abstract: str
    primary_category: str


def _on_other_papers(stack: Stack) -> dict[str, Any]:
    """Was the decision right? Ask both models about the papers that did not fit into the sample.

    ``collect`` finds more papers than it takes. The others come from the same weeks, and neither
    model has been trained or tested on them.
    """
    files = _rows(stack, "SELECT encode(artifact, 'base64') AS content FROM models ORDER BY id")
    both = [TextModel.from_bytes(base64.b64decode(file["content"])) for file in files]
    found = """
        SELECT title, abstract, primary_category
        FROM papers JOIN search_papers USING (arxiv_id) JOIN searches ON searches.id = search_id
        WHERE sample_of = primary_category AND NOT sampled
    """
    papers = [_Paper(**row) for row in _rows(stack, found)]
    truth = [paper.primary_category for paper in papers]
    answers = (best_categories(model, papers)[0] for model in both)
    gain = f1_gain(count(list(CATEGORIES), truth, *answers))
    return {"papers": len(papers), "macro_f1_gain": gain.as_json()}


def _all_searches_end(stack: Stack) -> None:
    """Wait until no search is queued or running."""
    with httpx.Client(base_url=stack.url) as http:

        def look() -> bool | None:
            searches = http.get("/v1/searches", params={"limit": 100}).json()["items"]
            return all(search["finished_at"] for search in searches) or None

        wait_for(look, seconds=900)


def _rows(stack: Stack, query: str) -> list[dict[str, Any]]:
    """Ask the database of a stack. It has no port outside, so psql has to run inside."""
    query = f"SELECT json_agg(r) FROM ({query}) AS r"  # noqa: S608 - only queries of this file
    psql = ("exec", "-T", "db", "psql", "-U", "papershelf", "-qAtc", query)
    rows: list[dict[str, Any]] = json.loads(stack.compose(*psql).stdout)
    return rows


# --- Load -------------------------------------------------------------------------------------

OHA = "ghcr.io/hatoo/oha@sha256:9e8cd7468794d692acda410de42738aa1d2fa0268a5c56d1d58581874ee2b0eb"
SECONDS = 20


def load() -> None:
    """A load generator in a container next to the API, with real abstracts as input."""
    texts = [
        json.dumps({"title": paper.title, "abstract": paper.abstract})
        for paper in islice(read_seed(SEED), 2000)
    ]
    rows = []
    with (
        Stack("papershelf-load", port=18000) as running,
        tempfile.NamedTemporaryFile("w", suffix=".jsonl") as bodies,
    ):
        bodies.write("\n".join(texts))
        bodies.flush()
        running.compose("up", "--build", "--wait")
        _model_answers(running)
        predict = ["-m", "POST", "-T", "application/json", "-Z", "/bodies.jsonl"]
        routes = {
            "POST /v1/predictions": ("/v1/predictions", predict),
            "GET /v1/papers?category=cs.CR&limit=20": ("/v1/papers?category=cs.CR&limit=20", []),
            "GET /health/live": ("/health/live", []),
        }
        for route, (path, options) in routes.items():
            for clients in (1, 16, 64):
                report = json.loads(
                    subprocess.check_output(
                        [
                            *("docker", "run", "--rm", "--network", "papershelf-load_outside"),
                            *("-v", f"{bodies.name}:/bodies.jsonl:ro", OHA, "--no-tui"),
                            *("--output-format", "json", "-z", f"{SECONDS}s", "-c", str(clients)),
                            *(*options, f"http://api:8000{path}"),
                        ],
                        text=True,
                    )
                )
                codes = report["statusCodeDistribution"]
                rows.append(
                    {
                        "route": route,
                        "clients": clients,
                        "requests_per_second": round(report["summary"]["requestsPerSec"]),
                        "p50_ms": round(1000 * report["latencyPercentiles"]["p50"], 1),
                        "p95_ms": round(1000 * report["latencyPercentiles"]["p95"], 1),
                        "p99_ms": round(1000 * report["latencyPercentiles"]["p99"], 1),
                        "answers": codes,
                    }
                )
                print(rows[-1], flush=True)
        memory = subprocess.check_output(
            ["docker", "stats", "--no-stream", "--format", "{{.Name}} {{.MemUsage}}"], text=True
        )
    save(
        "load",
        {
            "machine": f"{machine()}, Docker Desktop",
            "seconds_each": SECONDS,
            "api_processes": 1,
            "rows": rows,
            "memory": {
                name.removeprefix("papershelf-load-").removesuffix("-1"): used
                for name, used, *_ in (line.split() for line in memory.splitlines())
                if name.startswith("papershelf-load-")
            },
        },
    )


# --- The limit of arXiv -----------------------------------------------------------------------

WORKERS = 4
RETRY_AFTER = 15


def limit() -> None:
    """Four worker processes, eight searches of three pages, and one "slow down" from arXiv."""
    sys.path.insert(0, str(ROOT / "tests"))  # where the stand-in for arXiv lives
    from fake_arxiv import FakeArxiv

    with throw_away_postgres() as container, FakeArxiv(delay=0.4) as arxiv:
        url = container.get_connection_url()
        upgrade(make_url(url))
        asyncio.run(_queue_searches(Settings(database_url=url)))
        arxiv.retry_after = str(RETRY_AFTER)
        arxiv.script.extend([*[""] * 9, "429"])
        workers = [
            subprocess.Popen(
                [sys.executable, "-m", "papershelf", "work"],
                env=os.environ
                | {
                    "PAPERSHELF_DATABASE_URL": url,
                    "PAPERSHELF_ARXIV_URL": arxiv.url,
                    "PAPERSHELF_ARXIV_PAGE_SIZE": "20",
                    "PAPERSHELF_ARXIV_USER_AGENT": f"worker {number}",
                    "PAPERSHELF_LOG_LEVEL": "ERROR",
                },
            )
            for number in range(1, WORKERS + 1)
        ]
        with psycopg.connect(psycopg_dsn(make_url(url)), autocommit=True) as connection:
            unfinished = "SELECT count(*) FROM searches WHERE status IN ('queued', 'running')"
            wait_for(lambda: connection.execute(unfinished).fetchone() == (0,) or None, seconds=300)
            done = connection.execute(
                "SELECT status, count(*) FROM searches GROUP BY status"
            ).fetchall()
        for worker in workers:
            worker.terminate()
            worker.wait(10)
        zero = arxiv.log[0].started
        requests = [
            {
                "worker": int(request.user_agent.split()[1]),
                "started": round(request.started - zero, 3),
                "finished": round(request.finished - zero, 3),
                "refused": request.trick == "429",
            }
            for request in arxiv.log
        ]
        at_once = max(request.open_connections for request in arxiv.log)
    pauses = [b["started"] - a["finished"] for a, b in pairwise(requests)]
    save(
        "limit",
        {
            "workers": WORKERS,
            "searches": dict(done),
            "requests": requests,
            "shortest_pause": round(min(pauses), 3),
            "most_at_once": at_once,
            "retry_after": RETRY_AFTER,
            "pause_after_refusal": round(
                next(p for p, r in zip(pauses, requests, strict=False) if r["refused"]), 3
            ),
        },
    )


async def _queue_searches(settings: Settings) -> None:
    database = connect(settings, program="measure")
    for number in range(8):
        async with database.session.begin() as session:
            await ask(
                session, Question(f"ti:topic{number}", 60), fresh_for=timedelta(), queue_limit=100
            )
    await database.close()


# --- Pages ------------------------------------------------------------------------------------

ROWS = 1_000_000


def pages() -> None:
    """The time of one page of 20 papers, by how many papers lie before it."""
    with throw_away_postgres() as container:
        url = make_url(container.get_connection_url())
        upgrade(url)
        with psycopg.connect(psycopg_dsn(url), autocommit=True) as connection:
            connection.execute(
                """
                INSERT INTO papers (arxiv_id, version, title, abstract, primary_category,
                                    categories, published_at, updated_at)
                SELECT to_char(timestamp '2010-01-01' + n / 20000 * interval '1 month', 'YYMM')
                           || '.' || lpad(mod(n, 20000)::text, 5, '0'),
                       1, 'Title ' || n, repeat('word ', 200), 'cs.LG', '{cs.LG}',
                       timestamptz '2010-01-01Z' + n * interval '7 minutes',
                       timestamptz '2010-01-01Z' + n * interval '7 minutes'
                FROM generate_series(0, %s - 1) AS n
                """,
                [ROWS],
            )
            connection.execute("VACUUM ANALYZE papers")
            rows = []
            for skipped in (0, 1_000, 10_000, 100_000, 900_000):
                last = connection.execute(
                    "SELECT published_at, arxiv_id FROM papers"
                    " ORDER BY published_at DESC, arxiv_id DESC OFFSET %s LIMIT 1",
                    [max(skipped - 1, 0)],
                ).fetchone()
                assert last is not None
                after = (last[0], last[1]) if skipped else None
                rows.append(
                    {
                        "papers_before": skipped,
                        "keyset": _timed(connection, newest_papers(after=after, limit=21)),
                        "offset": _timed(connection, newest_papers(limit=21).offset(skipped)),
                    }
                )
                print(rows[-1], flush=True)
    save("pages", {"machine": f"{machine()}, Docker Desktop", "papers": ROWS, "rows": rows})


def _timed(connection: psycopg.Connection[Any], query: Any) -> dict[str, float]:
    """Median of five runs, and the 8 kB blocks PostgreSQL had to look at."""
    sql = str(
        query.compile(
            dialect=postgresql.dialect(),  # type: ignore[no-untyped-call]
            compile_kwargs={"literal_binds": True},
        )
    ).replace("%%", "%")
    plans = []
    for _ in range(5):
        row = connection.execute(
            f"EXPLAIN (ANALYZE, BUFFERS, FORMAT JSON) {sql}".encode()
        ).fetchone()
        assert row is not None
        plans.append(row[0][0])
    blocks = plans[-1]["Plan"]["Shared Hit Blocks"] + plans[-1]["Plan"]["Shared Read Blocks"]
    return {
        "milliseconds": round(statistics.median(plan["Execution Time"] for plan in plans), 3),
        "blocks": blocks,
    }


# --- The documentation of the API -------------------------------------------------------------

CHROME = (
    shutil.which("google-chrome") or "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
)


def docs() -> None:
    """What a browser shows at /docs."""
    picture = ROOT / "images" / "docs.png"
    with Stack("papershelf-docs", port=18000) as running, tempfile.TemporaryDirectory() as profile:
        running.compose("up", "--build", "--wait", "api")
        subprocess.run(
            [
                *(CHROME, "--headless", "--disable-gpu", "--hide-scrollbars"),
                *(f"--user-data-dir={profile}", "--virtual-time-budget=15000"),
                *("--window-size=1200,1285", "--force-device-scale-factor=2"),
                *(f"--screenshot={picture}", f"{running.url}/docs"),
            ],
            check=True,
            timeout=60,
        )
    print(f"written {picture}")


if __name__ == "__main__":
    commands = {run.__name__: run for run in (stack, life, today, load, limit, pages, docs)}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: {sys.argv[0]} {'|'.join(commands)}")
    print(f"{datetime.now(UTC):%Y-%m-%d %H:%M} UTC, {Path.cwd().name}")
    commands[sys.argv[1]]()
