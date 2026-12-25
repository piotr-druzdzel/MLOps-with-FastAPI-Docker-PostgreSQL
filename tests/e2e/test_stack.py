"""The built images, started with one command and used from outside.

``make e2e`` runs this. It needs Docker and takes about two minutes.
"""

from __future__ import annotations

import json
import subprocess
from collections.abc import Iterator
from itertools import pairwise

import httpx
import pytest

from stack import Stack, finished_search, wait_for

pytestmark = pytest.mark.e2e

ARXIV_LOG = "http://127.0.0.1:18001/log"


@pytest.fixture(scope="module")
def stack() -> Iterator[Stack]:
    with Stack("papershelf-e2e", port=18002, files=("compose.e2e.yaml",)) as running:
        running.compose("up", "--build", "--wait", "--scale", "worker=3")
        yield running
        print(running.compose("logs", "--no-color", "--tail", "50").stdout)  # noqa: T201


@pytest.fixture
def http(stack: Stack) -> Iterator[httpx.Client]:
    with httpx.Client(base_url=stack.url, timeout=20) as client:
        yield client


def test_a_new_installation_trains_its_first_model(http: httpx.Client) -> None:
    assert http.get("/health/ready").json()["status"] == "ready"

    def model() -> dict[str, object] | None:
        answer = http.get("/v1/model")
        return answer.json() if answer.status_code == 200 else None

    first = wait_for(model)
    assert (first["model"], first["activated_by"]) == (1, "promotion")

    answer = http.post(
        "/v1/predictions",
        json={
            "title": "A legged robot that opens doors",
            "abstract": "We train a controller for a quadruped robot with an arm. It walks to a"
            " door, grasps the handle and plans the motion of its body while it pulls.",
        },
    ).json()
    assert (answer["category"], answer["model"]) == ("cs.RO", 1)


def test_searches_of_three_workers_reach_arxiv_one_by_one(http: httpx.Client) -> None:
    """Four searches at once, and still three seconds between the requests."""
    questions = [
        {"query": f"cat:{category}", "max_results": 10}
        for category in ("cs.RO", "cs.CR", "cs.DB", "quant-ph")
    ]
    addresses = [
        http.post("/v1/searches", json=question).headers["location"] for question in questions
    ]
    done = [wait_for(finished_search(http, address)) for address in addresses]
    assert {search["status"] for search in done} == {"succeeded"}

    found = http.get(f"{addresses[0]}/papers").json()["items"]
    assert len(found) == done[0]["papers_found"] == 10
    paper = http.get(f"/v1/papers/{found[0]['arxiv_id']}").json()
    assert paper["primary_category"] == "cs.RO"

    log = httpx.get(ARXIV_LOG).json()
    assert len(log) == 4
    assert min(b["started"] - a["started"] for a, b in pairwise(log)) >= 3.0
    assert {request["open_connections"] for request in log} == {1}
    assert {request["user_agent"] for request in log} == {"papershelf/1.0"}


def test_the_commands_of_an_operator(stack: Stack) -> None:
    trained = stack.command("train")
    assert trained.returncode == 0, trained.stderr
    assert "model 2 rejected\n" in trained.stdout  # the same papers, so nothing to gain
    assert "model 1: too_few" in stack.command("monitor").stdout
    assert "1 *" in stack.command("models").stdout
    refused = stack.command("rollback", "--reason", "nothing to go back to")
    assert refused.returncode == 1
    assert "there is no earlier model" in refused.stderr


def test_starting_a_running_stack_again_is_no_failure(stack: Stack) -> None:
    """The jobs that run once end within a second now, while the command still waits."""
    for _ in range(2):
        stack.compose("up", "--wait", "--scale", "worker=3")


def test_every_volume_has_a_name(stack: Stack) -> None:
    """``down`` keeps volumes, and one without a name is never used again."""
    containers = stack.compose("ps", "--all", "--quiet").stdout.split()
    details = json.loads(subprocess.check_output(["docker", "inspect", *containers]))
    volumes = {m["Name"] for c in details for m in c["Mounts"] if m["Type"] == "volume"}
    assert volumes == {f"{stack.project}_database", f"{stack.project}_secrets"}


def test_everything_is_still_there_after_a_restart(stack: Stack, http: httpx.Client) -> None:
    before = http.get("/v1/searches").json()
    stack.compose("down")
    stack.compose("up", "--wait")
    assert http.get("/v1/searches").json() == before
    assert http.get("/v1/model").json()["model"] == 1


def test_nothing_runs_with_more_rights_than_it_needs(stack: Stack) -> None:
    looks_for = "id -u; touch /usr/x 2>&1; grep CapEff /proc/self/status"
    for service in ("api", "worker", "db"):
        seen = stack.compose("exec", "-T", service, "sh", "-c", looks_for).stdout
        uid, denied, capabilities = seen.strip().splitlines()
        assert int(uid) != 0
        assert "Read-only file system" in denied
        assert set(capabilities.split()[1]) == {"0"}


def test_the_database_has_no_way_out(stack: Stack) -> None:
    attempt = "import socket; socket.create_connection(('1.1.1.1', 443), timeout=3)"
    result = stack.compose(
        "run", "--rm", "-T", "--entrypoint", "python", "ops", "-c", attempt, check=False
    )
    assert result.returncode != 0
    assert "unreachable" in result.stderr.lower() or "timed out" in result.stderr.lower()
