"""The commands, in the order in which an installation meets them."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import subprocess
import sys
from collections.abc import Callable, Iterator
from datetime import timedelta
from pathlib import Path

import psycopg
import pytest
from sqlalchemy import URL
from typer.testing import CliRunner, Result

from fake_arxiv import FakeArxiv
from invented import START, papers
from papershelf.cli import app
from papershelf.config import get_settings
from papershelf.db.engine import connect, psycopg_dsn
from papershelf.seed import load_seed, write_seed

type Papershelf = Callable[..., Result]


@pytest.fixture
def papershelf(empty_database_url: URL, monkeypatch: pytest.MonkeyPatch) -> Iterator[Papershelf]:
    """Run a command as from a shell, with its settings from the environment."""
    monkeypatch.setenv(
        "PAPERSHELF_DATABASE_URL", empty_database_url.render_as_string(hide_password=False)
    )
    get_settings.cache_clear()
    handlers, level = logging.root.handlers[:], logging.root.level

    def run(*arguments: str, exits: int = 0) -> Result:
        result = CliRunner().invoke(app, arguments)
        assert result.exit_code == exits, result.output
        return result

    yield run
    get_settings.cache_clear()
    logging.basicConfig(handlers=handlers, level=level, force=True)


async def _load(seed: Path) -> None:
    database = connect(get_settings(), program="tests")
    await load_seed(database, seed)
    await database.close()


def test_the_life_of_an_installation(papershelf: Papershelf, tmp_path: Path) -> None:
    seed, later = tmp_path / "papers.jsonl.xz", tmp_path / "later.jsonl.xz"
    write_seed(seed, papers(1200))
    write_seed(later, papers(1500, first=2000, start=START + timedelta(days=365), jargon=0.8))

    papershelf("migrate")
    first = papershelf("bootstrap", "--seed", str(seed)).stdout
    assert "1200 papers loaded" in first
    assert "model 1 promoted\n" in first
    assert "better: macro-F1" in first
    again = papershelf("bootstrap", "--seed", str(seed)).stdout
    assert again == "model 1 is active, nothing to do\n"
    assert "model 1: too_few" in papershelf("monitor").stdout

    asyncio.run(_load(later))
    assert "model 1: retrain" in papershelf("monitor", exits=1).stdout  # an alarm for a scheduler
    assert "model 2 promoted" in papershelf("train").stdout
    assert "model 3 rejected" in papershelf("train").stdout
    runs = papershelf("models").stdout.splitlines()
    assert [line.split()[:2] for line in runs[1:4]][1] == ["2", "*"]  # the newest run is first
    assert "against model 1" in runs[2]
    assert "against random guesses" in runs[3]

    assert "model 1 is active again" in papershelf("rollback", "--reason", "odd answers").stdout
    history = papershelf("models").stdout
    assert "1 *" in history
    assert "rollback: odd answers" in history
    refused = papershelf("rollback", "--reason", "once more", exits=1)
    assert "there is no earlier model" in refused.stderr


def test_what_cannot_be_done_is_explained(papershelf: Papershelf) -> None:
    """In a sentence, not in a traceback."""
    papershelf("migrate")
    assert papershelf("train", exits=1).stderr == "there are no papers to train on\n"
    assert "no model is active, train one first" in papershelf("monitor", exits=1).stderr
    assert "no earlier model" in papershelf("rollback", "--reason", "doubt", exits=1).stderr


def test_collecting_twice_asks_once(papershelf: Papershelf) -> None:
    papershelf("migrate")
    assert papershelf("collect", "--weeks", "2").stdout.count(": 10 searches queued\n") == 2
    again = papershelf("collect", "--weeks", "3").stdout.splitlines()
    assert [line.split()[3] for line in again] == ["10", "0", "0"]


def test_docker_stops_a_worker(database_url: URL, arxiv: FakeArxiv, tmp_path: Path) -> None:
    """``docker stop`` sends SIGTERM. The search in progress must not be lost."""
    arxiv.delay = 30
    with psycopg.connect(psycopg_dsn(database_url), autocommit=True) as connection:

        def status() -> str:
            row = connection.execute("SELECT status FROM searches").fetchone()
            assert row is not None
            return str(row[0])

        connection.execute(
            "INSERT INTO searches (query, max_results, sort_by, sort_order, request_key)"
            " VALUES ('cat:cs.RO', 10, 'submittedDate', 'descending', 'x')"
        )
        settings = {
            "PAPERSHELF_DATABASE_URL": database_url.render_as_string(hide_password=False),
            "PAPERSHELF_ARXIV_URL": arxiv.url,
            "TMPDIR": str(tmp_path),
        }
        worker = subprocess.Popen(
            [sys.executable, "-m", "papershelf", "work"],
            env=os.environ | settings,
            stderr=subprocess.PIPE,
            text=True,
        )
        assert arxiv.first_request.wait(20)
        assert status() == "running"
        assert (tmp_path / "papershelf-worker.alive").exists()

        worker.send_signal(signal.SIGTERM)
        _, log = worker.communicate(timeout=5)
        assert worker.returncode == 0, log
        assert "search returned to the queue" in log
        assert status() == "queued"
