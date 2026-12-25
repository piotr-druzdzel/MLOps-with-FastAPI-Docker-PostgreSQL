"""Drive the compose stack from Python, for the end-to-end test and for the measurements."""

from __future__ import annotations

import os
import subprocess
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, Self

import httpx

ROOT = Path(__file__).resolve().parent.parent


class Stack:
    """A stack with a project name and a port of its own, removed with everything it stored."""

    def __init__(self, project: str, *, port: int, files: tuple[str, ...] = ()) -> None:
        self.project = project
        self.url = f"http://127.0.0.1:{port}"
        self._compose = ["docker", "compose", "-p", project]
        for file in ("compose.yaml", *files):
            self._compose += ["-f", file]
        self._environment = os.environ | {"PAPERSHELF_PORT": str(port)}

    def __enter__(self) -> Self:
        self.remove()  # whatever an interrupted run has left behind
        return self

    def __exit__(self, *_: object) -> None:
        self.remove()

    def compose(self, *arguments: str, check: bool = True) -> subprocess.CompletedProcess[str]:
        """``docker compose ...`` for this stack."""
        result = subprocess.run(
            [*self._compose, *arguments],
            cwd=ROOT,
            env=self._environment,
            capture_output=True,
            text=True,
            timeout=900,
            check=False,
        )
        if check and result.returncode != 0:
            raise RuntimeError(f"{' '.join(arguments)}: {result.stdout}{result.stderr}")
        return result

    def command(self, *arguments: str) -> subprocess.CompletedProcess[str]:
        """``papershelf ...`` in a container of its own."""
        return self.compose("run", "--rm", "-T", "ops", *arguments, check=False)

    def remove(self) -> None:
        self.compose("--profile", "ops", "down", "--volumes", "--remove-orphans")


def wait_for[T](look: Callable[[], T | None], *, seconds: float = 120) -> T:
    """Ask again until there is an answer."""
    until = time.monotonic() + seconds
    while time.monotonic() < until:
        if (answer := look()) is not None:
            return answer
        time.sleep(0.1)
    raise TimeoutError(f"nothing after {seconds:.0f} seconds")


def finished_search(http: httpx.Client, address: str) -> Callable[[], dict[str, Any] | None]:
    """For ``wait_for``: the search at this address once it has ended."""

    def look() -> dict[str, Any] | None:
        search: dict[str, Any] = http.get(address).raise_for_status().json()
        return search if search["status"] in {"succeeded", "failed"} else None

    return look
