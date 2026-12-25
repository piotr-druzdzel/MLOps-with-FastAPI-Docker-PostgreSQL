"""What the scripts share: where results go, and on which machine they were measured."""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any

from testcontainers.community.postgres import PostgresContainer

RESULTS = Path("results")
SEED = Path("data/seed/papers.jsonl.xz")
CACHE = Path(".cache")
OTHERS = CACHE / "others.jsonl.xz"
"""Papers of the same days as the seed. ``build_seed.py`` downloads them along with it. They are
too many for the repository."""


def save(name: str, result: dict[str, Any]) -> None:
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.json"
    path.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    print(f"written {path}")


def machine() -> str:
    name = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        name = subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip()
    return f"{name}, {os.cpu_count()} cores"


def throw_away_postgres() -> PostgresContainer:
    """The same PostgreSQL as in compose.yaml, gone when the ``with`` block ends."""
    return PostgresContainer("postgres:18.7-alpine3.24", driver="psycopg")
