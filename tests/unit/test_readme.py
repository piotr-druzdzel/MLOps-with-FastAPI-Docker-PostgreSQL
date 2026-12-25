"""The README is a claim. These tests hold it against the results and against the code."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from PIL import Image

from papershelf.api.app import create_app
from papershelf.cli import app as commands
from papershelf.config import Settings
from papershelf.db.searches import LEASE, SAMPLE_SIZE
from papershelf.ml.training import Recipe
from report import CHARTS, IMAGES, load_results, render, source_of

ROOT = Path(__file__).parents[2]
TEXT = (ROOT / "README.md").read_text()


def test_every_number_comes_from_the_results() -> None:
    assert render(TEXT, load_results()) == TEXT, "run `make report`"


@pytest.mark.parametrize("name", CHARTS)
def test_the_charts_were_drawn_from_these_results(name: str) -> None:
    with Image.open(ROOT / IMAGES / f"{name}.png") as chart:
        assert chart.info["Source"] == source_of(name), "run `make report`"


def test_links_and_pictures_lead_somewhere() -> None:
    inside = [t for t in re.findall(r"\]\(([^)]+)\)", TEXT) if not t.startswith("https://")]
    assert len(inside) > 10
    headings = {"#" + h.lower().replace(" ", "-") for h in re.findall(r"^#+ (.+)$", TEXT, re.M)}
    assert [t for t in inside if t not in headings and not (ROOT / t).exists()] == []


def test_the_settings_it_names_are_those_of_the_code() -> None:
    settings, text = Settings(), TEXT.replace("<br/>", " ")
    refresh, pause = settings.model_refresh_seconds, settings.arxiv_interval_seconds
    for claim in (
        f"after {LEASE.seconds} seconds another one starts the search again",
        f"on loan for {LEASE.seconds} seconds",
        f"without it {2 * pause:.0f}, {4 * pause:.0f}, {8 * pause:.0f} seconds",
        f"one request every {pause:.0f} s",
        f"newest {Recipe().test_papers}",
        f"the first {SAMPLE_SIZE} papers of each category in every week",
        f"loads it within {refresh:.0f} s",
    ):
        assert claim in text


def test_the_service_trains_with_the_settings_that_were_chosen() -> None:
    chosen, recipe = load_results()["models"]["chosen"], Recipe()
    assert chosen == {"alpha": recipe.alpha, "min_papers": recipe.min_papers}


def test_the_commands_it_names_exist() -> None:
    known = {c.callback.__name__ for c in commands.registered_commands if c.callback}
    named = set(re.findall(r"\bops ([a-z]+)", TEXT))
    assert {"collect", "monitor", "train", "rollback"} <= named <= known


def test_the_routes_it_names_exist() -> None:
    routes = set(create_app(Settings()).openapi()["paths"])
    named = set(re.findall(r"/(?:v1|health)/[a-z]+", TEXT)) | {"/metrics"}
    assert named <= {re.sub(r"/\{.*", "", route) for route in routes}
