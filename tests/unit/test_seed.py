"""The committed papers are what their manifest says, and hold nothing personal."""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import fields
from datetime import datetime
from pathlib import Path

import pytest

from build_seed import E_MAIL, PER_QUARTER, YEARS
from papershelf.arxiv.atom import PaperRecord
from papershelf.categories import CATEGORIES
from papershelf.seed import read_seed

FOLDER = Path(__file__).parents[2] / "data/seed"
MANIFEST = json.loads((FOLDER / "manifest.json").read_text())


@pytest.fixture(scope="module")
def papers() -> list[PaperRecord]:
    return list(read_seed(FOLDER / MANIFEST["file"]))


def test_the_manifest_describes_the_file(papers: list[PaperRecord]) -> None:
    content = (FOLDER / MANIFEST["file"]).read_bytes()
    assert hashlib.sha256(content).hexdigest() == MANIFEST["sha256"]
    assert len(papers) == len({paper.arxiv_id for paper in papers}) == MANIFEST["papers"]
    assert Counter(paper.primary_category for paper in papers) == MANIFEST["per_category"]
    moments = [paper.published_at for paper in papers]
    assert min(moments) == datetime.fromisoformat(MANIFEST["published_from"])
    assert max(moments) == datetime.fromisoformat(MANIFEST["published_until"])


def test_every_category_has_the_same_number_per_quarter(papers: list[PaperRecord]) -> None:
    quarters = Counter(
        (p.primary_category, p.published_at.year, (p.published_at.month - 1) // 3) for p in papers
    )
    assert {category for category, *_ in quarters} == set(CATEGORIES)
    assert {year for _, year, _ in quarters} == set(YEARS)
    assert max(quarters.values()) == PER_QUARTER
    assert sum(number == PER_QUARTER for number in quarters.values()) > 0.9 * len(quarters)


def test_nothing_personal_is_in_it(papers: list[PaperRecord]) -> None:
    assert "authors" not in {field.name for field in fields(PaperRecord)}
    assert [p.arxiv_id for p in papers if E_MAIL.search(f"{p.title} {p.abstract}")] == []
