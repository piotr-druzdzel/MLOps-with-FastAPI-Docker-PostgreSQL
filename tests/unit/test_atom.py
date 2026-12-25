"""What arXiv sends, in the forms it really comes in."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from fake_arxiv import entry, error_feed, feed
from papershelf.arxiv.atom import ArxivError, NotAnAtomFeed, parse_feed

MOMENT = datetime(2026, 3, 1, 9, 30, tzinfo=UTC)


def an_entry(**changes: object) -> str:
    values: dict[str, object] = {
        "arxiv_id": "2603.00001",
        "version": 1,
        "title": "Sorting parcels",
        "abstract": "A robot sorts parcels.",
        "categories": ["cs.RO"],
        "published": MOMENT,
        "updated": MOMENT,
    }
    return entry(**(values | changes))  # type: ignore[arg-type]


def test_a_paper_is_read_completely() -> None:
    later = datetime(2026, 4, 2, 8, 0, tzinfo=UTC)
    page = parse_feed(
        feed([an_entry(version=3, categories=["cs.RO", "cs.AI"], updated=later)], total=812)
    )

    assert (page.total, page.unreadable) == (812, 0)
    (paper,) = page.papers
    assert (paper.arxiv_id, paper.version) == ("2603.00001", 3)
    assert (paper.title, paper.abstract) == ("Sorting parcels", "A robot sorts parcels.")
    assert (paper.primary_category, paper.categories) == ("cs.RO", ("cs.RO", "cs.AI"))
    assert (paper.published_at, paper.updated_at) == (MOMENT, later)


@pytest.mark.parametrize(
    "arxiv_id", ["0704.0001", "2101.00001", "hep-ex/0307015", "math.GT/0309136"]
)
def test_ids_of_every_age(arxiv_id: str) -> None:
    (paper,) = parse_feed(feed([an_entry(arxiv_id=arxiv_id, version=12)], total=1)).papers
    assert (paper.arxiv_id, paper.version) == (arxiv_id, 12)


def test_line_breaks_are_layout() -> None:
    (paper,) = parse_feed(
        feed([an_entry(title="Sorting\n  parcels", abstract=" One\ntwo.\n ")], total=1)
    ).papers
    assert (paper.title, paper.abstract) == ("Sorting parcels", "One two.")


def test_foreign_classes_are_not_categories() -> None:
    """ACM and MSC classes come in the same element as arXiv's categories."""
    listed = ["cs.LG", "I.2.6", "68T05; 68T07", "cs.LG", "physics.atom-ph", "quant-ph"]
    (paper,) = parse_feed(feed([an_entry(categories=listed)], total=1)).papers
    assert paper.categories == ("cs.LG", "physics.atom-ph", "quant-ph")


@pytest.mark.parametrize(
    "broken",
    [
        {"abstract": ""},
        {"title": "  "},
        {"arxiv_id": "not-an-id"},
        {"version": 0},
        {"categories": ["I.2.6"]},
    ],
)
def test_an_incomplete_entry_is_counted_and_skipped(broken: dict[str, object]) -> None:
    page = parse_feed(feed([an_entry(), an_entry(**broken)], total=2))
    assert (len(page.papers), page.unreadable) == (1, 1)


def test_a_date_that_does_not_exist() -> None:
    impossible = an_entry().replace("<published>2026-03-01", "<published>2026-02-30")
    page = parse_feed(feed([an_entry(), impossible], total=2))
    assert (len(page.papers), page.unreadable) == (1, 1)


def test_an_empty_page_is_a_page() -> None:
    page = parse_feed(feed([], total=0))
    assert (page.total, page.papers) == (0, ())


def test_an_error_entry_is_not_a_paper() -> None:
    """The manual shows errors inside a 200 answer, so the entry decides and not the status."""
    with pytest.raises(ArxivError, match="start must be non-negative"):
        parse_feed(error_feed("start must be non-negative"))


ENTITIES = b"""<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]>
<feed xmlns="http://www.w3.org/2005/Atom">&b;</feed>"""


@pytest.mark.parametrize(
    "body",
    [
        b"",
        b"Rate exceeded.",
        b"<html><body>Down for maintenance</body></html>",
        feed([an_entry()], total=1)[:300],
        feed([], total=0).replace(b"<opensearch:totalResults>0</opensearch:totalResults>", b""),
        ENTITIES,
    ],
    ids=["nothing", "plain text", "html", "cut off", "no total", "entity expansion"],
)
def test_anything_else_is_not_a_feed(body: bytes) -> None:
    with pytest.raises(NotAnAtomFeed):
        parse_feed(body)
