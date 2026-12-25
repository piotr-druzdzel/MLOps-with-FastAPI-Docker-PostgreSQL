"""Read the Atom feeds that the arXiv API answers with.

The parser accepts what arXiv sends today and what its manual describes:

* An error is a feed with one entry whose id points to ``/api/errors``. The manual shows it
  inside a 200 answer; today it comes with status 400 or 500. The parser looks at the entry,
  not at the status.
* An id is a URL with a version, ``http://arxiv.org/abs/2101.00001v2``, or an old one with a
  slash, ``hep-ex/0307015v1``. The version is kept apart from the id, so that a later version
  of a paper updates it instead of adding a second one.
* ``<category>`` also carries ACM and MSC classes (``I.2.6``, ``68T05``). Only arXiv's own
  categories are kept.
* Titles and abstracts contain line breaks and leading spaces, which are layout, not text.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from xml.etree.ElementTree import Element, ParseError

from defusedxml import DefusedXmlException
from defusedxml.ElementTree import fromstring

_NS = {
    "atom": "http://www.w3.org/2005/Atom",
    "arxiv": "http://arxiv.org/schemas/atom",
    "search": "http://a9.com/-/spec/opensearch/1.1/",
}
_ID_PATTERN = r"\d{4}\.\d{4,5}|[a-z]+(?:-[a-z]+)*(?:\.[A-Z]{2})?/\d{7}"
_ABS_URL = re.compile(rf"https?://arxiv\.org/abs/(?P<id>{_ID_PATTERN})v(?P<version>[1-9]\d*)")
_CATEGORY = re.compile(r"[a-z]+(?:-[a-z]+)*(?:\.[A-Za-z]+(?:-[a-z]+)*)?")

ARXIV_ID_REGEX = rf"^(?:{_ID_PATTERN})$"
"""An arXiv id without its version, for validating input."""


class NotAnAtomFeed(ValueError):
    """The body is not Atom: a maintenance page, a proxy error, a cut-off answer."""


class ArxivError(ValueError):
    """arXiv answered with an error entry. The message is arXiv's own."""


@dataclass(frozen=True, slots=True)
class PaperRecord:
    """One paper as arXiv describes it. Author names are not read: nothing here needs them."""

    arxiv_id: str
    version: int
    title: str
    abstract: str
    primary_category: str
    categories: tuple[str, ...]
    published_at: datetime
    updated_at: datetime


@dataclass(frozen=True, slots=True)
class Page:
    """One page of results."""

    total: int
    """How many papers match the whole query, on every page together."""
    papers: tuple[PaperRecord, ...]
    unreadable: int = 0
    """Entries that lack a field every paper must have."""


def parse_feed(body: bytes) -> Page:
    """Turn an answer into a page of papers.

    Raises ``ArxivError`` for an error entry and ``NotAnAtomFeed`` for anything that is not a
    complete feed.
    """
    try:
        root = fromstring(body)
    except (ParseError, DefusedXmlException) as error:
        raise NotAnAtomFeed(f"the answer is not well-formed XML: {error}") from error
    if root.tag != f"{{{_NS['atom']}}}feed":
        raise NotAnAtomFeed(f"the answer is a <{root.tag}> document, not an Atom feed")

    entries = root.findall("atom:entry", _NS)
    for entry in entries:
        if "/api/errors" in _text(entry, "atom:id"):
            raise ArxivError(_text(entry, "atom:summary") or "arXiv gave no reason")

    total = _text(root, "search:totalResults")
    if not total.isdigit():
        raise NotAnAtomFeed("the feed does not say how many results there are")

    papers = [paper for entry in entries if (paper := _paper(entry)) is not None]
    return Page(total=int(total), papers=tuple(papers), unreadable=len(entries) - len(papers))


def _paper(entry: Element) -> PaperRecord | None:
    address = _ABS_URL.fullmatch(_text(entry, "atom:id"))
    primary = entry.find("arxiv:primary_category", _NS)
    title, abstract = _text(entry, "atom:title"), _text(entry, "atom:summary")
    try:
        published = datetime.fromisoformat(_text(entry, "atom:published"))
        updated = datetime.fromisoformat(_text(entry, "atom:updated"))
    except ValueError:
        return None
    if address is None or primary is None or not title or not abstract:
        return None

    main = primary.get("term", "")
    listed = [element.get("term", "") for element in entry.findall("atom:category", _NS)]
    if not _CATEGORY.fullmatch(main):
        return None
    # The primary category first, then the cross-lists, each once.
    categories = dict.fromkeys([main, *(term for term in listed if _CATEGORY.fullmatch(term))])
    return PaperRecord(
        arxiv_id=address["id"],
        version=int(address["version"]),
        title=title,
        abstract=abstract,
        primary_category=main,
        categories=tuple(categories),
        published_at=published,
        updated_at=updated,
    )


def _text(element: Element, path: str) -> str:
    """The text of a child element on one line, or an empty string."""
    return " ".join((element.findtext(path, default="", namespaces=_NS) or "").split())
