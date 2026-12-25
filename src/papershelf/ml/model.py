"""The model as the service runs it: a list of terms, a table of weights, and NumPy.

Training uses scikit-learn. The result is only numbers, so the service neither installs
scikit-learn nor unpickles anything: a pickle can run code when it is loaded, this file cannot.
A test checks that both sides give the same probabilities.
"""

from __future__ import annotations

import io
import json
import re
import zipfile
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any, Protocol

import numpy as np
from numpy.typing import NDArray

_WORD = re.compile(r"[^\W_]{2,}")
_FORMAT = 1
_EPOCH = (1980, 1, 1, 0, 0, 0)  # The oldest time a zip file can hold


class Text(Protocol):
    """Anything with a title and an abstract."""

    @property
    def title(self) -> str: ...
    @property
    def abstract(self) -> str: ...


def words(text: str) -> list[str]:
    """Lower-case words of two or more letters or digits."""
    return _WORD.findall(text.lower())


def terms(text: Text) -> list[str]:
    """What the model reads: every word and every pair of neighbours.

    The title counts twice, because it says in ten words what the abstract says in two hundred.
    This function is the only tokenizer: training and serving both call it.
    """
    title, abstract = words(text.title), words(text.abstract)
    pairs = [f"{a} {b}" for part in (title, title, abstract) for a, b in pairwise(part)]
    return title + title + abstract + pairs


@dataclass(frozen=True, slots=True)
class Prediction:
    """The answer for one text."""

    probabilities: dict[str, float]
    """Every category, the most probable first. They sum to one."""
    evidence: list[tuple[str, float]]
    """The terms that spoke most for the first category, and how much each added to its score."""
    word_count: int
    known_words: float
    """Share of the words that the model has seen in training."""

    @property
    def category(self) -> str:
        return next(iter(self.probabilities))

    @property
    def probability(self) -> float:
        return next(iter(self.probabilities.values()))


class BrokenModel(ValueError):
    """The bytes are not a model this code can read."""


@dataclass(frozen=True)
class TextModel:
    """TF-IDF and multinomial logistic regression, ready to score."""

    categories: tuple[str, ...]
    vocabulary: dict[str, int]
    idf: NDArray[np.float32]
    weights: NDArray[np.float32]
    """One row per term, one column per category."""
    bias: NDArray[np.float32]

    def _vector(self, text: Text) -> tuple[list[str], NDArray[np.intp], NDArray[np.float32]]:
        """The TF-IDF vector: the known terms, their rows in the table and their values."""
        counts = Counter(term for term in terms(text) if term in self.vocabulary)
        found = list(counts)
        index = np.array([self.vocabulary[term] for term in found], dtype=np.intp)
        count = np.array([counts[term] for term in found], dtype=np.float32)
        values = (1 + np.log(count)) * self.idf[index]
        length = np.linalg.norm(values)
        return found, index, values / length if length > 0 else values

    def _score(self, index: NDArray[np.intp], values: NDArray[np.float32]) -> NDArray[np.float64]:
        scores = (values @ self.weights[index] + self.bias).astype(np.float64)
        odds = np.exp(scores - scores.max())
        return np.asarray(odds / odds.sum(), dtype=np.float64)

    def probabilities(self, texts: Iterable[Text]) -> NDArray[np.float64]:
        """One row per text, one column per category in the order of ``categories``."""
        rows = [self._score(*self._vector(text)[1:]) for text in texts]
        return np.array(rows).reshape(-1, len(self.categories))

    def predict(self, text: Text, *, evidence: int = 5) -> Prediction:
        """The categories for one text, and the terms behind the first of them."""
        found, index, values = self._vector(text)
        scores = self._score(index, values)
        order = np.argsort(-scores, kind="stable")

        # What sets the first category apart: a term's part of its score minus the average part.
        rows = self.weights[index]
        parts = values * (rows[:, order[0]] - rows.mean(axis=1))
        strongest = [i for i in np.argsort(-parts, kind="stable")[:evidence] if parts[i] > 0]

        count, known = self.known_words(text)
        return Prediction(
            probabilities={self.categories[i]: float(scores[i]) for i in order},
            evidence=[(found[i], float(parts[i])) for i in strongest],
            word_count=count,
            known_words=known,
        )

    def known_words(self, text: Text) -> tuple[int, float]:
        """How many words a text has, and which share of them the model knows."""
        found = words(text.title) + words(text.abstract)
        if not found:
            return 0, 0.0
        return len(found), sum(word in self.vocabulary for word in found) / len(found)

    def to_bytes(self) -> bytes:
        """The model as one zip file. The same model always gives the same bytes."""
        ordered = sorted(self.vocabulary, key=self.vocabulary.__getitem__)
        header = {"format": _FORMAT, "categories": self.categories, "terms": ordered}
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            _add(archive, "model.json", json.dumps(header, ensure_ascii=False).encode())
            for name in ("idf", "weights", "bias"):
                array = io.BytesIO()
                np.save(array, getattr(self, name), allow_pickle=False)
                _add(archive, f"{name}.npy", array.getvalue())
        return buffer.getvalue()

    @classmethod
    def from_bytes(cls, data: bytes) -> TextModel:
        """Read what ``to_bytes`` wrote. Nothing in the file is ever executed."""
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as archive:
                header: dict[str, Any] = json.loads(archive.read("model.json"))
                idf, weights, bias = (
                    np.load(io.BytesIO(archive.read(f"{name}.npy")), allow_pickle=False)
                    for name in ("idf", "weights", "bias")
                )
            version, categories, ordered = header["format"], header["categories"], header["terms"]
        except (zipfile.BadZipFile, KeyError, ValueError) as error:
            raise BrokenModel(f"not a model file: {error}") from error
        if version != _FORMAT:
            raise BrokenModel(f"format {version} is not known, expected {_FORMAT}")
        if weights.shape != (len(ordered), len(categories)) or idf.shape != (len(ordered),):
            raise BrokenModel("the arrays do not fit the vocabulary and the categories")
        return cls(
            categories=tuple(categories),
            vocabulary={term: i for i, term in enumerate(ordered)},
            idf=idf,
            weights=weights,
            bias=bias,
        )


def _add(archive: zipfile.ZipFile, name: str, data: bytes) -> None:
    entry = zipfile.ZipInfo(name, date_time=_EPOCH)
    entry.compress_type = zipfile.ZIP_DEFLATED
    archive.writestr(entry, data)


def best_categories(
    model: TextModel, texts: Sequence[Text]
) -> tuple[list[str], NDArray[np.float64]]:
    """For many texts: the most probable category of each, and its probability."""
    scores = model.probabilities(texts)
    best = scores.argmax(axis=1)
    return [model.categories[i] for i in best], scores[np.arange(len(scores)), best]
