"""Train a model on older papers and test it on newer ones."""

from __future__ import annotations

import hashlib
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime
from importlib import resources
from importlib.metadata import version
from typing import TYPE_CHECKING, Protocol

import numpy as np

from papershelf.db.tables import Json
from papershelf.errors import NotPossible
from papershelf.ml.model import Text, TextModel, best_categories, terms
from papershelf.ml.scores import report

if TYPE_CHECKING:
    from sklearn.linear_model import LogisticRegression


class LabelledPaper(Text, Protocol):
    """What training needs to know about a paper."""

    @property
    def arxiv_id(self) -> str: ...
    @property
    def version(self) -> int: ...
    @property
    def primary_category(self) -> str: ...
    @property
    def categories(self) -> Sequence[str]: ...
    @property
    def published_at(self) -> datetime: ...


class NotEnoughPapers(NotPossible):
    """There is too little to learn from, or to test on."""


@dataclass(frozen=True, slots=True)
class Recipe:
    """The settings of a training run. ``results/models.json`` shows how they were chosen."""

    alpha: float = 0.01
    """Strength of the regularisation."""
    min_papers: int = 3
    """A term must occur in this many papers to be learnt."""
    test_papers: int = 500
    """The newest papers, which the model does not see. Never more than a fifth of all."""

    def as_json(self) -> Json:
        return asdict(self)


def split_by_date[P: LabelledPaper](
    papers: Iterable[P], test_papers: int
) -> tuple[list[P], list[P]]:
    """Older papers to train on, the newest to test on, with a clean cut in time.

    In service the model always reads papers that are newer than its training data. A random
    split would let it see the vocabulary of the test period, and would flatter it.

    The test takes a number of papers and not a share of them. How small a gain it can prove
    depends on the number alone, and whatever it takes is missing from the training at its most
    valuable end.
    """
    ordered = sorted(papers, key=lambda paper: (paper.published_at, paper.arxiv_id))
    if not ordered:
        raise NotEnoughPapers("there are no papers to train on")
    size = max(1, min(test_papers, len(ordered) // 5))
    cut = ordered[-size].published_at
    older = [paper for paper in ordered if paper.published_at < cut]
    return older, ordered[len(older) :]


def logistic_regression(alpha: float) -> LogisticRegression:
    """The classifier, with a solver that goes all the way to the optimum.

    The default one stops a little before it. Where it stops depends on the processor, so the same
    papers gave one model on arm64 and another on x86-64. Newton's method takes half the time.
    """
    from sklearn.linear_model import LogisticRegression

    return LogisticRegression(alpha=alpha, solver="newton-cg", tol=1e-6)


def fit(papers: Sequence[LabelledPaper], recipe: Recipe) -> TextModel:
    """Learn the terms, their weights and nothing else."""
    # Only training needs scikit-learn; the service runs without it.
    from sklearn.feature_extraction.text import TfidfVectorizer
    from threadpoolctl import threadpool_limits

    labels = [paper.primary_category for paper in papers]
    rare = [c for c, n in Counter(labels).items() if n < recipe.min_papers]
    if len(set(labels)) < 2 or rare:
        raise NotEnoughPapers(
            f"every category needs {recipe.min_papers} papers and there must be two categories"
            + (f", too few in {', '.join(sorted(rare))}" if rare else "")
        )
    vectorizer = TfidfVectorizer(analyzer=terms, sublinear_tf=True, min_df=recipe.min_papers)
    matrix = vectorizer.fit_transform(papers)
    classifier = logistic_regression(recipe.alpha)
    # The matrix is sparse and gives several threads nothing to share. With one thread for each of
    # 15 cores, OpenBLAS needs two to three times as long as with a single one.
    with threadpool_limits(1):
        classifier.fit(matrix, labels)

    weights, bias = classifier.coef_, classifier.intercept_
    if len(classifier.classes_) == 2:  # scikit-learn keeps one row for two classes
        weights, bias = np.vstack([-weights, weights]) / 2, np.concatenate([-bias, bias]) / 2
    return TextModel(
        categories=tuple(str(c) for c in classifier.classes_),
        vocabulary={str(term): int(i) for term, i in vectorizer.vocabulary_.items()},
        idf=vectorizer.idf_.astype(np.float32),
        weights=weights.T.astype(np.float32),
        bias=bias.astype(np.float32),
    )


def evaluate(model: TextModel, papers: Sequence[LabelledPaper]) -> Json:
    """Score a model on papers it has not seen."""
    answers, probabilities = best_categories(model, papers)
    return report(
        model.categories,
        [paper.primary_category for paper in papers],
        [paper.categories for paper in papers],
        answers,
        probabilities,
    )


def reference(
    model: TextModel, trained_on: Sequence[LabelledPaper], tested_on: Sequence[LabelledPaper]
) -> Json:
    """What is normal for this model at release. The drift report compares later papers with it.

    The mix of categories is that of the training papers. How many words are known, and how sure
    the model is, come from the test papers: in the training papers every frequent word is known
    by construction.
    """
    _, sure = best_categories(model, tested_on)
    known = [model.known_words(paper)[1] for paper in tested_on]
    return {
        "categories": dict(sorted(Counter(p.primary_category for p in trained_on).items())),
        "known_words": _histogram(known),
        "confidence": _histogram(sure),
        "mean_known_words": round(float(np.mean(known)), 4),
        "mean_confidence": round(float(np.mean(sure)), 4),
    }


def _histogram(values: Sequence[float] | np.ndarray) -> Json:
    """Ten equally filled bins: the edges between them, and how many values each holds.

    There are fewer bins when many values are equal, but always two at least.
    """
    edges = [float(e) for e in np.unique(np.quantile(values, np.arange(1, 10) / 10).round(6))]
    counts, _ = np.histogram(values, bins=[-np.inf, *edges, np.inf])
    return {"edges": edges, "counts": counts.tolist()}


def fingerprint(papers: Iterable[LabelledPaper]) -> str:
    """Which papers, in which versions and with which labels, went into a model."""
    lines = sorted(f"{p.arxiv_id}v{p.version} {p.primary_category}\n" for p in papers)
    return hashlib.sha256("".join(lines).encode()).hexdigest()


def code_version() -> str:
    """The version of the package and a hash of its source, which also works without git."""
    digest = hashlib.sha256()
    root = resources.files("papershelf")
    with resources.as_file(root) as folder:
        for path in sorted(folder.rglob("*.py")):
            digest.update(path.relative_to(folder).as_posix().encode())
            digest.update(path.read_bytes())
    return f"{version('papershelf')}+{digest.hexdigest()[:12]}"
