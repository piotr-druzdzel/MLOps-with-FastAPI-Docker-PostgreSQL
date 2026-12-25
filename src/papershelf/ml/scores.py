"""How good a model is, and whether a difference is more than noise.

Everything here starts from a table of counts: how many papers of category *t* got the answer
*a*. The F1 score depends on nothing else, so the bootstrap can draw new tables instead of new
papers. Drawing ``n`` papers with replacement and counting them is the same as one multinomial
draw over the cells of the table, and it is fast enough to be done 2,000 times on every call.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from papershelf.db.tables import Json

RESAMPLES = 2000
CONFIDENCE = 0.95

type Counts = NDArray[np.int64]
type Numbers = NDArray[np.float64]


@dataclass(frozen=True, slots=True)
class Interval:
    """A value, and the range that holds it in 95 of 100 resamples."""

    value: float
    low: float
    high: float

    def as_json(self) -> dict[str, float]:
        return {key: round(value, 4) for key, value in asdict(self).items()}


def count(labels: Sequence[str], *columns: Sequence[str]) -> Counts:
    """A table of counts with one axis per column, each in the order of ``labels``.

    ``count(labels, truth, answers)`` is the confusion matrix. With the answers of a second
    model it gets a third axis, and still knows which papers both models got right.
    """
    position = {label: i for i, label in enumerate(labels)}
    table = np.zeros((len(labels),) * len(columns), dtype=np.int64)
    cells = (np.array([position[x] for x in column], dtype=np.int64) for column in columns)
    np.add.at(table, tuple(cells), 1)
    return table


def f1_scores(confusion: ArrayLike) -> Numbers:
    """F1 of every category, 0 for one that does not occur. Accepts a stack of matrices."""
    table = np.asarray(confusion, dtype=np.float64)
    right = np.diagonal(table, axis1=-2, axis2=-1)
    in_truth, in_answers = table.sum(axis=-1), table.sum(axis=-2)
    return np.divide(2 * right, in_truth + in_answers, out=np.zeros_like(right), where=in_truth > 0)


def macro_f1(confusion: ArrayLike) -> Numbers:
    """F1 per category, averaged over the categories that occur. Accepts a stack of matrices."""
    occur = (np.asarray(confusion).sum(axis=-1) > 0).sum(axis=-1)
    return np.asarray(f1_scores(confusion).sum(axis=-1) / np.maximum(occur, 1))


def _resample(table: Counts, seed: int) -> NDArray[np.int64]:
    total = int(table.sum())
    draws = np.random.default_rng(seed).multinomial(total, table.ravel() / total, size=RESAMPLES)
    return draws.reshape(RESAMPLES, *table.shape)


def _interval(value: float, samples: Numbers) -> Interval:
    tail = (1 - CONFIDENCE) / 2
    low, high = np.quantile(samples, [tail, 1 - tail])
    return Interval(float(value), float(low), float(high))


def f1_interval(confusion: Counts, *, seed: int = 0) -> Interval:
    """The macro F1 of one model with its 95% interval."""
    return _interval(float(macro_f1(confusion)), macro_f1(_resample(confusion, seed)))


def f1_gain(table: Counts, *, seed: int = 0) -> Interval:
    """How much better the second model is, from ``count(labels, truth, first, second)``.

    Both models are scored on the same papers in every resample. What is hard for both cancels
    out, so this interval is much narrower than two separate ones would suggest.
    """

    def gain(tables: Counts) -> Numbers:
        return macro_f1(tables.sum(axis=-2)) - macro_f1(tables.sum(axis=-1))

    return _interval(float(gain(table)), gain(_resample(table, seed)))


def f1_change(before: Counts, now: Counts, *, seed: int = 0) -> Interval:
    """The change between two confusion matrices of the same model on different papers."""
    samples = macro_f1(_resample(now, seed + 1)) - macro_f1(_resample(before, seed))
    return _interval(float(macro_f1(now) - macro_f1(before)), samples)


def population_stability_index(expected: ArrayLike, actual: ArrayLike) -> float:
    """PSI, the usual measure of how far a distribution has moved. 0 means not at all.

    By convention, 0.1 is worth a look and 0.25 is a real shift. Half a count is added to every
    bin, so that an empty one does not make the result infinite.
    """
    e, a = np.asarray(expected, dtype=np.float64) + 0.5, np.asarray(actual, dtype=np.float64) + 0.5
    e, a = e / e.sum(), a / a.sum()
    return float(((a - e) * np.log(a / e)).sum())


def report(
    labels: Sequence[str],
    truth: Sequence[str],
    listed: Sequence[Sequence[str]],
    answers: Sequence[str],
    probabilities: Numbers,
) -> Json:
    """Everything worth keeping about one test, as plain JSON.

    ``listed`` holds all categories of each paper, the cross-lists included.
    """
    confusion = count(labels, truth, answers)
    right = np.array([a == t for a, t in zip(answers, truth, strict=True)])
    cross = np.array([a in every for a, every in zip(answers, listed, strict=True)])
    hits, papers, answered = np.diag(confusion), confusion.sum(axis=1), confusion.sum(axis=0)
    kept = [(t, a) for t, a, yes in zip(truth, answers, cross, strict=True) if yes]
    cross_listed = count(labels, [t for t, _ in kept], [a for _, a in kept])
    return {
        "papers": len(truth),
        "macro_f1": f1_interval(confusion).as_json(),
        "accuracy": round(float(right.mean()), 4),
        "accuracy_with_cross_lists": round(float(cross.mean()), 4),
        "errors": int((~right).sum()),
        "errors_that_are_cross_lists": int((cross & ~right).sum()),
        "always_the_largest_category": round(float(papers.max() / papers.sum()), 4),
        "calibration": _calibration(right, probabilities),
        "per_category": {
            label: {
                "papers": int(papers[i]),
                "precision": round(float(hits[i] / max(answered[i], 1)), 4),
                "recall": round(float(hits[i] / max(papers[i], 1)), 4),
                "f1": round(float(2 * hits[i] / max(papers[i] + answered[i], 1)), 4),
            }
            for i, label in enumerate(labels)
        },
        "labels": list(labels),
        "confusion": confusion.tolist(),
        # The part of it where the answer is one of the paper's own categories.
        "confusion_cross_listed": cross_listed.tolist(),
    }


def _calibration(right: NDArray[np.bool_], probabilities: Numbers) -> list[Json]:
    """Papers grouped by how sure the model said it was: how often was it right?"""
    group = np.minimum((probabilities * 10).astype(int), 9)
    return [
        {
            "from": g / 10,
            "papers": int((group == g).sum()),
            "said": round(float(probabilities[group == g].mean()), 4),
            "was_right": round(float(right[group == g].mean()), 4),
        }
        for g in range(10)
        if (group == g).any()
    ]
