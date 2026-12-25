"""The statistics behind a release: right values, and the right amount of doubt."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import f1_score

from papershelf.ml.scores import (
    count,
    f1_change,
    f1_gain,
    f1_interval,
    f1_scores,
    macro_f1,
    population_stability_index,
    report,
)

LABELS = ["a", "b", "c"]


def answers(truth: list[str], accuracy: float, seed: int) -> list[str]:
    """A model that is right with a given probability and guesses otherwise."""
    rng = np.random.default_rng(seed)
    return [t if rng.random() < accuracy else str(rng.choice(LABELS)) for t in truth]


@pytest.fixture
def truth() -> list[str]:
    return [str(x) for x in np.random.default_rng(0).choice(LABELS, size=1000, p=[0.6, 0.3, 0.1])]


def test_f1_agrees_with_scikit_learn(truth: list[str]) -> None:
    given = answers(truth, 0.7, seed=1)
    confusion = count(LABELS, truth, given)
    assert f1_scores(confusion) == pytest.approx(f1_score(truth, given, average=None))
    assert float(macro_f1(confusion)) == pytest.approx(f1_score(truth, given, average="macro"))


def test_a_category_that_does_not_occur_is_left_out() -> None:
    assert float(macro_f1([[5, 0, 0], [0, 5, 0], [0, 0, 0]])) == 1.0


def test_the_interval_holds_the_value(truth: list[str]) -> None:
    result = f1_interval(count(LABELS, truth, answers(truth, 0.7, seed=1)))
    assert result.low < result.value < result.high
    assert result.high - result.low < 0.1


def test_the_interval_is_right_95_times_in_100() -> None:
    """Draw many samples from a known population and see how often the interval holds the truth."""
    population = np.array([[50, 8, 2], [5, 20, 5], [2, 3, 5]]) / 100
    target = float(macro_f1(population))
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(300):
        sample = rng.multinomial(800, population.ravel()).reshape(3, 3)
        interval = f1_interval(sample)
        hits += interval.low <= target <= interval.high
    assert 0.91 <= hits / 300 <= 0.98


def test_a_model_is_not_better_than_itself(truth: list[str]) -> None:
    same = answers(truth, 0.7, seed=1)
    gain = f1_gain(count(LABELS, truth, same, same))
    assert (gain.value, gain.low, gain.high) == (0, 0, 0)


def test_equally_good_models_differ_by_noise(truth: list[str]) -> None:
    gain = f1_gain(count(LABELS, truth, answers(truth, 0.7, 1), answers(truth, 0.7, 2)))
    assert gain.value != 0
    assert gain.low < 0 < gain.high


def test_a_better_model_is_seen_and_so_is_a_worse_one(truth: list[str]) -> None:
    weak, strong = answers(truth, 0.6, 1), answers(truth, 0.8, 2)
    assert f1_gain(count(LABELS, truth, weak, strong)).low > 0
    assert f1_gain(count(LABELS, truth, strong, weak)).high < 0


def test_comparing_on_the_same_papers_is_sharper(truth: list[str]) -> None:
    """Two models that agree on most papers: the paired interval is far narrower."""
    first = answers(truth, 0.7, seed=1)
    second = [t if i % 20 == 0 else a for i, (t, a) in enumerate(zip(truth, first, strict=True))]
    paired = f1_gain(count(LABELS, truth, first, second))
    separate = f1_change(count(LABELS, truth, first), count(LABELS, truth, second))
    assert paired.value == pytest.approx(separate.value)
    assert (paired.high - paired.low) < 0.5 * (separate.high - separate.low)
    assert paired.low > 0 > separate.low


def test_psi() -> None:
    assert population_stability_index([10, 20, 30], [10, 20, 30]) == 0
    assert population_stability_index([100, 100], [102, 98]) < 0.01
    assert population_stability_index([100, 100, 100], [250, 40, 10]) > 0.25
    assert np.isfinite(population_stability_index([100, 0], [0, 100]))


def test_the_report_counts_cross_lists() -> None:
    truth, given = ["a", "a", "b", "c"], ["a", "b", "b", "a"]
    listed = [["a"], ["a", "b"], ["b"], ["c"]]
    result = report(LABELS, truth, listed, given, np.array([0.95, 0.55, 0.9, 0.31]))
    assert result["accuracy"] == 0.5
    assert result["accuracy_with_cross_lists"] == 0.75
    assert (result["errors"], result["errors_that_are_cross_lists"]) == (2, 1)
    assert result["always_the_largest_category"] == 0.5
    assert result["confusion"] == [[1, 1, 0], [0, 1, 0], [1, 0, 0]]
    assert result["confusion_cross_listed"] == [[1, 1, 0], [0, 1, 0], [0, 0, 0]]
    assert result["per_category"]["a"] == {"papers": 2, "precision": 0.5, "recall": 0.5, "f1": 0.5}
    assert [(g["from"], g["papers"], g["was_right"]) for g in result["calibration"]] == [
        (0.3, 1, 0),
        (0.5, 1, 0),
        (0.9, 2, 1),
    ]


def test_the_report_of_a_model_that_is_always_wrong() -> None:
    result = report(LABELS, ["a", "b"], [["a"], ["b"]], ["b", "c"], np.array([0.5, 0.5]))
    assert result["macro_f1"]["value"] == 0
    assert result["accuracy_with_cross_lists"] == 0
    assert result["confusion_cross_listed"] == [[0] * 3] * 3
