"""Older papers to learn from, newer papers to be judged on."""

from __future__ import annotations

import subprocess
import sys
from datetime import timedelta

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from invented import START, paper, papers
from papershelf.ml.model import terms
from papershelf.ml.training import (
    NotEnoughPapers,
    Recipe,
    code_version,
    evaluate,
    fingerprint,
    fit,
    reference,
    split_by_date,
)


def test_the_test_papers_are_all_newer() -> None:
    older, newer = split_by_date(reversed(papers(100)), 15)
    assert (len(older), len(newer)) == (85, 15)
    assert max(p.published_at for p in older) < min(p.published_at for p in newer)


def test_the_test_takes_a_fifth_at_most() -> None:
    older, newer = split_by_date(papers(100), 500)
    assert (len(older), len(newer)) == (80, 20)


def test_papers_of_the_same_moment_stay_together() -> None:
    batch = [paper(100 + i, published=START + timedelta(days=30)) for i in range(6)]
    older, newer = split_by_date([*papers(24), *batch], 4)
    assert (len(older), len(newer)) == (24, 6)


def test_no_papers() -> None:
    with pytest.raises(NotEnoughPapers):
        split_by_date([], 20)


def test_a_category_needs_a_few_papers() -> None:
    with pytest.raises(NotEnoughPapers, match=r"too few in cs\.CR"):
        fit([*[paper(i) for i in range(10)], paper(11, category="cs.CR")], Recipe())


def test_a_trained_model_beats_guessing() -> None:
    older, newer = split_by_date(papers(600), 500)
    result = evaluate(fit(older, Recipe()), newer)
    assert result["macro_f1"]["low"] > 0.8
    assert result["accuracy"] > 2 * result["always_the_largest_category"]


def test_training_goes_all_the_way_to_the_optimum() -> None:
    """There the loss is flat. A solver that stops before it gives a model of its own making."""
    some, recipe = papers(400), Recipe()
    model = fit(some, recipe)
    vectorizer = TfidfVectorizer(analyzer=terms, sublinear_tf=True, min_df=recipe.min_papers)
    matrix = vectorizer.fit_transform(some)
    truth = [[c == p.primary_category for c in model.categories] for p in some]
    error = model.probabilities(some) - np.array(truth)
    slope = (matrix.T @ error + recipe.alpha * model.weights) / len(some)
    assert np.abs(slope).max() < 2e-6
    assert np.abs(error.mean(axis=0)).max() < 2e-6


def test_the_reference_describes_training_and_test() -> None:
    older, newer = split_by_date(papers(600), 500)
    normal = reference(fit(older, Recipe()), older, newer)
    assert sum(normal["categories"].values()) == len(older)
    for name in ("known_words", "confidence"):
        assert sum(normal[name]["counts"]) == len(newer)
        assert len(normal[name]["counts"]) == len(normal[name]["edges"]) + 1
    assert 0 < normal["mean_confidence"] <= 1


def test_the_fingerprint_depends_on_the_papers_and_not_on_their_order() -> None:
    some = papers(20)
    assert fingerprint(some) == fingerprint(reversed(some))
    assert fingerprint(some) != fingerprint(some[1:])
    relabelled = [paper(1, category="cs.CR"), *some[1:]]
    assert fingerprint(relabelled) != fingerprint([paper(1), *some[1:]])


def test_the_code_version_names_the_source() -> None:
    release, _, digest = code_version().partition("+")
    assert release.count(".") == 2
    assert len(digest) == 12
    assert code_version() == code_version()


def test_the_service_runs_without_scikit_learn() -> None:
    """Its image does not contain it, so importing the API must not need it."""
    program = (
        "import sys; sys.modules['sklearn'] = sys.modules['scipy'] = None\n"
        "import papershelf.api.app, papershelf.worker, papershelf.ml.drift, papershelf.cli"
    )
    assert subprocess.run([sys.executable, "-c", program], check=False).returncode == 0
