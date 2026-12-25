"""The scorer must agree with scikit-learn, and its file must be safe to load."""

from __future__ import annotations

import io
import pickle
import zipfile
from dataclasses import replace

import numpy as np
import pytest
from sklearn.feature_extraction.text import TfidfVectorizer

from invented import paper, papers
from papershelf.ml.model import BrokenModel, TextModel, best_categories, terms, words
from papershelf.ml.training import Recipe, fit, logistic_regression

TRAINING = papers(400, signal=0.3)
NEW = papers(200, first=400, signal=0.3, jargon=0.2, seed=1)


@pytest.fixture(scope="module")
def model() -> TextModel:
    return fit(TRAINING, Recipe())


def test_the_scorer_agrees_with_scikit_learn(model: TextModel) -> None:
    recipe = Recipe()
    vectorizer = TfidfVectorizer(analyzer=terms, sublinear_tf=True, min_df=recipe.min_papers)
    labels = [p.primary_category for p in TRAINING]
    matrix = vectorizer.fit_transform(TRAINING)
    classifier = logistic_regression(recipe.alpha)
    expected = classifier.fit(matrix, labels).predict_proba(vectorizer.transform(NEW))

    assert model.categories == tuple(classifier.classes_)
    np.testing.assert_allclose(model.probabilities(NEW), expected, atol=1e-5)


def test_two_categories_agree_as_well() -> None:
    """scikit-learn stores a single row of weights for two classes."""
    pair = [p for p in TRAINING if p.primary_category in {"cs.RO", "cs.CR"}]
    small = fit(pair, Recipe())
    answers, _ = best_categories(small, pair)
    assert np.mean([a == p.primary_category for a, p in zip(answers, pair, strict=True)]) > 0.95
    np.testing.assert_allclose(small.probabilities(pair).sum(axis=1), 1)


def test_one_text_and_many_give_the_same(model: TextModel) -> None:
    answers, probabilities = best_categories(model, NEW)
    for i in range(20):
        one = model.predict(NEW[i])
        assert one.category == answers[i]
        assert one.probability == pytest.approx(probabilities[i])
        assert sum(one.probabilities.values()) == pytest.approx(1)
        assert list(one.probabilities.values()) == sorted(one.probabilities.values(), reverse=True)


def test_the_evidence_is_in_the_text_and_speaks_for_the_answer(model: TextModel) -> None:
    text = paper(1, title="Grasp planning", abstract="A robot arm with a gripper and a manipulator")
    answer = model.predict(text)
    assert answer.category == "cs.RO"
    assert answer.evidence
    assert {term for term, _ in answer.evidence} <= set(terms(text))
    assert all(weight > 0 for _, weight in answer.evidence)
    assert [w for _, w in answer.evidence] == sorted((w for _, w in answer.evidence), reverse=True)


def test_words_nobody_knows(model: TextModel) -> None:
    answer = model.predict(paper(1, title="zzz", abstract="xxx yyy"))
    assert (answer.word_count, answer.known_words, answer.evidence) == (3, 0.0, [])
    assert sum(answer.probabilities.values()) == pytest.approx(1)

    half = model.predict(paper(1, title="robot", abstract="xxx"))
    assert half.known_words == 0.5
    assert model.predict(paper(1, title="?", abstract="-")).word_count == 0


def test_words_are_lower_case_and_longer_than_a_letter() -> None:
    text = "A Zero-Shot model_v2: $\\alpha$ for Schrödinger's 10 cats"
    assert words(text) == [
        "zero",
        "shot",
        "model",
        "v2",
        "alpha",
        "for",
        "schrödinger",
        "10",
        "cats",
    ]


def test_the_title_counts_twice_and_pairs_stay_within_a_part() -> None:
    found = terms(paper(1, title="Robot arms", abstract="Two grippers"))
    assert sorted(found) == sorted(
        [
            "robot",
            "arms",
            "robot",
            "arms",
            "two",
            "grippers",
            "robot arms",
            "robot arms",
            "two grippers",
        ]
    )


def test_a_model_survives_the_trip_to_a_file(model: TextModel) -> None:
    data = model.to_bytes()
    copy = TextModel.from_bytes(data)
    np.testing.assert_array_equal(copy.probabilities(NEW), model.probabilities(NEW))
    assert copy.to_bytes() == data


def test_the_same_papers_give_the_same_file(model: TextModel) -> None:
    assert fit(TRAINING, Recipe()).to_bytes() == model.to_bytes()


class _RunsCode:
    def __reduce__(self) -> tuple[object, tuple[str]]:
        return pytest.fail, ("loading a model file ran code from it",)


def _with(data: bytes, name: str, content: bytes) -> bytes:
    """The same archive with one member replaced."""
    result = io.BytesIO()
    with zipfile.ZipFile(io.BytesIO(data)) as old, zipfile.ZipFile(result, "w") as new:
        for member in old.namelist():
            new.writestr(member, content if member == name else old.read(member))
    return result.getvalue()


def test_a_file_cannot_run_code(model: TextModel) -> None:
    evil = io.BytesIO()
    np.save(evil, np.array([_RunsCode()], dtype=object), allow_pickle=True)
    for data in (
        pickle.dumps(_RunsCode()),
        _with(model.to_bytes(), "idf.npy", evil.getvalue()),
        _with(model.to_bytes(), "idf.npy", pickle.dumps(_RunsCode())),
    ):
        with pytest.raises(BrokenModel):
            TextModel.from_bytes(data)


def test_a_damaged_file_is_refused(model: TextModel) -> None:
    data = model.to_bytes()
    short = io.BytesIO()
    np.save(short, model.idf[:-1])
    unknown = b'{"format": 99, "categories": [], "terms": []}'
    for broken in (
        b"",
        data[:-100],
        _with(data, "idf.npy", short.getvalue()),
        _with(data, "model.json", unknown),
        _with(data, "model.json", b"{}"),
    ):
        with pytest.raises(BrokenModel):
            TextModel.from_bytes(broken)


def test_bias_alone_does_not_break_a_text_without_terms(model: TextModel) -> None:
    """A length of zero must not divide by zero."""
    flat = replace(model, bias=np.zeros_like(model.bias))
    scores = flat.probabilities([paper(1, title="zzz", abstract="xxx")])
    np.testing.assert_allclose(scores, 1 / len(model.categories))
