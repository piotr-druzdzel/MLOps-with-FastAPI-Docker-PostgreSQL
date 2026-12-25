"""The measurements behind the README: which model, and what the rule for a release is worth.

    uv run --group embeddings python scripts/experiments.py models
    uv run python scripts/experiments.py replay
    uv run python scripts/experiments.py others
    uv run python scripts/experiments.py windows
    uv run python scripts/experiments.py rules
    uv run python scripts/experiments.py gate

Each one reads the seed papers and writes a file in ``results/``. ``scripts/report.py`` makes the
charts and the tables of the README from them. ``replay`` starts its own PostgreSQL in Docker.
``others`` also needs the papers that ``scripts/build_seed.py`` leaves in ``.cache``.
"""

from __future__ import annotations

import asyncio
import hashlib
import os
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from itertools import pairwise, product
from typing import Any

import numpy as np
from numpy.typing import NDArray
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import ComplementNB
from sklearn.svm import LinearSVC
from sqlalchemy.orm import undefer

from common import CACHE, OTHERS, SEED, machine, save, throw_away_postgres
from papershelf.arxiv.atom import PaperRecord
from papershelf.categories import CATEGORIES
from papershelf.config import Settings
from papershelf.db.engine import connect
from papershelf.db.migrate import upgrade
from papershelf.db.tables import Json, Model
from papershelf.ml import drift, training
from papershelf.ml.model import TextModel, best_categories, terms, words
from papershelf.ml.release import Champion, Verdict, judge, load_champion, train_and_release
from papershelf.ml.scores import (
    RESAMPLES,
    Interval,
    count,
    f1_gain,
    f1_interval,
    f1_scores,
    macro_f1,
)
from papershelf.ml.training import Recipe
from papershelf.seed import load_seed, read_seed

LABELS = list(CATEGORIES)

type Papers = Sequence[PaperRecord]
type Answers = list[str]


def day(year: int, month: int = 1) -> datetime:
    return datetime(year, month, 1, tzinfo=UTC)


def between(papers: Papers, first: datetime, last: datetime) -> list[PaperRecord]:
    return [paper for paper in papers if first <= paper.published_at < last]


def truth_of(papers: Papers) -> Answers:
    return [paper.primary_category for paper in papers]


def some_of(papers: Papers, share: float, rng: np.random.Generator) -> list[PaperRecord]:
    """What is left when the others get lost on the way to a training."""
    kept = rng.choice(len(papers), size=round(share * len(papers)), replace=False)
    return [papers[i] for i in sorted(kept)]


# --- Which model ------------------------------------------------------------------------------

START, TEST_FROM, END = day(2017), day(2025), day(2027)
# Settings are chosen here: train on everything before the first year, look at the next two.
FOLDS = [(day(2019), day(2021)), (day(2021), day(2023)), (day(2023), day(2025))]


class TermsAnd:
    """TF-IDF of the service's own terms, followed by a classifier of scikit-learn."""

    def __init__(self, make: Callable[[float], Any], analyzer: Callable[..., list[str]] = terms):
        self.make, self.analyzer = make, analyzer

    def answers(self, setting: float, older: Papers, newer: Papers) -> Answers:
        vectorizer = TfidfVectorizer(
            analyzer=self.analyzer, sublinear_tf=True, min_df=Recipe().min_papers
        )
        classifier = self.make(setting)
        classifier.fit(vectorizer.fit_transform(older), truth_of(older))
        return [str(answer) for answer in classifier.predict(vectorizer.transform(newer))]


class EmbeddingsAnd:
    """The sentence model bge-small, followed by logistic regression."""

    NAME = "BAAI/bge-small-en-v1.5"

    def __init__(self, papers: Papers) -> None:
        # The model is public. Nothing personal has to go with the request for it.
        os.environ |= {"HF_HUB_DISABLE_IMPLICIT_TOKEN": "1", "HF_HUB_DISABLE_TELEMETRY": "1"}
        from fastembed import TextEmbedding

        CACHE.mkdir(exist_ok=True)
        encoder = TextEmbedding(self.NAME, threads=4, cache_dir=str(CACHE / "fastembed"))
        texts = [f"{paper.title}. {paper.abstract}" for paper in papers]
        started = time.perf_counter()
        for text in texts[:100]:
            list(encoder.embed([text]))
        self.milliseconds = 1000 * (time.perf_counter() - started) / 100

        key = hashlib.sha256("\n".join(texts).encode()).hexdigest()[:12]
        stored = CACHE / f"embeddings-{key}.npy"
        if not stored.exists():
            np.save(stored, np.array(list(encoder.embed(texts, batch_size=32)), dtype=np.float32))
        self.rows = {p.arxiv_id: row for p, row in zip(papers, np.load(stored), strict=True)}
        self.megabytes = sum(f.stat().st_size for f in CACHE.rglob("*.onnx")) / 1e6

    def _matrix(self, papers: Papers) -> NDArray[np.float64]:
        return np.array([self.rows[paper.arxiv_id] for paper in papers], dtype=np.float64)

    def answers(self, setting: float, older: Papers, newer: Papers) -> Answers:
        classifier = training.logistic_regression(setting)
        classifier.fit(self._matrix(older), truth_of(older))
        return [str(answer) for answer in classifier.predict(self._matrix(newer))]


def validate(papers: Papers, answers: Callable[[Papers, Papers], Answers]) -> Answers:
    """Answers for all validation years together, each given by a model of the years before."""
    given: Answers = []
    for first, last in FOLDS:
        given += answers(between(papers, START, first), between(papers, first, last))
    return given


def with_recipe(recipe: Recipe, older: Papers, newer: Papers) -> Answers:
    """Train as the service does, and answer."""
    return best_categories(training.fit(older, recipe), newer)[0]


def score(truth: Answers, given: Answers) -> float:
    return round(float(macro_f1(count(LABELS, truth, given))), 4)


def models() -> None:
    """Choose settings on the papers before 2025, then test every approach once on the rest."""
    papers = list(read_seed(SEED))
    validation = truth_of([p for first, last in FOLDS for p in between(papers, first, last)])

    grid = []
    recipes = [
        Recipe(alpha=alpha, min_papers=least)
        for alpha, least in product((0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0), (2, 3, 5))
    ]
    for recipe in recipes:
        reached = score(validation, validate(papers, partial(with_recipe, recipe)))
        grid.append({"alpha": recipe.alpha, "min_papers": recipe.min_papers, "macro_f1": reached})
        print(grid[-1], flush=True)
    recipe = recipes[int(np.argmax([row["macro_f1"] for row in grid]))]

    def reader(title: int, abstract: int, *, pairs: bool) -> Callable[[PaperRecord], list[str]]:
        def read(paper: PaperRecord) -> list[str]:
            parts = [words(paper.title)] * title + [words(paper.abstract)] * abstract
            singles = [word for part in parts for word in part]
            return singles + [f"{a} {b}" for part in parts for a, b in pairwise(part) if pairs]

        return read

    readers = {
        "as used": terms,
        "title counted once": reader(1, 1, pairs=True),
        "without pairs of words": reader(2, 1, pairs=False),
        "title only": reader(1, 0, pairs=True),
        "abstract only": reader(0, 1, pairs=True),
    }
    kept: dict[str, Answers] = {}
    ablation = []
    for name, analyzer in readers.items():
        approach = TermsAnd(training.logistic_regression, analyzer)
        kept[name] = validate(papers, partial(approach.answers, recipe.alpha))
        change = f1_gain(count(LABELS, validation, kept["as used"], kept[name]))
        ablation.append(
            {
                "variant": name,
                "macro_f1": score(validation, kept[name]),
                "against_as_used": change.as_json(),
            }
        )
        print(ablation[-1], flush=True)

    # Every approach gets its best setting from the validation years, and one try on the test.
    older, newer = between(papers, START, TEST_FROM), between(papers, TEST_FROM, END)
    truth = truth_of(newer)
    started = time.perf_counter()
    model = training.fit(older, recipe)
    seconds = time.perf_counter() - started
    started = time.perf_counter()
    for paper in newer[:500]:
        model.predict(paper)
    milliseconds = 1000 * (time.perf_counter() - started) / 500
    ours = best_categories(model, newer)[0]
    embeddings = EmbeddingsAnd(papers)
    rivals: dict[str, tuple[Any, tuple[float, ...]]] = {
        "Naive Bayes": (TermsAnd(lambda x: ComplementNB(alpha=x)), (0.1, 0.3, 1.0)),
        "Linear SVM": (TermsAnd(lambda x: LinearSVC(C=x)), (0.1, 0.3, 1.0, 3.0)),
        "Sentence embeddings": (embeddings, (0.03, 0.1, 0.3, 1.0)),
    }
    rng = np.random.default_rng(0)
    tested: dict[str, tuple[Answers, float | None]] = {
        "Random guesses": (rng.choice(truth_of(older), size=len(newer)).tolist(), None),
        "TF-IDF, logistic regression": (ours, recipe.alpha),
    }
    validated = {"TF-IDF, logistic regression": kept["as used"]}
    for name, (rival, settings) in rivals.items():
        given_with = {s: validate(papers, partial(rival.answers, s)) for s in settings}
        reached_with = {s: score(validation, given) for s, given in given_with.items()}
        chosen = max(settings, key=reached_with.__getitem__)
        validated[name] = given_with[chosen]
        tested[name] = (rival.answers(chosen, older, newer), chosen)
        print(name, reached_with, flush=True)

    listed = [paper.categories for paper in newer]
    approaches = {
        name: {
            "setting": setting,
            "macro_f1": f1_interval(count(LABELS, truth, given)).as_json(),
            "accuracy": round(
                float(np.mean([a == t for a, t in zip(given, truth, strict=True)])), 4
            ),
            "accuracy_with_cross_lists": round(
                float(np.mean([a in every for a, every in zip(given, listed, strict=True)])), 4
            ),
            "against_the_service": f1_gain(count(LABELS, truth, ours, given)).as_json(),
        }
        for name, (given, setting) in tested.items()
    }
    # The same comparison on the validation years. Their papers chose the settings, so it favours
    # nobody but is no independent test.
    for name, given in validated.items():
        gain = f1_gain(count(LABELS, validation, kept["as used"], given))
        approaches[name]["against_the_service_in_validation"] = gain.as_json()
        print(name, approaches[name], flush=True)
    save(
        "models",
        {
            "machine": machine(),
            "validation": {"from": 2019, "until": 2024, "papers": len(validation)},
            "grid": grid,
            "chosen": {"alpha": recipe.alpha, "min_papers": recipe.min_papers},
            "ablation": ablation,
            "test": {
                "trained_on": len(older),
                "papers": len(newer),
                "from": newer[0].published_at.date().isoformat(),
                "until": newer[-1].published_at.date().isoformat(),
                "approaches": approaches,
                "report": training.evaluate(model, newer),
            },
            "cost": {
                "terms": len(model.vocabulary),
                "training_seconds": round(seconds, 1),
                "megabytes": round(len(model.to_bytes()) / 1e6, 1),
                "milliseconds_per_text": round(milliseconds, 2),
                "embedding_megabytes": round(embeddings.megabytes),
                "embedding_milliseconds_per_text": round(embeddings.milliseconds, 1),
                "embedding_threads": 4,
            },
            "revised_a_year_later": round(
                float(np.mean([(p.updated_at - p.published_at).days > 365 for p in papers])), 4
            ),
        },
    )


# --- The life of the model, replayed ----------------------------------------------------------

HALF_YEARS = [day(year, month) for year in range(2019, 2027) for month in (1, 7)] + [END]


def replay() -> None:
    """Live through 2019 to 2026 with the service's own commands and a database of its own."""
    with throw_away_postgres() as container:
        settings = Settings(database_url=container.get_connection_url())
        upgrade(settings.sqlalchemy_url)
        save("replay", asyncio.run(_replay(settings)))


async def _replay(settings: Settings) -> Json:
    papers = list(read_seed(SEED))
    database = connect(settings, program="replay", statement_seconds=60)
    await load_seed(database, SEED)
    steps: list[Json] = []
    all_answers: dict[str, Answers] = {"never": [], "gate": [], "always": [], "damaged": []}
    truth: Answers = []
    scored: list[PaperRecord] = []
    first: TextModel | None = None
    rng = np.random.default_rng(0)
    for now, later in pairwise(HALF_YEARS):
        checked = await drift.check(database, before=now) if steps else None
        run = await train_and_release(database, before=now)
        async with database.session() as session:
            champion = await load_champion(session)
            stored = await session.get_one(Model, run.id, options=[undefer(Model.artifact)])
        assert champion is not None
        newest = TextModel.from_bytes(stored.artifact)
        first = first or newest

        # The same training, but nine of ten papers got lost on the way.
        older, tested_on = training.split_by_date(between(papers, START, now), Recipe().test_papers)
        rest = some_of(older, 0.1, rng)
        damaged = training.fit(rest, Recipe())
        verdict = judge(damaged, rest, tested_on, champion)

        ahead = between(papers, now, later)
        right = truth_of(ahead)
        answers = {
            "never": best_categories(first, ahead)[0],
            "gate": best_categories(champion.model, ahead)[0],
            "always": best_categories(newest, ahead)[0],
            "damaged": best_categories(damaged, ahead)[0],
        }
        truth += right
        scored += ahead
        for name, given in answers.items():
            all_answers[name] += given
        steps.append(
            {
                "from": now.date().isoformat(),
                "papers": len(ahead),
                "macro_f1": {name: score(right, given) for name, given in answers.items()},
                "trained_until": run.train_until.date().isoformat(),
                "trained_on": run.train_papers,
                "tested_on": run.test_papers,
                "decision": run.decision,
                "reason": run.decision_reason,
                "damaged_run_released": verdict.promote,
                "drift": checked
                and {
                    "status": checked.status,
                    "papers": checked.papers,
                    "change": checked.findings.get("macro_f1_change"),
                    "known_words": checked.findings.get("mean_known_words"),
                },
            }
        )
        print(steps[-1], flush=True)
    await database.close()

    assert first is not None
    return {
        "machine": machine(),
        "papers": len(papers),
        "scored_papers": len(truth),
        "trainings": len(steps),
        "releases": sum(step["decision"] == "promoted" for step in steps),
        "damaged_runs_released": sum(step["damaged_run_released"] for step in steps),
        "macro_f1": {
            name: f1_interval(count(LABELS, truth, given)).as_json()
            for name, given in all_answers.items()
        },
        "gains": {
            "gate_over_never": _gain(truth, all_answers["never"], all_answers["gate"]),
            "always_over_gate": _gain(truth, all_answers["gate"], all_answers["always"]),
            "gate_over_damaged": _gain(truth, all_answers["damaged"], all_answers["gate"]),
        },
        "steps": steps,
        "words": _new_words(papers, first) | {"accuracy": _with_and_without(scored, all_answers)},
    }


def _gain(truth: Answers, before: Answers, after: Answers) -> Json:
    return f1_gain(count(LABELS, truth, before, after)).as_json()


# A selection for the chart. The script checks that the first model knows none of them.
NEW_WORDS = {
    "BERT": ["bert"],
    "COVID": ["covid"],
    "transformer(s)": ["transformer", "transformers"],
    "ChatGPT, GPT": ["chatgpt", "gpt"],
    "LLM(s)": ["llm", "llms"],
    "prompt(s), prompting": ["prompt", "prompts", "prompting"],
    "RAG": ["rag"],
    "agentic": ["agentic"],
}


def _uses(paper: PaperRecord, some: Iterable[str]) -> bool:
    return not {*words(paper.title), *words(paper.abstract)}.isdisjoint(some)


def _with_and_without(papers: Papers, given: dict[str, Answers]) -> Json:
    """Is a model wrong where the new words are, or everywhere? Since 2023, when most came up."""
    selection = [word for some in NEW_WORDS.values() for word in some]
    recent = np.array([paper.published_at >= day(2023) for paper in papers])
    new = np.array([_uses(paper, selection) for paper in papers])
    right = {
        name: np.array([a == p.primary_category for a, p in zip(answers, papers, strict=True)])
        for name, answers in given.items()
    }
    return {
        name: {"papers": int(rows.sum())}
        | {model: round(float(right[model][rows].mean()), 4) for model in ("never", "gate")}
        for name, rows in (("with_new_words", recent & new), ("without", recent & ~new))
    }


def _new_words(papers: Papers, first: TextModel) -> Json:
    """Words the model of 2019 does not know: the share of papers per year that use them."""
    known = [word for some in NEW_WORDS.values() for word in some if word in first.vocabulary]
    assert not known, known
    by_year = {year: between(papers, day(year), day(year + 1)) for year in range(2018, 2027)}
    return {
        "years": list(by_year),
        "share": {
            name: [
                round(sum(_uses(paper, some) for paper in of_year) / len(of_year), 4)
                for of_year in by_year.values()
            ]
            for name, some in NEW_WORDS.items()
        },
        "most_used_new_words": {
            year: drift.new_words(
                training.fit(between(papers, START, day(year)), Recipe()), some, top=5
            )
            for year, some in by_year.items()
            if year >= 2019
        },
    }


# --- The replay in memory ---------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class HalfYear:
    """The models that could answer in it, and whether a new one was released at its beginning."""

    first_day: datetime
    end: datetime
    released: bool
    models: dict[str, TextModel]


def half_years(papers: Papers, test_papers: int) -> Iterator[HalfYear]:
    """The same releases as in ``replay``, by the same rule, without a database."""
    champion: Champion | None = None
    first: TextModel | None = None
    for number, (now, later) in enumerate(pairwise(HALF_YEARS), start=1):
        older, tested_on = training.split_by_date(between(papers, START, now), test_papers)
        newest = training.fit(older, Recipe())
        first = first or newest
        if released := judge(newest, older, tested_on, champion).promote:
            record = Model(id=number, train_until=older[-1].published_at)
            champion = Champion(record, number, newest)
        assert champion is not None
        models = {"never": first, "gate": champion.model, "always": newest}
        yield HalfYear(now, later, released, models)


# --- Papers from outside the seed file --------------------------------------------------------


def others() -> None:
    """Do the findings of the replay hold on papers that nobody has chosen?

    The models learn from the seed papers as before. They are scored on the others of the same
    days, which arXiv has sent along.
    """
    if not OTHERS.exists():
        raise SystemExit(f"{OTHERS} is missing: scripts/build_seed.py downloads these papers")
    seed, rest = list(read_seed(SEED)), list(read_seed(OTHERS))
    assert not {paper.arxiv_id for paper in seed} & {paper.arxiv_id for paper in rest}
    truth: Answers = []
    answers: dict[str, Answers] = {"never": [], "gate": [], "always": []}
    steps: list[Json] = []
    for half_year in half_years(seed, Recipe().test_papers):
        ahead = between(rest, half_year.first_day, half_year.end)
        right = truth_of(ahead)
        given = {name: best_categories(m, ahead)[0] for name, m in half_year.models.items()}
        tables = {name: _evenly(count(LABELS, right, column)) for name, column in given.items()}
        truth += right
        for name, column in given.items():
            answers[name] += column
        newest = f1_scores(tables["always"])
        steps.append(
            {
                "from": half_year.first_day.date().isoformat(),
                "papers": len(ahead),
                "released": half_year.released,
                "macro_f1": {name: round(float(macro_f1(t)), 4) for name, t in tables.items()},
                "f1_of_the_newest_model": {
                    category: round(float(f1), 4)
                    for category, f1 in zip(LABELS, newest, strict=True)
                    if category in right
                },
            }
        )
        print(steps[-1], flush=True)
    save(
        "others",
        {
            "scored_papers": len(truth),
            "per_category": {category: truth.count(category) for category in LABELS},
            "macro_f1": {
                name: round(float(macro_f1(_evenly(count(LABELS, truth, column)))), 4)
                for name, column in answers.items()
            },
            "gains": {
                "gate_over_never": _even_gain(truth, answers["never"], answers["gate"]),
                "always_over_gate": _even_gain(truth, answers["gate"], answers["always"]),
            },
            "steps": steps,
        },
    )


def _evenly(table: NDArray[np.int64]) -> NDArray[np.float64]:
    """Every category counts the same, as in the seed file, however many papers it has here."""
    papers = table.sum(axis=tuple(range(1, table.ndim)), keepdims=True)
    return np.asarray(table / np.maximum(papers, 1))


def _even_gain(truth: Answers, before: Answers, after: Answers) -> Json:
    """``f1_gain`` with that weighting: new papers are drawn category by category."""
    table = count(LABELS, truth, before, after)
    rng = np.random.default_rng(0)
    draws = np.stack(
        [
            rng.multinomial(row.sum(), row.ravel() / row.sum(), size=RESAMPLES).reshape(
                RESAMPLES, *row.shape
            )
            / row.sum()
            for row in table
        ],
        axis=1,
    )

    def gain(tables: NDArray[np.float64]) -> NDArray[np.float64]:
        return macro_f1(tables.sum(axis=-2)) - macro_f1(tables.sum(axis=-1))

    low, high = np.quantile(gain(draws), [0.025, 0.975])
    return Interval(float(gain(_evenly(table))), float(low), float(high)).as_json()


# --- How many test papers ---------------------------------------------------------------------


def windows() -> None:
    """The same replay with other numbers of test papers, in memory."""
    with ProcessPoolExecutor(4) as pool:
        rows = list(pool.map(_with_window, (250, 500, 1000, 2000)))
    save("windows", {"rows": rows})


def _with_window(test_papers: int) -> Json:
    papers = list(read_seed(SEED))
    releases = 0
    truth: Answers = []
    answers: dict[str, Answers] = {"gate": [], "always": []}
    for half_year in half_years(papers, test_papers):
        releases += half_year.released
        ahead = between(papers, half_year.first_day, half_year.end)
        truth += truth_of(ahead)
        for name, given in answers.items():
            given += best_categories(half_year.models[name], ahead)[0]
    row: Json = {
        "test_papers": test_papers,
        "releases": releases,
        "macro_f1": {name: score(truth, given) for name, given in answers.items()},
    }
    print(row, flush=True)
    return row


# --- Strict or lenient ------------------------------------------------------------------------


def rules() -> None:
    """The rule of the service against a lenient one: release unless the new model is worse.

    First nothing goes wrong. Then the source breaks step by step: each training gets only a part
    of the share of papers that the one before still got. Which papers are lost is a matter of
    chance, so every scenario is played ten times. Before each training, the drift check looks at
    the model that answers.
    """
    with ProcessPoolExecutor(4) as pool:
        runs = list(pool.map(_both_rules, *zip(*product((1.0, 0.9, 0.8), range(10)), strict=True)))
    save("rules", {"trainings": len(HALF_YEARS) - 1, "runs": runs})


def _opens(verdict: Verdict, *, lenient: bool) -> bool:
    """Whether a rule releases the model. The first one has to beat random guesses in any case."""
    if not lenient or verdict.compared_with is None or verdict.comparison is None:
        return verdict.promote
    return bool(verdict.comparison["macro_f1_gain"]["high"] >= 0)


def _alarm(champion: Champion, papers: Papers, now: datetime) -> bool:
    """What the drift check says of a model on that day."""
    record = champion.record
    since = [paper for paper in papers if record.test_until < paper.published_at < now]
    findings = drift.compare(champion.model, record.metrics, record.reference, since)
    return drift.status(findings) == "retrain"


def _both_rules(kept: float, seed: int) -> Json:
    papers = list(read_seed(SEED))
    truth: Answers = []
    answers: dict[str, Answers] = {"strict": [], "lenient": []}
    champions: dict[str, Champion | None] = dict.fromkeys(answers)
    result: Json = {
        rule: {"releases": 0, "damaged_released": 0, "checks": 0, "alarms": 0}
        | dict.fromkeys(("answers_seen", "changed", "now_right", "no_longer_right"), 0)
        for rule in answers
    }
    rng = np.random.default_rng(seed)
    for number, (now, later) in enumerate(pairwise(HALF_YEARS)):
        older, tested_on = training.split_by_date(between(papers, START, now), Recipe().test_papers)
        reached = some_of(older, kept**number, rng)
        newest = training.fit(reached, Recipe())
        record = Model(
            id=number + 1,
            train_until=older[-1].published_at,
            test_until=tested_on[-1].published_at,
            metrics=training.evaluate(newest, tested_on),
            reference=training.reference(newest, reached, tested_on),
        )
        tenth = some_of(older, 0.1, rng)
        damaged = training.fit(tenth, Recipe())
        ahead = between(papers, now, later)
        right = np.array(truth_of(ahead))
        for rule, row in result.items():
            before, lenient = champions[rule], rule == "lenient"
            if before is not None:
                row["checks"] += 1
                row["alarms"] += _alarm(before, papers, now)
            if _opens(judge(newest, reached, tested_on, before), lenient=lenient):
                champions[rule] = Champion(record, number + 1, newest)
                row["releases"] += 1
                if before is not None:
                    old = np.array(best_categories(before.model, ahead)[0])
                    new = np.array(best_categories(newest, ahead)[0])
                    row["answers_seen"] += len(ahead)
                    row["changed"] += int((old != new).sum())
                    row["now_right"] += int(((old != new) & (new == right)).sum())
                    row["no_longer_right"] += int(((old != new) & (old == right)).sum())
            champion = champions[rule]
            assert champion is not None
            verdict = judge(damaged, tenth, tested_on, champion)
            row["damaged_released"] += _opens(verdict, lenient=lenient)
            given = best_categories(champion.model, ahead)[0]
            answers[rule] += given
            row["last_macro_f1"] = score(truth_of(ahead), given)
        truth += truth_of(ahead)
    for rule, given in answers.items():
        result[rule]["macro_f1"] = score(truth, given)
    result |= {"kept": kept, "seed": seed, "papers_of_the_last_training": len(reached)}
    result["lenient_over_strict"] = _gain(truth, answers["strict"], answers["lenient"])
    print(result, flush=True)
    return result


# --- What the rule is worth -------------------------------------------------------------------

PAIRS = 200
DRAWS = 400


def _halves(seed: int) -> tuple[Answers, Answers]:
    """Two models, each trained on a random half of the same papers, answer the test papers."""
    papers = list(read_seed(SEED))
    older, newer = between(papers, START, TEST_FROM), between(papers, TEST_FROM, END)
    order = np.random.default_rng(seed).permutation(len(older))
    half = len(older) // 2
    a, b = (
        best_categories(training.fit([older[i] for i in part], Recipe()), newer)[0]
        for part in (order[:half], order[half : 2 * half])
    )
    return a, b


def gate() -> None:
    """How often are models released that are no better, and how often those that are?"""
    papers = list(read_seed(SEED))
    older, newer = between(papers, START, TEST_FROM), between(papers, TEST_FROM, END)
    truth = truth_of(newer)
    size = Recipe().test_papers
    rng = np.random.default_rng(0)

    def compare(before: Answers, after: Answers, papers: int) -> tuple[bool, bool]:
        """On papers drawn at random: does the higher score win, and does the gate open?"""
        drawn = rng.choice(len(truth), size=papers, replace=True)
        gain = f1_gain(
            count(LABELS, *([column[i] for i in drawn] for column in (truth, before, after)))
        )
        return gain.value > 0, gain.low > 0

    with ProcessPoolExecutor(4) as pool:
        pairs = list(pool.map(_halves, range(PAIRS)))
    equal = [compare(a, b, size) for a, b in pairs]

    newest = best_categories(training.fit(older, Recipe()), newer)[0]
    better = []
    for year in (2019, 2021, 2023):
        old = best_categories(training.fit(between(papers, START, day(year)), Recipe()), newer)[0]
        for number in (100, 200, 500, 1000, 2000):
            opened = [compare(old, newest, number)[1] for _ in range(DRAWS)]
            better.append(
                {
                    "old_model_trained_until": year - 1,
                    "true_gain": _gain(truth, old, newest)["value"],
                    "test_papers": number,
                    "released": round(float(np.mean(opened)), 4),
                }
            )
            print(better[-1], flush=True)
    save(
        "gate",
        {
            "machine": machine(),
            "equal_models": {
                "pairs": PAIRS,
                "test_papers": size,
                "released_by_higher_score": sum(higher for higher, _ in equal),
                "released_by_gate": sum(opened for _, opened in equal),
            },
            "better_models": {"draws": DRAWS, "rows": better},
        },
    )


if __name__ == "__main__":
    commands = {run.__name__: run for run in (models, replay, others, windows, rules, gate)}
    if len(sys.argv) != 2 or sys.argv[1] not in commands:
        raise SystemExit(f"usage: {sys.argv[0]} {'|'.join(commands)}")
    commands[sys.argv[1]]()
