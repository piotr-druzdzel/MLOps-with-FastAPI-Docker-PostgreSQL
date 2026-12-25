"""Draw the charts and write the numbers of the README, both from the files in ``results/``.

    uv run python scripts/report.py              # images/*.png and README.md
    uv run python scripts/report.py --check      # fail if the README shows other numbers
    uv run python scripts/report.py --out DIR    # draw the charts somewhere else

Text between ``<!-- BEGIN generated:x -->`` and ``<!-- END generated:x -->`` belongs to this
script. The rest of the README states no measured numbers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections.abc import Callable, Sequence
from math import ceil
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Rectangle

from common import RESULTS

README = Path("README.md")
IMAGES = Path("images")

type Results = dict[str, Any]

# --- Words and numbers ------------------------------------------------------------------------

NO_BREAK = "\N{NO-BREAK SPACE}"


def signed(value: float, digits: int = 3) -> str:
    return f"{value:+.{digits}f}".replace("-", "\N{MINUS SIGN}")


def interval(value: dict[str, float], *, sign: bool = False) -> str:
    """The 95% interval, for example "0.762 to 0.796"."""
    show = signed if sign else "{:.3f}".format
    return f"{show(value['low'])} to {show(value['high'])}"


def percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def in_words(number: int) -> str:
    small = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"]
    small += ["eleven", "twelve"]
    return small[number] if number < len(small) else f"{number:,}"


def table(header: Sequence[str], rows: Sequence[Sequence[str]], align: str) -> str:
    """A Markdown table. ``align`` has one letter per column: l or r."""
    lines = [header, [{"l": "---", "r": "--:"}[letter] for letter in align], *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def console(lines: Sequence[dict[str, str]]) -> str:
    """Commands and what they printed."""
    shown = "\n\n".join(f"$ {line['command']}\n{line['output']}" for line in lines)
    return f"```console\n{shown}\n```"


# --- What the README says ---------------------------------------------------------------------


def summary(r: Results) -> str:
    steps, totals, others = r["replay"]["steps"], r["replay"], r["others"]
    equal, test, cost = r["gate"]["equal_models"], r["models"]["test"], r["models"]["cost"]
    ours = test["approaches"]["TF-IDF, logistic regression"]
    embeddings = test["approaches"]["Sentence embeddings"]["against_the_service"]
    slower = cost["embedding_milliseconds_per_text"] / cost["milliseconds_per_text"]
    start, limit = r["stack"]["seconds_from_empty_volumes"], r["limit"]
    return "\n".join(
        [
            "- **A model that is never replaced fades.** Trained on papers until mid 2018, it"
            f" falls from a macro-F1 of {steps[0]['macro_f1']['never']:.2f} in early 2019 to"
            f" {steps[-1]['macro_f1']['never']:.2f} in late 2026. The release rule is worth"
            f" {totals['gains']['gate_over_never']['value']:.3f} over these years, and"
            f" {others['gains']['gate_over_never']['value']:.3f} on {others['scored_papers']:,}"
            " papers from outside this repository. Only"
            f" {totals['releases']} of {totals['trainings']} trained models had to go live.",
            '- **"Take the one that scores higher" is a coin toss.** Between two equally good'
            f" models it picked the new one in {equal['released_by_higher_score']} of"
            f" {equal['pairs']} cases. The rule did so in {equal['released_by_gate']}, and it"
            f" stopped all {totals['trainings']} models that were trained on damaged data.",
            "- **The limit of arXiv holds for all workers together.**"
            f" {in_words(limit['workers']).capitalize()} worker processes sent"
            f" {len(limit['requests'])} requests: never two at the same time, and at least"
            f" {limit['shortest_pause']:.3f} seconds apart.",
            f"- **The model is small and explains itself.** It reaches {percent(ours['accuracy'])}"
            " accuracy on ten overlapping categories and names the words behind each answer."
            f" Sentence embeddings gain about {embeddings['value']:.2f} of macro-F1 and need more"
            f" than {slower // 100 * 100:.0f} times as long per text.",
            "- **One command starts everything.** With the images built, the API is ready within"
            f" {ceil(start['ready'])} seconds of `docker compose up`, and within"
            f" {ceil(start['first_model'])} its first model, trained on the spot, answers.",
        ]
    )


def replay_text(r: Results) -> str:
    replay, others = r["replay"], r["others"]
    steps, score, gains = replay["steps"], replay["macro_f1"], replay["gains"]
    rows = [
        [
            name,
            str(releases),
            f"{score[key]['value']:.3f}",
            f"{steps[0]['macro_f1'][key]:.3f}",
            f"{steps[-1]['macro_f1'][key]:.3f}",
        ]
        for name, key, releases in (
            ("Never replace the first model", "never", 1),
            ("**Release by the rule**", "gate", replay["releases"]),
            ("Release every new model", "always", replay["trainings"]),
            ("Release every new model, damaged training data", "damaged", replay["trainings"]),
        )
    ]
    behind, ahead = gains["gate_over_never"], gains["always_over_gate"]
    return "\n".join(
        [
            "The seed papers let the service live through the years 2019 to 2026 in fast motion."
            " Every half-year it trains on the papers known by then, and the rule decides whether"
            " the new model goes live. Each strategy is scored on the papers of the next half-year,"
            f" {replay['scored_papers']:,} in total, which none of its models has seen.",
            "",
            table(
                ["Strategy", "Releases", "Macro-F1, all years", "early 2019", "late 2026"],
                rows,
                "lrrrr",
            ),
            "",
            "Macro-F1 is the mean of the F1 scores of the ten categories; random guesses reach"
            f" {r['models']['test']['approaches']['Random guesses']['macro_f1']['value']:.2f}."
            f" Over all years the rule is {behind['value']:.3f} better than never replacing the"
            f" model (95% interval {interval(behind)}).",
            "",
            "**It is not the luck of a few papers.** On the way to the seed papers arXiv sent"
            " others from the same days, which are not in this repository. On"
            f" {others['scored_papers']:,} of them the rule is"
            f" {others['gains']['gate_over_never']['value']:.3f} better"
            f" ({interval(others['gains']['gate_over_never'])}). In late 2026, though, it scores"
            f" {others['steps'][-1]['macro_f1']['gate']:.3f} on them and not"
            f" {steps[-1]['macro_f1']['gate']:.3f}, and that has a [reason](#keep-the-model-fit).",
            "",
            "**Why not simply release every new model?** If nothing ever goes wrong, that scores"
            f" another {ahead['value']:.3f} ({interval(ahead)}). The last line of the table shows"
            " what happens when something does: there, nine of ten training papers got lost on the"
            " way to each training, and every one of these models went live. The rule let"
            f" {in_words(replay['damaged_runs_released'])} of them through. What else it buys, and"
            " at which price, is in section 2.",
        ]
    )


def words_text(r: Results) -> str:
    replay = r["replay"]
    words = replay["words"]
    new, rest = words["accuracy"]["with_new_words"], words["accuracy"]["without"]
    share = words["share"]["LLM(s)"][-1]
    trained_on = [step["trained_on"] for step in replay["steps"] if step["decision"] == "promoted"]
    return (
        f"The field changed its language. In {words['years'][-1]}, {percent(share)} of the papers"
        " talk about LLMs, a word the first model has never read. Since 2023 it is"
        f" {100 * (new['gate'] - new['never']):.1f} points of accuracy behind the released models"
        " on papers that use a word of this chart, and"
        f" {100 * (rest['gate'] - rest['never']):.1f} points behind on all others. New words make"
        " it worse, but they are not the whole story. The later models have also read more:"
        f" {trained_on[-1]:,} papers at the last release against {trained_on[0]:,} at the first."
    )


def gate_text(r: Results) -> str:
    equal = r["gate"]["equal_models"]
    size = equal["test_papers"]
    chances = {
        row["true_gain"]: row["released"]
        for row in r["gate"]["better_models"]["rows"]
        if row["test_papers"] == size
    }
    large, middle, small = sorted(chances, reverse=True)
    expected = equal["pairs"] * 0.025
    return (
        "Two models trained on random halves of the same papers differ by luck alone. On"
        f" {size} test papers one of them still scores higher, and in"
        f" {equal['released_by_higher_score']} of {equal['pairs']} pairs that was the new one. The"
        " rule asks for more: both models answer the same papers, and the whole 95% interval of"
        f" the gain has to lie above zero. That let {equal['released_by_gate']} of the"
        f" {equal['pairs']} through; an interval of 95% allows about {expected:.0f}.\n\n"
        "The right side shows what the rule misses. A model that is really better by"
        f" {large:.3f} is released at the first attempt in {percent(chances[large])} of the cases,"
        f" one that is better by {middle:.3f} in {percent(chances[middle])}, and one that is better"
        f" by {small:.3f} in {percent(chances[small])}. A small gain is not lost, it waits: the"
        " next training is compared with the same old model."
    )


RULES = ("strict", "lenient")


def rules_text(r: Results) -> str:
    trainings, runs = r["rules"]["trainings"], r["rules"]["runs"]

    def with_share(kept: float) -> list[Results]:
        return [run for run in runs if run["kept"] == kept]

    def mean(kept: float, rule: str, what: str) -> float:
        return sum(run[rule][what] for run in with_share(kept)) / len(with_share(kept))

    def mean_gain(kept: float) -> float:
        some = with_share(kept)
        return sum(run["lenient_over_strict"]["value"] for run in some) / len(some)

    healthy, repeated = with_share(1.0)[0], len(with_share(1.0))
    strict, lenient, gain = healthy["strict"], healthy["lenient"], healthy["lenient_over_strict"]
    let_through = [run[rule]["damaged_released"] for run in with_share(1.0) for rule in RULES]
    in_the_database = r["replay"]["macro_f1"]["gate"]["value"]
    assert strict["macro_f1"] == in_the_database, "two replays of one rule, two results"
    assert lenient["releases"] == trainings, "the lenient rule has refused a healthy model"
    assert not any(let_through), "a damaged model went live"
    assert mean_gain(0.9) > 0 > mean_gain(0.8), "the text below tells another story"
    changed = lenient["changed"]
    alarms, looks = (
        {rule: sum(run[rule][what] for run in with_share(0.8)) for rule in RULES}
        for what in ("alarms", "checks")
    )
    assert max(alarms.values()) < 0.05 * looks["strict"], "the drift check does notice it"
    return "\n".join(
        [
            "**Strict or lenient?** The question can also be turned around: release every new"
            " model that is not worse by more than noise. In the replay this lenient rule released"
            f" all {trainings} models and scored {gain['value']:.3f} more than the strict one"
            f" ({interval(gain)}). Both stopped every one of {trainings * repeated} models whose"
            " training had lost nine of ten papers. So where a release costs nothing, the lenient"
            " rule is the better one. Here the strict one decides, for two reasons:",
            "",
            "- **Every replacement changes answers.** The lenient rule changed"
            f" {percent(changed / lenient['answers_seen'])} of them, and did so"
            f" {in_words(lenient['releases'] - 1)} times in eight years; the strict one changed"
            f" {percent(strict['changed'] / strict['answers_seen'])}, but only"
            f" {in_words(strict['releases'] - 1)} times. Of the answers that the lenient rule"
            f" changed, {percent(lenient['now_right'] / changed)} became right and"
            f" {percent(lenient['no_longer_right'] / changed)} became wrong.",
            "- **The lenient rule has no floor.** When a source breaks step by step, every single"
            f" step looks like noise. In {in_words(repeated)} runs, the share of papers that"
            " reached a training fell by a fifth each time. On average"
            f" {mean(0.8, 'lenient', 'releases'):.0f} of {trainings} models went live, and the last"
            f" of them scored {mean(0.8, 'lenient', 'last_macro_f1'):.2f} in late 2026. The strict"
            f" rule ended at {mean(0.8, 'strict', 'last_macro_f1'):.2f}, nearly always with the"
            " model from before the damage. The drift check was no help: it rang"
            f" {in_words(alarms['lenient'])} times in {looks['lenient']} looks with the lenient"
            f" rule, and {in_words(alarms['strict'])} times with the strict one. The source has to"
            " break that fast, though: when the share fell by a tenth each time, the lenient rule"
            f" stayed ahead, by {mean_gain(0.9):.3f}.",
        ]
    )


def monitor_text(r: Results) -> str:
    checked = [step for step in r["replay"]["steps"] if step["drift"]]
    replaced = [step for step in checked if step["decision"] == "promoted"]
    silent = [step for step in replaced if step["drift"]["status"] == "ok"]
    of_the_check = [step["drift"]["change"] for step in checked]
    of_the_rule = [_gain_of(step) for step in checked]
    wider = _mean_width(of_the_check) / _mean_width(of_the_rule)
    assert 1.8 < wider < 2.4, f"not twice as wide any more: {wider:.2f}"
    example = silent[0]
    change = example["drift"]["change"]
    return (
        "**The drift check is an alarm, not the trigger.** It compares new papers with those the"
        " active model was tested on at its release. The rule lets two models answer the same"
        " papers; the check has only one model and different papers, so its interval is about"
        f" twice as wide. It sees large losses only: {in_words(len(silent))} of the"
        f" {in_words(len(replaced))} replacements in the replay came without an alarm. In"
        f" {_month(example['from'])}, for example, the check saw no loss (macro-F1"
        f" {signed(change['value'])}, interval {interval(change, sign=True)}), and on the same day"
        f" a new model turned out to be better by {_gain_of(example)['value']:.3f}. So training"
        " follows a schedule, and the check is there for what happens between two trainings: a"
        " sudden loss, like the one [at the end of 2026](#keep-the-model-fit)."
    )


def _gain_of(step: Results) -> dict[str, float]:
    """The gain and its interval, from the sentence that a training run leaves behind."""
    found = re.search(r"macro-F1 (\S+) .* interval (\S+) to (\S+),", step["reason"])
    assert found is not None, step["reason"]
    return dict(zip(("value", "low", "high"), map(float, found.groups()), strict=True))


def _mean_width(intervals: Sequence[dict[str, float]]) -> float:
    return sum(i["high"] - i["low"] for i in intervals) / len(intervals)


def _month(day: str) -> str:
    names = "January February March April May June July August September October November December"
    return f"{names.split()[int(day[5:7]) - 1]} {day[:4]}"


def today_text(r: Results) -> str:
    today, found = r["today"], r["today"]["drift"]["findings"]
    training, others = today["training"], today["on_other_papers"]
    outcome = (today["drift"]["status"], training["decision"], others["macro_f1_gain"]["low"] > 0)
    expected = ("retrain", "promoted", True)
    assert outcome == expected, f"the text below tells another story: {outcome}"

    release, loss = found["macro_f1_at_release"], -found["macro_f1_change"]["value"]
    falls = {category: old - new for category, (old, new) in found["f1_scores"].items()}
    worst = max(falls, key=lambda category: falls[category])
    *before, last = [step["f1_of_the_newest_model"][worst] for step in r["others"]["steps"]]
    papers, new = training["comparison"]["papers"], training["macro_f1"]["value"]
    old = new - training["comparison"]["macro_f1_gain"]["value"]
    return "\n".join(
        [
            console(today["lines"]),
            "",
            "The alarm rang, the new model was better by more than noise, and it went live. Was"
            f" that right? For the same weeks arXiv had sent {others['papers']:,} other papers,"
            " which neither of the two has read. On these the new one is better by"
            f" {others['macro_f1_gain']['value']:.3f} ({interval(others['macro_f1_gain'])}).",
            "",
            f"**Training does not win everything back.** On the newest {papers} papers the new"
            f" model reaches {new:.3f} and the old one {old:.3f}, after {release['value']:.3f} at"
            " its release."
            f" {percent(falls[worst] / len(falls) / loss)} of the reported loss comes from"
            f" `{worst}` alone,"
            f" and there even the new model has an F1 of only"
            f" {training['per_category'][worst]['f1']:.2f}. The papers from outside this"
            " repository (section 1) say the same: in late 2026 the newest model of the replay"
            f" recognises `{worst}` with {last:.2f}, after {min(before):.2f} to {max(before):.2f}"
            " in all the half-years before. Its papers seem to have become hard to tell from those"
            f" of its neighbours. And a part of the loss may be luck: {papers} papers leave the"
            f" score at the release anywhere between {release['low']:.3f} and"
            f" {release['high']:.3f}.",
        ]
    )


def model_text(r: Results) -> str:
    models = r["models"]
    test, cost, validation = models["test"], models["cost"], models["validation"]
    report = test["report"]
    ours = "TF-IDF, logistic regression"
    names = {
        "Random guesses": "Random guesses",
        "Naive Bayes": "TF-IDF, naive Bayes",
        "Linear SVM": "TF-IDF, linear SVM",
        ours: f"**{ours}**",
        "Sentence embeddings": "Sentence embeddings (bge-small)",
    }
    in_use = test["approaches"][ours]["macro_f1"]
    rows = []
    for key, name in names.items():
        approach = test["approaches"][key]
        gains = [
            approach["against_the_service"],
            approach.get("against_the_service_in_validation"),
        ]
        rows.append(
            [
                name,
                f"{approach['macro_f1']['value']:.3f}",
                *(
                    f"{signed(gain['value'])} ({interval(gain, sign=True)})".replace(" ", NO_BREAK)
                    if gain and key != ours
                    else ""
                    for gain in gains
                ),
            ]
        )
    ablation = {row["variant"]: -row["against_as_used"]["value"] for row in models["ablation"]}
    sure = report["calibration"][-1]
    half = next(group for group in report["calibration"] if group["from"] == 0.5)
    share = report["errors_that_are_cross_lists"] / report["errors"]
    per_category = report["per_category"]
    best = max(per_category, key=lambda c: per_category[c]["f1"])
    among = _errors_among(report, ["cs.AI", "cs.CL", "cs.LG", "stat.ML"])
    return "\n".join(
        [
            f"**{percent(share)} of the errors are cross-listed papers.** {report['errors']} of"
            f" the {test['papers']:,} answers differ from the primary category, and in"
            f" {report['errors_that_are_cross_lists']} of these the authors listed the paper in"
            f" the predicted category too. {percent(among / report['errors'])} of the errors stay"
            " within four neighbouring fields: `cs.AI`, `cs.CL`, `cs.LG` and `stat.ML`. Where a"
            " field has a language of its own, the same model reaches an F1 of"
            f" {per_category[best]['f1']:.2f} (`{best}`).",
            "",
            "**The probability can be taken at its word.** When the model is at least 90% sure"
            f" ({sure['papers']} of the {test['papers']:,} papers), it is right in"
            f" {percent(sure['was_right'])} of the cases; between 50% and 60%, in"
            f" {percent(half['was_right'])}.",
            "",
            f"**It was chosen against others.** Every approach was tuned on the years"
            f" {validation['from']} to {validation['until']}, trained on the"
            f" {test['trained_on']:,} papers before {test['from'][:4]}, and tested with that one"
            f" setting on {test['papers']:,} papers from {test['from']} to {test['until']}:",
            "",
            table(
                [
                    "Approach",
                    "Macro-F1",
                    "Against the one in use",
                    f"The same in {validation['from']} to {validation['until']}",
                ],
                rows,
                "lrrr",
            ),
            "",
            "In brackets are 95% intervals; that of the model in use, in bold, is"
            f" {interval(in_use)}. Embeddings are a little better, at the edge of what the"
            f" {validation['papers']:,} papers of the years before can show. For that they need a"
            f" model of {cost['embedding_megabytes']} MB and"
            f" {cost['embedding_milliseconds_per_text']:.0f} ms per text on"
            f" {cost['embedding_threads']} threads. The model in use has {cost['megabytes']} MB,"
            f" needs {cost['milliseconds_per_text']:.1f} ms on one thread, and can name the words"
            " that decided. It counts words and pairs of words, the title twice. The pairs are"
            f" worth {ablation['without pairs of words']:.3f} and the title"
            f" {ablation['abstract only']:.3f}, although counting it twice adds no more than"
            f" {ablation['title counted once']:.3f}, which may be noise.",
        ]
    )


def _errors_among(report: Results, categories: Sequence[str]) -> int:
    """Errors where both the truth and the answer are one of these."""
    position = [report["labels"].index(category) for category in categories]
    return sum(report["confusion"][i][j] for i in position for j in position if i != j)


def limit_text(r: Results) -> str:
    limit, real = r["limit"], r["today"]["requests"]
    assert real["sent"] == real["answered"], "arXiv has refused something: say so"
    seconds = limit["requests"][-1]["finished"]
    workers, searches = in_words(limit["workers"]), in_words(limit["searches"]["succeeded"])
    return (
        f"{workers.capitalize()} worker processes got {searches} searches of three pages each, in"
        " front of a stand-in for arXiv that wrote down who came when."
        f" {len(limit['requests'])} requests took {seconds:.0f} seconds, and the shortest pause"
        f" between two of them was {limit['shortest_pause']:.3f} seconds. One request was refused"
        f" with `429` and `Retry-After: {limit['retry_after']}`. After that all {workers} stayed"
        f" silent for {limit['pause_after_refusal']:.1f} seconds, not only the one that was"
        " refused.\n\n"
        f"In front of the real arXiv, on {r['today']['date']}, a new installation sent"
        f" {real['sent']} requests in {real['seconds']} seconds, at least"
        f" {real['shortest_pause']:.3f} seconds apart by its own log. All of them were answered."
    )


def start_text(r: Results) -> str:
    images, start = r["stack"]["images"], r["stack"]["seconds_from_empty_volumes"]
    rows = [
        [f"`{name}`", what, f"{size['compressed_mb']} MB", f"{size['unpacked_mb']} MB"]
        for (name, size), what in zip(
            images.items(),
            ("the API and the worker", "training and operator commands, with the seed papers"),
            strict=True,
        )
    ]
    return "\n".join(
        [
            table(["Image", "Runs", "To download", "On disk"], rows, "llrr"),
            "",
            f"From empty volumes and with built images, the API is ready after"
            f" {start['ready']:.1f} seconds, migration included. The first model answers after"
            f" {start['first_model']:.1f} seconds: by then the seed papers are loaded and a model"
            " is trained, tested and released. `docker compose up --wait` returns after"
            f" {start['command']:.1f} seconds (medians of three starts).",
        ]
    )


def load_text(r: Results) -> str:
    load = r["load"]
    rows = [
        [
            f"`{row['route'].split('?')[0]}`" if row["clients"] == 1 else "",
            str(row["clients"]),
            f"{row['requests_per_second']:,}",
            f"{row['p50_ms']:.1f} ms",
            f"{row['p95_ms']:.1f} ms",
        ]
        for row in load["rows"]
    ]
    answers = sum(sum(row["answers"].values()) for row in load["rows"])
    assert all(set(row["answers"]) == {"200"} for row in load["rows"])
    most = max(
        row["requests_per_second"] for row in load["rows"] if row["route"].startswith("POST")
    )
    return "\n".join(
        [
            table(["Route", "Clients", "Requests per second", "p50", "p95"], rows, "lrrrr"),
            "",
            f"One process answers about {round(most, -2):,} predictions per second. Beyond that,"
            " more clients only wait longer; the next step would be a second container. A"
            " prediction includes the row it writes to the log of predictions, a page of papers"
            " its 20 abstracts."
            f" Measured on one machine ({load['machine']}) that also ran the load generator,"
            f" {load['seconds_each']} seconds per line, with real abstracts as input. All"
            f" {answers:,} answers were `200`, and the API held"
            f" {_megabytes(load['memory']['api'])} of memory.",
        ]
    )


def _megabytes(used: str) -> str:
    return f"{float(used.removesuffix('MiB')) * 1.048576:.0f} MB"


def pages_text(r: Results) -> str:
    pages = r["pages"]
    last = pages["rows"][-1]
    keyset, offset = last["keyset"], last["offset"]
    windows = {row["test_papers"]: row["macro_f1"]["gate"] for row in r["windows"]["rows"]}
    others = ", ".join(f"{score:.3f} with {size:,}" for size, score in windows.items())
    return "\n".join(
        [
            f"- **Pages.** After {last['papers_before']:,} of {pages['papers']:,} papers, the next"
            f" page takes {keyset['milliseconds']:.2f} ms and {keyset['blocks']} blocks with a"
            f" keyset, {offset['milliseconds']:.0f} ms and {offset['blocks']:,} blocks with"
            " `OFFSET`.",
            f"- **Test papers.** In the replay the rule reaches a macro-F1 of {others}. Fewer"
            " papers cannot prove a gain, more of them are missing from the training. The choice"
            " was made on these numbers, so the replay flatters it a little.",
        ]
    )


def data_text(r: Results) -> str:
    seed = r["seed"]
    size = r["seed_megabytes"]
    counts = seed["per_category"]
    fewer = " and ".join(f"{n} from `{c}`" for c, n in counts.items() if n < max(counts.values()))
    return (
        f"[`{seed['file']}`](data/seed/{seed['file']}) holds {seed['papers']:,} papers"
        f" ({size:.1f} MB): the first 25 of every quarter from 2017 to 2026 in each of the ten"
        f" categories, which makes {max(counts.values()):,} per category ({fewer}). It was"
        f" collected on {seed['retrieved']} by"
        " [`scripts/build_seed.py`](scripts/build_seed.py) through the service's own worker."
        " arXiv returns the newest version of a text:"
        f" {percent(r['models']['revised_a_year_later'])} of these papers were revised more than a"
        " year after they were submitted, so a few old papers use newer words."
    )


BLOCKS: dict[str, Callable[[Results], str]] = {
    "summary": summary,
    "replay": replay_text,
    "words": words_text,
    "gate": gate_text,
    "rules": rules_text,
    "monitor": monitor_text,
    "model": model_text,
    "limit": limit_text,
    "start": start_text,
    "load": load_text,
    "requests": lambda r: console(r["stack"]["requests"]),
    "life": lambda r: console(r["life"]["lines"]),
    "today": today_text,
    "pages": pages_text,
    "data": data_text,
}

_BLOCK = re.compile(
    r"(<!-- BEGIN generated:(?P<name>\w+) -->\n).*?(<!-- END generated:(?P=name) -->)", re.DOTALL
)


def render(readme: str, results: Results) -> str:
    """The README with every generated block filled from the results."""
    found = [match["name"] for match in _BLOCK.finditer(readme)]
    if sorted(found) != sorted(BLOCKS):
        raise SystemExit(f"blocks in the README: {found}, blocks of the report: {list(BLOCKS)}")
    return _BLOCK.sub(lambda m: f"{m[1]}{BLOCKS[m['name']](results)}\n{m[3]}", readme)


# --- Charts -----------------------------------------------------------------------------------

BLUE, ORANGE, AQUA, GREY = "#257de0", "#f47230", "#00b894", "#9c9c9c"
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
BLUES = LinearSegmentedColormap.from_list("blues", ["#eef5fd", "#9dc8f7", "#257de0", "#0e3d7e"])
ORANGES = LinearSegmentedColormap.from_list("oranges", ["#fdf1ea", "#f9b48f", "#f47230"])

STYLE: Any = {
    "font.family": "DejaVu Sans",
    "font.size": 10.5,
    "text.color": INK,
    "axes.edgecolor": "#c2c2c2",
    "axes.labelcolor": MUTED,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "axes.titlesize": 11,
    "axes.titlelocation": "left",
    "axes.titlepad": 12,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "xtick.major.size": 0,
    "ytick.major.size": 0,
    "lines.solid_capstyle": "round",
    "lines.solid_joinstyle": "round",
}


def headline(figure: Figure, title: str, subtitle: str) -> None:
    height = figure.get_figheight()
    figure.text(0.012, 1 - 0.16 / height, title, size=14, weight="bold", va="top")
    figure.text(0.012, 1 - 0.48 / height, subtitle, size=10.5, color=MUTED, va="top")


def readable_on(color: Any) -> str:
    """Black or white, whichever has the higher contrast on this color."""
    red, green, blue = (
        c / 12.92 if c <= 0.04 else ((c + 0.055) / 1.055) ** 2.4 for c in to_rgb(color)
    )
    return INK if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.2 else "white"


def replay_chart(r: Results) -> Figure:
    steps = r["replay"]["steps"]
    figure, ax = plt.subplots(figsize=(10, 5))
    figure.subplots_adjust(left=0.055, right=0.735, top=0.82, bottom=0.075)
    releases = in_words(r["replay"]["releases"])
    headline(
        figure,
        f"A model that is never replaced fades. {releases.capitalize()} well-founded releases"
        " prevent it.",
        "Macro-F1 on the papers of each half-year, which none of the models has seen",
    )
    starts = [int(s["from"][:4]) + (int(s["from"][5:7]) - 1) / 12 for s in steps]
    middles = [start + 0.25 for start in starts]
    lines = {name: [step["macro_f1"][name] for step in steps] for name in steps[0]["macro_f1"]}

    ax.fill_between(middles, lines["never"], lines["gate"], color=BLUE, alpha=0.08, linewidth=0)
    ax.plot(middles, lines["always"], color=GREY, linewidth=1.5)
    ax.plot(middles, lines["never"], color=ORANGE, linewidth=2.5)
    ax.plot(middles, lines["gate"], color=BLUE, linewidth=2.5)
    for name, color, text, weight in (
        ("always", GREY, "every new model released", "normal"),
        ("gate", BLUE, "released by the rule", "bold"),
        ("never", ORANGE, "never replaced", "bold"),
    ):
        end = lines[name][-1]
        ax.plot(middles[-1], end, "o", color=color, markersize=8, markeredgecolor="white")
        lift = {"always": 9, "gate": -8}.get(name, 0)
        ax.annotate(
            f"{end:.3f}  {text}",
            (middles[-1], end),
            xytext=(11, lift),
            textcoords="offset points",
            va="center",
            weight=weight,
            annotation_clip=False,
        )
    first = lines["never"][0]
    ax.annotate(
        f"{first:.3f}",
        (middles[0], first),
        xytext=(0, 9),
        textcoords="offset points",
        ha="center",
        weight="bold",
    )

    # One mark per training, on a strip below the lines.
    low = 0.6555
    for start, step in zip(starts, steps, strict=True):
        released = step["decision"] == "promoted"
        ax.plot(
            start,
            low,
            "o",
            markersize=8,
            color=BLUE if released else "white",
            markeredgecolor=BLUE if released else GREY,
            markeredgewidth=1.3,
            clip_on=False,
            zorder=3,
        )
        if released:
            ax.plot([start, start], [low, 0.8175], color=BLUE, linewidth=0.8, alpha=0.35, zorder=0)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", linestyle="", color=BLUE, markersize=8, label="released"),
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="white",
                markeredgecolor=GREY,
                markersize=8,
                label="trained and refused",
            ),
        ],
        loc="lower left",
        bbox_to_anchor=(1.005, -0.012),
        frameon=False,
        handletextpad=0.3,
        labelspacing=0.35,
    )
    ax.set(xlim=(2018.93, 2026.87), ylim=(0.648, 0.8225))
    ax.set_yticks([0.68, 0.72, 0.76, 0.80])
    ax.yaxis.set_major_formatter("{x:.2f}")
    ax.set_xticks(range(2019, 2027))
    ax.grid(axis="y")
    ax.spines[["left", "bottom"]].set_visible(False)
    return figure


def words_chart(r: Results) -> Figure:
    words = r["replay"]["words"]
    years, share = words["years"], words["share"]
    figure, ax = plt.subplots(figsize=(10, 4.5))
    figure.subplots_adjust(left=0.185, right=0.985, top=0.77, bottom=0.03)
    headline(
        figure,
        f"{percent(share['LLM(s)'][-1])} of the papers of {years[-1]} talk about LLMs,"
        " a word the first model never read",
        "Papers per year that use words it does not know, in percent",
    )
    top = max(max(row) for row in share.values())
    for y, (word, row) in enumerate(share.items()):
        for x, value in enumerate(row):
            color = BLUES((value / top) ** 0.6) if value else "#f7f7f7"
            ax.add_patch(Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", linewidth=2.5))
            text = "0" if not value else f"{100 * value:.0f}" if value > 0.095 else ""
            text = text or f"{100 * value:.1f}"
            ink = MUTED if not value else readable_on(color)
            ax.text(x + 0.5, y + 0.52, text, ha="center", va="center", color=ink)
        ax.text(-0.15, y + 0.52, word, ha="right", va="center")
    ax.set(xlim=(0, len(years)), ylim=(len(share), 0))
    ax.set_xticks([x + 0.5 for x in range(len(years))], [str(year) for year in years])
    ax.xaxis.tick_top()
    ax.set_yticks([])
    ax.spines[:].set_visible(False)
    return figure


def gate_chart(r: Results) -> Figure:
    equal, rows = r["gate"]["equal_models"], r["gate"]["better_models"]["rows"]
    figure, (left, right) = plt.subplots(1, 2, figsize=(10, 4.4), width_ratios=[1, 1.35])
    figure.subplots_adjust(left=0.03, right=0.985, top=0.71, bottom=0.125, wspace=0.16)
    headline(
        figure,
        "The rule refuses luck, and still lets real progress through",
        "How often a new model replaces the active one",
    )

    left.set_title("The new model is equally good")
    bars = (
        (GREY, "the higher score wins", equal["released_by_higher_score"]),
        (BLUE, "the rule: better by more than noise", equal["released_by_gate"]),
    )
    for y, (color, name, released) in enumerate(bars):
        left.barh(y, released / equal["pairs"], height=0.34, color=color)
        left.text(0, y - 0.24, name, va="bottom")
        left.text(
            released / equal["pairs"] + 0.012,
            y,
            f"{released} of {equal['pairs']}",
            va="center",
            weight="bold",
        )
    left.set(xlim=(0, 0.72), ylim=(1.55, -0.62))
    left.set_xticks([])
    left.set_yticks([])
    left.spines[:].set_visible(False)

    right.set_title("The new model is really better, by this much macro-F1")
    sizes = sorted({row["test_papers"] for row in rows})
    gains = sorted({row["true_gain"] for row in rows}, reverse=True)
    for gain, color in zip(gains, ("#0f4a96", BLUE, "#84b9f3"), strict=True):
        line = [row["released"] for row in rows if row["true_gain"] == gain]
        right.plot(sizes, line, color=color, linewidth=2.5, marker="o", markersize=5)
        right.annotate(
            f"+{gain:.3f}",
            (sizes[0], line[0]),
            xytext=(-9, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "pad": 1.5},
        )
    right.axvline(equal["test_papers"], color=MUTED, linewidth=1.5, linestyle=(0, (4, 3)), zorder=0)
    right.text(equal["test_papers"] * 1.05, 0.03, f"{equal['test_papers']} test papers, used here")
    right.set_xscale("log")
    right.set_xticks(sizes, [f"{size:,}" for size in sizes])
    right.minorticks_off()
    right.set(xlim=(60, 2200), ylim=(0, 1.04), xlabel="test papers")
    right.set_yticks([0, 0.25, 0.5, 0.75, 1])
    right.yaxis.set_major_formatter(lambda value, _: percent(value))
    right.grid(axis="y")
    right.spines["left"].set_visible(False)
    return figure


def confusion_chart(r: Results) -> Figure:
    report = r["models"]["test"]["report"]
    labels, table, shared = report["labels"], report["confusion"], report["confusion_cross_listed"]
    figure = plt.figure(figsize=(10, 5.6))
    left = figure.add_axes((0.083, 0.075, 0.46, 0.69))
    right = figure.add_axes((0.745, 0.075, 0.24, 0.69))
    errors = report["errors_that_are_cross_lists"] / report["errors"]
    headline(
        figure,
        f"{percent(errors)} of the errors are papers that belong to both categories",
        f"Answers for {report['papers']:,} papers since {r['models']['test']['from'][:4]}",
    )
    size = len(labels)
    worst = max(table[i][j] for i in range(size) for j in range(size) if i != j)
    for i in range(size):
        for j in range(size):
            value = table[i][j]
            if i == j:
                color: Any = BLUES(0.25 + 0.5 * value / max(map(sum, table)))
            else:
                color = ORANGES(value / worst) if value else "#f7f7f7"
            left.add_patch(
                Rectangle((j, i), 1, 1, facecolor=color, edgecolor="white", linewidth=1.5)
            )
            if value:
                left.text(
                    j + 0.5, i + 0.52, value, ha="center", va="center", color=readable_on(color)
                )
        f1 = report["per_category"][labels[i]]["f1"]
        left.text(size + 0.25, i + 0.52, f"{f1:.2f}", va="center", weight="bold")
    left.text(size + 0.25, -0.28, "F1", weight="bold")
    left.set(xlim=(0, size), ylim=(size, 0))
    left.set_yticks([i + 0.5 for i in range(size)], labels)
    left.set_xticks([i + 0.5 for i in range(size)], labels, rotation=40, ha="left")
    left.xaxis.tick_top()
    left.tick_params(colors=INK, pad=3)
    left.set_xlabel("rows: primary category, columns: answer of the model", labelpad=8)
    left.spines[:].set_visible(False)

    pairs = sorted(
        ((table[i][j], i, j) for i in range(size) for j in range(size) if i != j), reverse=True
    )[:8]
    for y, (papers, i, j) in enumerate(pairs):
        both = shared[i][j]
        right.barh(y, both, height=0.5, color=AQUA, edgecolor="white", linewidth=1.5)
        right.barh(
            y, papers - both, left=both, height=0.5, color=ORANGE, edgecolor="white", linewidth=1.5
        )
        right.text(papers + 0.6, y, str(papers), va="center")
    names = [f"{labels[i]} \N{RIGHTWARDS ARROW} {labels[j]}" for _, i, j in pairs]
    right.set_yticks(range(len(pairs)), names)
    right.tick_params(axis="y", colors=INK)
    right.set(xlim=(0, pairs[0][0] * 1.12), ylim=(len(pairs) - 0.4, -1.75))
    right.set_xticks([])
    right.spines[["left", "bottom"]].set_visible(False)
    right.legend(
        handles=[
            Rectangle((0, 0), 1, 1, color=AQUA, label="listed there too by its authors"),
            Rectangle((0, 0), 1, 1, color=ORANGE, label="not listed there"),
        ],
        loc="upper left",
        bbox_to_anchor=(-0.53, 1.0),
        frameon=False,
        handlelength=0.9,
        handleheight=0.9,
        handletextpad=0.5,
        labelspacing=0.35,
        borderpad=0,
    )
    right.set_title("The most frequent errors", x=-0.53)
    return figure


def limit_chart(r: Results) -> Figure:
    limit = r["limit"]
    requests = limit["requests"]
    figure, ax = plt.subplots(figsize=(10, 3.7))
    figure.subplots_adjust(left=0.08, right=0.985, top=0.73, bottom=0.135)
    headline(
        figure,
        "Four workers, one request at a time, and silence when arXiv asks for it",
        "Every request of the four processes, as a stand-in for arXiv saw them",
    )
    refused = next(i for i, request in enumerate(requests) if request["refused"])
    quiet, again = requests[refused]["finished"], requests[refused + 1]["started"]
    ax.axvspan(quiet, again, color=ORANGE, alpha=0.1, linewidth=0)
    ax.text(
        (quiet + again) / 2,
        limit["workers"] / 2 + 0.5,
        f"429, retry after\n{limit['retry_after']} seconds:\nall of them wait",
        ha="center",
        va="center",
        linespacing=1.5,
    )
    for request in requests:
        width = request["finished"] - request["started"]
        ax.add_patch(
            FancyBboxPatch(
                (request["started"], request["worker"] - 0.27),
                width,
                0.54,
                boxstyle="round,pad=0,rounding_size=0.12",
                mutation_aspect=0.6,
                color=ORANGE if request["refused"] else BLUE,
                linewidth=1.5,
            )
        )
    ax.set_yticks(
        range(1, limit["workers"] + 1), [f"worker {n}" for n in range(1, limit["workers"] + 1)]
    )
    ax.tick_params(axis="y", colors=INK)
    ax.set(
        xlim=(-1, requests[-1]["finished"] + 1),
        ylim=(limit["workers"] + 0.55, 0.45),
        xlabel="seconds",
    )
    ax.grid(axis="y")
    ax.spines["left"].set_visible(False)
    return figure


# Each chart with the result files it is made from.
CHARTS: dict[str, tuple[Callable[[Results], Figure], list[str]]] = {
    "replay": (replay_chart, ["replay"]),
    "words": (words_chart, ["replay"]),
    "gate": (gate_chart, ["gate"]),
    "confusion": (confusion_chart, ["models"]),
    "limit": (limit_chart, ["limit"]),
}


def source_of(chart: str) -> str:
    """A hash of the results behind a chart. It is written into the PNG, and a test compares it."""
    data = b"".join((RESULTS / f"{name}.json").read_bytes() for name in CHARTS[chart][1])
    return hashlib.sha256(data).hexdigest()


def draw(results: Results, folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    mpl.use("Agg")
    with mpl.rc_context(STYLE):
        for name, (chart, _) in CHARTS.items():
            figure = chart(results)
            figure.savefig(folder / f"{name}.png", dpi=150, metadata={"Source": source_of(name)})
            plt.close(figure)


# --- Command line -----------------------------------------------------------------------------


def load_results() -> Results:
    results = {path.stem: json.loads(path.read_text()) for path in sorted(RESULTS.glob("*.json"))}
    seed = Path("data/seed/manifest.json")
    results["seed"] = json.loads(seed.read_text())
    results["seed_megabytes"] = (seed.parent / results["seed"]["file"]).stat().st_size / 1e6
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0] if __doc__ else None)
    parser.add_argument("--check", action="store_true", help="only compare the README")
    parser.add_argument("--out", type=Path, help="draw the charts here, leave the README alone")
    options = parser.parse_args()
    results = load_results()
    if options.out:
        draw(results, options.out)
        return
    current = README.read_text()
    wanted = render(current, results)
    if options.check:
        if wanted != current:
            raise SystemExit("README.md does not match results/: run `make report`")
        return
    README.write_text(wanted)
    draw(results, IMAGES)


if __name__ == "__main__":
    main()
