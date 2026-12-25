# When should a live model be replaced?

[![CI](https://github.com/piotr-druzdzel/MLOps-with-FastAPI-Docker-PostgreSQL/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/MLOps-with-FastAPI-Docker-PostgreSQL/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**Papershelf** is a small service whose model has to stay good. It searches [arXiv](https://arxiv.org), keeps the papers in PostgreSQL, and predicts from a title and an abstract which category a paper belongs to. The language of research changes, so the model is trained again and again. A new one goes live only when it beats the active one by more than noise.

![Line chart of macro-F1 per half-year from 2019 to 2026. The model that is never replaced falls further and further below the models released by the rule. A strip of marks below shows which of the trained models were released.](images/replay.png)

**In short**

<!-- BEGIN generated:summary -->
- **A model that is never replaced fades.** Trained on papers until mid 2018, it falls from a macro-F1 of 0.77 in early 2019 to 0.68 in late 2026. The release rule is worth 0.040 over these years, and 0.035 on 13,138 papers from outside this repository. Only 5 of 16 trained models had to go live.
- **"Take the one that scores higher" is a coin toss.** Between two equally good models it picked the new one in 97 of 200 cases. The rule did so in 6, and it stopped all 16 models that were trained on damaged data.
- **The limit of arXiv holds for all workers together.** Four worker processes sent 25 requests: never two at the same time, and at least 3.011 seconds apart.
- **The model is small and explains itself.** It reaches 78% accuracy on ten overlapping categories and names the words behind each answer. Sentence embeddings gain about 0.01 of macro-F1 and need more than 100 times as long per text.
- **One command starts everything.** With the images built, the API is ready within 4 seconds of `docker compose up`, and within 9 its first model, trained on the spot, answers.
<!-- END generated:summary -->

```bash
docker compose up --build --wait     # then open http://localhost:18000/docs
```

Built with FastAPI, Pydantic 2, SQLAlchemy 2, Alembic, PostgreSQL 18, httpx, NumPy, scikit-learn, Docker Compose and uv.

## 1. A model that is left alone fades

<!-- BEGIN generated:replay -->
The seed papers let the service live through the years 2019 to 2026 in fast motion. Every half-year it trains on the papers known by then, and the rule decides whether the new model goes live. Each strategy is scored on the papers of the next half-year, 7,895 in total, which none of its models has seen.

| Strategy | Releases | Macro-F1, all years | early 2019 | late 2026 |
| --- | --: | --: | --: | --: |
| Never replace the first model | 1 | 0.737 | 0.768 | 0.682 |
| **Release by the rule** | 5 | 0.778 | 0.768 | 0.783 |
| Release every new model | 16 | 0.784 | 0.768 | 0.783 |
| Release every new model, damaged training data | 16 | 0.677 | 0.588 | 0.699 |

Macro-F1 is the mean of the F1 scores of the ten categories; random guesses reach 0.10. Over all years the rule is 0.040 better than never replacing the model (95% interval 0.034 to 0.047).

**It is not the luck of a few papers.** On the way to the seed papers arXiv sent others from the same days, which are not in this repository. On 13,138 of them the rule is 0.035 better (0.028 to 0.043). In late 2026, though, it scores 0.745 on them and not 0.783, and that has a [reason](#keep-the-model-fit).

**Why not simply release every new model?** If nothing ever goes wrong, that scores another 0.006 (0.002 to 0.010). The last line of the table shows what happens when something does: there, nine of ten training papers got lost on the way to each training, and every one of these models went live. The rule let none of them through. What else it buys, and at which price, is in section 2.
<!-- END generated:replay -->

![Heat map: the share of papers per year that use words the first model does not know, such as BERT, transformers, LLMs, RAG and agentic. The words come up one after the other, and LLMs outgrow all others.](images/words.png)

<!-- BEGIN generated:words -->
The field changed its language. In 2026, 22% of the papers talk about LLMs, a word the first model has never read. Since 2023 it is 8.2 points of accuracy behind the released models on papers that use a word of this chart, and 6.6 points behind on all others. New words make it worse, but they are not the whole story. The later models have also read more: 8,870 papers at the last release against 1,580 at the first.
<!-- END generated:words -->

## 2. A higher score is not a better model

![Two charts. Left: how often a new model replaces an equally good one, when the higher score wins and with the rule. Right: how often the rule releases a model that is really better, by the size of the gain and the number of test papers.](images/gate.png)

<!-- BEGIN generated:gate -->
Two models trained on random halves of the same papers differ by luck alone. On 500 test papers one of them still scores higher, and in 97 of 200 pairs that was the new one. The rule asks for more: both models answer the same papers, and the whole 95% interval of the gain has to lie above zero. That let 6 of the 200 through; an interval of 95% allows about 5.

The right side shows what the rule misses. A model that is really better by 0.063 is released at the first attempt in 98% of the cases, one that is better by 0.037 in 76%, and one that is better by 0.016 in 32%. A small gain is not lost, it waits: the next training is compared with the same old model.
<!-- END generated:gate -->

<!-- BEGIN generated:rules -->
**Strict or lenient?** The question can also be turned around: release every new model that is not worse by more than noise. In the replay this lenient rule released all 16 models and scored 0.006 more than the strict one (0.002 to 0.010). Both stopped every one of 160 models whose training had lost nine of ten papers. So where a release costs nothing, the lenient rule is the better one. Here the strict one decides, for two reasons:

- **Every replacement changes answers.** The lenient rule changed 4% of them, and did so 15 times in eight years; the strict one changed 8%, but only four times. Of the answers that the lenient rule changed, 49% became right and 30% became wrong.
- **The lenient rule has no floor.** When a source breaks step by step, every single step looks like noise. In ten runs, the share of papers that reached a training fell by a fifth each time. On average 14 of 16 models went live, and the last of them scored 0.62 in late 2026. The strict rule ended at 0.68, nearly always with the model from before the damage. The drift check was no help: it rang four times in 150 looks with the lenient rule, and five times with the strict one. The source has to break that fast, though: when the share fell by a tenth each time, the lenient rule stayed ahead, by 0.008.
<!-- END generated:rules -->

<!-- BEGIN generated:monitor -->
**The drift check is an alarm, not the trigger.** It compares new papers with those the active model was tested on at its release. The rule lets two models answer the same papers; the check has only one model and different papers, so its interval is about twice as wide. It sees large losses only: three of the four replacements in the replay came without an alarm. In July 2021, for example, the check saw no loss (macro-F1 +0.011, interval −0.033 to +0.059), and on the same day a new model turned out to be better by 0.039. So training follows a schedule, and the check is there for what happens between two trainings: a sudden loss, like the one [at the end of 2026](#keep-the-model-fit).
<!-- END generated:monitor -->

## 3. Many errors are papers between two fields

![Confusion matrix of the ten categories, next to the eight most frequent confusions, each split into papers that their authors also listed in the predicted category and papers that they did not.](images/confusion.png)

<!-- BEGIN generated:model -->
**32% of the errors are cross-listed papers.** 439 of the 2,000 answers differ from the primary category, and in 140 of these the authors listed the paper in the predicted category too. 44% of the errors stay within four neighbouring fields: `cs.AI`, `cs.CL`, `cs.LG` and `stat.ML`. Where a field has a language of its own, the same model reaches an F1 of 0.95 (`quant-ph`).

**The probability can be taken at its word.** When the model is at least 90% sure (852 of the 2,000 papers), it is right in 96% of the cases; between 50% and 60%, in 58%.

**It was chosen against others.** Every approach was tuned on the years 2019 to 2024, trained on the 7,870 papers before 2025, and tested with that one setting on 2,000 papers from 2025-01-01 to 2026-10-06:

| Approach | Macro-F1 | Against the one in use | The same in 2019 to 2024 |
| --- | --: | --: | --: |
| Random guesses | 0.100 | −0.680 (−0.702 to −0.659) |  |
| TF-IDF, naive Bayes | 0.740 | −0.040 (−0.056 to −0.024) | −0.030 (−0.039 to −0.021) |
| TF-IDF, linear SVM | 0.777 | −0.003 (−0.011 to +0.005) | −0.005 (−0.009 to −0.001) |
| **TF-IDF, logistic regression** | 0.780 |  |  |
| Sentence embeddings (bge-small) | 0.793 | +0.013 (−0.005 to +0.029) | +0.009 (+0.000 to +0.019) |

In brackets are 95% intervals; that of the model in use, in bold, is 0.762 to 0.797. Embeddings are a little better, at the edge of what the 5,895 papers of the years before can show. For that they need a model of 66 MB and 24 ms per text on 4 threads. The model in use has 3.3 MB, needs 0.1 ms on one thread, and can name the words that decided. It counts words and pairs of words, the title twice. The pairs are worth 0.010 and the title 0.012, although counting it twice adds no more than 0.003, which may be noise.
<!-- END generated:model -->

## 4. One request every three seconds, whoever asks

arXiv asks its users to ["make no more than one request every three seconds, and limit requests to a single connection at a time"](https://info.arxiv.org/help/api/tou.html), and counts all machines of a user as one. A timer in every worker cannot promise that. So the turn to speak is an advisory lock in PostgreSQL, and the end of the last pause is a row in a table. Whoever wants to ask takes the lock, waits until the pause is over, asks, and writes down when the next request may start.

![Timeline: the requests of four workers over a minute and a half. They never overlap, and after a refusal nobody sends anything for fifteen seconds.](images/limit.png)

<!-- BEGIN generated:limit -->
Four worker processes got eight searches of three pages each, in front of a stand-in for arXiv that wrote down who came when. 25 requests took 94 seconds, and the shortest pause between two of them was 3.011 seconds. One request was refused with `429` and `Retry-After: 15`. After that all four stayed silent for 15.0 seconds, not only the one that was refused.

In front of the real arXiv, on 2026-12-25, a new installation sent 40 requests in 158 seconds, at least 3.003 seconds apart by its own log. All of them were answered.
<!-- END generated:limit -->

## 5. What it needs to run

<!-- BEGIN generated:start -->
| Image | Runs | To download | On disk |
| --- | --- | --: | --: |
| `papershelf` | the API and the worker | 93 MB | 332 MB |
| `papershelf-train` | training and operator commands, with the seed papers | 157 MB | 560 MB |

From empty volumes and with built images, the API is ready after 3.8 seconds, migration included. The first model answers after 8.8 seconds: by then the seed papers are loaded and a model is trained, tested and released. `docker compose up --wait` returns after 9.7 seconds (medians of three starts).
<!-- END generated:start -->

<!-- BEGIN generated:load -->
| Route | Clients | Requests per second | p50 | p95 |
| --- | --: | --: | --: | --: |
| `POST /v1/predictions` | 1 | 767 | 1.2 ms | 1.7 ms |
|  | 16 | 998 | 15.6 ms | 19.0 ms |
|  | 64 | 1,092 | 56.8 ms | 73.9 ms |
| `GET /v1/papers` | 1 | 1,183 | 0.8 ms | 1.0 ms |
|  | 16 | 1,351 | 11.4 ms | 15.0 ms |
|  | 64 | 1,187 | 52.8 ms | 64.5 ms |
| `GET /health/live` | 1 | 13,250 | 0.1 ms | 0.1 ms |
|  | 16 | 19,105 | 0.8 ms | 1.5 ms |
|  | 64 | 18,793 | 3.1 ms | 5.1 ms |

One process answers about 1,100 predictions per second. Beyond that, more clients only wait longer; the next step would be a second container. A prediction includes the row it writes to the log of predictions, a page of papers its 20 abstracts. Measured on one machine (Apple M5 Pro, 15 cores, Docker Desktop) that also ran the load generator, 20 seconds per line, with real abstracts as input. All 1,154,527 answers were `200`, and the API held 130 MB of memory.
<!-- END generated:load -->

## How it works

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    client(["client"]) -->|HTTP| api
    cron(["schedule"]) -->|"collect,<br/>monitor,<br/>train"| ops
    subgraph compose ["docker compose"]
        api["<b>api</b><br/>FastAPI,<br/>scores with<br/>NumPy"]
        ops["<b>ops</b><br/>command line,<br/>scikit-learn"]
        db[("<b>PostgreSQL</b><br/>papers,<br/>searches,<br/>models,<br/>releases,<br/>predictions")]
        worker["<b>worker</b><br/>one or<br/>more"]
    end
    api <-->|"searches,<br/>papers,<br/>active model"| db
    ops <-->|"papers in,<br/>models out"| db
    db <-->|"searches in,<br/>papers out"| worker
    worker -->|"one<br/>request<br/>every 3 s"| arxiv["arXiv<br/>API"]
    arxiv ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

A search is a row that waits until a worker takes it. The client gets an address at once and the papers a little later:

```mermaid
%%{init: {"sequence": {"mirrorActors": false, "diagramMarginY": 52, "diagramMarginX": 10, "actorMargin": 30, "width": 120}}}%%
sequenceDiagram
    participant C as Client
    participant A as API
    participant P as PostgreSQL
    participant W as Worker
    participant X as arXiv
    C->>A: POST /v1/searches
    A->>P: Is the same question waiting,<br/>running or answered today?
    A->>P: No: store the search as queued
    A-->>C: 202, Location:<br/>/v1/searches/{id}
    W->>P: SELECT ... FOR UPDATE<br/>SKIP LOCKED
    P-->>W: the search, on loan<br/>for 60 seconds
    loop every page
        W->>P: take the lock, wait for<br/>the end of the pause
        W->>X: GET /api/query
        X-->>W: Atom feed
        W->>P: next request in 3 seconds,<br/>free the lock
    end
    W->>P: papers, links and status<br/>in one transaction
    C->>A: GET /v1/searches/{id}
    A-->>C: 200, succeeded
```

The model has a cycle of its own. It learns from a sample: the seed papers, and what `collect` adds, the first 25 papers of each category in every week. Every run is recorded with its data window, parameters, scores, code version and checksum, released or not:

```mermaid
%%{init: {"flowchart": {"wrappingWidth": 260, "minNodeWidth": 50, "rankSpacing": 30, "nodeSpacing": 30, "diagramPadding": 10}}}%%
flowchart LR
    papers[("sample<br/>of papers")] -->|"older<br/>ones"| fit["train"]
    papers -->|"newest<br/>500"| judge
    fit --> judge{{"better than<br/>the active<br/>model by<br/>more than<br/>noise?"}}
    judge -->|no| shelf["only<br/>recorded"]
    judge -->|yes| active["active:<br/>the API<br/>loads it<br/>within 5 s"]
    active -->|"rollback"| before["the model<br/>before it"]
    active --> check{{"drift<br/>check"}}
    check -->|"exit<br/>code 1"| alarm["alarm"]
    before & alarm ~~~ pad["...................."]:::pad
    classDef pad fill:none,stroke:none,color:transparent
```

### When something goes wrong

| When | Then | Tested in |
|---|---|---|
| a worker dies in the middle of a search | after 60 seconds another one starts the search again; whatever the first might still store is refused | [`test_searches.py`](tests/integration/test_searches.py) |
| a process dies while it talks to arXiv | its connection breaks, and PostgreSQL gives the lock to the next one, which starts the pause anew | [`test_arxiv_slot.py`](tests/integration/test_arxiv_slot.py) |
| arXiv answers with `429` or a `5xx` | all workers wait as long as `Retry-After` says; without it 6, 12, 24 seconds | [`test_client.py`](tests/unit/test_client.py) |
| arXiv hides an error in a feed, or sends an empty page in the middle | the search fails with arXiv's own message, or the page is asked for again | [`test_worker.py`](tests/integration/test_worker.py) |
| twenty people ask the same at the same moment | one search, and everybody gets its address | [`test_searches.py`](tests/integration/test_searches.py) |
| papers arrive while somebody turns pages | no paper is skipped or shown twice | [`test_papers.py`](tests/integration/test_papers.py) |
| the database goes away | `503` with `Retry-After`, `/health/ready` fails; when it is back, so is the service | [`test_api.py`](tests/integration/test_api.py) |
| a new model cannot be loaded | the present one stays in service, and a counter in `/metrics` goes up | [`test_release.py`](tests/integration/test_release.py) |
| two trainings end at the same moment | one is released; the other was compared with a model that is no longer active, and is refused | [`test_release.py`](tests/integration/test_release.py) |

## Use it

![The interactive documentation of the API in a browser: the routes for searches, papers, predictions and operations.](images/docs.png)

Answers of the running service:

<!-- BEGIN generated:requests -->
```console
$ curl -s localhost:18000/v1/searches \
    --json '{"query": "cat:cs.RO AND abs:grasping", "max_results": 50}' | jq '{id, status}'
{
  "id": "01a2af00-2cfe-7549-8ba1-6381b91df1c3",
  "status": "queued"
}

$ curl -s localhost:18000/v1/searches/01a2af00-2cfe-7549-8ba1-6381b91df1c3 \
    | jq '{status, total_results, papers_found}'
{
  "status": "succeeded",
  "total_results": 3695,
  "papers_found": 50
}

$ curl -s 'localhost:18000/v1/searches/01a2af00-2cfe-7549-8ba1-6381b91df1c3/papers?limit=3' \
    | jq -c '.items[] | [.arxiv_id, .primary_category, .title[:60]]'
["2612.41434","cs.RO","ProDigi: Towards Generalized Dexterous Manipulation with Age"]
["2612.41331","cs.RO","GroundedRUA: Local Physical Grounding for Long-Horizon Robot"]
["2612.41306","cs.RO","A two-finger harvesting end-effector with belt-driven active"]

$ curl -s localhost:18000/v1/predictions --json '{
    "title": "Grasp planning for a two-finger gripper in cluttered bins",
    "abstract": "The robot finds a collision-free path for its arm from a single depth image."
  }' | jq -c '.ranking[], .evidence[]'
{"category":"cs.RO","name":"Robotics","probability":0.9983}
{"category":"quant-ph","name":"Quantum Physics","probability":0.0005}
{"category":"cs.AI","name":"Artificial Intelligence","probability":0.0003}
{"term":"robot","weight":1.841}
{"term":"planning","weight":1.335}
{"term":"grasp","weight":0.875}
{"term":"the robot","weight":0.661}
{"term":"planning for","weight":0.622}

$ curl -s 'localhost:18000/v1/papers?limit=1000' | jq
{
  "type": "/problems/invalid-request",
  "title": "The request is not valid",
  "status": 422,
  "detail": "1 field is not valid",
  "instance": "/v1/papers",
  "request_id": "fe7f3b840fae4ed0a35b0fa2a3c0501f",
  "errors": [
    {
      "where": "query.limit",
      "message": "Input should be less than or equal to 100"
    }
  ]
}
```
<!-- END generated:requests -->

Every error has this form ([RFC 9457](https://www.rfc-editor.org/rfc/rfc9457)), and its `type` is an address that explains it.

## Keep the model fit

An installation that believes it is the beginning of 2022 meets the present. To repeat this, start an empty one with `docker compose up --wait api`; the full stack would train a model of today by itself.

<!-- BEGIN generated:life -->
```console
$ docker compose run --rm ops bootstrap --before 2022-01-01
9870 papers loaded
model 1 promoted
  trained on 4375 papers until 2021-04-13
  better: macro-F1 +0.694 against random guesses, 95% interval +0.652 to +0.735, on 500 papers

$ docker compose run --rm ops monitor
model 1: ok
  4995 papers published 2022-01-01 to 2026-10-06
  macro-F1       0.777 at release, 0.765 now, change -0.012 (-0.045 to +0.026)
  F1 fell most   cs.CL 0.82 to 0.72, cs.LG 0.54 to 0.46, cs.CR 0.90 to 0.83
  known words    95.4% at release, 94.5% now, PSI 0.10
  confidence     0.76 at release, 0.73 now, PSI 0.03
  category mix   PSI 0.01 against the training papers
  new words      llms (535), llm (433), prompting (89), agentic (61), rag (54), llama (51)

$ docker compose run --rm ops train
model 2 promoted
  trained on 9370 papers until 2026-04-08
  better: macro-F1 +0.050 against model 1, 95% interval +0.020 to +0.080, on 500 papers

$ curl -s localhost:18000/v1/model | jq '{model, activated_by, reason}'
{
  "model": 2,
  "activated_by": "promotion",
  "reason": "better: macro-F1 +0.050 against model 1, 95% interval +0.020 to +0.080, on 500 papers"
}

$ docker compose run --rm ops rollback --reason 'just to show it'
model 1 is active again

$ docker compose run --rm ops models
MODEL    TRAINED UNTIL  PAPERS  MACRO-F1  DECISION  GAIN (95% INTERVAL)
    2    2026-04-08       9370     0.791  promoted  +0.050 (+0.020 to +0.080) against model 1
    1 *  2021-04-13       4375     0.777  promoted  +0.694 (+0.652 to +0.735) against random guesses

ACTIVATED         MODEL  BY
2026-12-25 20:12      1  rollback: just to show it
2026-12-25 20:12      2  promotion
2026-12-25 20:12      1  promotion
```
<!-- END generated:life -->

The API notices a release or a roll-back by itself; no restart is needed. And now the present: a new installation, with the model it has trained on the seed papers, asks arXiv for the last four weeks.

<!-- BEGIN generated:today -->
```console
$ docker compose run --rm ops collect
week from 2026-11-23: 10 searches queued
week from 2026-11-30: 10 searches queued
week from 2026-12-07: 10 searches queued
week from 2026-12-14: 10 searches queued

$ docker compose run --rm ops monitor
model 1: retrain
  1000 papers published 2026-11-23 to 2026-12-16
  macro-F1       0.791 at release, 0.722 now, change -0.069 (-0.110 to -0.024)
  F1 fell most   cs.AI 0.61 to 0.34, cs.CV 0.83 to 0.75, cs.CR 0.90 to 0.82
  known words    96.1% at release, 95.7% now, PSI 0.03
  confidence     0.75 at release, 0.74 now, PSI 0.02
  category mix   PSI 0.00 against the training papers
  new words      libero (14), astra (10), excluded (9), judging (9), cached (9), rejects (9)

$ docker compose run --rm ops train
model 2 promoted
  trained on 10370 papers until 2026-12-02
  better: macro-F1 +0.027 against model 1, 95% interval +0.004 to +0.051, on 500 papers
```

The alarm rang, the new model was better by more than noise, and it went live. Was that right? For the same weeks arXiv had sent 3,572 other papers, which neither of the two has read. On these the new one is better by 0.020 (0.011 to 0.028).

**Training does not win everything back.** On the newest 500 papers the new model reaches 0.748 and the old one 0.721, after 0.791 at its release. 40% of the reported loss comes from `cs.AI` alone, and there even the new model has an F1 of only 0.36. The papers from outside this repository (section 1) say the same: in late 2026 the newest model of the replay recognises `cs.AI` with 0.38, after 0.50 to 0.66 in all the half-years before. Its papers seem to have become hard to tell from those of its neighbours. And a part of the loss may be luck: 500 papers leave the score at the release anywhere between 0.756 and 0.822.
<!-- END generated:today -->

A schedule does the rest. It runs on Tuesdays, because arXiv [announces](https://info.arxiv.org/help/availability.html) the papers of a weekend on Monday evening:

```cron
# Every week: collect the papers of the last one, then check the model. Exit code 1 is an alarm.
15 5 * * 2   cd /srv/papershelf && docker compose run --rm -T ops collect
45 5 * * 2   cd /srv/papershelf && docker compose run --rm -T ops monitor
# Every month: a new model.
15 6 1 * *   cd /srv/papershelf && docker compose run --rm -T ops train
```

## Decisions

| Decision | Why |
|---|---|
| A gain has to be proven, not only positive | Two equally good models almost never score the same. Section 2 weighs this rule against a lenient one |
| The newest papers are the test, not a random choice | In service the model always reads papers that are newer than its training data |
| The model learns from a sample, not from what people search for | A popular topic would bend the training and the test alike |
| The model that goes live is the tested one, not a refit on all papers | A refit would be a model that nobody has tested |
| TF-IDF and logistic regression, not embeddings | A hundredth of macro-F1 does not pay for a second model file and many times the computing, and every answer can name the words behind it |
| Training goes on until the solver has reached the optimum | The default settings stop a little before it, and where they stop depends on the processor: two machines would make two models from the same papers |
| The API scores with NumPy, only training needs scikit-learn | A smaller image, and no pickle: a model file is data and cannot run code |
| PostgreSQL is also the queue | `SKIP LOCKED` and a lease are enough at this volume, and a search is stored together with its papers or not at all |
| PostgreSQL is also the model registry | A model is a few megabytes, a release is one row, and one backup holds everything; a tracking server would be a second thing to run and to keep consistent |
| An advisory lock guards the limit of arXiv | It belongs to a connection: if the process dies, it is free again |
| Keyset pagination, not `OFFSET` | Papers arrive while somebody reads, and the last page has to be as fast as the first |
| The API asks for the active model every five seconds | A lost notification would leave the old model in service; a look that fails is repeated |
| Releases and roll-backs only on the command line | The API has no login |
| Texts sent for a prediction are not stored | They may be unpublished; a hash, the share of known words and the answer are enough to watch them |
| What must always hold is a constraint in the database | A script or a person with `psql` cannot break it either |

Two of them in numbers:

<!-- BEGIN generated:pages -->
- **Pages.** After 900,000 of 1,000,000 papers, the next page takes 0.04 ms and 7 blocks with a keyset, 667 ms and 136,543 blocks with `OFFSET`.
- **Test papers.** In the replay the rule reaches a macro-F1 of 0.773 with 250, 0.778 with 500, 0.771 with 1,000, 0.768 with 2,000. Fewer papers cannot prove a gain, more of them are missing from the training. The choice was made on these numbers, so the replay flatters it a little.
<!-- END generated:pages -->

## Limits

- **The replay is a simulation.** Its papers come from the first days of each quarter, and it trains twice a year.
- **Ten categories of equal size are an exam, not real life.** In the training and in every score each of them counts the same, although `cs.LG` receives many times as many papers as `cs.DB`.
- **An interval of 95% is meant for one look.** Who checks a model every week will see a false alarm now and then. It costs one training run, because the rule still decides.
- **An alarm that training cannot silence keeps ringing.** The check compares with the test at the release, and that stands until another model is released.
- **The settings of the model were chosen on the years 2019 to 2024,** which are also years of the replay. Its scores in these years may be a little too good. The comparison of the strategies is fair, because all of them use the same settings.
- **The labels are a luxury.** arXiv says at once which category a paper belongs to, so every day brings a new exam. Where the truth arrives late, both the rule and the drift check have to wait for it.
- **Ten categories out of about 150.** A text from another field gets the nearest of the ten.
- **No login and no limit per client.** The port is open to this machine only. Put a gateway in front before you change that.
- **Two tables only grow:** the log of predictions and the log of requests to arXiv. Nothing deletes old rows yet.
- **One laptop.** The load test and its target shared a machine, so its figures show the order of magnitude and no more.

## Data

<!-- BEGIN generated:data -->
[`papers.jsonl.xz`](data/seed/papers.jsonl.xz) holds 9,870 papers (3.2 MB): the first 25 of every quarter from 2017 to 2026 in each of the ten categories, which makes 1,000 per category (998 from `cs.AI` and 872 from `stat.ML`). It was collected on 2026-12-25 by [`scripts/build_seed.py`](scripts/build_seed.py) through the service's own worker. arXiv returns the newest version of a text: 8% of these papers were revised more than a year after they were submitted, so a few old papers use newer words.
<!-- END generated:data -->

The papers from outside this repository (section 1) came with the same answers. To get them again, run that script, which takes half an hour, and then `scripts/experiments.py others`.

arXiv offers its metadata (title, abstract, categories, identifiers) "under the terms of the Creative Commons Universal (CC0 1.0) Public Domain Declaration", see its [terms of use](https://info.arxiv.org/help/api/tou.html). Papershelf stores no names of authors, and the seed file leaves out texts that contain an e-mail address. The checksum and the rule of the selection are in [`manifest.json`](data/seed/manifest.json).

Thank you to arXiv for use of its open access interoperability. This project is not affiliated with arXiv and not endorsed by it.

## Run it

You need Docker 25 or newer, with Compose. Nothing has to be configured: the database password is made up at the first start and stays in a volume that only these containers see. [`.env.example`](.env.example) lists what can be changed.

```bash
docker compose up --build --wait
docker compose run --rm ops --help      # commands of the operator
docker compose up --wait --scale worker=3
docker compose down                     # --volumes deletes papers and models too
```

To work on the code you also need [uv](https://docs.astral.sh/uv/):

```bash
make setup         # install the locked dependencies
make test          # unit and integration tests; they start a PostgreSQL of their own
make e2e           # build the images and test the running stack
make ci            # lint, types, tests, and this README against results/
make experiments   # sections 1 to 3: the comparison of models, the replay, the rule
make measure       # sections 4 and 5, and the transcripts; about 40 requests go to arXiv
make report        # draw the charts and fill in the numbers of this README
```

No test talks to arXiv: a stand-in answers instead.

## Project structure

```text
src/papershelf/
  api/          routes, schemas, problem details, metrics, the model in service
  arxiv/        the Atom feed, the client, the slot that keeps the limit
  db/           tables, migrations, queries for papers and searches, locks
  ml/           the model, its training, scores, the release rule, the drift check
  collect.py    draws the sample that the model learns from
  worker.py     takes searches from the queue
  cli.py        serve, work, migrate, collect, bootstrap, train, models, rollback, monitor
data/seed/      papers for the first model, with their manifest
scripts/        the experiments, the measurements and the report behind this README
results/        what they measured, as JSON
tests/          unit, integration (real PostgreSQL), e2e (the compose stack)
compose.yaml    the whole service on one machine
Dockerfile      two images: serve and train
```

## License

[MIT](LICENSE) for the code. It does not cover the metadata of the papers in `data/seed`, which arXiv has placed in the public domain (CC0 1.0).
