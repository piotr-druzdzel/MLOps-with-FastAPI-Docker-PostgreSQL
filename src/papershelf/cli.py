"""Commands for everything that is not an HTTP request.

Whatever changes the active model is here and not in the API: the API has no login, and a stranger
must not be able to replace a model.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import signal
from collections.abc import Callable, Coroutine
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated

import typer

from papershelf import log
from papershelf.config import Settings, get_settings
from papershelf.db.engine import Database, connect
from papershelf.db.tables import Model
from papershelf.errors import NotPossible

app = typer.Typer(no_args_is_help=True, add_completion=False, rich_markup_mode=None, help=__doc__)
logger = logging.getLogger(__name__)

After = Annotated[
    datetime | None,
    typer.Option(
        formats=["%Y-%m-%d"],
        metavar="YYYY-MM-DD",
        help="Use only papers published after this day began (UTC).",
    ),
]
Before = Annotated[
    datetime | None,
    typer.Option(
        formats=["%Y-%m-%d"],
        metavar="YYYY-MM-DD",
        help="Use only papers published before this day (UTC).",
    ),
]


@app.callback()
def main() -> None:
    log.configure(get_settings().log_level)


def _run[T](work: Callable[[Settings, Database], Coroutine[None, None, T]]) -> T:
    """Open the database, do one job, close it. Jobs may use longer statements than the API."""

    async def job() -> T:
        settings = get_settings()
        database = connect(settings, program="papershelf job", statement_seconds=120)
        try:
            return await work(settings, database)
        finally:
            await database.close()

    try:
        return asyncio.run(job())
    except NotPossible as error:
        typer.echo(str(error), err=True)
        raise typer.Exit(1) from error


def _utc(day: datetime | None) -> datetime | None:
    return day and day.replace(tzinfo=UTC)


def _show_run(run: Model) -> None:
    typer.echo(f"model {run.id} {run.decision}")
    typer.echo(f"  trained on {run.train_papers} papers until {run.train_until:%Y-%m-%d}")
    typer.echo(f"  {run.decision_reason}")


# --- Services ---------------------------------------------------------------------------------


@app.command()
def serve() -> None:
    """Run the API."""
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "papershelf.api.app:create_app",
        factory=True,
        host=settings.host,
        port=settings.port,
        log_config=None,
        access_log=False,
        server_header=False,
        timeout_graceful_shutdown=10,
    )


@app.command()
def work() -> None:
    """Run a worker that sends queued searches to arXiv."""
    from papershelf.worker import Worker, http_client

    async def run(settings: Settings, database: Database) -> None:
        async with http_client(settings) as http:
            worker = asyncio.create_task(Worker(settings, database, http).run())
            # Docker stops a container with SIGTERM. The search in progress goes back to the queue.
            for stop in (signal.SIGTERM, signal.SIGINT):
                asyncio.get_running_loop().add_signal_handler(stop, worker.cancel)
            with contextlib.suppress(asyncio.CancelledError):
                await worker

    _run(run)


# --- Database ---------------------------------------------------------------------------------


@app.command()
def migrate() -> None:
    """Bring the database schema up to date."""
    from papershelf.db.migrate import upgrade

    upgrade(get_settings().sqlalchemy_url)


@app.command()
def collect(
    weeks: Annotated[int, typer.Option(min=1, help="How many full weeks to look back.")] = 4,
) -> None:
    """Queue searches for a sample of the latest papers.

    The model learns from this sample alone. A week that has been collected is not asked for
    again, one that was missed is made up for.
    """
    from papershelf.collect import collect as queue_searches

    async def run(settings: Settings, database: Database) -> None:
        today = datetime.now(UTC).date()
        found = await queue_searches(database, settings, weeks=weeks, today=today)
        for monday, missing in found.items():
            typer.echo(f"week from {monday}: {missing} searches queued")

    _run(run)


SeedFile = Annotated[
    Path, typer.Option(envvar="PAPERSHELF_SEED_FILE", help="The papers to load.", exists=True)
]


@app.command()
def bootstrap(seed: SeedFile = Path("data/seed/papers.jsonl.xz"), before: Before = None) -> None:
    """Load the seed papers and train the first model.

    Does nothing if there is a model already. With --before, the first model is as old as that,
    and the next training has something to improve.
    """
    from papershelf.ml.release import newest_activation, train_and_release
    from papershelf.seed import load_seed

    async def run(settings: Settings, database: Database) -> None:
        async with database.session() as session:
            present = await newest_activation(session)
        if present is not None:
            typer.echo(f"model {present.model_id} is active, nothing to do")
            return
        stored = await load_seed(database, seed)
        typer.echo(f"{stored.new} papers loaded")
        _show_run(await train_and_release(database, before=_utc(before)))

    _run(run)


# --- Life of the model ------------------------------------------------------------------------


@app.command()
def train(before: Before = None) -> None:
    """Train a model, and release it if it is better.

    It is compared with the active model on the newest papers, which neither has seen. The run is
    recorded in any case.
    """
    from papershelf.ml.release import train_and_release

    async def run(settings: Settings, database: Database) -> None:
        _show_run(await train_and_release(database, before=_utc(before)))

    _run(run)


def _gain(run: Model) -> str:
    if run.comparison is None:
        return run.decision_reason
    gain = run.comparison["macro_f1_gain"]
    return (
        f"{gain['value']:+.3f} ({gain['low']:+.3f} to {gain['high']:+.3f})"
        f" against {run.comparison['opponent']}"
    )


@app.command()
def models() -> None:
    """List every training run and every release.

    Each macro-F1 was measured on the papers that were the newest at the time, so two of them
    cannot be compared. The gain can: there, both models answered the same papers.
    """
    from papershelf.ml.release import all_activations, all_models

    async def run(settings: Settings, database: Database) -> None:
        async with database.session() as session:
            runs, releases = await all_models(session), await all_activations(session)
        active = releases[0].model_id if releases else None
        typer.echo("MODEL    TRAINED UNTIL  PAPERS  MACRO-F1  DECISION  GAIN (95% INTERVAL)")
        for m in runs:
            mark = "*" if m.id == active else " "
            typer.echo(
                f"{m.id:>5} {mark}  {m.train_until:%Y-%m-%d}     {m.train_papers:>6}"
                f"     {m.metrics['macro_f1']['value']:.3f}  {m.decision:8}  {_gain(m)}"
            )
        typer.echo("\nACTIVATED         MODEL  BY")
        for a in releases:
            why = f": {a.reason}" if a.kind == "rollback" else ""
            typer.echo(f"{a.activated_at:%Y-%m-%d %H:%M}  {a.model_id:>5}  {a.kind}{why}")

    _run(run)


@app.command()
def rollback(
    reason: Annotated[str, typer.Option(help="Why. It is kept in the release history.")],
) -> None:
    """Go back to the model that answered before the active one."""
    from papershelf.ml.release import roll_back

    async def run(settings: Settings, database: Database) -> None:
        back = await roll_back(database, reason=reason)
        typer.echo(f"model {back.model_id} is active again")

    _run(run)


@app.command()
def monitor(after: After = None, before: Before = None) -> None:
    """Compare new papers with those the model was tested on.

    Exits with 1 when the model should be retrained, so that a scheduler can raise an alarm.
    """
    from papershelf.ml.drift import check, describe

    async def run(settings: Settings, database: Database) -> str:
        report = await check(database, after=_utc(after), before=_utc(before))
        typer.echo(describe(report))
        return report.status

    if _run(run) == "retrain":
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
