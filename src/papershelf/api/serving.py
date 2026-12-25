"""The model inside a running service, replaced without a restart when another is activated."""

from __future__ import annotations

import asyncio
import logging

from papershelf.api.observe import ACTIVE_MODEL, MODEL_LOAD_FAILURES
from papershelf.db.engine import Database
from papershelf.ml.release import Champion, load_champion, newest_activation

logger = logging.getLogger(__name__)


class Serving:
    """Holds the champion. A request takes the reference once, so a swap never splits one."""

    def __init__(self, database: Database) -> None:
        self._database = database
        self.champion: Champion | None = None

    async def refresh(self) -> None:
        """Load the active model if it is not the one in memory."""
        async with self._database.session() as session:
            newest = await newest_activation(session)
            present = self.champion.activation_id if self.champion else None
            if (newest and newest.id) == present:
                return
            champion = await load_champion(session)
        self.champion = champion
        ACTIVE_MODEL.set(champion.record.id if champion else 0)
        logger.info("model loaded", extra={"model": champion.record.id if champion else None})

    async def watch(self, seconds: float) -> None:
        """Look for another model every few seconds, and every second while there is none.

        A failure keeps the present model in service. Whatever the failure is, the next look has
        to happen: if this loop ended, the service would never see a release again, and nobody
        would notice.
        """
        while True:
            try:
                await self.refresh()
            except Exception as error:  # noqa: BLE001
                MODEL_LOAD_FAILURES.inc()
                logger.error("the active model cannot be loaded", extra={"error": repr(error)})
            await asyncio.sleep(seconds if self.champion else min(seconds, 1.0))
