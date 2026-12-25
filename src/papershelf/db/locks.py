"""The keys of the PostgreSQL advisory locks, in one place so that no two can collide.

An advisory lock is a lock on a number instead of a row. PostgreSQL releases it when the
session or transaction that holds it ends, for whatever reason, so a crashed process never
leaves one behind.
"""

from __future__ import annotations

from typing import Final

ARXIV_LOCK: Final = 7_201
"""Held while one process talks to arXiv."""

MIGRATION_LOCK: Final = 7_202
"""Held while the schema is migrated."""

RELEASE_LOCK: Final = 7_203
"""Held while a model is promoted or rolled back."""

SEARCH_LOCK_SPACE: Final = 7_204
"""First half of a two-part key; the second half is a hash of the search."""
