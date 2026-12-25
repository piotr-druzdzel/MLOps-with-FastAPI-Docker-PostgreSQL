"""Failures that are no bugs."""

from __future__ import annotations


class NotPossible(Exception):
    """What was asked for cannot be done now. The message tells the person who asked why."""
