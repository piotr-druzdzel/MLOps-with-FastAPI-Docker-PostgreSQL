"""Settings that would do harm are refused before anything starts."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from papershelf.config import Settings


@pytest.fixture(autouse=True)
def no_settings_from_the_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    """A developer may have some of them set."""
    import os

    for name in list(os.environ):
        if name.startswith("PAPERSHELF_"):
            monkeypatch.delenv(name)


def test_nobody_can_configure_away_the_limit_of_arxiv(monkeypatch: pytest.MonkeyPatch) -> None:
    assert Settings().arxiv_interval_seconds == 3.0
    monkeypatch.setenv("PAPERSHELF_ARXIV_INTERVAL_SECONDS", "1")
    with pytest.raises(ValidationError, match="arXiv allows one request every 3 seconds"):
        Settings()
    monkeypatch.setenv("PAPERSHELF_ARXIV_URL", "http://127.0.0.1:8080/api/query")
    assert Settings().arxiv_interval_seconds == 1.0  # a stand-in for tests may be asked faster


def test_the_password_comes_from_a_file(tmp_path: Path) -> None:
    (tmp_path / "papershelf_database_password").write_text("p@ss/word:with#signs\n")
    settings = Settings(_secrets_dir=tmp_path)
    assert settings.sqlalchemy_url.password == "p@ss/word:with#signs"
    assert "p@ss" not in repr(settings)


def test_the_name_sent_to_arxiv_has_no_personal_data() -> None:
    assert Settings().arxiv_user_agent == "papershelf/1.0"
