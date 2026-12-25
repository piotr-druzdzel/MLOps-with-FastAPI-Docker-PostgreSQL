"""Settings, read from environment variables that start with ``PAPERSHELF_``.

The database password may also come from a file, ``/run/secrets/papershelf_database_password``,
which is how the compose stack passes it: the password is then in no environment, no image and
no repository.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Self

from pydantic import Field, SecretStr, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict
from sqlalchemy import URL, make_url

SECRETS_DIR = Path("/run/secrets")

ARXIV_MIN_INTERVAL = 3.0
"""Seconds between two requests, from arXiv's terms of use for its APIs."""


class Settings(BaseSettings):
    """Everything that differs between two installations. See ``.env.example``."""

    model_config = SettingsConfigDict(
        env_prefix="PAPERSHELF_",
        secrets_dir=SECRETS_DIR if SECRETS_DIR.is_dir() else None,
        extra="ignore",
    )

    database_url: str = "postgresql+psycopg://papershelf@localhost:5432/papershelf"
    database_password: SecretStr | None = None
    database_pool_size: int = Field(default=10, ge=1, le=100)

    arxiv_url: str = "https://export.arxiv.org/api/query"
    arxiv_interval_seconds: float = Field(default=ARXIV_MIN_INTERVAL, gt=0)
    arxiv_timeout_seconds: float = Field(default=60.0, gt=0)
    arxiv_attempts: int = Field(default=4, ge=1, le=10)
    arxiv_page_size: int = Field(default=200, ge=1, le=2000)
    arxiv_user_agent: str = "papershelf/1.0"

    search_fresh_hours: float = Field(default=24.0, ge=0)
    """How long a finished search answers the same question again. arXiv publishes new papers
    once a day and asks its users not to repeat a query within that day."""
    search_queue_limit: int = Field(default=100, ge=1)
    worker_poll_seconds: float = Field(default=1.0, gt=0)

    model_refresh_seconds: float = Field(default=5.0, gt=0)
    """How often a running service looks whether another model has been activated."""

    host: str = "127.0.0.1"
    port: int = Field(default=8000, ge=1, le=65535)
    log_level: str = "INFO"

    @model_validator(mode="after")
    def _respect_arxiv(self) -> Self:
        if "arxiv.org" in self.arxiv_url and self.arxiv_interval_seconds < ARXIV_MIN_INTERVAL:
            raise ValueError(
                f"arXiv allows one request every {ARXIV_MIN_INTERVAL:g} seconds, "
                f"arxiv_interval_seconds is {self.arxiv_interval_seconds:g}"
            )
        return self

    @property
    def sqlalchemy_url(self) -> URL:
        """The database URL with the password put in, if there is one."""
        url = make_url(self.database_url)
        if self.database_password is None:
            return url
        return url.set(password=self.database_password.get_secret_value())


@lru_cache
def get_settings() -> Settings:
    """The settings of this process, read once."""
    return Settings()
