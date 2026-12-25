# Two images from one file. "serve" runs the API and the worker, "train" adds scikit-learn and
# the seed papers. Base images are pinned by digest: the same file gives the same image next year.

FROM ghcr.io/astral-sh/uv:0.11.17@sha256:03bdc89bb9798628846e60c3a9ad19006c8c3c724ccd2985a33145c039a0577b AS uv

FROM python:3.13.18-slim-trixie@sha256:8ecf205d1da0963036b80808e1d91b2a92c6eb305ecf9e663b5b4934e33d0f1f AS runtime
ENV PATH=/app/.venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN useradd --uid 10001 --user-group --no-create-home --shell /usr/sbin/nologin papershelf
WORKDIR /app

FROM runtime AS build
COPY --from=uv /uv /usr/local/bin/uv
# Bytecode is compiled here, because the running container cannot write any.
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
# The dependencies are a layer of their own: they change less often than the code.
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-install-project
COPY README.md LICENSE ./
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --no-editable

FROM build AS build-train
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --locked --no-default-groups --group train --no-editable

FROM runtime AS train
COPY --from=build-train /app/.venv ./.venv
COPY data/seed ./data/seed
ENV PAPERSHELF_SEED_FILE=/app/data/seed/papers.jsonl.xz
USER 10001
ENTRYPOINT ["papershelf"]
CMD ["--help"]

FROM runtime AS serve
COPY --from=build /app/.venv ./.venv
USER 10001
EXPOSE 8000
ENTRYPOINT ["papershelf"]
CMD ["serve"]
