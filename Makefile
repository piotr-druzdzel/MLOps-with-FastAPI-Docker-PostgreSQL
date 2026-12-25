.DEFAULT_GOAL := help
.PHONY: help up down setup test e2e lint format typecheck ci experiments measure report

help: ## Show this list
	@awk 'BEGIN {FS = ":.*## "} /^[a-z0-9-]+:.*## / {printf "  %-12s %s\n", $$1, $$2}' $(MAKEFILE_LIST)

up: ## Build and start the service, then http://localhost:18000/docs
	docker compose up --build --wait

down: ## Stop the service, keep its data
	docker compose down

setup: ## Install the locked dependencies
	uv sync --locked

test: ## Run the unit and integration tests with coverage (they start a PostgreSQL in Docker)
	uv run pytest --cov

e2e: ## Build the images, start the whole stack and test it from outside
	uv run pytest -m e2e

lint: ## Lint and check the formatting
	uv run ruff check .
	uv run ruff format --check .

format: ## Fix what the linter can fix and reformat
	uv run ruff check --fix .
	uv run ruff format .

typecheck: ## Check the types
	uv run mypy

ci: lint typecheck test ## Everything the CI runs, except the e2e job
	uv run python scripts/report.py --check
	uv run python scripts/report.py --out "$$(mktemp -d)"

experiments: ## Compare models, replay the years, test the release rule (writes results/)
	uv run --group embeddings python scripts/experiments.py models
	uv run python scripts/experiments.py replay
	uv run python scripts/experiments.py windows
	uv run python scripts/experiments.py rules
	uv run python scripts/experiments.py gate

measure: ## Measure the running system in Docker (writes results/)
	uv run python scripts/measure.py stack
	uv run python scripts/measure.py life
	uv run python scripts/measure.py today
	uv run python scripts/measure.py load
	uv run python scripts/measure.py limit
	uv run python scripts/measure.py pages
	uv run python scripts/measure.py docs

report: ## Draw the charts and write the numbers of the README from results/
	uv run python scripts/report.py
