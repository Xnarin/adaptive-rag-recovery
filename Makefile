.PHONY: sync up down lint format typecheck invariants test test-db check check-all install-hooks

sync:
	uv sync --extra dev

up:
	docker compose up -d --wait

down:
	docker compose down

lint:
	uv run ruff check src eval scripts tests
	uv run ruff format --check src eval scripts tests

format:
	uv run ruff format src eval scripts tests
	uv run ruff check --fix src eval scripts tests

typecheck:
	uv run mypy src eval tests scripts

invariants:
	uv run python scripts/check_invariants.py

test:
	uv run pytest -m "not db and not live_api"

test-db:
	uv run pytest -m db

check:
	bash scripts/harness.sh

check-all:
	bash scripts/harness.sh --with-db

install-hooks:
	bash scripts/install_hooks.sh
