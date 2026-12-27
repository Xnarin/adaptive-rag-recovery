#!/usr/bin/env bash
set -euo pipefail

WITH_DB=0
for arg in "$@"; do
  case "$arg" in
    --with-db) WITH_DB=1 ;;
    *)
      echo "Unknown argument: $arg" >&2
      echo "Usage: $0 [--with-db]" >&2
      exit 2
      ;;
  esac
done

echo "==> [1/4] Ruff lint & format check"
uv run ruff check src eval scripts tests
uv run ruff format --check src eval scripts tests

echo "==> [2/4] Mypy strict typecheck"
uv run mypy src eval tests scripts

echo "==> [3/4] Architectural & anti-leakage invariants"
uv run python scripts/check_invariants.py

echo "==> [4/4] Unit test suite (zero-cost, no DB / no live API)"
uv run pytest -m "not db and not live_api"

if [[ "$WITH_DB" -eq 1 ]]; then
  echo "==> [5/5] PostgreSQL + pgvector integration test suite"
  uv run pytest -m db
fi

echo "HARNESS PASSED."
