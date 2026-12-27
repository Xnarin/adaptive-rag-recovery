# CLAUDE.md

Read [`AGENTS.md`](AGENTS.md) and [`docs/DESIGN.md`](docs/DESIGN.md) before making any changes.

## Quick Rules
1. Preserve all 6 hard invariants in `AGENTS.md` (offset invariance, zero label leakage in `agent/`, `dev`-only tuning before `frozen.sha256`, equal `4,000`-char final budget, fail-closed verbatim citations, measure-first backend).
2. Run `make check` (`./scripts/harness.sh`) after every code change; run `make check-all` when modifying SQL, DB, or retrieval logic.
3. Never run `--split eval` or inspect `eval` queries/docs during development.
4. Keep unit/DB tests `$0` (use `HashMockEmbedder` and mocked LLM clients).
