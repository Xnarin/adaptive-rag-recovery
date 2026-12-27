# AGENTS.md — Engineering & Experiment Guidelines for `adaptive-rag-recovery`

> Read this file before modifying any code, SQL, prompt, or evaluation script.
> Full architecture and experimental design live in [`docs/DESIGN.md`](docs/DESIGN.md).

---

## 1. Mission & Non-Negotiable Principles

`adaptive-rag-recovery` investigates three engineering questions on `LegalBench-RAG-mini` (72 legal contracts, `8,682,104` chars, 776 queries):
1. **Retrieval Engineering (Track A):** Where does naive fixed-size retrieval fail (`Stage 1 Doc Miss` vs `Stage 2 Span Truncation` vs `Stage 3 Reranker Regression`), and how much does each single factor (`Header`, `StrucChunk`, `Hybrid RRF`, `Reranker`, and scoped `Embedder` comparison) contribute under an **equal character budget**?
2. **Agent Engineering (Track B):** When retrieval looks uncertain, does letting an LLM decide *when* to retry (`B3a`) and *which recovery tool* to run (`B3b`) actually beat a deterministic rule policy (`B2`), Always-Retry (`B1`), and 1-Pass (`B0`), relative to the theoretical action-space ceiling (`B4 Oracle`)?
3. **Backend Engineering (Track C):** Under concurrent load (`c = 1, 5, 10, 30`) on `FastAPI + pgvector:pg17`, where is the **measured** latency bottleneck, and how does `Exact Scan` trade off against `HNSW`?

---

## 2. Six Hard Invariants (Automated Harness Enforces These)

Every change MUST preserve all six invariants. Violating any of them is a build-breaking bug:

### Invariant 1 — Exact Character Offset Preservation
- Every row in `chunks` MUST satisfy `documents.raw_content[start_char:end_char] == chunks.raw_text`.
- Contextual headers (`[Document | Section]`) belong **only** in `chunks.indexed_text`, NEVER mutated into `raw_text` or `start_char/end_char`.
- Enforced by: `tests/test_chunker_offsets.py`.

### Invariant 2 — Zero Label Leakage into Runtime Agent
- `src/adaptive_rag/agent/` MUST operate **exclusively** on runtime-observable signals encapsulated in `ObservableState` (`src/adaptive_rag/agent/state.py`).
- `src/adaptive_rag/agent/` MUST NEVER import anything from `eval` or reference gold fields (`gold_file_path`, `gold_spans`, `actual_recall`, `oracle_failure_type`).
- `ObservableState` MUST keep `ConfigDict(extra="forbid", frozen=True)`.
- Enforced by: `scripts/check_invariants.py` (static AST + runtime schema check) and `tests/test_no_label_leakage.py`.

### Invariant 3 — Strict Dev / Eval Split Discipline (Anti-Leakage Protocol)
- Queries are partitioned at the **document level** into `dev` (29 docs, ~314 queries) and `eval` (43 docs, ~462 queries) in `splits/manifest.json`.
- **All 72 documents remain indexed in PostgreSQL** during both `dev` and `eval` so distractor difficulty never becomes artificially easier.
- All error analysis, chunker heuristics, Track A retriever selection (`A0~A4b`, `A-E`), `B2` rule thresholds, and `B3` prompts MUST be developed and locked using **`dev` queries ONLY**. Do NOT open or inspect `eval` queries or `eval` document text while tuning.
- Running any script with `--split eval` MUST pass through `eval/guard.py`, which blocks execution unless `splits/frozen.sha256` exists, matches the current code/config hash, and `--allow-eval` is passed explicitly.
- Enforced by: `eval/guard.py`, `scripts/check_invariants.py`, `tests/test_eval_guard.py`.

### Invariant 4 — Equal Character Budget (`4,000` chars) Across All Arms & Actions
- Track A reports `Recall@B` across fixed character budgets (`B = 2000, 4000, 8000`) using **Interval-Union** span merging (`0.0 <= Recall, Precision <= 1.0`). Never double-count overlapping spans.
- Track B allows recovery tools such as `EXPAND_NEIGHBORS` to collect up to `6,000` chars of candidate text, **but final context packing passed to the LLM and scored by `Recall@4000` MUST be capped identically at `4,000` chars across `B0~B4` and every action.**
- Enforced by: `tests/test_metrics_union.py`, `tests/test_budget_packing.py`.

### Invariant 5 — Fail-Closed Verbatim Citation Verification
- Every `ANSWER` returned by the generator MUST include verbatim quotes verified against the exact `raw_text` of the chunks passed in that request.
- If any required quote fails verbatim verification, the pipeline MUST fail closed to `ABSTAIN` (never stream or return unverified claims as `ANSWER`).
- Keep citation/hallucination metrics separated into 4 distinct axes: `Citation Validity`, `Citation Gold-Span Overlap`, `Abstention F1`, and `Claim Support` (40-case arm-blind manual review).

### Invariant 6 — Measure-First Backend & Neutral Experimental Reporting
- **Backend:** Never pre-commit to caching, threadpool tuning, or HNSW overrides before profiling concurrent latency (`embed_ms`, `db_ms`, `queue_wait_ms`, `p95`, `QPS`) at `c = 1, 5, 10, 30` and recording before/after artifacts in `results/`.
- **Experiments:** Change **one factor at a time** (`B0 → B1 → B2 → B3a → B3b → B4`, where `B1` uses `Always + Rule Action` matching `B2`'s action selector).
- **Neutrality:** `B2` (rules) beating `B3b` (LLM) on cost, `Regression Rate`, or `p95` is a strong engineering result—report honestly, never cherry-pick or overfit.
- **No Unverified Claims:** Never cite pre-measurement estimates (cost, latency, Colab runtime) as measured results. Only report metrics backed by saved `results/*.json` artifacts with `git_sha` and `config_hash`.

---

## 3. Repository Layout & Ownership Boundaries

```text
src/adaptive_rag/
├── config.py        # Typed Pydantic Settings (.env)
├── db.py            # Async psycopg3 pool, pgvector registration, session scan controls
├── ingestion/       # Loader, offset-invariant chunker, cache-first embedder, idempotent indexer
├── retrieval/       # pgvector/tsvector RRF search, pg_trgm catalog match, neighbor expand, 4k packer
├── agent/           # STRICT ZONE: ObservableState, B0-B3b policies, fail-closed generator, pipeline
└── api/             # FastAPI endpoints (/health, /v1/documents/ingest, /v1/query)

eval/                # Evaluation-only layer (NEVER imported by src/adaptive_rag/agent/)
├── guard.py         # Frozen hash & eval-split anti-leakage gate
├── metrics.py       # Interval-union Recall/Precision@B, ΔRecall, Recovery/Regression@τ, Cluster CI
├── prepare_splits.py# Deterministic 72-doc / 776-query manifest & stratified doc-level split
└── run_*.py / bench_backend.py

scripts/             # Verification harness (check_invariants.py, harness.sh, install_hooks.sh)
tests/               # Zero-cost unit tests + @pytest.mark.db pgvector integration tests
```

---

## 4. Standard Commands (Harness-First Workflow)

Always run the harness before committing or declaring any task done:

```bash
# Install dependencies (dev + core, zero heavy ML packages needed for fast CI)
uv sync --extra dev

# Start local PostgreSQL 17 + pgvector 0.8 container
make up

# Run full fast verification harness (ruff + mypy + invariants + unit tests, $0 API)
make check

# Run full verification including live pgvector integration tests
make check-all

# Individual harness stages
make lint          # ruff check + ruff format --check
make typecheck     # mypy src eval tests
make invariants    # python scripts/check_invariants.py
make test          # pytest -m "not db and not live_api"
make test-db       # pytest -m db (requires running pgvector Docker container)

# Install local git pre-commit hook
make install-hooks
```

---

## 5. Coding & Experiment Conventions

- **Python 3.12+**: Use modern typing (`list[str]`, `X | None`, `StrEnum`), full type annotations on all public functions, `from __future__ import annotations` where helpful.
- **Zero-cost CI**: Unit and DB tests MUST use `HashMockEmbedder` / mocked LLM clients so CI runs at `$0` cost and requires no external API keys or GPU.
- **Embedding unification**: All compared embedders (`qwen3-0.6b`, `bge-m3`, `gemini-001`) MUST produce L2-normalized `1024`-dim float32 vectors (`chunks.embedding vector(1024)`), isolated by `chunks.embedder_id` and cached in `.parquet` by `(embedder_id, sha256(text))`.
- **Scope guardrails (v1)**: Do NOT introduce `LangGraph`, `Redis`, `MCP`, `ACL`, `GraphRAG/Neo4j`, full 79M corpus indexing, or a separate frontend. Do NOT add `FOLLOW_REFERENCE` unless Day 4–7 `dev` error analysis proves long-range cross-references are a major failure mode.
- **Adopted `how-agents-work` Runtime & Eval Primitives**:
  - Use `src/adaptive_rag/runtime.py` (`call_with_single_owner_retry` with SDK retries disabled, unified `CostLedger` with pre-call `guard()`, `StageDiagnostics`, `BoundedResource` for Track C if profiling confirms CPU blocking, and `wrap_untrusted_context` around external contract excerpts).
  - Use `eval/spec.py` (`EvalStatus.NOT_EVALUATED` separated from `FAIL`, plus `EvaluatorSpec.fingerprint()` stamped on all `results/*.json` reports).
- **Commit hygiene**: Keep commits scoped by milestone, run `make check` before every commit, and never commit `.env`, `cache/*.parquet`, or raw API secrets.
