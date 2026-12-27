# adaptive-rag-recovery

> **Hybrid RAG Retrieval Failure Decomposition, Recovery Decision Agent & Backend Concurrency Profiling on `LegalBench-RAG-mini` (`FastAPI` + `PostgreSQL/pgvector`)**

[![CI](https://github.com/Xnarin/adaptive-rag-recovery/actions/workflows/ci.yml/badge.svg)](https://github.com/Xnarin/adaptive-rag-recovery/actions/workflows/ci.yml)

> **Status:** Day 1–3 foundation, engineering guidelines, and automated verification harness complete. Experiments (`Track A / B / C`) are pending execution — no experimental claims are reported until backed by frozen `results/*.json` artifacts.

---

## Core Engineering Questions

1. **Retrieval Engineering (`Track A`):** On 72 legal contracts (`8.68M` chars, `LegalBench-RAG-mini`), where does naive fixed-500-char retrieval fail (`Stage 1 Doc Miss` vs `Stage 2 Span Truncation` vs `Stage 3 Reranker Regression`), and how much does each single change (`Header`, `StrucChunk`, `Hybrid RRF`, `Reranker`, plus scoped `Embedder` ablation) improve `Recall@4000` under an **equal character budget**?
2. **Agent Engineering (`Track B`):** When Pass-1 retrieval is uncertain, does delegating *when* to retry (`B3a`) and *which recovery tool* to run (`B3b`) to an LLM outperform deterministic rules (`B2`), Always-Retry (`B1`), and 1-Pass (`B0`), measured against the theoretical action-space ceiling (`B4 Oracle`) using `ΔRecall@4000`, `Recovery/Regression Rate@τ`, `Abstention F1`, and `Cost per Query / Successful Retrieval`?
3. **Backend Engineering (`Track C`):** Under concurrent load (`c = 1, 5, 10, 30`) on `FastAPI + pgvector:pg17`, where is the real latency bottleneck, and how does `Exact Scan` compare against `HNSW`?

---

## Architecture & Invariants

Full specification: [`docs/DESIGN.md`](docs/DESIGN.md) · Engineering & Agent rules: [`AGENTS.md`](AGENTS.md)

| Invariant | Enforcement |
|---|---|
| Exact character offsets (`raw_content[s:e] == raw_text`) | `tests/test_chunker_offsets.py` |
| Zero label leakage (`agent/` receives `ObservableState` only) | `scripts/check_invariants.py` + `tests/test_no_label_leakage.py` |
| Anti-leakage `dev` (29 docs) / `eval` (43 docs) protocol on full 72-doc index | `eval/guard.py` + `tests/test_eval_guard.py` |
| Equal `4,000`-char final context budget across all Arms & actions | `tests/test_budget_packing.py` |
| Interval-Union span metrics (fixes official overlapping-span `Recall > 1.0` bug) | `tests/test_metrics_union.py` |
| Fail-closed verbatim citation validation | Generator + API tests (Track B) |

---

## Quickstart

```bash
# 1. Install core + dev dependencies with uv
uv sync --extra dev

# 2. Start PostgreSQL 17 + pgvector 0.8
make up

# 3. Run the full verification harness (lint + mypy + invariants + unit tests)
make check

# 4. Run live pgvector integration tests as well
make check-all

# 5. Install local pre-commit hook
make install-hooks
```

---

## Roadmap

- [x] **Day 1–3 Scaffold & Harness:** Repo structure, `AGENTS.md`, `docs/DESIGN.md`, `pgvector:pg17` schema, offset-invariant chunker, Interval-Union metrics + official bug counterexample, `ObservableState` anti-leakage boundary, `eval/guard.py`, `prepare_splits.py`, Colab GPU precompute notebook, CI.
- [ ] **Day 4–7 (`Track A` + `Track A-E`):** `A0~A4b` retrieval failure decomposition & scoped 3-way embedder comparison (`qwen3-0.6b` vs `bge-m3` vs `gemini-embedding-001` at `1024d`) on `dev`.
- [ ] **Day 8–11 (`Track B`):** Recovery tools, `B0/B1/B2/B3a/B3b` policies, and `B4 (Oracle)` evaluator.
- [ ] **Day 12–14 (`Track C`):** `FastAPI` endpoints, fail-closed citations, `Exact vs HNSW`, and concurrency bottleneck profiling (`c = 1, 5, 10, 30`).
- [ ] **Day 15–21 (Freeze & Final Eval):** 40 verified unanswerables, `frozen.sha256` lock, single-shot `eval` run, 40-case arm-blind manual `Claim Support` check, cluster bootstrap 95% CI, final portfolio README.
