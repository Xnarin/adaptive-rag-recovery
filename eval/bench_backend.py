"""Track C Backend Performance & Concurrency Profiling Harness (`eval/bench_backend.py`).

Follows Hard Invariant 6 (**Measure-First, Optimize-Second**):
1. Part 1 (`Exact Scan` vs `HNSW` at `ef_search ∈ {40, 100, 200}`):
   Measures `Recall@4000`, `p50_ms`, `p95_ms`, `QPS`, `EXPLAIN` plan operator, and Postgres relation/index
   memory footprints on the live 72-contract (`struct_hdr`, `bge-m3`) `pgvector:pg17` database.
2. Part 2 (FastAPI `/v1/query` Concurrency Load Test at `c ∈ {1, 5, 10, 30}`):
   Measures stage latency breakdown (`embed_ms`, `queue_wait_ms`, `db_ms`, `p50`, `p95`, `QPS`)
   AND live asyncio **event-loop starvation lag** (`event_loop_max_lag_ms`) via a concurrent 10ms probe task.
   Supports comparing `inline` vs `bounded_executor` (`BoundedResource` from `how-agents-work` Ch.14).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np

from adaptive_rag.agent.generator import MockGeneratorClient
from adaptive_rag.api.app import create_app
from adaptive_rag.config import Settings
from adaptive_rag.db import DBPool, create_pool, search_transaction
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.ingestion.embedder import (
    Embedder,
    EmbeddingInputType,
    FloatArray,
    ParquetCacheEmbedder,
)
from adaptive_rag.retrieval.assembler import pack_chunks_to_budget
from adaptive_rag.retrieval.search import SearchMode, search_chunks
from adaptive_rag.runtime import BoundedResource
from eval.metrics import span_recall_precision
from eval.run_track_a import BenchmarkQuery, load_benchmark_queries, load_split_docs
from eval.spec import EvaluatorSpec


class CalibratedCPUEmbedder:
    """Wraps a real Parquet-cached embedder with real synchronous NumPy CPU matrix work.

    Explicitly simulates uncached single-query CPU neural inference (e.g., ~35-50ms GIL/BLAS work
    on a CPU-only API server) so event-loop blocking (`inline`) vs `BoundedResource` executor
    isolation can be measured reproducibly without downloading 2.5GB PyTorch weights in CI.
    """

    def __init__(self, inner: Embedder, *, matmul_dim: int = 768, repeats: int = 3) -> None:
        self._inner = inner
        self._rng = np.random.default_rng(42)
        self._a = self._rng.standard_normal((matmul_dim, matmul_dim), dtype=np.float32)
        self._b = self._rng.standard_normal((matmul_dim, matmul_dim), dtype=np.float32)
        self._repeats = repeats

    @property
    def embedder_id(self) -> str:
        return self._inner.embedder_id

    @property
    def dim(self) -> int:
        return self._inner.dim

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray:
        # Execute real CPU-bound matrix multiplication (releases GIL inside OpenBLAS,
        # yet still blocks the asyncio event loop if called inline from an async coroutine!).
        acc = 0.0
        for _ in range(self._repeats):
            c = self._a @ self._b
            acc += float(c[0, 0])
        _ = acc
        return self._inner.embed(texts, input_type=input_type)


def _git_sha(repo_root: Path) -> str:
    try:
        return subprocess.check_output(
            ["git", "-C", str(repo_root), "rev-parse", "--short", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


async def _measure_relation_sizes(pool: DBPool) -> dict[str, Any]:
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                pg_relation_size('chunks') AS chunks_heap_bytes,
                pg_total_relation_size('chunks') AS chunks_total_bytes,
                COALESCE(
                    (SELECT SUM(pg_relation_size(indexrelid)) FROM pg_index WHERE indrelid = 'chunks'::regclass),
                    0
                ) AS chunks_all_indexes_bytes,
                (SELECT COUNT(*) FROM chunks) AS total_chunk_rows
            """
        )
        row = await cur.fetchone()
        await cur.execute(
            """
            SELECT indexname, pg_relation_size(indexname::regclass) AS bytes
            FROM pg_indexes
            WHERE tablename = 'chunks'
            ORDER BY bytes DESC
            """
        )
        idx_rows = await cur.fetchall()
    assert row is not None
    return {
        "total_chunk_rows": int(row[3]),
        "chunks_heap_mb": round(int(row[0]) / (1024 * 1024), 2),
        "chunks_total_mb": round(int(row[1]) / (1024 * 1024), 2),
        "chunks_all_indexes_mb": round(int(row[2]) / (1024 * 1024), 2),
        "indexes_mb": {str(r[0]): round(int(r[1]) / (1024 * 1024), 2) for r in idx_rows},
    }


async def _explain_dense_plan(
    pool: DBPool,
    *,
    query_vec: list[float],
    profile: IndexProfile,
    embedder_id: str,
    exact_scan: bool,
    ef_search: int,
) -> list[str]:
    async with (
        search_transaction(
            pool, exact_scan=exact_scan, ef_search=ef_search, iterative_scan="strict_order"
        ) as conn,
        conn.cursor() as cur,
    ):
        await cur.execute(
            """
            EXPLAIN (ANALYZE, BUFFERS)
            SELECT c.id
            FROM chunks c
            WHERE c.index_profile = %s AND c.embedder_id = %s
            ORDER BY c.embedding <=> %s::vector ASC, c.id ASC
            LIMIT 20
            """,
            (profile.value, embedder_id, query_vec),
        )
        rows = await cur.fetchall()
    return [str(r[0]) for r in rows]


async def benchmark_exact_vs_hnsw(
    pool: DBPool,
    queries: list[BenchmarkQuery],
    *,
    embedder: Embedder,
    profile: IndexProfile = IndexProfile.STRUCT_HDR,
    ef_values: tuple[int, ...] = (40, 100, 200),
    sample_n: int = 100,
) -> dict[str, Any]:
    """Compare `Exact Scan` vs `HNSW (ef_search=40, 100, 200)` on live `pgvector:pg17`."""
    subset = queries[:sample_n]
    q_vecs = embedder.embed([q.query for q in subset], input_type="query")

    configs: list[tuple[str, bool, int]] = [("exact_scan", True, 100)] + [
        (f"hnsw_ef_{ef}", False, ef) for ef in ef_values
    ]
    rows: list[dict[str, Any]] = []

    for label, exact, ef in configs:
        # Warm-up 5 queries so Postgres shared buffers are warm across all scan modes.
        for q, v in zip(subset[:5], q_vecs[:5], strict=True):
            await search_chunks(
                pool,
                query_text=q.query,
                query_embedding=v,
                profile=profile,
                embedder_id=embedder.embedder_id,
                mode=SearchMode.DENSE,
                top_k=20,
                exact_scan=exact,
                ef_search=ef,
            )

        latencies_ms: list[float] = []
        recalls: list[float] = []
        t_wall_start = time.perf_counter()
        for q, v in zip(subset, q_vecs, strict=True):
            t0 = time.perf_counter()
            hits = await search_chunks(
                pool,
                query_text=q.query,
                query_embedding=v,
                profile=profile,
                embedder_id=embedder.embedder_id,
                mode=SearchMode.DENSE,
                top_k=20,
                exact_scan=exact,
                ef_search=ef,
            )
            latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            packed = pack_chunks_to_budget([h.to_packable() for h in hits], char_budget=4000)
            recalls.append(span_recall_precision(list(packed.spans), list(q.gold_spans)).recall)
        wall_s = time.perf_counter() - t_wall_start
        plan = await _explain_dense_plan(
            pool,
            query_vec=q_vecs[0].tolist(),
            profile=profile,
            embedder_id=embedder.embedder_id,
            exact_scan=exact,
            ef_search=ef,
        )
        rows.append(
            {
                "mode": label,
                "exact_scan": exact,
                "ef_search": ef if not exact else None,
                "n_queries": len(subset),
                "recall_at_4000": round(float(np.mean(recalls)), 4),
                "p50_ms": round(float(np.quantile(latencies_ms, 0.50)), 2),
                "p95_ms": round(float(np.quantile(latencies_ms, 0.95)), 2),
                "mean_ms": round(float(np.mean(latencies_ms)), 2),
                "qps": round(len(subset) / wall_s, 2) if wall_s > 0 else 0.0,
                "explain_head": plan[:6],
            }
        )

    sizes = await _measure_relation_sizes(pool)
    return {
        "embedder_id": embedder.embedder_id,
        "profile": profile.value,
        "relation_sizes": sizes,
        "modes": rows,
    }


async def _run_concurrency_level(
    client: httpx.AsyncClient,
    queries: list[str],
    *,
    concurrency: int,
    total_requests: int,
    exact_scan: bool = False,
    ef_search: int = 100,
) -> dict[str, Any]:
    """Send `total_requests` concurrent `/v1/query` calls and track event-loop starvation lag."""
    sem = asyncio.Semaphore(concurrency)
    latencies: list[float] = []
    embed_ms_list: list[float] = []
    queue_wait_list: list[float] = []
    db_ms_list: list[float] = []
    errors = 0

    # Periodic probe measuring how long the asyncio event loop stalls under load.
    loop_lags_ms: list[float] = []
    stop_probe = asyncio.Event()

    async def _loop_lag_probe() -> None:
        interval = 0.01
        while not stop_probe.is_set():
            t0 = time.perf_counter()
            await asyncio.sleep(interval)
            lag = max(0.0, (time.perf_counter() - t0 - interval) * 1000.0)
            loop_lags_ms.append(lag)

    async def _one(req_idx: int) -> None:
        nonlocal errors
        q_text = queries[req_idx % len(queries)]
        async with sem:
            t0 = time.perf_counter()
            resp = await client.post(
                "/v1/query",
                json={
                    "query": q_text,
                    "policy": "B0",
                    "run_generation": False,
                    "exact_scan": exact_scan,
                    "ef_search": ef_search,
                },
            )
            elapsed = (time.perf_counter() - t0) * 1000.0
            if resp.status_code != 200:
                errors += 1
                return
            latencies.append(elapsed)
            body = resp.json()
            for tr in body.get("traces", []):
                st = tr["stage"]
                ms = float(tr["latency_ms"])
                if st == "pass1_embed":
                    embed_ms_list.append(ms)
                elif st == "embed_queue_wait":
                    queue_wait_list.append(ms)
                elif st == "pass1_db_search":
                    db_ms_list.append(ms)

    probe_task = asyncio.create_task(_loop_lag_probe())
    t_start = time.perf_counter()
    try:
        await asyncio.gather(*(_one(i) for i in range(total_requests)))
    finally:
        stop_probe.set()
        await probe_task
    wall_s = time.perf_counter() - t_start

    return {
        "concurrency": concurrency,
        "total_requests": total_requests,
        "errors": errors,
        "qps": round((total_requests - errors) / wall_s, 2) if wall_s > 0 else 0.0,
        "total_p50_ms": round(float(np.quantile(latencies, 0.50)), 2) if latencies else 0.0,
        "total_p95_ms": round(float(np.quantile(latencies, 0.95)), 2) if latencies else 0.0,
        "embed_mean_ms": round(float(np.mean(embed_ms_list)), 2) if embed_ms_list else 0.0,
        "queue_wait_mean_ms": round(float(np.mean(queue_wait_list)), 2) if queue_wait_list else 0.0,
        "db_p50_ms": round(float(np.quantile(db_ms_list, 0.50)), 2) if db_ms_list else 0.0,
        "db_p95_ms": round(float(np.quantile(db_ms_list, 0.95)), 2) if db_ms_list else 0.0,
        "event_loop_p95_lag_ms": round(float(np.quantile(loop_lags_ms, 0.95)), 2)
        if loop_lags_ms
        else 0.0,
        "event_loop_max_lag_ms": round(float(max(loop_lags_ms)), 2) if loop_lags_ms else 0.0,
    }


async def benchmark_concurrency_profile(
    pool: DBPool,
    query_texts: list[str],
    *,
    settings: Settings,
    embedder: Embedder,
    bounded_limit: int | None,
    concurrencies: tuple[int, ...] = (1, 5, 10, 30),
    requests_per_level: int = 30,
) -> list[dict[str, Any]]:
    """Run concurrency sweep (`c = 1, 5, 10, 30`) through real FastAPI `/v1/query` + `pgvector`."""
    bounded = BoundedResource("embed-worker", limit=bounded_limit) if bounded_limit else None
    app = create_app(
        settings=settings,
        pool=pool,
        embedder=embedder,
        generator=MockGeneratorClient(mode="valid"),
        bounded_embedder=bounded,
        trace_log_path=None,
    )
    results: list[dict[str, Any]] = []
    try:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://bench",
            timeout=60.0,
        ) as client:
            for c in concurrencies:
                res = await _run_concurrency_level(
                    client,
                    query_texts,
                    concurrency=c,
                    total_requests=max(requests_per_level, c),
                )
                results.append(res)
    finally:
        if bounded is not None:
            bounded.close()
    return results


async def run_track_c_benchmark(
    *,
    embedder_id: str,
    sample_n: int,
    requests_per_level: int,
    bounded_workers: int,
    label: str,
    output_path: Path,
) -> dict[str, Any]:
    repo_root = Path(__file__).resolve().parents[1]
    settings = Settings(embedder_id=embedder_id, index_profile="struct_hdr")
    pool = create_pool(settings.database_url, min_size=4, max_size=32)
    await pool.open(wait=True)

    try:
        dev_docs = load_split_docs(settings.splits_dir, "dev")
        queries = load_benchmark_queries(settings.data_dir / "benchmarks", dev_docs)
        cached_embedder = ParquetCacheEmbedder(
            settings.cache_dir / f"{embedder_id}.parquet",
            embedder_id=embedder_id,
            dim=settings.embedding_dim,
            fallback=None,
        )
        cpu_embedder = CalibratedCPUEmbedder(cached_embedder, matmul_dim=768, repeats=3)
        q_texts = [q.query for q in queries[:sample_n]]

        exact_vs_hnsw = await benchmark_exact_vs_hnsw(
            pool, queries, embedder=cached_embedder, sample_n=sample_n
        )
        conc_db_only = await benchmark_concurrency_profile(
            pool,
            q_texts,
            settings=settings,
            embedder=cached_embedder,
            bounded_limit=None,
            requests_per_level=requests_per_level,
        )
        conc_cpu_inline = await benchmark_concurrency_profile(
            pool,
            q_texts,
            settings=settings,
            embedder=cpu_embedder,
            bounded_limit=None,
            requests_per_level=requests_per_level,
        )
        conc_cpu_bounded = await benchmark_concurrency_profile(
            pool,
            q_texts,
            settings=settings,
            embedder=cpu_embedder,
            bounded_limit=bounded_workers,
            requests_per_level=requests_per_level,
        )

        git_sha = _git_sha(repo_root)
        spec = EvaluatorSpec(
            track="Track C (Backend Exact vs HNSW & Concurrency)",
            impl_version="1.0.0",
            split="dev",
            git_sha=git_sha,
            primary_model=embedder_id,
        )
        report: dict[str, Any] = {
            "label": label,
            "git_sha": git_sha,
            "evaluator_spec": spec.to_dict(),
            "exact_vs_hnsw": exact_vs_hnsw,
            "concurrency_db_only_cached_embed": conc_db_only,
            "concurrency_cpu_embed_inline": conc_cpu_inline,
            "concurrency_cpu_embed_bounded_resource": {
                "workers": bounded_workers,
                "levels": conc_cpu_bounded,
            },
        }
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return report
    finally:
        await pool.close()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run Track C backend latency and concurrency benchmarks."
    )
    parser.add_argument("--embedder", default="bge-m3")
    parser.add_argument("--sample-n", type=int, default=80)
    parser.add_argument("--requests-per-level", type=int, default=30)
    parser.add_argument("--bounded-workers", type=int, default=4)
    parser.add_argument("--label", default="baseline")
    parser.add_argument("--output", type=Path, default=Path("results/track_c_baseline.json"))
    args = parser.parse_args()

    rep = asyncio.run(
        run_track_c_benchmark(
            embedder_id=args.embedder,
            sample_n=args.sample_n,
            requests_per_level=args.requests_per_level,
            bounded_workers=args.bounded_workers,
            label=args.label,
            output_path=args.output,
        )
    )
    print(f"\n=== Track C ({args.label}) saved to {args.output} ===")
    print("1) Exact vs HNSW (Recall@4000 & Latency):")
    for m in rep["exact_vs_hnsw"]["modes"]:
        print(
            f"  {m['mode']:14s} | R@4k={m['recall_at_4000']:.4f} | p50={m['p50_ms']:6.2f}ms "
            f"| p95={m['p95_ms']:6.2f}ms | QPS={m['qps']:6.1f} | {m['explain_head'][0]}"
        )
    print("2) Concurrency — DB-only (cached embed):")
    for r in rep["concurrency_db_only_cached_embed"]:
        print(
            f"  c={r['concurrency']:2d} | p50={r['total_p50_ms']:6.1f}ms | p95={r['total_p95_ms']:6.1f}ms "
            f"| db_p95={r['db_p95_ms']:6.1f}ms | QPS={r['qps']:5.1f} | loop_max_lag={r['event_loop_max_lag_ms']:5.1f}ms"
        )
    print("3) Concurrency — CPU-bound embed INLINE (blocks event loop):")
    for r in rep["concurrency_cpu_embed_inline"]:
        print(
            f"  c={r['concurrency']:2d} | p50={r['total_p50_ms']:6.1f}ms | p95={r['total_p95_ms']:6.1f}ms "
            f"| embed={r['embed_mean_ms']:5.1f}ms | QPS={r['qps']:5.1f} | loop_max_lag={r['event_loop_max_lag_ms']:6.1f}ms"
        )
    print(f"4) Concurrency — CPU-bound embed BOUNDED RESOURCE (workers={args.bounded_workers}):")
    for r in rep["concurrency_cpu_embed_bounded_resource"]["levels"]:
        print(
            f"  c={r['concurrency']:2d} | p50={r['total_p50_ms']:6.1f}ms | p95={r['total_p95_ms']:6.1f}ms "
            f"| q_wait={r['queue_wait_mean_ms']:5.1f}ms | QPS={r['qps']:5.1f} | loop_max_lag={r['event_loop_max_lag_ms']:6.1f}ms"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
