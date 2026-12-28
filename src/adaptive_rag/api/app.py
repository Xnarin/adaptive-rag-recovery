"""FastAPI backend for `adaptive-rag-recovery` (`/health`, `/v1/documents/ingest`, `/v1/query`).

Designed as a production-identical app factory (`create_app`) supporting:
- Live PostgreSQL 17 + `pgvector 0.8` async connection pooling (`psycopg_pool`)
- Fail-Closed verbatim citation verification (Hard Invariant 5)
- Equal `4,000`-char final context packing across all recovery policies (Hard Invariant 4)
- Optional `BoundedResource` executor isolation for Track C concurrency profiling
- Append-only JSONL stage traces (`logs/traces.jsonl`) with zero PII raw-text dumping (Ch.12)
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException

from adaptive_rag.agent.generator import (
    AnthropicGeneratorClient,
    GeneratorLLMClient,
    MockGeneratorClient,
)
from adaptive_rag.agent.pipeline import PipelineConfig, run_recovery_pipeline
from adaptive_rag.agent.policy import (
    AnthropicRouterClient,
    B0NoRetryPolicy,
    B1AlwaysRetryPolicy,
    B2RulePolicy,
    B3aLLMTriggerPolicy,
    B3bLLMFullPolicy,
    MockRouterClient,
    RecoveryPolicy,
    RouterLLMClient,
    RulePolicyConfig,
)
from adaptive_rag.agent.state import ActionType
from adaptive_rag.api.schemas import (
    CitationDTO,
    HealthResponse,
    IngestDocumentRequest,
    IngestDocumentResponse,
    QueryRequest,
    QueryResponse,
    RetrievedChunkDTO,
)
from adaptive_rag.config import Settings
from adaptive_rag.db import DBPool, apply_schema, create_pool
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.ingestion.embedder import (
    Embedder,
    HashMockEmbedder,
    ParquetCacheEmbedder,
    SentenceTransformerEmbedder,
)
from adaptive_rag.ingestion.indexer import index_documents
from adaptive_rag.ingestion.loader import DocumentRecord, normalize_doc_title
from adaptive_rag.retrieval.search import SearchMode
from adaptive_rag.runtime import BoundedResource, CostLedger, RetryBudget


@dataclass
class AppRuntime:
    """Explicit runtime container owned by the FastAPI application."""

    settings: Settings
    pool: DBPool
    embedder: Embedder
    generator: GeneratorLLMClient
    router_client: RouterLLMClient
    rule_config: RulePolicyConfig
    ledger: CostLedger
    bounded_embedder: BoundedResource | None
    trace_log_path: Path | None
    owns_pool: bool = True

    def build_policy(self, name: Literal["B0", "B1", "B2", "B3a", "B3b"]) -> RecoveryPolicy:
        if name == "B0":
            return B0NoRetryPolicy(self.rule_config)
        if name == "B1":
            return B1AlwaysRetryPolicy(self.rule_config)
        if name == "B2":
            return B2RulePolicy(self.rule_config)
        if name == "B3a":
            return B3aLLMTriggerPolicy(self.router_client, self.rule_config)
        if name == "B3b":
            return B3bLLMFullPolicy(self.router_client)
        raise ValueError(f"Unsupported policy: {name!r}")


def _default_embedder(settings: Settings) -> Embedder:
    if settings.embedder_id == "mock-hash":
        return HashMockEmbedder(embedder_id="mock-hash", dim=settings.embedding_dim)
    cache_path = settings.cache_dir / f"{settings.embedder_id}.parquet"
    model_map = {
        "qwen3-0.6b": "Qwen/Qwen3-Embedding-0.6B",
        "bge-m3": "BAAI/bge-m3",
    }
    fallback: Embedder | None = None
    if settings.embedder_id in model_map:
        fallback = SentenceTransformerEmbedder(
            model_map[settings.embedder_id],
            embedder_id=settings.embedder_id,
            dim=settings.embedding_dim,
        )
    return ParquetCacheEmbedder(
        cache_path,
        embedder_id=settings.embedder_id,
        dim=settings.embedding_dim,
        fallback=fallback,
        persist_misses=False,
    )


def _append_trace_jsonl(path: Path | None, record: dict[str, object]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    except OSError:
        # Ch.12 principle: "untraced rather than broken" — never fail a live request on log I/O.
        return


def create_app(
    *,
    settings: Settings | None = None,
    pool: DBPool | None = None,
    embedder: Embedder | None = None,
    generator: GeneratorLLMClient | None = None,
    router_client: RouterLLMClient | None = None,
    rule_config: RulePolicyConfig | None = None,
    bounded_embedder: BoundedResource | None = None,
    trace_log_path: Path | None = Path("logs/traces.jsonl"),
) -> FastAPI:
    """Create a configured FastAPI app with optional injected dependencies for testing/benchmarking."""
    cfg = settings or Settings()
    ledger = CostLedger()
    retry_budget = RetryBudget()

    owns_pool = pool is None
    db_pool = pool or create_pool(
        cfg.database_url,
        min_size=cfg.db_pool_min_size,
        max_size=cfg.db_pool_max_size,
    )
    emb = embedder or _default_embedder(cfg)

    if generator is not None:
        gen_client = generator
    elif cfg.anthropic_api_key:
        gen_client = AnthropicGeneratorClient(
            api_key=cfg.anthropic_api_key,
            model=cfg.anthropic_model,
            ledger=ledger,
            retry_budget=retry_budget,
        )
    else:
        gen_client = MockGeneratorClient(mode="valid")

    if router_client is not None:
        r_client = router_client
    elif cfg.anthropic_api_key:
        r_client = AnthropicRouterClient(
            api_key=cfg.anthropic_api_key,
            model=cfg.anthropic_model,
            ledger=ledger,
            retry_budget=retry_budget,
        )
    else:
        r_client = MockRouterClient()

    runtime = AppRuntime(
        settings=cfg,
        pool=db_pool,
        embedder=emb,
        generator=gen_client,
        router_client=r_client,
        rule_config=rule_config or RulePolicyConfig(),
        ledger=ledger,
        bounded_embedder=bounded_embedder,
        trace_log_path=trace_log_path,
        owns_pool=owns_pool,
    )

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if runtime.owns_pool:
            await apply_schema(runtime.settings.database_url)
            await runtime.pool.open(wait=True)
        try:
            yield
        finally:
            if runtime.owns_pool:
                await runtime.pool.close()
            if runtime.bounded_embedder is not None:
                runtime.bounded_embedder.close(wait=False)

    app = FastAPI(
        title="adaptive-rag-recovery",
        version="0.1.0",
        description="Hybrid RAG failure decomposition & recovery decision backend on LegalBench-RAG-mini.",
        lifespan=lifespan,
    )
    app.state.runtime = runtime

    @app.get("/health", response_model=HealthResponse)
    async def health() -> HealthResponse:
        try:
            async with runtime.pool.connection() as conn, conn.cursor() as cur:
                await cur.execute("SELECT COUNT(*) FROM documents")
                d_row = await cur.fetchone()
                await cur.execute(
                    "SELECT COUNT(*) FROM chunks WHERE index_profile = %s AND embedder_id = %s",
                    (runtime.settings.index_profile, runtime.embedder.embedder_id),
                )
                c_row = await cur.fetchone()
            return HealthResponse(
                status="ok",
                db_connected=True,
                documents_count=int(d_row[0]) if d_row else 0,
                chunks_count=int(c_row[0]) if c_row else 0,
                embedder_id=runtime.embedder.embedder_id,
                index_profile=runtime.settings.index_profile,
                concurrency_mode="bounded_executor"
                if runtime.bounded_embedder is not None
                else "inline",
            )
        except Exception:
            return HealthResponse(
                status="degraded",
                db_connected=False,
                documents_count=0,
                chunks_count=0,
                embedder_id=runtime.embedder.embedder_id,
                index_profile=runtime.settings.index_profile,
                concurrency_mode="bounded_executor"
                if runtime.bounded_embedder is not None
                else "inline",
            )

    @app.post("/v1/documents/ingest", response_model=IngestDocumentResponse)
    async def ingest_document(req: IngestDocumentRequest) -> IngestDocumentResponse:
        profile = IndexProfile(runtime.settings.index_profile)
        sha = hashlib.sha256(req.raw_content.encode("utf-8")).hexdigest()
        doc = DocumentRecord(
            file_path=req.file_path,
            sub_dataset=req.sub_dataset,
            doc_title=req.doc_title or normalize_doc_title(req.file_path, req.raw_content),
            content_sha256=sha,
            raw_content=req.raw_content,
        )
        stats = await index_documents(
            runtime.pool,
            [doc],
            profile=profile,
            embedder=runtime.embedder,
            force_reindex=req.force_reindex,
        )
        return IngestDocumentResponse(
            file_path=req.file_path,
            documents_processed=stats.documents_processed,
            documents_skipped=stats.documents_skipped,
            chunks_written=stats.chunks_written,
        )

    @app.post("/v1/query", response_model=QueryResponse)
    async def query_contracts(req: QueryRequest) -> QueryResponse:
        try:
            policy = runtime.build_policy(req.policy)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pipe_cfg = PipelineConfig(
            index_profile=IndexProfile(runtime.settings.index_profile),
            pass1_search_mode=SearchMode.DENSE,
            final_char_budget=runtime.settings.final_char_budget,
            expand_candidate_budget=runtime.settings.expand_candidate_budget,
            ef_search=req.ef_search,
            rrf_k=runtime.settings.rrf_k,
            exact_scan=req.exact_scan,
            run_generation=req.run_generation,
        )
        res = await run_recovery_pipeline(
            runtime.pool,
            query=req.query,
            embedder=runtime.embedder,
            policy=policy,
            generator=runtime.generator if req.run_generation else None,
            config=pipe_cfg,
            ledger=runtime.ledger,
            bounded_embedder=runtime.bounded_embedder,
        )

        if res.verified_answer is not None:
            decision = res.verified_answer.decision
            answer = res.verified_answer.answer
            citations = [
                CitationDTO(chunk_id=c.chunk_id, quote=c.quote)
                for c in res.verified_answer.citations
            ]
            reason = res.verified_answer.reason
            citation_validity: bool | None = res.verified_answer.citation_validity
            fail_closed = res.verified_answer.fail_closed_triggered
        else:
            decision = res.final_decision.action
            answer = ""
            citations = []
            reason = res.final_decision.reason
            citation_validity = None
            fail_closed = False

        _append_trace_jsonl(
            runtime.trace_log_path,
            {
                "policy": res.policy_name,
                "decision": decision.value,
                "retried": res.retried,
                "recovery_action": res.recovery_action.value if res.recovery_action else None,
                "fail_closed": fail_closed,
                "packed_chars": res.final_packed.total_chars,
                "stage_chunk_ids": res.diagnostics.stage_chunk_ids,
                "total_latency_ms": round(res.total_latency_ms, 3),
                "cost_usd": round(res.cost_usd, 6),
            },
        )

        return QueryResponse(
            query=req.query,
            policy_name=res.policy_name,
            decision=decision
            if decision in {ActionType.ANSWER, ActionType.ABSTAIN}
            else ActionType.ABSTAIN,
            answer=answer,
            citations=citations,
            reason=reason,
            retried=res.retried,
            recovery_action=res.recovery_action,
            citation_validity=citation_validity,
            fail_closed_triggered=fail_closed,
            packed_chars=res.final_packed.total_chars,
            char_budget=res.final_packed.char_budget,
            retrieved_chunks=[
                RetrievedChunkDTO(
                    chunk_id=c.chunk_id,
                    document_id=c.document_id,
                    file_path=c.file_path,
                    doc_title=c.doc_title,
                    chunk_index=c.chunk_index,
                    section_path=c.section_path,
                    start_char=c.start_char,
                    end_char=c.end_char,
                    score=c.score,
                )
                for c in res.final_packed.chunks
            ],
            traces=list(res.traces),
            total_latency_ms=res.total_latency_ms,
            cost_usd=res.cost_usd,
        )

    return app


# Module-level ASGI entrypoint for `uvicorn adaptive_rag.api.app:app`.
app = create_app()
