"""End-to-end Adaptive Recovery RAG Pipeline (`Pass 1 -> ObservableState -> Policy -> Recovery -> 4k Pack -> Fail-Closed Generator`).

Shared identically by FastAPI `/v1/query` and `eval/run_track_b.py` (Production-Identical Runner,
`how-agents-work` Ch.11) while upholding Hard Invariants 2, 4, and 5.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

from adaptive_rag.agent.generator import (
    GeneratorLLMClient,
    VerifiedAnswer,
    verify_citations_fail_closed,
)
from adaptive_rag.agent.ontology import expand_query_with_ontology, strip_contract_prefix
from adaptive_rag.agent.policy import RecoveryPolicy, build_observable_state
from adaptive_rag.agent.state import (
    ActionType,
    CatalogMatch,
    ObservableState,
    RecoveryDecision,
    StageTrace,
)
from adaptive_rag.db import DBPool
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.ingestion.embedder import Embedder
from adaptive_rag.retrieval.assembler import PackableChunk, PackedContext, pack_chunks_to_budget
from adaptive_rag.retrieval.search import (
    SearchHit,
    SearchMode,
    expand_neighbor_chunks,
    match_catalog_documents,
    search_chunks,
)
from adaptive_rag.runtime import BoundedResource, CostLedger, StageDiagnostics


@dataclass(frozen=True)
class PipelineConfig:
    """Runtime configuration for the adaptive recovery pipeline."""

    index_profile: IndexProfile = IndexProfile.STRUCT_HDR
    pass1_search_mode: SearchMode = SearchMode.DENSE
    pass1_top_k: int = 20
    final_char_budget: int = 4000
    expand_candidate_budget: int = 6000
    expand_window: int = 1
    ef_search: int = 100
    rrf_k: int = 60
    exact_scan: bool = False
    run_generation: bool = True


@dataclass(frozen=True)
class PipelineResult:
    """Complete structured output from a single end-to-end query run."""

    query: str
    policy_name: str
    pass1_decision: RecoveryDecision
    final_decision: RecoveryDecision
    retried: bool
    recovery_action: ActionType | None
    pass1_packed: PackedContext
    final_packed: PackedContext
    verified_answer: VerifiedAnswer | None
    diagnostics: StageDiagnostics
    traces: tuple[StageTrace, ...]
    total_latency_ms: float
    cost_usd: float


def _embed_single_query_sync(embedder: Embedder, text: str) -> list[float]:
    return [float(x) for x in embedder.embed([text], input_type="query")[0]]


async def encode_query(
    embedder: Embedder,
    query_text: str,
    bounded_embedder: BoundedResource | None = None,
) -> tuple[list[float], float, float]:
    """Return `(vector_list, queue_wait_ms, exec_ms)` for a single query."""
    if bounded_embedder is not None:
        vec, q_ms, exec_ms = await bounded_embedder.run(
            _embed_single_query_sync, embedder, query_text
        )
        return vec, q_ms, exec_ms

    t0 = time.perf_counter()
    vec = _embed_single_query_sync(embedder, query_text)
    return vec, 0.0, (time.perf_counter() - t0) * 1000.0


async def execute_recovery_tool(
    pool: DBPool,
    *,
    query: str,
    action: ActionType,
    pass1_hits: list[SearchHit],
    catalog_matches: list[CatalogMatch],
    embedder: Embedder,
    config: PipelineConfig,
    target_document_ids: tuple[int, ...] = (),
    rewritten_query: str | None = None,
    bounded_embedder: BoundedResource | None = None,
) -> tuple[list[SearchHit], list[PackableChunk], PackedContext]:
    """Execute one of the 3 recovery tools and repack strictly to `config.final_char_budget` (4,000 chars).

    Shared by production `run_recovery_pipeline` and `eval/run_track_b.py` (`B4 Oracle`).
    """
    if action == ActionType.FILTER_DOCUMENT:
        doc_ids = list(target_document_ids)
        if not doc_ids and catalog_matches:
            doc_ids = [m.document_id for m in catalog_matches[:2]]
        _, stripped_clause_q = strip_contract_prefix(query)
        effective_q = rewritten_query.strip() if rewritten_query else stripped_clause_q
        q_vec, _, _ = await encode_query(embedder, effective_q, bounded_embedder)
        hits = await search_chunks(
            pool,
            query_text=effective_q,
            query_embedding=q_vec,
            profile=config.index_profile,
            embedder_id=embedder.embedder_id,
            mode=config.pass1_search_mode,
            top_k=config.pass1_top_k,
            candidate_k=max(50, config.pass1_top_k),
            rrf_k=config.rrf_k,
            document_ids=doc_ids or None,
            exact_scan=config.exact_scan,
            ef_search=config.ef_search,
        )
        packables = [h.to_packable() for h in hits]
        packed = pack_chunks_to_budget(packables, char_budget=config.final_char_budget)
        return hits, packables, packed

    if action == ActionType.EXPAND_NEIGHBORS:
        seed_hits = pass1_hits[:4]
        candidates = await expand_neighbor_chunks(
            pool,
            seed_hits,
            profile=config.index_profile,
            embedder_id=embedder.embedder_id,
            window=config.expand_window,
            candidate_char_budget=config.expand_candidate_budget,
        )
        # Hard Invariant 4: even after 6,000-char candidate gathering, final context is capped at 4,000 chars.
        packed = pack_chunks_to_budget(candidates, char_budget=config.final_char_budget)
        return pass1_hits, candidates, packed

    if action == ActionType.REWRITE_QUERY:
        expanded_default, _ = expand_query_with_ontology(query)
        effective_q = rewritten_query.strip() if rewritten_query else expanded_default
        doc_ids = list(target_document_ids)
        if not doc_ids and catalog_matches and catalog_matches[0].trgm_similarity >= 0.25:
            doc_ids = [catalog_matches[0].document_id]
        q_vec, _, _ = await encode_query(embedder, effective_q, bounded_embedder)
        hits = await search_chunks(
            pool,
            query_text=effective_q,
            query_embedding=q_vec,
            profile=config.index_profile,
            embedder_id=embedder.embedder_id,
            mode=config.pass1_search_mode,
            top_k=config.pass1_top_k,
            candidate_k=max(50, config.pass1_top_k),
            rrf_k=config.rrf_k,
            document_ids=doc_ids or None,
            exact_scan=config.exact_scan,
            ef_search=config.ef_search,
        )
        packables = [h.to_packable() for h in hits]
        packed = pack_chunks_to_budget(packables, char_budget=config.final_char_budget)
        return hits, packables, packed

    raise ValueError(f"Unsupported recovery tool action: {action}")


async def run_recovery_pipeline(
    pool: DBPool,
    *,
    query: str,
    embedder: Embedder,
    policy: RecoveryPolicy,
    generator: GeneratorLLMClient | None = None,
    config: PipelineConfig | None = None,
    ledger: CostLedger | None = None,
    bounded_embedder: BoundedResource | None = None,
) -> PipelineResult:
    """Execute one full Pass-1 -> Policy -> Optional Recovery (MAX_RETRIES=1) -> Generator run."""
    cfg = config or PipelineConfig()
    t_total_start = time.perf_counter()
    cost_before = ledger.total_usd if ledger is not None else 0.0
    diag = StageDiagnostics()
    traces: list[StageTrace] = []

    # Stage 1: Pass 1 embedding + retrieval + public catalog title match
    q_vec, q_wait_ms, embed_ms = await encode_query(embedder, query, bounded_embedder)
    if q_wait_ms > 0.0:
        traces.append(StageTrace(stage="embed_queue_wait", latency_ms=q_wait_ms))
    traces.append(StageTrace(stage="pass1_embed", latency_ms=embed_ms))

    t_db = time.perf_counter()
    pass1_hits = await search_chunks(
        pool,
        query_text=query,
        query_embedding=q_vec,
        profile=cfg.index_profile,
        embedder_id=embedder.embedder_id,
        mode=cfg.pass1_search_mode,
        top_k=cfg.pass1_top_k,
        candidate_k=max(50, cfg.pass1_top_k),
        rrf_k=cfg.rrf_k,
        exact_scan=cfg.exact_scan,
        ef_search=cfg.ef_search,
    )
    catalog_matches = await match_catalog_documents(pool, query, top_k=3)
    db_ms = (time.perf_counter() - t_db) * 1000.0
    traces.append(
        StageTrace(stage="pass1_db_search", latency_ms=db_ms, detail=f"hits={len(pass1_hits)}")
    )

    pass1_packables = [h.to_packable() for h in pass1_hits]
    pass1_packed = pack_chunks_to_budget(pass1_packables, char_budget=cfg.final_char_budget)
    diag.log_stage("pass1_raw_candidates", [h.chunk_id for h in pass1_hits], latency_ms=db_ms)
    diag.log_stage("pass1_packed_4000", [c.chunk_id for c in pass1_packed.chunks])

    # Stage 2: Build strictly runtime-observable state and invoke recovery policy
    state1: ObservableState = build_observable_state(
        query, pass1_hits, catalog_matches, retry_count=0
    )
    t_pol1 = time.perf_counter()
    dec1 = await policy.decide(state1)
    pol1_ms = (time.perf_counter() - t_pol1) * 1000.0
    traces.append(
        StageTrace(
            stage="policy_pass1", latency_ms=pol1_ms, detail=f"{dec1.action.value}: {dec1.reason}"
        )
    )

    retried = False
    recovery_action: ActionType | None = None
    final_packed = pass1_packed
    final_dec = dec1

    # Stage 3: Execute at most 1 recovery action (`MAX_RETRIES = 1`)
    if dec1.action in {
        ActionType.FILTER_DOCUMENT,
        ActionType.EXPAND_NEIGHBORS,
        ActionType.REWRITE_QUERY,
    }:
        retried = True
        recovery_action = dec1.action
        t_rec = time.perf_counter()
        rec_hits, rec_cands, final_packed = await execute_recovery_tool(
            pool,
            query=query,
            action=dec1.action,
            pass1_hits=pass1_hits,
            catalog_matches=catalog_matches,
            embedder=embedder,
            config=cfg,
            target_document_ids=dec1.target_document_ids,
            rewritten_query=dec1.rewritten_query,
            bounded_embedder=bounded_embedder,
        )
        rec_ms = (time.perf_counter() - t_rec) * 1000.0
        traces.append(
            StageTrace(
                stage=f"recovery_{dec1.action.value.lower()}",
                latency_ms=rec_ms,
                detail=f"cands={len(rec_cands)}, packed_chars={final_packed.total_chars}",
            )
        )
        diag.log_stage("recovery_candidates", [c.chunk_id for c in rec_cands], latency_ms=rec_ms)
        diag.log_stage("final_packed_4000", [c.chunk_id for c in final_packed.chunks])

        state2 = build_observable_state(query, rec_hits, catalog_matches, retry_count=1)
        t_pol2 = time.perf_counter()
        final_dec = await policy.decide(state2)
        pol2_ms = (time.perf_counter() - t_pol2) * 1000.0
        traces.append(
            StageTrace(
                stage="policy_pass2",
                latency_ms=pol2_ms,
                detail=f"{final_dec.action.value}: {final_dec.reason}",
            )
        )
    else:
        diag.log_stage("final_packed_4000", [c.chunk_id for c in final_packed.chunks])

    # Stage 4: Optional answer generation + Fail-Closed verbatim citation verification
    verified: VerifiedAnswer | None = None
    if cfg.run_generation and generator is not None:
        if final_dec.action == ActionType.ABSTAIN:
            verified = VerifiedAnswer(
                decision=ActionType.ABSTAIN,
                raw_decision=ActionType.ABSTAIN,
                answer="",
                citations=(),
                reason=f"policy_abstained: {final_dec.reason}",
                citation_validity=True,
                fail_closed_triggered=False,
                misattributed_count=0,
                unsupported_count=0,
                verification_errors=(),
            )
        else:
            t_gen = time.perf_counter()
            raw_out = await generator.generate(query, final_packed.chunks)
            verified = verify_citations_fail_closed(raw_out, final_packed.chunks)
            gen_ms = (time.perf_counter() - t_gen) * 1000.0
            traces.append(
                StageTrace(
                    stage="generate_and_verify",
                    latency_ms=gen_ms,
                    detail=f"decision={verified.decision.value}, fail_closed={verified.fail_closed_triggered}",
                )
            )

    total_ms = (time.perf_counter() - t_total_start) * 1000.0
    cost_after = ledger.total_usd if ledger is not None else 0.0
    return PipelineResult(
        query=query,
        policy_name=policy.name,
        pass1_decision=dec1,
        final_decision=final_dec,
        retried=retried,
        recovery_action=recovery_action,
        pass1_packed=pass1_packed,
        final_packed=final_packed,
        verified_answer=verified,
        diagnostics=diag,
        traces=tuple(traces),
        total_latency_ms=total_ms,
        cost_usd=max(0.0, cost_after - cost_before),
    )
