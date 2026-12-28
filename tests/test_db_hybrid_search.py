"""Live PostgreSQL 17 + pgvector 0.8 integration tests (`@pytest.mark.db`).

Validates:
- Idempotent schema DDL & SHA-256 ingestion
- Multi-embedder (`embedder_id`) isolation inside unified `vector(1024)` `chunks` table
- Dense, Sparse (`tsvector`), and Hybrid RRF search
- `FILTER_DOCUMENT` with `hnsw.iterative_scan = strict_order`
- `Exact Scan` vs `HNSW` execution toggle
- `pg_trgm` public catalog title matching
- `EXPAND_NEIGHBORS` + equal `4,000`-char repacking
"""

from __future__ import annotations

import hashlib
import os

import pytest

from adaptive_rag.db import apply_schema, create_pool
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.ingestion.embedder import HashMockEmbedder
from adaptive_rag.ingestion.indexer import index_documents
from adaptive_rag.ingestion.loader import DocumentRecord
from adaptive_rag.retrieval.assembler import pack_chunks_to_budget
from adaptive_rag.retrieval.search import (
    SearchMode,
    expand_neighbor_chunks,
    match_catalog_documents,
    search_chunks,
)

pytestmark = pytest.mark.db


def _db_url() -> str:
    return os.environ.get(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/adaptive_rag",
    )


def _sample_docs() -> list[DocumentRecord]:
    acme_text = (
        "ACME CLOUD MASTER AGREEMENT\n\n"
        "SECTION 1. CONFIDENTIALITY\n"
        "Receiving Party shall hold all Acme proprietary source code in strict confidence.\n\n"
        "SECTION 2. TERMINATION\n"
        "Either party may terminate this Acme Cloud Master Agreement upon 45 days written notice.\n\n"
        "SECTION 3. GOVERNING LAW\n"
        "This agreement is governed by the laws of the State of Delaware."
    )
    beta_text = (
        "BETA ROBOTICS NON-DISCLOSURE AGREEMENT\n\n"
        "SECTION 1. PURPOSE\n"
        "Beta Robotics discloses actuator blueprints solely for evaluation purposes.\n\n"
        "SECTION 2. LIABILITY CAP\n"
        "Neither party shall be liable for consequential damages exceeding one hundred thousand dollars."
    )
    return [
        DocumentRecord(
            file_path="cuad/acme_cloud_master.txt",
            sub_dataset="cuad",
            doc_title="Acme Cloud Master Agreement",
            content_sha256=hashlib.sha256(acme_text.encode("utf-8")).hexdigest(),
            raw_content=acme_text,
        ),
        DocumentRecord(
            file_path="contractnli/beta_robotics_nda.txt",
            sub_dataset="contractnli",
            doc_title="Beta Robotics Non-Disclosure Agreement",
            content_sha256=hashlib.sha256(beta_text.encode("utf-8")).hexdigest(),
            raw_content=beta_text,
        ),
    ]


async def test_pgvector_hybrid_filter_exact_and_neighbors() -> None:
    db_url = _db_url()
    await apply_schema(db_url)
    pool = create_pool(db_url, min_size=1, max_size=4)
    await pool.open(wait=True)

    try:
        # Clean test rows safely before asserting.
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("TRUNCATE TABLE chunks, documents RESTART IDENTITY CASCADE")

        docs = _sample_docs()
        emb_a = HashMockEmbedder(embedder_id="mock-qwen", dim=1024)
        emb_b = HashMockEmbedder(embedder_id="mock-gemini", dim=1024)

        stats_first = await index_documents(
            pool, docs, profile=IndexProfile.STRUCT_HDR, embedder=emb_a
        )
        assert stats_first.documents_processed == 2
        assert stats_first.chunks_written > 0

        # Idempotent re-index must skip unchanged documents.
        stats_repeat = await index_documents(
            pool, docs, profile=IndexProfile.STRUCT_HDR, embedder=emb_a
        )
        assert stats_repeat.documents_skipped == 2
        assert stats_repeat.chunks_written == 0

        # Second embedder shares the same documents table without colliding with emb_a.
        stats_b = await index_documents(pool, docs, profile=IndexProfile.STRUCT_HDR, embedder=emb_b)
        assert stats_b.documents_processed == 2

        # 1) Public catalog title match via pg_trgm
        catalog = await match_catalog_documents(pool, "Acme Cloud Master Agreement termination")
        assert catalog
        assert catalog[0].doc_title == "Acme Cloud Master Agreement"
        acme_doc_id = catalog[0].document_id

        # 2) Hybrid RRF search + Exact Scan toggle
        q_text = "Acme termination 45 days written notice"
        q_vec = emb_a.embed([q_text], input_type="query")[0]

        hnsw_hits = await search_chunks(
            pool,
            query_text=q_text,
            query_embedding=q_vec,
            profile=IndexProfile.STRUCT_HDR,
            embedder_id=emb_a.embedder_id,
            mode=SearchMode.HYBRID_RRF,
            top_k=5,
            exact_scan=False,
        )
        exact_hits = await search_chunks(
            pool,
            query_text=q_text,
            query_embedding=q_vec,
            profile=IndexProfile.STRUCT_HDR,
            embedder_id=emb_a.embedder_id,
            mode=SearchMode.HYBRID_RRF,
            top_k=5,
            exact_scan=True,
        )
        assert hnsw_hits and exact_hits
        assert hnsw_hits[0].file_path == "cuad/acme_cloud_master.txt"
        assert "45 days written notice" in hnsw_hits[0].raw_text
        assert exact_hits[0].chunk_id == hnsw_hits[0].chunk_id

        # 3) FILTER_DOCUMENT with hnsw.iterative_scan = strict_order
        filtered = await search_chunks(
            pool,
            query_text="consequential damages liability",
            query_embedding=emb_a.embed(["consequential damages liability"], input_type="query")[0],
            profile=IndexProfile.STRUCT_HDR,
            embedder_id=emb_a.embedder_id,
            mode=SearchMode.DENSE,
            top_k=5,
            document_ids=[acme_doc_id],
            iterative_scan="strict_order",
        )
        assert filtered
        assert all(hit.document_id == acme_doc_id for hit in filtered)

        # 4) EXPAND_NEIGHBORS + unified 4,000-char repacking
        expanded = await expand_neighbor_chunks(
            pool,
            hnsw_hits[:1],
            profile=IndexProfile.STRUCT_HDR,
            embedder_id=emb_a.embedder_id,
            window=1,
            candidate_char_budget=6000,
        )
        assert len(expanded) >= len(hnsw_hits[:1])
        packed = pack_chunks_to_budget(expanded, char_budget=4000)
        assert packed.total_chars <= 4000

        # 5) End-to-end Track A evaluate_arm (Hybrid + Rerank) with zero-cost mocks
        from adaptive_rag.retrieval.assembler import CharSpan
        from adaptive_rag.retrieval.reranker import HashMockReranker
        from eval.run_track_a import BenchmarkQuery, TrackAArmSpec, evaluate_arm

        acme_doc = docs[0]
        target = "45 days written notice"
        start = acme_doc.raw_content.index(target)
        queries = [
            BenchmarkQuery(
                query_id="cuad:0000",
                sub_dataset="cuad",
                query="Acme Cloud Master Agreement termination 45 days written notice",
                gold_spans=(CharSpan(acme_doc.file_path, start, start + len(target)),),
                doc_cluster_id=acme_doc.file_path,
            )
        ]
        res = await evaluate_arm(
            pool,
            queries,
            arm=TrackAArmSpec(
                "A4b_struct_hdr_rerank_enriched",
                IndexProfile.STRUCT_HDR,
                SearchMode.HYBRID_RRF,
                emb_a.embedder_id,
                rerank_top_k=5,
                rerank_use_header=True,
            ),
            embedder=emb_a,
            reranker=HashMockReranker(),
        )
        assert res["metrics_by_budget"]["4000"]["stage1_doc_hit_rate"] == 1.0
        assert res["metrics_by_budget"]["4000"]["mean_recall"] == 1.0
        assert res["stage_survival_at_4000"]["mean_recall_in_raw_candidates"] == 1.0
        assert res["stage_survival_at_4000"]["mean_final_recall_4000"] == 1.0

        # 6) End-to-end Track B recovery pipeline + Fail-Closed verification + B4 Oracle
        from adaptive_rag.agent.generator import MockGeneratorClient
        from adaptive_rag.agent.pipeline import PipelineConfig, run_recovery_pipeline
        from adaptive_rag.agent.policy import B2RulePolicy, RulePolicyConfig
        from adaptive_rag.agent.state import ActionType
        from eval.run_track_b import evaluate_b4_oracle

        pipe_cfg = PipelineConfig(
            index_profile=IndexProfile.STRUCT_HDR,
            pass1_search_mode=SearchMode.DENSE,
            final_char_budget=4000,
        )
        mock_rule_cfg = RulePolicyConfig(min_abstain_dense_sim=0.05)
        pipe_ok = await run_recovery_pipeline(
            pool,
            query="Consider the Acme Cloud Master Agreement; What is the termination notice period?",
            embedder=emb_a,
            policy=B2RulePolicy(mock_rule_cfg),
            generator=MockGeneratorClient(mode="valid"),
            config=pipe_cfg,
        )
        assert pipe_ok.final_packed.total_chars <= 4000
        assert pipe_ok.verified_answer is not None
        assert pipe_ok.verified_answer.decision == ActionType.ANSWER
        assert pipe_ok.verified_answer.citation_validity is True

        pipe_fail_closed = await run_recovery_pipeline(
            pool,
            query="Consider the Acme Cloud Master Agreement; What is the termination notice period?",
            embedder=emb_a,
            policy=B2RulePolicy(mock_rule_cfg),
            generator=MockGeneratorClient(mode="hallucinated"),
            config=pipe_cfg,
        )
        assert pipe_fail_closed.verified_answer is not None
        assert pipe_fail_closed.verified_answer.decision == ActionType.ABSTAIN
        assert pipe_fail_closed.verified_answer.fail_closed_triggered is True

        oracle_res = await evaluate_b4_oracle(pool, queries, embedder=emb_a, config=pipe_cfg)
        assert oracle_res["summary"]["mean_final_recall"] == 1.0
    finally:
        await pool.close()
