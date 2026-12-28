"""FastAPI endpoint integration tests (`/health`, `/v1/documents/ingest`, `/v1/query`, Fail-Closed)."""

from __future__ import annotations

import os
from pathlib import Path

import httpx
import pytest

from adaptive_rag.agent.generator import MockGeneratorClient
from adaptive_rag.agent.policy import RulePolicyConfig
from adaptive_rag.api.app import create_app
from adaptive_rag.config import Settings
from adaptive_rag.db import apply_schema, create_pool
from adaptive_rag.ingestion.embedder import HashMockEmbedder

pytestmark = pytest.mark.db


def _db_url() -> str:
    return os.environ.get(
        "DATABASE_URL",
        "postgresql://postgres:postgres@localhost:5432/adaptive_rag",
    )


async def test_fastapi_health_ingest_query_and_fail_closed(tmp_path: Path) -> None:
    db_url = _db_url()
    await apply_schema(db_url)
    pool = create_pool(db_url, min_size=1, max_size=4)
    await pool.open(wait=True)

    try:
        async with pool.connection() as conn, conn.cursor() as cur:
            await cur.execute("TRUNCATE TABLE chunks, documents RESTART IDENTITY CASCADE")

        settings = Settings(
            database_url=db_url,
            embedder_id="mock-api",
            index_profile="struct_hdr",
        )
        embedder = HashMockEmbedder(embedder_id="mock-api", dim=1024)
        trace_file = tmp_path / "traces.jsonl"

        app_valid = create_app(
            settings=settings,
            pool=pool,
            embedder=embedder,
            generator=MockGeneratorClient(mode="valid"),
            rule_config=RulePolicyConfig(min_abstain_dense_sim=0.05),
            trace_log_path=trace_file,
        )

        transport = httpx.ASGITransport(app=app_valid)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # 1) Health check before ingest
            h1 = await client.get("/health")
            assert h1.status_code == 200
            assert h1.json()["status"] == "ok"
            assert h1.json()["documents_count"] == 0

            # 2) Ingest a contract idempotently
            contract_text = (
                "DELTA SERVICES AGREEMENT\n\n"
                "SECTION 1. TERMINATION\n"
                "Either party may terminate this Agreement upon 60 days prior written notice.\n"
            )
            ing1 = await client.post(
                "/v1/documents/ingest",
                json={
                    "file_path": "cuad/delta_services.txt",
                    "sub_dataset": "cuad",
                    "raw_content": contract_text,
                },
            )
            assert ing1.status_code == 200
            assert ing1.json()["documents_processed"] == 1
            assert ing1.json()["chunks_written"] >= 1

            # Repeat ingest skips unchanged document
            ing2 = await client.post(
                "/v1/documents/ingest",
                json={
                    "file_path": "cuad/delta_services.txt",
                    "sub_dataset": "cuad",
                    "raw_content": contract_text,
                },
            )
            assert ing2.status_code == 200
            assert ing2.json()["documents_skipped"] == 1

            # 3) Query returns verified ANSWER with verbatim citation + writes JSONL trace
            q1 = await client.post(
                "/v1/query",
                json={
                    "query": "What is the termination notice period in Delta Services Agreement?",
                    "policy": "B0",
                    "run_generation": True,
                },
            )
            assert q1.status_code == 200
            body = q1.json()
            assert body["decision"] == "ANSWER"
            assert body["citation_validity"] is True
            assert body["fail_closed_triggered"] is False
            assert body["packed_chars"] <= 4000
            assert len(body["citations"]) == 1
            assert trace_file.exists()

        # 4) Hallucinating generator MUST fail closed to ABSTAIN over HTTP!
        app_halluc = create_app(
            settings=settings,
            pool=pool,
            embedder=embedder,
            generator=MockGeneratorClient(mode="hallucinated"),
            rule_config=RulePolicyConfig(min_abstain_dense_sim=0.05),
            trace_log_path=None,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app_halluc), base_url="http://test"
        ) as client:
            q2 = await client.post(
                "/v1/query",
                json={
                    "query": "What is the termination notice period in Delta Services Agreement?",
                    "policy": "B0",
                    "run_generation": True,
                },
            )
            assert q2.status_code == 200
            body2 = q2.json()
            assert body2["decision"] == "ABSTAIN"
            assert body2["citation_validity"] is False
            assert body2["fail_closed_triggered"] is True
            assert body2["citations"] == []
    finally:
        await pool.close()
