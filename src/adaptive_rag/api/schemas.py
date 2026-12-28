"""Pydantic v2 request and response contracts for FastAPI endpoints."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from adaptive_rag.agent.state import ActionType, StageTrace
from adaptive_rag.ingestion.loader import SubDataset


class HealthResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok", "degraded"]
    db_connected: bool
    documents_count: int
    chunks_count: int
    embedder_id: str
    index_profile: str
    concurrency_mode: Literal["inline", "bounded_executor"]


class IngestDocumentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str = Field(min_length=1)
    sub_dataset: SubDataset
    raw_content: str = Field(min_length=1)
    doc_title: str | None = None
    force_reindex: bool = False


class IngestDocumentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_path: str
    documents_processed: int
    documents_skipped: int
    chunks_written: int


class CitationDTO(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: int
    quote: str


class RetrievedChunkDTO(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: int
    document_id: int
    file_path: str
    doc_title: str
    chunk_index: int
    section_path: str
    start_char: int
    end_char: int
    score: float


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    policy: Literal["B0", "B1", "B2", "B3a", "B3b"] = "B2"
    run_generation: bool = True
    exact_scan: bool = False
    ef_search: int = Field(default=100, ge=1, le=2000)


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str
    policy_name: str
    decision: ActionType
    answer: str
    citations: list[CitationDTO]
    reason: str
    retried: bool
    recovery_action: ActionType | None
    citation_validity: bool | None
    fail_closed_triggered: bool
    packed_chars: int
    char_budget: int
    retrieved_chunks: list[RetrievedChunkDTO]
    traces: list[StageTrace]
    total_latency_ms: float
    cost_usd: float
