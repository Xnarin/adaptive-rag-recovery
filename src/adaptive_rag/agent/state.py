"""Runtime-only observable state and action contracts for the recovery agent.

HARD INVARIANT 2 (Zero Label Leakage):
This module defines the ONLY input surface visible to Track B policies (`B0~B3b`).
All models forbid extra fields (`extra="forbid"`) and are immutable (`frozen=True`)
so evaluation labels can never slip into runtime decision-making.
"""

from __future__ import annotations

from enum import StrEnum

from pydantic import BaseModel, ConfigDict, Field


class ActionType(StrEnum):
    """5-action recovery space (2 terminal + 3 recovery tools, MAX_RETRIES = 1)."""

    ANSWER = "ANSWER"
    FILTER_DOCUMENT = "FILTER_DOCUMENT"
    EXPAND_NEIGHBORS = "EXPAND_NEIGHBORS"
    REWRITE_QUERY = "REWRITE_QUERY"
    ABSTAIN = "ABSTAIN"


class CatalogMatch(BaseModel):
    """Public document catalog title match computed at runtime via `pg_trgm`."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: int
    doc_title: str
    sub_dataset: str
    trgm_similarity: float = Field(ge=0.0, le=1.0)


class ObservedChunk(BaseModel):
    """Single retrieved chunk visible to the agent at runtime."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    chunk_id: int
    document_id: int
    doc_title: str
    chunk_index: int = Field(ge=0)
    section_path: str = ""
    start_char: int = Field(ge=0)
    end_char: int = Field(gt=0)
    raw_text: str
    dense_sim: float | None = None
    fts_score: float | None = None
    rrf_score: float = 0.0


class ScoreSummary(BaseModel):
    """Distribution summary of Pass-1 retrieval scores."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    top1_dense_sim: float = 0.0
    top1_fts_score: float = 0.0
    top1_rrf: float = 0.0
    top5_rrf: float = 0.0
    rrf_margin_top1_top5: float = 0.0
    top_doc_share: float = Field(default=0.0, ge=0.0, le=1.0)
    unique_docs_in_top_k: int = Field(default=0, ge=0)


class TextCues(BaseModel):
    """Lightweight deterministic text cues extracted from Pass-1 chunk content."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    has_cross_reference_cue: bool = False
    has_sentence_truncation_cue: bool = False
    top1_matches_catalog_doc: bool = False


class ObservableState(BaseModel):
    """Complete runtime-observable state passed to Trigger/Action policies.

    Strictly forbids any ground-truth or evaluation-only fields.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    query: str = Field(min_length=1)
    retry_count: int = Field(default=0, ge=0, le=1)
    catalog_doc_matches: tuple[CatalogMatch, ...] = ()
    retrieved_chunks: tuple[ObservedChunk, ...] = ()
    score_summary: ScoreSummary = Field(default_factory=ScoreSummary)
    text_cues: TextCues = Field(default_factory=TextCues)


class RecoveryDecision(BaseModel):
    """Output of a Trigger/Action policy."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    action: ActionType
    reason: str
    target_document_ids: tuple[int, ...] = ()
    rewritten_query: str | None = None
    policy_name: str = ""


class StageTrace(BaseModel):
    """Structured per-stage latency and action trace for observability logs."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    stage: str
    latency_ms: float = Field(ge=0.0)
    detail: str = ""
