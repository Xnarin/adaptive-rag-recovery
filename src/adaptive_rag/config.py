"""Application configuration via typed environment settings."""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings loaded from environment variables or `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = Field(
        default="postgresql://postgres:postgres@localhost:5432/adaptive_rag",
    )
    db_pool_min_size: int = Field(default=2, ge=1)
    db_pool_max_size: int = Field(default=16, ge=1)

    embedder_id: str = Field(default="qwen3-0.6b")
    embedding_dim: int = Field(default=1024, ge=1)
    index_profile: str = Field(default="struct_hdr")

    # Budget invariants (Invariant 4: all arms pack final context to 4,000 chars)
    final_char_budget: int = Field(default=4000, ge=100)
    expand_candidate_budget: int = Field(default=6000, ge=100)
    rrf_k: int = Field(default=60, ge=1)
    hnsw_ef_search: int = Field(default=100, ge=1)

    # Paths
    data_dir: Path = Field(default=Path("data/legalbench_rag_mini"))
    cache_dir: Path = Field(default=Path("cache"))
    splits_dir: Path = Field(default=Path("splits"))
    results_dir: Path = Field(default=Path("results"))

    # Optional external APIs (never required for unit or DB CI)
    anthropic_api_key: str | None = Field(default=None)
    anthropic_model: str = Field(default="claude-haiku-5-5")
    gemini_api_key: str | None = Field(default=None)
    gemini_embedding_model: str = Field(default="gemini-embedding-001")
