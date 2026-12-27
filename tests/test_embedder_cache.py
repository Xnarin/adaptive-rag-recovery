"""Tests for multi-embedder Parquet cache, L2 normalization, and fallback isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from adaptive_rag.ingestion.embedder import (
    EmbeddingInputType,
    FloatArray,
    HashMockEmbedder,
    ParquetCacheEmbedder,
    l2_normalize,
)


class _CountingFallback(HashMockEmbedder):
    def __init__(self, embedder_id: str) -> None:
        super().__init__(embedder_id=embedder_id, dim=1024)
        self.calls = 0

    def embed(
        self,
        texts: list[str],
        *,
        input_type: EmbeddingInputType = "document",
    ) -> FloatArray:
        self.calls += 1
        return super().embed(texts, input_type=input_type)


def test_l2_normalize_produces_unit_vectors() -> None:
    raw = np.array([[3.0, 4.0, 0.0], [1.0, 1.0, 1.0]], dtype=np.float32)
    normed = l2_normalize(raw)
    norms = np.linalg.norm(normed, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-6)


def test_parquet_cache_roundtrip_and_zero_fallback_on_hit(tmp_path: Path) -> None:
    cache_file = tmp_path / "qwen3-0.6b.parquet"
    fallback = _CountingFallback(embedder_id="qwen3-0.6b")

    writer = ParquetCacheEmbedder(
        cache_file,
        embedder_id="qwen3-0.6b",
        dim=1024,
        fallback=fallback,
        persist_misses=True,
    )
    texts = [
        "Thirty days prior written notice.",
        "Confidential information excludes public domain.",
    ]
    v1 = writer.embed(texts, input_type="document")
    assert fallback.calls == 1
    assert v1.shape == (2, 1024)
    assert cache_file.exists()

    # Reload with NO fallback: must serve both texts strictly from Parquet cache.
    reader = ParquetCacheEmbedder(cache_file, embedder_id="qwen3-0.6b", dim=1024, fallback=None)
    v2 = reader.embed(texts, input_type="document")
    assert np.allclose(v1, v2, atol=1e-6)

    # Query input_type is keyed separately from document input_type -> cache miss without fallback.
    with pytest.raises(KeyError):
        reader.embed([texts[0]], input_type="query")
