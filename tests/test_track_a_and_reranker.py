"""Tests for reranker cache, official mini slicing, and Track A runner arm construction."""

from __future__ import annotations

from pathlib import Path

import pytest

from adaptive_rag.retrieval.reranker import HashMockReranker, ParquetCacheReranker
from eval.download_mini import select_official_mini_tests
from eval.run_track_a import default_track_a_arms


def test_parquet_cache_reranker_roundtrip_and_miss_guard(tmp_path: Path) -> None:
    cache_path = tmp_path / "rerank.parquet"
    mock = HashMockReranker(reranker_id="qwen3-reranker-0.6b")

    writer = ParquetCacheReranker(
        cache_path,
        reranker_id="qwen3-reranker-0.6b",
        fallback=mock,
        persist_misses=True,
    )
    query = "termination notice days"
    docs = [
        "Either party may terminate upon 30 days written notice.",
        "Governing law is the State of Delaware.",
    ]
    scores_1 = writer.score(query, docs)
    assert scores_1[0] > scores_1[1]
    assert cache_path.exists()

    reader = ParquetCacheReranker(cache_path, reranker_id="qwen3-reranker-0.6b", fallback=None)
    scores_2 = reader.score(query, docs)
    assert scores_2 == pytest.approx(scores_1)

    with pytest.raises(KeyError):
        reader.score("unseen query", docs)


def test_select_official_mini_tests_is_deterministic_and_caps_count() -> None:
    fake_tests = [
        {"query": f"q{i}", "snippets": [{"file_path": f"cuad/doc_{i % 10}.txt", "span": [0, 5]}]}
        for i in range(50)
    ]
    s1 = select_official_mini_tests(fake_tests, max_tests=15)
    s2 = select_official_mini_tests(fake_tests, max_tests=15)
    assert len(s1) == 15
    assert s1 == s2


def test_default_track_a_arms_scopes_embedder_ablation_without_matrix_explosion() -> None:
    arms = default_track_a_arms(
        "qwen3-0.6b",
        include_rerank=True,
        compare_embedders=["qwen3-0.6b", "bge-m3", "gemini-001"],
    )
    arm_ids = [a.arm_id for a in arms]
    assert arm_ids[:6] == [
        "A0_naive500_dense",
        "A1_naive500_hdr_dense",
        "A2_struct_hdr_dense",
        "A3_struct_hdr_hybrid",
        "A4a_naive500_rerank_raw",
        "A4b_struct_hdr_rerank_enriched",
    ]
    # Extra embedders only add 2 scoped struct_hdr arms each (Dense + Hybrid), not 6 each.
    assert len(arms) == 6 + 2 * 2
    assert all(a.profile.value == "struct_hdr" for a in arms[6:])
