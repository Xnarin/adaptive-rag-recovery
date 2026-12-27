"""Tests enforcing Hard Invariant 4: equal 4,000-char final context budget across all actions."""

from __future__ import annotations

from adaptive_rag.retrieval.assembler import PackableChunk, pack_chunks_to_budget


def _make_chunk(idx: int, length: int, score: float, start: int = 0) -> PackableChunk:
    text = f"chunk-{idx}-" + ("x" * (length - len(f"chunk-{idx}-")))
    return PackableChunk(
        chunk_id=idx,
        document_id=1,
        file_path="maud/merger.txt",
        doc_title="Merger Agreement",
        chunk_index=idx,
        section_path="Section 2.1",
        start_char=start,
        end_char=start + len(text),
        raw_text=text,
        score=score,
    )


def test_expand_neighbors_6000_pool_is_repacked_strictly_to_4000_chars() -> None:
    # Simulate EXPAND_NEIGHBORS gathering 6 chunks x 1,000 chars = 6,000 candidate chars.
    candidates = [_make_chunk(i, 1000, score=1.0 - i * 0.05, start=i * 1000) for i in range(6)]
    assert sum(len(c.raw_text) for c in candidates) == 6000

    packed = pack_chunks_to_budget(candidates, char_budget=4000)
    assert packed.total_chars == 4000
    assert packed.total_chars <= packed.char_budget
    assert sum(len(c.raw_text) for c in packed.chunks) == 4000
    assert [c.chunk_index for c in packed.chunks] == [0, 1, 2, 3]


def test_boundary_trim_preserves_exact_span_length() -> None:
    candidates = [
        _make_chunk(0, 1500, score=0.9, start=0),
        _make_chunk(1, 1500, score=0.8, start=1500),
        _make_chunk(2, 1500, score=0.7, start=3000),
    ]
    packed = pack_chunks_to_budget(candidates, char_budget=4000)
    assert packed.total_chars == 4000
    assert len(packed.chunks) == 3
    trimmed = packed.chunks[-1]
    assert len(trimmed.raw_text) == 1000
    assert trimmed.end_char - trimmed.start_char == 1000
    assert trimmed.start_char == 3000
    assert trimmed.end_char == 4000
