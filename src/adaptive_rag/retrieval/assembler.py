"""Interval-union merging and equal-character-budget context packing.

HARD INVARIANT 4:
All experimental arms (`B0~B4`) and all recovery actions (including `EXPAND_NEIGHBORS`,
which may gather up to `6,000` chars of candidate neighbors) MUST pass through
`pack_chunks_to_budget(..., char_budget=4000)` before `Recall@4000` scoring and LLM generation.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CharSpan:
    """Half-open character span `[start_char, end_char)` within a specific corpus document."""

    file_path: str
    start_char: int
    end_char: int

    def __post_init__(self) -> None:
        if self.start_char < 0 or self.end_char <= self.start_char:
            raise ValueError(f"Invalid CharSpan [{self.start_char}, {self.end_char})")

    @property
    def length(self) -> int:
        return self.end_char - self.start_char


@dataclass(frozen=True)
class PackableChunk:
    """Minimal chunk view needed for equal-budget context packing."""

    chunk_id: int
    document_id: int
    file_path: str
    doc_title: str
    chunk_index: int
    section_path: str
    start_char: int
    end_char: int
    raw_text: str
    score: float


@dataclass(frozen=True)
class PackedContext:
    """Budget-capped context ready for both `Recall@B` evaluation and LLM generation."""

    chunks: tuple[PackableChunk, ...]
    spans: tuple[CharSpan, ...]
    total_chars: int
    char_budget: int


def merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]:
    """Merge overlapping or adjacent `[start, end)` intervals into disjoint sorted intervals."""
    valid = [(s, e) for s, e in intervals if e > s]
    if not valid:
        return []
    valid.sort(key=lambda pair: (pair[0], pair[1]))
    merged: list[tuple[int, int]] = [valid[0]]
    for start, end in valid[1:]:
        prev_start, prev_end = merged[-1]
        if start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, end))
        else:
            merged.append((start, end))
    return merged


def pack_chunks_to_budget(
    candidates: list[PackableChunk],
    *,
    char_budget: int = 4000,
    deduplicate_by_span: bool = True,
) -> PackedContext:
    """Greedily pack ranked candidate chunks without exceeding `char_budget` raw characters.

    If adding the next chunk would exceed `char_budget`, trims the tail of that chunk
    while updating its `end_char` identically so exact character offsets remain invariant.
    """
    if char_budget <= 0:
        raise ValueError("char_budget must be positive")

    ranked = sorted(candidates, key=lambda c: (-c.score, c.document_id, c.chunk_index))
    seen_spans: set[tuple[str, int, int]] = set()
    selected: list[PackableChunk] = []
    spans: list[CharSpan] = []
    used = 0

    for chunk in ranked:
        if used >= char_budget:
            break
        key = (chunk.file_path, chunk.start_char, chunk.end_char)
        if deduplicate_by_span and key in seen_spans:
            continue
        seen_spans.add(key)

        remaining = char_budget - used
        if len(chunk.raw_text) <= remaining:
            selected.append(chunk)
            spans.append(CharSpan(chunk.file_path, chunk.start_char, chunk.end_char))
            used += len(chunk.raw_text)
        else:
            trimmed_text = chunk.raw_text[:remaining]
            trimmed_end = chunk.start_char + len(trimmed_text)
            trimmed = PackableChunk(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                file_path=chunk.file_path,
                doc_title=chunk.doc_title,
                chunk_index=chunk.chunk_index,
                section_path=chunk.section_path,
                start_char=chunk.start_char,
                end_char=trimmed_end,
                raw_text=trimmed_text,
                score=chunk.score,
            )
            selected.append(trimmed)
            spans.append(CharSpan(trimmed.file_path, trimmed.start_char, trimmed.end_char))
            used += len(trimmed_text)
            break

    return PackedContext(
        chunks=tuple(selected),
        spans=tuple(spans),
        total_chars=used,
        char_budget=char_budget,
    )
