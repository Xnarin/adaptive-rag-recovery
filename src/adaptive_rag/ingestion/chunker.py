"""Offset-invariant document chunkers (`naive_500`, `naive_500_hdr`, `struct_hdr`).

HARD INVARIANT 1:
Every generated `ChunkRecord` MUST satisfy:
    doc.raw_content[chunk.start_char : chunk.end_char] == chunk.raw_text
Contextual document/section headers are placed EXCLUSIVELY in `indexed_text`.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from adaptive_rag.ingestion.loader import DocumentRecord


class IndexProfile(StrEnum):
    """Supported Track A chunking profiles."""

    NAIVE_500 = "naive_500"
    NAIVE_500_HDR = "naive_500_hdr"
    STRUCT_HDR = "struct_hdr"


@dataclass(frozen=True)
class ChunkRecord:
    """Single document chunk with exact character offsets into `DocumentRecord.raw_content`."""

    file_path: str
    index_profile: IndexProfile
    chunk_index: int
    section_path: str
    start_char: int
    end_char: int
    raw_text: str
    indexed_text: str


# Matches common legal contract section/article headings without mutating raw offsets.
_HEADING_RE = re.compile(
    r"^(?:"
    r"(?:ARTICLE|SECTION|CLAUSE|PART|SCHEDULE|EXHIBIT|APPENDIX)\s+[A-Z0-9IVX]+(?:\.[0-9A-Za-z]+)*[^\n]{0,100}"
    r"|(?:[0-9]{1,2}\.(?:[0-9]{1,2}\.?)*)\s+[A-Z][^\n]{1,100}"
    r"|(?:[A-Z][A-Z0-9\s,&/\-]{4,80})"
    r")$"
)

_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n")
_SENTENCE_END_RE = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9(\"])")


def _format_indexed_text(doc_title: str, section_path: str, raw_text: str) -> str:
    header = f"[Document: {doc_title}"
    if section_path:
        header += f" | Section: {section_path}"
    header += "]\n"
    return header + raw_text


def _verify_offset(raw_content: str, start: int, end: int, raw_text: str) -> None:
    if start < 0 or end <= start or end > len(raw_content):
        raise ValueError(f"Invalid chunk offsets [{start}, {end}) for length {len(raw_content)}")
    if raw_content[start:end] != raw_text:
        raise AssertionError(f"Offset invariance violated at [{start}, {end})")


def _iter_line_spans(raw_content: str) -> list[tuple[int, int, str]]:
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for line in raw_content.splitlines(keepends=True):
        end = pos + len(line)
        spans.append((pos, end, line))
        pos = end
    return spans


def _detect_headings(raw_content: str) -> list[tuple[int, str]]:
    """Return `(char_offset, heading_text)` pairs sorted by position."""
    headings: list[tuple[int, str]] = []
    for start, _end, line in _iter_line_spans(raw_content):
        stripped = line.strip()
        if not stripped or len(stripped) > 120:
            continue
        if _HEADING_RE.match(stripped) and not stripped.endswith(","):
            headings.append((start, re.sub(r"\s+", " ", stripped)))
    return headings


def _section_at(headings: list[tuple[int, str]], offset: int) -> str:
    current = ""
    for pos, title in headings:
        if pos <= offset:
            current = title
        else:
            break
    return current


def _split_oversized_span(
    raw_content: str, start: int, end: int, max_chars: int
) -> list[tuple[int, int]]:
    """Split a span exceeding `max_chars` along sentence or whitespace boundaries, preserving exact offsets."""
    if end - start <= max_chars:
        return [(start, end)]

    pieces: list[tuple[int, int]] = []
    cursor = start
    while cursor < end:
        limit = min(cursor + max_chars, end)
        if limit == end:
            pieces.append((cursor, end))
            break

        window = raw_content[cursor:limit]
        # Prefer the last sentence boundary past 40% of max_chars.
        min_cut = int(max_chars * 0.4)
        cut_rel: int | None = None
        for match in _SENTENCE_END_RE.finditer(window):
            if match.start() >= min_cut:
                cut_rel = match.end()

        if cut_rel is None:
            ws = window.rfind(" ")
            nl = window.rfind("\n")
            best_ws = max(ws, nl)
            cut_rel = best_ws + 1 if best_ws >= min_cut else len(window)

        next_cursor = cursor + cut_rel
        if next_cursor <= cursor:
            next_cursor = limit
        pieces.append((cursor, next_cursor))
        cursor = next_cursor
    return pieces


def chunk_naive_fixed(
    doc: DocumentRecord,
    *,
    chunk_size: int = 500,
    include_header: bool = False,
) -> list[ChunkRecord]:
    """Fixed-size non-overlapping chunking matching LegalBench-RAG Table 4 (`Naive`, overlap 0)."""
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    profile = IndexProfile.NAIVE_500_HDR if include_header else IndexProfile.NAIVE_500
    raw = doc.raw_content
    headings = _detect_headings(raw) if include_header else []

    chunks: list[ChunkRecord] = []
    idx = 0
    for start in range(0, len(raw), chunk_size):
        end = min(start + chunk_size, len(raw))
        raw_text = raw[start:end]
        if not raw_text:
            continue
        _verify_offset(raw, start, end, raw_text)
        section = _section_at(headings, start) if include_header else ""
        indexed = (
            _format_indexed_text(doc.doc_title, section, raw_text) if include_header else raw_text
        )
        chunks.append(
            ChunkRecord(
                file_path=doc.file_path,
                index_profile=profile,
                chunk_index=idx,
                section_path=section,
                start_char=start,
                end_char=end,
                raw_text=raw_text,
                indexed_text=indexed,
            )
        )
        idx += 1
    return chunks


def chunk_structure_aware(
    doc: DocumentRecord,
    *,
    target_chars: int = 800,
    max_chars: int = 1200,
) -> list[ChunkRecord]:
    """Clause- and section-boundary-aware chunking with contextual headers in `indexed_text`.

    Packs contiguous paragraphs within the same section up to `target_chars` (hard cap `max_chars`)
    while preserving exact contiguous `[start_char, end_char)` offsets into `doc.raw_content`.
    """
    if target_chars <= 0 or max_chars < target_chars:
        raise ValueError("Require 0 < target_chars <= max_chars")

    raw = doc.raw_content
    if not raw:
        return []

    headings = _detect_headings(raw)
    heading_positions = {pos for pos, _ in headings}

    # Build exact paragraph spans covering the entire document without losing characters.
    para_spans: list[tuple[int, int]] = []
    cursor = 0
    for match in _PARAGRAPH_SPLIT_RE.finditer(raw):
        if match.start() > cursor:
            para_spans.append((cursor, match.start()))
        cursor = match.end()
    if cursor < len(raw):
        para_spans.append((cursor, len(raw)))

    # Refine any paragraph that contains an embedded heading line so headings start new blocks.
    atomic_spans: list[tuple[int, int]] = []
    for p_start, p_end in para_spans:
        internal_breaks = sorted(pos for pos in heading_positions if p_start < pos < p_end)
        if not internal_breaks:
            atomic_spans.extend(_split_oversized_span(raw, p_start, p_end, max_chars))
            continue
        sub_cursor = p_start
        for brk in internal_breaks:
            atomic_spans.extend(_split_oversized_span(raw, sub_cursor, brk, max_chars))
            sub_cursor = brk
        atomic_spans.extend(_split_oversized_span(raw, sub_cursor, p_end, max_chars))

    # Merge contiguous spans within the same section up to target_chars / max_chars.
    merged_spans: list[tuple[int, int, str]] = []
    cur_start: int | None = None
    cur_end: int = 0
    cur_section: str = ""

    for s, e in atomic_spans:
        if not raw[s:e].strip():
            continue
        sec = _section_at(headings, s)
        starts_new_heading = s in heading_positions
        if cur_start is None:
            cur_start, cur_end, cur_section = s, e, sec
            continue

        combined_len = e - cur_start
        same_section = sec == cur_section
        can_merge = (
            not starts_new_heading
            and same_section
            and (
                combined_len <= target_chars
                or ((cur_end - cur_start) < int(target_chars * 0.4) and combined_len <= max_chars)
            )
        )
        if can_merge:
            cur_end = e
        else:
            merged_spans.append((cur_start, cur_end, cur_section))
            cur_start, cur_end, cur_section = s, e, sec

    if cur_start is not None:
        merged_spans.append((cur_start, cur_end, cur_section))

    chunks: list[ChunkRecord] = []
    for idx, (s, e, sec) in enumerate(merged_spans):
        raw_text = raw[s:e]
        _verify_offset(raw, s, e, raw_text)
        indexed = _format_indexed_text(doc.doc_title, sec, raw_text)
        chunks.append(
            ChunkRecord(
                file_path=doc.file_path,
                index_profile=IndexProfile.STRUCT_HDR,
                chunk_index=idx,
                section_path=sec,
                start_char=s,
                end_char=e,
                raw_text=raw_text,
                indexed_text=indexed,
            )
        )
    return chunks


def chunk_document(doc: DocumentRecord, profile: IndexProfile) -> list[ChunkRecord]:
    """Dispatch chunking according to `IndexProfile`."""
    if profile == IndexProfile.NAIVE_500:
        return chunk_naive_fixed(doc, chunk_size=500, include_header=False)
    if profile == IndexProfile.NAIVE_500_HDR:
        return chunk_naive_fixed(doc, chunk_size=500, include_header=True)
    if profile == IndexProfile.STRUCT_HDR:
        return chunk_structure_aware(doc, target_chars=800, max_chars=1200)
    raise ValueError(f"Unsupported index profile: {profile}")
