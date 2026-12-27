"""Retrieval engines (Dense / Sparse / Hybrid RRF / FilterDoc / ExpandNeighbors) and 4,000-char packer."""

from adaptive_rag.retrieval.assembler import (
    CharSpan,
    PackedContext,
    merge_intervals,
    pack_chunks_to_budget,
)
from adaptive_rag.retrieval.search import (
    SearchHit,
    SearchMode,
    expand_neighbor_chunks,
    match_catalog_documents,
    search_chunks,
)

__all__ = [
    "CharSpan",
    "PackedContext",
    "SearchHit",
    "SearchMode",
    "expand_neighbor_chunks",
    "match_catalog_documents",
    "merge_intervals",
    "pack_chunks_to_budget",
    "search_chunks",
]
