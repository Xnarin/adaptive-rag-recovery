"""Document loading, offset-invariant chunking, cache-first embedding, and indexing."""

from adaptive_rag.ingestion.chunker import ChunkRecord, IndexProfile, chunk_document
from adaptive_rag.ingestion.embedder import (
    Embedder,
    GeminiAPIEmbedder,
    HashMockEmbedder,
    ParquetCacheEmbedder,
    SentenceTransformerEmbedder,
    l2_normalize,
    text_sha256,
)
from adaptive_rag.ingestion.loader import DocumentRecord, normalize_doc_title

__all__ = [
    "ChunkRecord",
    "DocumentRecord",
    "Embedder",
    "GeminiAPIEmbedder",
    "HashMockEmbedder",
    "IndexProfile",
    "ParquetCacheEmbedder",
    "SentenceTransformerEmbedder",
    "chunk_document",
    "l2_normalize",
    "normalize_doc_title",
    "text_sha256",
]
