-- Schema for adaptive-rag-recovery (PostgreSQL 17 + pgvector 0.8+)
-- Enforces Invariant 1 (exact raw_text offsets) and unified 1024d multi-embedder storage.

CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

CREATE TABLE IF NOT EXISTS documents (
    id              BIGSERIAL PRIMARY KEY,
    file_path       TEXT NOT NULL UNIQUE,
    sub_dataset     TEXT NOT NULL CHECK (sub_dataset IN ('privacy_qa', 'contractnli', 'cuad', 'maud')),
    doc_title       TEXT NOT NULL,
    content_sha256  TEXT NOT NULL,
    char_length     INTEGER NOT NULL CHECK (char_length > 0),
    raw_content     TEXT NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_documents_sub_dataset ON documents (sub_dataset);
CREATE INDEX IF NOT EXISTS idx_documents_title_trgm ON documents USING gin (doc_title gin_trgm_ops);

CREATE TABLE IF NOT EXISTS chunks (
    id              BIGSERIAL PRIMARY KEY,
    document_id     BIGINT NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    index_profile   TEXT NOT NULL,                 -- 'naive_500' | 'naive_500_hdr' | 'struct_hdr'
    embedder_id     TEXT NOT NULL,                 -- 'qwen3-0.6b' | 'bge-m3' | 'gemini-001' | 'mock-hash'
    chunk_index     INTEGER NOT NULL CHECK (chunk_index >= 0),
    section_path    TEXT NOT NULL DEFAULT '',
    start_char      INTEGER NOT NULL,
    end_char        INTEGER NOT NULL,
    raw_text        TEXT NOT NULL,                 -- Invariant: documents.raw_content[start_char:end_char]
    indexed_text    TEXT NOT NULL,                 -- Search/embedding text ([Document | Section] + raw_text)
    embedding       vector(1024) NOT NULL,         -- Unified 1024d L2-normalized embedding
    tsv             tsvector GENERATED ALWAYS AS (to_tsvector('english', indexed_text)) STORED,
    CONSTRAINT chk_span_valid CHECK (start_char >= 0 AND end_char > start_char),
    CONSTRAINT chk_raw_len CHECK (char_length(raw_text) = end_char - start_char),
    CONSTRAINT uq_chunk_profile_emb_seq UNIQUE (document_id, index_profile, embedder_id, chunk_index)
);

CREATE INDEX IF NOT EXISTS idx_chunks_profile_emb_doc
    ON chunks (index_profile, embedder_id, document_id, chunk_index);
CREATE INDEX IF NOT EXISTS idx_chunks_tsv_gin
    ON chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS idx_chunks_embedding_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64);
-- Partial HNSW index for the Track A-E winning serving slice (eliminates multi-profile post-filter scan waste).
CREATE INDEX IF NOT EXISTS idx_chunks_struct_bge_m3_hnsw
    ON chunks USING hnsw (embedding vector_cosine_ops) WITH (m = 16, ef_construction = 64)
    WHERE index_profile = 'struct_hdr' AND embedder_id = 'bge-m3';
