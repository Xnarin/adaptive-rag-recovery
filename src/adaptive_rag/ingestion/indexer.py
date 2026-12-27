"""Idempotent SHA-256 document and chunk indexer for PostgreSQL + pgvector."""

from __future__ import annotations

from dataclasses import dataclass

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection

from adaptive_rag.db import DBPool, Row
from adaptive_rag.ingestion.chunker import IndexProfile, chunk_document
from adaptive_rag.ingestion.embedder import Embedder
from adaptive_rag.ingestion.loader import DocumentRecord


@dataclass(frozen=True)
class IndexStats:
    """Summary of an ingestion run."""

    documents_processed: int
    documents_skipped: int
    chunks_written: int


async def upsert_document(
    conn: AsyncConnection[Row],
    doc: DocumentRecord,
) -> tuple[int, bool]:
    """Insert or update a document by `file_path`. Returns `(document_id, content_changed)`."""
    async with conn.cursor() as cur:
        await cur.execute(
            "SELECT id, content_sha256 FROM documents WHERE file_path = %s",
            (doc.file_path,),
        )
        existing = await cur.fetchone()
        if existing is not None:
            doc_id = int(existing[0])
            if str(existing[1]) == doc.content_sha256:
                return doc_id, False
            await cur.execute(
                """
                UPDATE documents
                SET sub_dataset = %s,
                    doc_title = %s,
                    content_sha256 = %s,
                    char_length = %s,
                    raw_content = %s,
                    updated_at = NOW()
                WHERE id = %s
                """,
                (
                    doc.sub_dataset,
                    doc.doc_title,
                    doc.content_sha256,
                    doc.char_length,
                    doc.raw_content,
                    doc_id,
                ),
            )
            return doc_id, True

        await cur.execute(
            """
            INSERT INTO documents (file_path, sub_dataset, doc_title, content_sha256, char_length, raw_content)
            VALUES (%s, %s, %s, %s, %s, %s)
            RETURNING id
            """,
            (
                doc.file_path,
                doc.sub_dataset,
                doc.doc_title,
                doc.content_sha256,
                doc.char_length,
                doc.raw_content,
            ),
        )
        row = await cur.fetchone()
        assert row is not None
        return int(row[0]), True


async def index_documents(
    pool: DBPool,
    docs: list[DocumentRecord],
    *,
    profile: IndexProfile,
    embedder: Embedder,
    force_reindex: bool = False,
) -> IndexStats:
    """Idempotently index `docs` for a `(profile, embedder.embedder_id)` slice."""
    processed = 0
    skipped = 0
    chunks_written = 0

    async with pool.connection() as conn:
        await register_vector_async(conn)
        for doc in docs:
            async with conn.transaction():
                doc_id, changed = await upsert_document(conn, doc)
                async with conn.cursor() as cur:
                    await cur.execute(
                        """
                        SELECT COUNT(*) FROM chunks
                        WHERE document_id = %s AND index_profile = %s AND embedder_id = %s
                        """,
                        (doc_id, profile.value, embedder.embedder_id),
                    )
                    count_row = await cur.fetchone()
                    existing_count = int(count_row[0]) if count_row else 0

                    if not changed and not force_reindex and existing_count > 0:
                        skipped += 1
                        continue

                    await cur.execute(
                        """
                        DELETE FROM chunks
                        WHERE document_id = %s AND index_profile = %s AND embedder_id = %s
                        """,
                        (doc_id, profile.value, embedder.embedder_id),
                    )

                    chunks = chunk_document(doc, profile)
                    if not chunks:
                        processed += 1
                        continue

                    vectors = embedder.embed(
                        [c.indexed_text for c in chunks],
                        input_type="document",
                    )

                    rows = [
                        (
                            doc_id,
                            profile.value,
                            embedder.embedder_id,
                            chunk.chunk_index,
                            chunk.section_path,
                            chunk.start_char,
                            chunk.end_char,
                            chunk.raw_text,
                            chunk.indexed_text,
                            vec.tolist(),
                        )
                        for chunk, vec in zip(chunks, vectors, strict=True)
                    ]
                    await cur.executemany(
                        """
                        INSERT INTO chunks (
                            document_id, index_profile, embedder_id, chunk_index,
                            section_path, start_char, end_char, raw_text, indexed_text, embedding
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        """,
                        rows,
                    )
                    processed += 1
                    chunks_written += len(rows)

    return IndexStats(
        documents_processed=processed,
        documents_skipped=skipped,
        chunks_written=chunks_written,
    )
