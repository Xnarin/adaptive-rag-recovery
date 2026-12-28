"""PostgreSQL + pgvector Dense, Sparse (`tsvector`), Hybrid RRF, FilterDoc & ExpandNeighbors search."""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import numpy.typing as npt

from adaptive_rag.agent.state import CatalogMatch
from adaptive_rag.db import DBPool, IterativeScanMode, search_transaction
from adaptive_rag.ingestion.chunker import IndexProfile
from adaptive_rag.retrieval.assembler import PackableChunk


class SearchMode(StrEnum):
    """Supported retrieval modes for Track A & Track B."""

    DENSE = "dense"
    SPARSE = "sparse"
    HYBRID_RRF = "hybrid_rrf"


@dataclass(frozen=True)
class SearchHit:
    """Single chunk returned from PostgreSQL search."""

    chunk_id: int
    document_id: int
    file_path: str
    sub_dataset: str
    doc_title: str
    chunk_index: int
    section_path: str
    start_char: int
    end_char: int
    raw_text: str
    dense_sim: float | None
    fts_score: float | None
    rrf_score: float

    def to_packable(self) -> PackableChunk:
        score = self.rrf_score
        if score == 0.0 and self.dense_sim is not None:
            score = self.dense_sim
        elif score == 0.0 and self.fts_score is not None:
            score = self.fts_score
        return PackableChunk(
            chunk_id=self.chunk_id,
            document_id=self.document_id,
            file_path=self.file_path,
            doc_title=self.doc_title,
            chunk_index=self.chunk_index,
            section_path=self.section_path,
            start_char=self.start_char,
            end_char=self.end_char,
            raw_text=self.raw_text,
            score=score,
        )


async def match_catalog_documents(
    pool: DBPool,
    query: str,
    *,
    top_k: int = 3,
    min_similarity: float = 0.05,
) -> list[CatalogMatch]:
    """Match runtime query against public `documents.doc_title` catalog using `pg_trgm`."""
    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                id,
                doc_title,
                sub_dataset,
                GREATEST(similarity(doc_title, %s), word_similarity(doc_title, %s)) AS trgm_sim
            FROM documents
            WHERE GREATEST(similarity(doc_title, %s), word_similarity(doc_title, %s)) >= %s
            ORDER BY trgm_sim DESC, id ASC
            LIMIT %s
            """,
            (query, query, query, query, min_similarity, top_k),
        )
        rows = await cur.fetchall()
    return [
        CatalogMatch(
            document_id=int(r[0]),
            doc_title=str(r[1]),
            sub_dataset=str(r[2]),
            trgm_similarity=min(1.0, max(0.0, float(r[3]))),
        )
        for r in rows
    ]


async def search_chunks(
    pool: DBPool,
    *,
    query_text: str,
    query_embedding: list[float] | npt.NDArray[np.float32],
    profile: IndexProfile,
    embedder_id: str,
    mode: SearchMode = SearchMode.HYBRID_RRF,
    top_k: int = 20,
    candidate_k: int = 50,
    rrf_k: int = 60,
    dense_weight: float = 1.0,
    sparse_weight: float = 1.0,
    document_ids: list[int] | None = None,
    exact_scan: bool = False,
    ef_search: int = 100,
    iterative_scan: IterativeScanMode = "strict_order",
) -> list[SearchHit]:
    """Execute Dense, Sparse, or Hybrid RRF search with optional `FILTER_DOCUMENT` and scan toggles."""
    vec_list = (
        query_embedding.tolist() if isinstance(query_embedding, np.ndarray) else query_embedding
    )
    doc_filter = document_ids if document_ids else None

    async with (
        search_transaction(
            pool,
            exact_scan=exact_scan,
            ef_search=ef_search,
            iterative_scan=iterative_scan,
        ) as conn,
        conn.cursor() as cur,
    ):
        if mode == SearchMode.DENSE:
            await cur.execute(
                """
                SELECT
                    c.id, c.document_id, d.file_path, d.sub_dataset, d.doc_title,
                    c.chunk_index, c.section_path, c.start_char, c.end_char, c.raw_text,
                    (1.0 - (c.embedding <=> %s::vector))::float8 AS dense_sim,
                    NULL::float8 AS fts_score,
                    (1.0 - (c.embedding <=> %s::vector))::float8 AS rrf_score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                WHERE c.index_profile = %s
                  AND c.embedder_id = %s
                  AND (%s::bigint[] IS NULL OR c.document_id = ANY(%s::bigint[]))
                ORDER BY c.embedding <=> %s::vector ASC, c.id ASC
                LIMIT %s
                """,
                (
                    vec_list,
                    vec_list,
                    profile.value,
                    embedder_id,
                    doc_filter,
                    doc_filter,
                    vec_list,
                    top_k,
                ),
            )
        elif mode == SearchMode.SPARSE:
            await cur.execute(
                """
                WITH q AS (
                    SELECT NULLIF(
                        replace(plainto_tsquery('english', %s)::text, ' & ', ' | '),
                        ''
                    )::tsquery AS tsq
                )
                SELECT
                    c.id, c.document_id, d.file_path, d.sub_dataset, d.doc_title,
                    c.chunk_index, c.section_path, c.start_char, c.end_char, c.raw_text,
                    NULL::float8 AS dense_sim,
                    ts_rank(c.tsv, q.tsq, 1)::float8 AS fts_score,
                    ts_rank(c.tsv, q.tsq, 1)::float8 AS rrf_score
                FROM chunks c
                JOIN documents d ON d.id = c.document_id
                CROSS JOIN q
                WHERE c.index_profile = %s
                  AND c.embedder_id = %s
                  AND (%s::bigint[] IS NULL OR c.document_id = ANY(%s::bigint[]))
                  AND q.tsq IS NOT NULL
                  AND c.tsv @@ q.tsq
                ORDER BY fts_score DESC, c.id ASC
                LIMIT %s
                """,
                (
                    query_text,
                    profile.value,
                    embedder_id,
                    doc_filter,
                    doc_filter,
                    top_k,
                ),
            )
        else:
            await cur.execute(
                """
                WITH q AS (
                    SELECT NULLIF(
                        replace(plainto_tsquery('english', %s)::text, ' & ', ' | '),
                        ''
                    )::tsquery AS tsq
                ),
                dense_hits AS (
                    SELECT
                        c.id,
                        (1.0 - (c.embedding <=> %s::vector))::float8 AS dense_sim,
                        ROW_NUMBER() OVER (ORDER BY c.embedding <=> %s::vector ASC, c.id ASC) AS dense_rank
                    FROM chunks c
                    WHERE c.index_profile = %s
                      AND c.embedder_id = %s
                      AND (%s::bigint[] IS NULL OR c.document_id = ANY(%s::bigint[]))
                    ORDER BY c.embedding <=> %s::vector ASC, c.id ASC
                    LIMIT %s
                ),
                sparse_hits AS (
                    SELECT
                        c.id,
                        ts_rank(c.tsv, q.tsq, 1)::float8 AS fts_score,
                        ROW_NUMBER() OVER (
                            ORDER BY ts_rank(c.tsv, q.tsq, 1) DESC, c.id ASC
                        ) AS sparse_rank
                    FROM chunks c
                    CROSS JOIN q
                    WHERE c.index_profile = %s
                      AND c.embedder_id = %s
                      AND (%s::bigint[] IS NULL OR c.document_id = ANY(%s::bigint[]))
                      AND q.tsq IS NOT NULL
                      AND c.tsv @@ q.tsq
                    ORDER BY fts_score DESC, c.id ASC
                    LIMIT %s
                ),
                fused AS (
                    SELECT
                        COALESCE(dh.id, sh.id) AS id,
                        dh.dense_sim,
                        sh.fts_score,
                        (
                            COALESCE(%s::float8 / (%s::float8 + dh.dense_rank), 0.0)
                            + COALESCE(%s::float8 / (%s::float8 + sh.sparse_rank), 0.0)
                        )::float8 AS rrf_score
                    FROM dense_hits dh
                    FULL OUTER JOIN sparse_hits sh ON dh.id = sh.id
                )
                SELECT
                    c.id, c.document_id, d.file_path, d.sub_dataset, d.doc_title,
                    c.chunk_index, c.section_path, c.start_char, c.end_char, c.raw_text,
                    f.dense_sim, f.fts_score, f.rrf_score
                FROM fused f
                JOIN chunks c ON c.id = f.id
                JOIN documents d ON d.id = c.document_id
                ORDER BY f.rrf_score DESC, c.id ASC
                LIMIT %s
                """,
                (
                    query_text,
                    vec_list,
                    vec_list,
                    profile.value,
                    embedder_id,
                    doc_filter,
                    doc_filter,
                    vec_list,
                    candidate_k,
                    profile.value,
                    embedder_id,
                    doc_filter,
                    doc_filter,
                    candidate_k,
                    dense_weight,
                    float(rrf_k),
                    sparse_weight,
                    float(rrf_k),
                    top_k,
                ),
            )
        rows = await cur.fetchall()

    return [
        SearchHit(
            chunk_id=int(r[0]),
            document_id=int(r[1]),
            file_path=str(r[2]),
            sub_dataset=str(r[3]),
            doc_title=str(r[4]),
            chunk_index=int(r[5]),
            section_path=str(r[6]),
            start_char=int(r[7]),
            end_char=int(r[8]),
            raw_text=str(r[9]),
            dense_sim=float(r[10]) if r[10] is not None else None,
            fts_score=float(r[11]) if r[11] is not None else None,
            rrf_score=float(r[12]),
        )
        for r in rows
    ]


async def expand_neighbor_chunks(
    pool: DBPool,
    seed_hits: list[SearchHit],
    *,
    profile: IndexProfile,
    embedder_id: str,
    window: int = 1,
    candidate_char_budget: int = 6000,
    neighbor_decay: float = 0.85,
) -> list[PackableChunk]:
    """Fetch `chunk_index ± window` neighbors around `seed_hits` up to `candidate_char_budget`.

    Callers MUST still pass the returned candidates through `pack_chunks_to_budget(..., char_budget=4000)`
    to uphold Hard Invariant 4 (equal 4,000-char final context budget).
    """
    if not seed_hits:
        return []

    target_pairs: dict[tuple[int, int], float] = {}
    for hit in seed_hits:
        base_score = hit.rrf_score if hit.rrf_score > 0.0 else (hit.dense_sim or 0.0)
        for delta in range(-window, window + 1):
            nbr_idx = hit.chunk_index + delta
            if nbr_idx < 0:
                continue
            weight = 1.0 if delta == 0 else neighbor_decay ** abs(delta)
            pair_score = base_score * weight
            key = (hit.document_id, nbr_idx)
            if key not in target_pairs or pair_score > target_pairs[key]:
                target_pairs[key] = pair_score

    doc_ids = sorted({doc_id for doc_id, _ in target_pairs})
    chunk_indices = sorted({c_idx for _, c_idx in target_pairs})

    async with pool.connection() as conn, conn.cursor() as cur:
        await cur.execute(
            """
            SELECT
                c.id, c.document_id, d.file_path, d.doc_title,
                c.chunk_index, c.section_path, c.start_char, c.end_char, c.raw_text
            FROM chunks c
            JOIN documents d ON d.id = c.document_id
            WHERE c.index_profile = %s
              AND c.embedder_id = %s
              AND c.document_id = ANY(%s::bigint[])
              AND c.chunk_index = ANY(%s::int[])
            """,
            (profile.value, embedder_id, doc_ids, chunk_indices),
        )
        rows = await cur.fetchall()

    candidates: list[PackableChunk] = []
    for r in rows:
        doc_id = int(r[1])
        c_idx = int(r[4])
        matched_score = target_pairs.get((doc_id, c_idx))
        if matched_score is None:
            continue
        candidates.append(
            PackableChunk(
                chunk_id=int(r[0]),
                document_id=doc_id,
                file_path=str(r[2]),
                doc_title=str(r[3]),
                chunk_index=c_idx,
                section_path=str(r[5]),
                start_char=int(r[6]),
                end_char=int(r[7]),
                raw_text=str(r[8]),
                score=matched_score,
            )
        )

    candidates.sort(key=lambda c: (-c.score, c.document_id, c.chunk_index))
    collected: list[PackableChunk] = []
    total = 0
    for cand in candidates:
        if total >= candidate_char_budget:
            break
        collected.append(cand)
        total += len(cand.raw_text)
    return collected
