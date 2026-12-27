"""Async PostgreSQL + pgvector connection pool and search session controls."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal

from pgvector.psycopg import register_vector_async
from psycopg import AsyncConnection, sql
from psycopg_pool import AsyncConnectionPool

SCHEMA_PATH = Path(__file__).resolve().parents[2] / "sql" / "schema.sql"
IterativeScanMode = Literal["off", "relaxed_order", "strict_order"]
Row = tuple[Any, ...]
DBPool = AsyncConnectionPool[AsyncConnection[Row]]


async def _configure_connection(conn: AsyncConnection[Row]) -> None:
    """Register pgvector codec on every pooled connection once extensions exist."""
    try:
        await register_vector_async(conn)
    except Exception:
        # Extension may not yet be created on a brand-new database before apply_schema().
        await conn.rollback()


def create_pool(
    database_url: str,
    *,
    min_size: int = 2,
    max_size: int = 16,
) -> DBPool:
    """Create an unopened async psycopg3 connection pool."""
    return AsyncConnectionPool(
        conninfo=database_url,
        min_size=min_size,
        max_size=max_size,
        open=False,
        configure=_configure_connection,
    )


async def apply_schema(database_url: str, schema_path: Path = SCHEMA_PATH) -> None:
    """Apply `sql/schema.sql` idempotently to the target PostgreSQL database."""
    ddl = schema_path.read_text(encoding="utf-8")
    async with await AsyncConnection.connect(database_url, autocommit=True) as conn:
        await conn.execute(ddl)


@asynccontextmanager
async def search_transaction(
    pool: DBPool,
    *,
    exact_scan: bool = False,
    ef_search: int = 100,
    iterative_scan: IterativeScanMode = "strict_order",
) -> AsyncIterator[AsyncConnection[Row]]:
    """Open a read transaction with local pgvector scan parameters applied cleanly.

    Uses `SET LOCAL` so per-request scan toggles (`Exact vs HNSW`, `ef_search`,
    `hnsw.iterative_scan`) never leak across pooled connections.
    """
    async with pool.connection() as conn:
        await register_vector_async(conn)
        async with conn.transaction():
            if exact_scan:
                await conn.execute("SET LOCAL enable_indexscan = off")
                await conn.execute("SET LOCAL enable_bitmapscan = off")
            else:
                await conn.execute(
                    sql.SQL("SET LOCAL hnsw.ef_search = {}").format(sql.Literal(int(ef_search)))
                )
                await conn.execute(
                    sql.SQL("SET LOCAL hnsw.iterative_scan = {}").format(
                        sql.Literal(iterative_scan)
                    )
                )
            yield conn
