import json

from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ...errors import StorageCapabilityError
from ..database import get_session, run_plugin_sql
from ..sqlite_hooks import configure_sqlite_connections
from ..vector_store import ScoredIndexEntry, VectorStore


def _vec_table_name(index_version_id: int) -> str:
    return f"nonebot_plugin_knowledge_vec_v{int(index_version_id)}"


class SqliteVectorStore(VectorStore):
    """SQLite vector store with a sqlite-vec table per index version."""

    dialect_name = "sqlite"

    async def initialize(self, engine: Engine | AsyncEngine) -> None:
        configure_sqlite_connections(engine)
        async with get_session() as session:
            ok, detail = await self.check_health(session)
            if not ok:
                raise StorageCapabilityError(detail)

    async def check_health(self, session: AsyncSession) -> tuple[bool, str]:
        try:
            vec_res = await run_plugin_sql(session, "SELECT vec_version()")
            vec_ver = str(vec_res.scalar() or "")
            if not vec_ver:
                return False, "sqlite-vec extension failed to load"
            return True, f"sqlite-vec {vec_ver}"
        except Exception as exc:
            return False, f"SQLite capability check failed: {exc}"

    async def ensure_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
        dimension: int,
    ) -> None:
        table = _vec_table_name(index_version_id)
        await run_plugin_sql(
            session,
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {table} USING vec0(
                chunk_id INTEGER PRIMARY KEY,
                embedding float[{int(dimension)}] distance_metric=cosine
            )
            """,
        )

    async def drop_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
    ) -> None:
        table = _vec_table_name(index_version_id)
        await run_plugin_sql(session, f"DROP TABLE IF EXISTS {table}")

    async def write_vectors(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        rows: list[tuple[int, list[float]]],
    ) -> None:
        if not rows:
            return
        import sqlite_vec

        table = _vec_table_name(index_version_id)
        await run_plugin_sql(
            session,
            f"INSERT INTO {table} (chunk_id, embedding) VALUES (:entry_id, :vector)",
            [
                {"entry_id": entry_id, "vector": sqlite_vec.serialize_float32(vector)}
                for entry_id, vector in rows
            ],
        )

    async def delete_vectors(
        self, session: AsyncSession, *, index_version_id: int, entry_ids: list[int]
    ) -> None:
        if entry_ids:
            await run_plugin_sql(
                session,
                f"DELETE FROM {_vec_table_name(index_version_id)} "
                "WHERE chunk_id IN (SELECT value FROM json_each(:ids))",
                {"ids": json.dumps(entry_ids)},
            )

    async def find_nearest_entries(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        query_vector: list[float],
        limit: int,
        doc_ids: list[int] | None = None,
    ) -> list[ScoredIndexEntry]:
        import sqlite_vec

        table = _vec_table_name(index_version_id)
        # Apply document filtering inside vec0's KNN before its candidate limit.
        doc_scope = (
            """AND chunk_id IN (
                SELECT e.id FROM nonebot_plugin_knowledge_index_entry AS e
                JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = e.text_chunk_id
                JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
                WHERE e.index_version_id = :ver_id AND d.status = 'active'
                  AND d.id IN (SELECT value FROM json_each(:doc_ids))
            )"""
            if doc_ids is not None
            else ""
        )
        k_fetch = int(limit)
        result = await run_plugin_sql(
            session,
            f"""
            WITH knn AS MATERIALIZED (
                SELECT chunk_id, distance
                FROM {table}
                WHERE embedding MATCH :qvec AND k = :k_fetch
                {doc_scope}
            )
            SELECT knn.chunk_id, knn.distance
            FROM knn
            JOIN nonebot_plugin_knowledge_index_entry AS e ON e.id = knn.chunk_id
            JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = e.text_chunk_id
            JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
            WHERE e.kb_id = :kb_id
              AND e.index_version_id = :ver_id
              AND d.status = 'active'
            ORDER BY knn.distance ASC, knn.chunk_id
            LIMIT :limit
            """,
            {
                "qvec": sqlite_vec.serialize_float32(query_vector),
                "k_fetch": k_fetch,
                "kb_id": kb_id,
                "ver_id": index_version_id,
                "limit": int(limit),
                **({"doc_ids": json.dumps(doc_ids)} if doc_ids is not None else {}),
            },
        )

        return [
            ScoredIndexEntry(entry_id=int(row[0]), score=1.0 - float(row[1]))
            for row in result.fetchall()
        ]
