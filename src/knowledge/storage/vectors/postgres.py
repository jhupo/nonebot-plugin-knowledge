from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ...errors import StorageCapabilityError
from ..database import get_session, run_plugin_sql
from ..vector_store import ScoredIndexEntry, VectorStore


def _format_pgvector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.8g}" for v in vec) + "]"


class PostgresVectorStore(VectorStore):
    """PostgreSQL vector store powered by pgvector cosine search."""

    dialect_name = "postgresql"

    async def initialize(self, engine: Engine | AsyncEngine) -> None:
        async with get_session() as session:
            ok, detail = await self.check_health(session)
            if not ok:
                raise StorageCapabilityError(detail)

    async def check_health(self, session: AsyncSession) -> tuple[bool, str]:
        try:
            res = await run_plugin_sql(
                session,
                "SELECT extversion FROM pg_extension WHERE extname = 'vector'",
            )
            ver = res.scalar()
            if not ver:
                return (
                    False,
                    "PostgreSQL extension 'vector' (pgvector) is not enabled. "
                    "Run 'CREATE EXTENSION vector;' in the target database.",
                )
            table = (
                await run_plugin_sql(
                    session,
                    "SELECT to_regclass('nonebot_plugin_knowledge_chunk_vec')",
                )
            ).scalar()
            if table is None:
                return False, "Vector table is missing. Run the plugin database migrations."
            return True, f"pgvector {ver}"
        except Exception as exc:
            return False, f"PostgreSQL capability check failed: {exc}"

    async def ensure_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
        dimension: int,
    ) -> None:
        version_id = int(index_version_id)
        await run_plugin_sql(
            session,
            f"CREATE INDEX IF NOT EXISTS idx_kb_vec_hnsw_v{version_id} "
            "ON nonebot_plugin_knowledge_chunk_vec USING hnsw (embedding vector_cosine_ops) "
            f"WHERE index_version_id = {version_id}",
        )

    async def drop_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
    ) -> None:
        idx_name = f"idx_kb_vec_hnsw_v{int(index_version_id)}"
        await run_plugin_sql(session, f"DROP INDEX IF EXISTS {idx_name}")
        await run_plugin_sql(
            session,
            "DELETE FROM nonebot_plugin_knowledge_chunk_vec WHERE index_version_id = :ver_id",
            {"ver_id": index_version_id},
        )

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
        await run_plugin_sql(
            session,
            """
            INSERT INTO nonebot_plugin_knowledge_chunk_vec (
                chunk_id, kb_id, index_version_id, embedding
            ) VALUES (
                :chunk_id, :kb_id, :ver_id, CAST(:vec AS vector)
            )
            """,
            [
                {
                    "chunk_id": chunk_id,
                    "kb_id": kb_id,
                    "ver_id": index_version_id,
                    "vec": _format_pgvector_literal(vec),
                }
                for chunk_id, vec in rows
            ],
        )

    async def delete_vectors(
        self, session: AsyncSession, *, index_version_id: int, entry_ids: list[int]
    ) -> None:
        if entry_ids:
            await run_plugin_sql(
                session,
                "DELETE FROM nonebot_plugin_knowledge_chunk_vec WHERE chunk_id = ANY(:ids)",
                {"ids": entry_ids},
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
        result = await run_plugin_sql(
            session,
            """
            SELECT v.chunk_id, (v.embedding <=> CAST(:qvec AS vector)) AS distance
            FROM nonebot_plugin_knowledge_chunk_vec AS v
            JOIN nonebot_plugin_knowledge_index_entry AS e ON e.id = v.chunk_id
            JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = e.text_chunk_id
            JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
            WHERE v.kb_id = :kb_id
              AND v.index_version_id = :ver_id
              AND d.status = 'active'
              AND (CAST(:doc_ids AS integer[]) IS NULL OR d.id = ANY(:doc_ids))
            ORDER BY distance ASC, v.chunk_id
            LIMIT :limit
            """,
            {
                "qvec": _format_pgvector_literal(query_vector),
                "kb_id": kb_id,
                "ver_id": index_version_id,
                "limit": int(limit),
                "doc_ids": doc_ids,
            },
        )
        return [
            ScoredIndexEntry(entry_id=int(row[0]), score=1.0 - float(row[1]))
            for row in result.fetchall()
        ]
