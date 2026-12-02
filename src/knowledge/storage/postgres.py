from nonebot import require
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from ..exceptions import StorageCapabilityError
from .base import ScoredChunkId, StorageBackend, exec_plugin_sql


def _format_pgvector_literal(vec: list[float]) -> str:
    return "[" + ",".join(f"{v:.8g}" for v in vec) + "]"


class PostgresStorageBackend(StorageBackend):
    """PostgreSQL backend powered by tsvector+GIN and pgvector cosine search."""

    dialect_name = "postgresql"

    async def initialize(self, engine: Engine | AsyncEngine) -> None:
        async with get_session() as session:
            ok, detail = await self.check_health(session)
            if not ok:
                raise StorageCapabilityError(detail)

            await exec_plugin_sql(
                session,
                """
                CREATE TABLE IF NOT EXISTS nonebot_plugin_knowledge_chunk_fts (
                    chunk_id INTEGER PRIMARY KEY
                        REFERENCES nonebot_plugin_knowledge_chunk(id) ON DELETE CASCADE,
                    kb_id INTEGER NOT NULL,
                    index_version_id INTEGER NOT NULL,
                    tsv TSVECTOR NOT NULL
                )
                """,
            )
            await exec_plugin_sql(
                session,
                """
                CREATE INDEX IF NOT EXISTS idx_kb_chunk_fts_gin
                ON nonebot_plugin_knowledge_chunk_fts USING GIN (tsv)
                """,
            )
            await exec_plugin_sql(
                session,
                """
                CREATE INDEX IF NOT EXISTS idx_kb_chunk_fts_scope
                ON nonebot_plugin_knowledge_chunk_fts (kb_id, index_version_id)
                """,
            )
            await exec_plugin_sql(
                session,
                """
                CREATE TABLE IF NOT EXISTS nonebot_plugin_knowledge_chunk_vec (
                    chunk_id INTEGER PRIMARY KEY
                        REFERENCES nonebot_plugin_knowledge_chunk(id) ON DELETE CASCADE,
                    kb_id INTEGER NOT NULL,
                    index_version_id INTEGER NOT NULL,
                    embedding vector NOT NULL
                )
                """,
            )
            await exec_plugin_sql(
                session,
                """
                CREATE INDEX IF NOT EXISTS idx_kb_chunk_vec_scope
                ON nonebot_plugin_knowledge_chunk_vec (kb_id, index_version_id)
                """,
            )
            await session.commit()

    async def check_health(self, session: AsyncSession) -> tuple[bool, str]:
        try:
            res = await exec_plugin_sql(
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
            return True, f"pgvector {ver}, tsvector+GIN ready"
        except Exception as exc:
            return False, f"PostgreSQL capability check failed: {exc}"

    async def ensure_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
        dimension: int,
    ) -> None:
        return None

    async def create_partial_hnsw_index(
        self,
        session: AsyncSession,
        index_version_id: int,
        dimension: int,
    ) -> None:
        """Optionally create a per-version partial expression HNSW index for large KBs."""
        idx_name = f"idx_kb_vec_hnsw_v{int(index_version_id)}"
        await exec_plugin_sql(
            session,
            f"""
            CREATE INDEX IF NOT EXISTS {idx_name}
            ON nonebot_plugin_knowledge_chunk_vec
            USING hnsw ((embedding::vector({int(dimension)})) vector_cosine_ops)
            WHERE index_version_id = {int(index_version_id)}
            """,
        )

    async def drop_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
    ) -> None:
        idx_name = f"idx_kb_vec_hnsw_v{int(index_version_id)}"
        await exec_plugin_sql(session, f"DROP INDEX IF EXISTS {idx_name}")
        await exec_plugin_sql(
            session,
            "DELETE FROM nonebot_plugin_knowledge_chunk_fts WHERE index_version_id = :ver_id",
            {"ver_id": index_version_id},
        )
        await exec_plugin_sql(
            session,
            "DELETE FROM nonebot_plugin_knowledge_chunk_vec WHERE index_version_id = :ver_id",
            {"ver_id": index_version_id},
        )

    async def upsert_chunk_indexes(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        dimension: int,
        rows: list[tuple[int, str, list[float]]],
    ) -> None:
        if not rows:
            return
        for chunk_id, segmented_text, vec in rows:
            await exec_plugin_sql(
                session,
                """
                INSERT INTO nonebot_plugin_knowledge_chunk_fts (
                    chunk_id, kb_id, index_version_id, tsv
                ) VALUES (
                    :chunk_id, :kb_id, :ver_id, to_tsvector('simple', :segmented_text)
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    tsv = EXCLUDED.tsv
                """,
                {
                    "chunk_id": chunk_id,
                    "kb_id": kb_id,
                    "ver_id": index_version_id,
                    "segmented_text": segmented_text,
                },
            )
            await exec_plugin_sql(
                session,
                """
                INSERT INTO nonebot_plugin_knowledge_chunk_vec (
                    chunk_id, kb_id, index_version_id, embedding
                ) VALUES (
                    :chunk_id, :kb_id, :ver_id, CAST(:vec AS vector)
                )
                ON CONFLICT (chunk_id) DO UPDATE SET
                    embedding = EXCLUDED.embedding
                """,
                {
                    "chunk_id": chunk_id,
                    "kb_id": kb_id,
                    "ver_id": index_version_id,
                    "vec": _format_pgvector_literal(vec),
                },
            )

    async def delete_chunk_indexes(
        self,
        session: AsyncSession,
        *,
        index_version_id: int,
        chunk_ids: list[int],
    ) -> None:
        if not chunk_ids:
            return
        for cid in chunk_ids:
            await exec_plugin_sql(
                session,
                "DELETE FROM nonebot_plugin_knowledge_chunk_fts WHERE chunk_id = :cid",
                {"cid": cid},
            )
            await exec_plugin_sql(
                session,
                "DELETE FROM nonebot_plugin_knowledge_chunk_vec WHERE chunk_id = :cid",
                {"cid": cid},
            )

    async def search_keyword(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        segmented_query: str,
        limit: int,
    ) -> list[ScoredChunkId]:
        tokens = [tok for tok in segmented_query.split() if tok.strip()]
        if not tokens:
            return []
        tsquery_str = " | ".join(tokens)
        result = await exec_plugin_sql(
            session,
            """
            SELECT f.chunk_id, ts_rank_cd(f.tsv, to_tsquery('simple', :q)) AS rank
            FROM nonebot_plugin_knowledge_chunk_fts AS f
            JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = f.chunk_id
            JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
            WHERE f.kb_id = :kb_id
              AND f.index_version_id = :ver_id
              AND d.status = 'active'
              AND f.tsv @@ to_tsquery('simple', :q)
            ORDER BY rank DESC
            LIMIT :limit
            """,
            {
                "q": tsquery_str,
                "kb_id": kb_id,
                "ver_id": index_version_id,
                "limit": int(limit),
            },
        )
        return [
            ScoredChunkId(chunk_id=int(row[0]), score=float(row[1]))
            for row in result.fetchall()
        ]

    async def search_vector(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        query_vector: list[float],
        limit: int,
    ) -> list[ScoredChunkId]:
        result = await exec_plugin_sql(
            session,
            """
            SELECT v.chunk_id, (v.embedding <=> CAST(:qvec AS vector)) AS distance
            FROM nonebot_plugin_knowledge_chunk_vec AS v
            JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = v.chunk_id
            JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
            WHERE v.kb_id = :kb_id
              AND v.index_version_id = :ver_id
              AND d.status = 'active'
            ORDER BY distance ASC
            LIMIT :limit
            """,
            {
                "qvec": _format_pgvector_literal(query_vector),
                "kb_id": kb_id,
                "ver_id": index_version_id,
                "limit": int(limit),
            },
        )
        return [
            ScoredChunkId(chunk_id=int(row[0]), score=max(0.0, 1.0 - float(row[1])))
            for row in result.fetchall()
        ]
