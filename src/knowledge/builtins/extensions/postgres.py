from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ...errors import StorageCapabilityError
from ...i18n import Lang
from ...vector import ScoredEntry, VectorIndex, VectorRow


def _layout(index: VectorIndex) -> tuple[str, str]:
    if index.encoding == "float16":
        return "nonebot_plugin_knowledge_half_vec", "halfvec"
    return "nonebot_plugin_knowledge_chunk_vec", "vector"


def _literal(vector: Sequence[float]) -> str:
    return "[" + ",".join(f"{value:.9g}" for value in vector) + "]"


class PostgresVectorStore:
    name = "postgres"
    encodings = frozenset({"float32", "float16"})

    async def initialize(self, connection: AsyncConnection) -> None:
        if connection.dialect.name != "postgresql":
            raise StorageCapabilityError(
                Lang.nbp_knowledge.vector.dialect(name=self.name, dialect=connection.dialect.name)
            )
        if not await connection.scalar(text("SELECT to_regtype('halfvec') IS NOT NULL")):
            self.encodings = frozenset({"float32"})

    async def check_health(self, connection: AsyncConnection) -> tuple[bool, str]:
        version = await connection.scalar(text("SELECT extversion FROM pg_extension WHERE extname='vector'"))
        if not version:
            return False, Lang.nbp_knowledge.storage.pg_extension()
        return True, f"pgvector {version}"

    async def create_index(self, connection: AsyncConnection, index: VectorIndex) -> None:
        table, dtype = _layout(index)
        await connection.exec_driver_sql(f"""CREATE TABLE IF NOT EXISTS {table} (
            chunk_id INTEGER PRIMARY KEY REFERENCES nonebot_plugin_knowledge_index_entry(id) ON DELETE CASCADE,
            kb_id INTEGER NOT NULL, index_version_id INTEGER NOT NULL,
            embedding {dtype}({index.dimension}) NOT NULL)""")
        await connection.exec_driver_sql(
            f"CREATE INDEX IF NOT EXISTS idx_kb_vec_hnsw_v{index.id} "
            f"ON {table} USING hnsw (embedding {dtype}_cosine_ops) WHERE index_version_id = {index.id}"
        )

    async def drop_index(self, connection: AsyncConnection, index: VectorIndex) -> None:
        table, _ = _layout(index)
        await connection.exec_driver_sql(f"DROP INDEX IF EXISTS idx_kb_vec_hnsw_v{index.id}")
        await connection.execute(text(f"DELETE FROM {table} WHERE index_version_id=:version"), {"version": index.id})

    async def write(self, connection: AsyncConnection, index: VectorIndex, rows: Sequence[VectorRow]) -> None:
        if not rows:
            return
        table, dtype = _layout(index)
        await connection.execute(
            text(
                f"INSERT INTO {table} (chunk_id,kb_id,index_version_id,embedding) "
                f"VALUES (:id,:kb,:version,CAST(:vec AS {dtype}))"
            ),
            [{"id": row.entry_id, "kb": index.kb_id, "version": index.id, "vec": _literal(row.vector)} for row in rows],
        )

    async def delete(self, connection: AsyncConnection, index: VectorIndex, entry_ids: Sequence[int]) -> None:
        table, _ = _layout(index)
        if entry_ids:
            await connection.execute(
                text(f"DELETE FROM {table} WHERE index_version_id=:version AND chunk_id=ANY(:ids)"),
                {"version": index.id, "ids": list(entry_ids)},
            )

    async def search(
        self,
        connection: AsyncConnection,
        index: VectorIndex,
        vector: Sequence[float],
        *,
        limit: int,
        doc_ids: Sequence[int] | None = None,
    ) -> list[ScoredEntry]:
        if doc_ids is not None and not doc_ids:
            return []
        table, dtype = _layout(index)
        # Materialize filtered candidates before ranking to avoid ANN post-filter loss.
        source = table
        prefix = ""
        if doc_ids is not None:
            source = "eligible"
            prefix = f"""WITH eligible AS MATERIALIZED (
                SELECT v.* FROM {table} v
                JOIN nonebot_plugin_knowledge_index_entry e ON e.id=v.chunk_id
                JOIN nonebot_plugin_knowledge_chunk c ON c.id=e.text_chunk_id
                WHERE v.index_version_id=:version AND c.doc_id=ANY(:docs))"""
        rows = await connection.execute(
            text(f"""{prefix}
            SELECT chunk_id, embedding <=> CAST(:vec AS {dtype}) AS distance FROM {source}
            WHERE kb_id=:kb AND index_version_id=:version ORDER BY distance, chunk_id LIMIT :k
        """),
            {
                "vec": _literal(vector),
                "kb": index.kb_id,
                "version": index.id,
                "docs": list(doc_ids) if doc_ids is not None else None,
                "k": limit,
            },
        )
        return [ScoredEntry(entry_id, 1.0 - distance) for entry_id, distance in rows]


__extension__ = PostgresVectorStore
