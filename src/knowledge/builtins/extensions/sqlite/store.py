import json
from array import array
from collections.abc import Sequence

from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncConnection

from ....errors import StorageCapabilityError
from ....i18n import Lang
from ....vector import ScoredEntry, VectorIndex, VectorRow
from .hooks import attach_sqlite_vec, load_sqlite_vec


def _table(index: VectorIndex) -> str:
    return f"nonebot_plugin_knowledge_vec_v{int(index.id)}"


def _encode(vector: Sequence[float], encoding: str) -> bytes:
    if encoding == "int8":
        # A positive per-vector scale cancels out in cosine similarity.
        scale = 127 / max(map(abs, vector))
        return array("b", (round(value * scale) for value in vector)).tobytes()
    return array("f", vector).tobytes()


class SQLiteVectorStore:
    name = "sqlite"
    encodings = frozenset({"float32", "int8"})

    async def initialize(self, connection: AsyncConnection) -> None:
        if connection.dialect.name != "sqlite":
            raise StorageCapabilityError(
                Lang.nbp_knowledge.vector.dialect(name=self.name, dialect=connection.dialect.name)
            )
        attach_sqlite_vec(connection.engine)
        if not connection.info.get("knowledge_vec"):
            await connection.run_sync(load_sqlite_vec)
            connection.info["knowledge_vec"] = True

    async def check_health(self, connection: AsyncConnection) -> tuple[bool, str]:
        version = await connection.scalar(text("SELECT vec_version()"))
        return bool(version), f"sqlite-vec {version}"

    async def create_index(self, connection: AsyncConnection, index: VectorIndex) -> None:
        dtype = "int8" if index.encoding == "int8" else "float"
        await connection.exec_driver_sql(
            f"CREATE VIRTUAL TABLE IF NOT EXISTS {_table(index)} USING vec0("
            f"chunk_id INTEGER PRIMARY KEY, embedding {dtype}[{index.dimension}] distance_metric=cosine)"
        )

    async def drop_index(self, connection: AsyncConnection, index: VectorIndex) -> None:
        await connection.exec_driver_sql(f"DROP TABLE IF EXISTS {_table(index)}")

    async def write(self, connection: AsyncConnection, index: VectorIndex, rows: Sequence[VectorRow]) -> None:
        if not rows:
            return
        value = "vec_int8(:vec)" if index.encoding == "int8" else ":vec"
        await connection.execute(
            text(f"INSERT INTO {_table(index)} (chunk_id, embedding) VALUES (:id, {value})"),
            [{"id": row.entry_id, "vec": _encode(row.vector, index.encoding)} for row in rows],
        )

    async def delete(self, connection: AsyncConnection, index: VectorIndex, entry_ids: Sequence[int]) -> None:
        if entry_ids:
            await connection.execute(
                text(f"DELETE FROM {_table(index)} WHERE chunk_id IN (SELECT value FROM json_each(:ids))"),
                {"ids": json.dumps(list(entry_ids))},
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
        scope = (
            ""
            if doc_ids is None
            else """AND chunk_id IN (
            SELECT e.id FROM nonebot_plugin_knowledge_index_entry e
            JOIN nonebot_plugin_knowledge_chunk c ON c.id=e.text_chunk_id
            WHERE e.index_version_id=:version AND c.doc_id IN (SELECT value FROM json_each(:docs))
        )"""
        )
        query = "vec_int8(:vec)" if index.encoding == "int8" else ":vec"
        rows = await connection.execute(
            text(f"""
            WITH knn AS MATERIALIZED (
                SELECT chunk_id, distance FROM {_table(index)}
                WHERE embedding MATCH {query} AND k=:k {scope}
            ) SELECT chunk_id, distance FROM knn ORDER BY distance, chunk_id
        """),
            {
                "vec": _encode(vector, index.encoding),
                "k": limit,
                "version": index.id,
                "docs": json.dumps(list(doc_ids)) if doc_ids is not None else None,
            },
        )
        return [ScoredEntry(entry_id, 1.0 - distance) for entry_id, distance in rows]
