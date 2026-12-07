from typing import Any

from nonebot import require
from sqlalchemy import event
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession
from sqlalchemy.util import await_only

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session, plugin_config as orm_plugin_config

from ..exceptions import StorageCapabilityError
from .base import ScoredChunkId, StorageBackend, exec_plugin_sql

_HOOKED_ENGINES: set[int] = set()
_VEC_EXT_PATHS: list[str] = []
_ALEMBIC_FILTER_REGISTERED: list[bool] = []
_VIRTUAL_TABLE_PREFIXES = (
    "nonebot_plugin_knowledge_vec_",
    "nonebot_plugin_knowledge_fts",
    "nonebot_plugin_knowledge_chunks_fts",
)


def register_alembic_virtual_table_filter() -> None:
    """Exclude plugin-managed SQLite virtual/shadow tables from Alembic autogenerate reflection."""
    if _ALEMBIC_FILTER_REGISTERED:
        return
    prev = orm_plugin_config.alembic_context.get("include_name")

    def _include_name(
        name: str | None,
        type_: str,
        parent_names: dict[str, Any],
    ) -> bool:
        if type_ == "table" and isinstance(name, str) and name.startswith(_VIRTUAL_TABLE_PREFIXES):
            return False
        if callable(prev):
            return bool(prev(name, type_, parent_names))
        return True

    orm_plugin_config.alembic_context["include_name"] = _include_name
    _ALEMBIC_FILTER_REGISTERED.append(True)


def _load_sqlite_vec(dbapi_conn: Any, ext_path: str) -> None:
    aio_conn = getattr(dbapi_conn, "driver_connection", None) or getattr(
        dbapi_conn, "_connection", None
    )
    if aio_conn is not None and hasattr(aio_conn, "enable_load_extension"):
        await_fn = getattr(dbapi_conn, "await_", await_only)
        await_fn(aio_conn.enable_load_extension(True))
        try:
            await_fn(aio_conn.load_extension(ext_path))
        finally:
            await_fn(aio_conn.enable_load_extension(False))
    elif hasattr(dbapi_conn, "enable_load_extension"):
        dbapi_conn.enable_load_extension(True)
        try:
            dbapi_conn.load_extension(ext_path)
        finally:
            dbapi_conn.enable_load_extension(False)


def _on_any_sqlite_connect(dbapi_conn: Any, _record: Any) -> None:
    if _VEC_EXT_PATHS:
        _load_sqlite_vec(dbapi_conn, _VEC_EXT_PATHS[0])


def register_sqlite_vec_autoload() -> bool:
    """Register an early SQLAlchemy Engine connect hook so Alembic/ORM can inspect vec0 tables."""
    if _VEC_EXT_PATHS:
        return True
    try:
        import sqlite_vec
    except ImportError:
        return False

    _VEC_EXT_PATHS.append(sqlite_vec.loadable_path())
    event.listen(Engine, "connect", _on_any_sqlite_connect)
    return True


def _vec_table_name(index_version_id: int) -> str:
    return f"nonebot_plugin_knowledge_vec_v{int(index_version_id)}"


def _format_fts_query(segmented_query: str) -> str:
    tokens = [tok.replace('"', '""') for tok in segmented_query.split() if tok.strip()]
    if not tokens:
        return ""
    return " OR ".join(f'"{tok}"' for tok in tokens)


class SqliteStorageBackend(StorageBackend):
    """SQLite backend powered by FTS5 and per-IndexVersion sqlite-vec virtual tables."""

    dialect_name = "sqlite"

    def _register_connect_hook(self, engine: Engine | AsyncEngine) -> None:
        sync_engine = engine.sync_engine if isinstance(engine, AsyncEngine) else engine
        engine_id = id(sync_engine)
        if engine_id in _HOOKED_ENGINES:
            return

        if not register_sqlite_vec_autoload():
            raise StorageCapabilityError(
                "sqlite-vec is not installed; install with [sqlite] extra"
            )

        @event.listens_for(sync_engine, "connect")
        def _on_connect(dbapi_conn: Any, _record: Any) -> None:
            cursor = dbapi_conn.cursor()
            try:
                cursor.execute("PRAGMA journal_mode=WAL")
                cursor.execute("PRAGMA foreign_keys=ON")
                cursor.execute("PRAGMA busy_timeout=5000")
            finally:
                cursor.close()

        _HOOKED_ENGINES.add(engine_id)

    async def initialize(self, engine: Engine | AsyncEngine) -> None:
        self._register_connect_hook(engine)
        async with get_session() as session:
            ok, detail = await self.check_health(session)
            if not ok:
                raise StorageCapabilityError(detail)
            await exec_plugin_sql(
                session,
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS nonebot_plugin_knowledge_fts USING fts5(
                    segmented_text,
                    chunk_id UNINDEXED,
                    kb_id UNINDEXED,
                    index_version_id UNINDEXED,
                    tokenize='unicode61'
                )
                """,
            )
            await session.commit()

    async def check_health(self, session: AsyncSession) -> tuple[bool, str]:
        try:
            fts_res = await exec_plugin_sql(
                session, "SELECT sqlite_compileoption_used('ENABLE_FTS5')"
            )
            fts_enabled = bool(fts_res.scalar())
            if not fts_enabled:
                return False, "SQLite FTS5 compile option is not enabled"

            vec_res = await exec_plugin_sql(session, "SELECT vec_version()")
            vec_ver = str(vec_res.scalar() or "")
            if not vec_ver:
                return False, "sqlite-vec extension failed to load"
            return True, f"FTS5 enabled, sqlite-vec {vec_ver}"
        except Exception as exc:
            return False, f"SQLite capability check failed: {exc}"

    async def ensure_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
        dimension: int,
    ) -> None:
        table = _vec_table_name(index_version_id)
        await exec_plugin_sql(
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
        await exec_plugin_sql(
            session,
            "DELETE FROM nonebot_plugin_knowledge_fts WHERE index_version_id = :ver_id",
            {"ver_id": index_version_id},
        )
        await exec_plugin_sql(session, f"DROP TABLE IF EXISTS {table}")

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
        import sqlite_vec

        await self.ensure_index_version_storage(session, index_version_id, dimension)
        table = _vec_table_name(index_version_id)
        for chunk_id, segmented_text, vec in rows:
            await exec_plugin_sql(
                session,
                """
                INSERT INTO nonebot_plugin_knowledge_fts (
                    segmented_text, chunk_id, kb_id, index_version_id
                ) VALUES (:segmented_text, :chunk_id, :kb_id, :ver_id)
                """,
                {
                    "segmented_text": segmented_text,
                    "chunk_id": chunk_id,
                    "kb_id": kb_id,
                    "ver_id": index_version_id,
                },
            )
            await exec_plugin_sql(
                session,
                f"INSERT OR REPLACE INTO {table} (chunk_id, embedding) VALUES (:chunk_id, :vec)",
                {
                    "chunk_id": chunk_id,
                    "vec": sqlite_vec.serialize_float32(vec),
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
        table = _vec_table_name(index_version_id)
        for cid in chunk_ids:
            await exec_plugin_sql(
                session,
                "DELETE FROM nonebot_plugin_knowledge_fts WHERE chunk_id = :cid",
                {"cid": cid},
            )
            try:
                await exec_plugin_sql(
                    session,
                    f"DELETE FROM {table} WHERE chunk_id = :cid",
                    {"cid": cid},
                )
            except Exception:
                # Ignore if the vec0 virtual table has not been created yet.
                pass

    async def search_keyword(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        segmented_query: str,
        limit: int,
    ) -> list[ScoredChunkId]:
        fts_query = _format_fts_query(segmented_query)
        if not fts_query:
            return []
        result = await exec_plugin_sql(
            session,
            """
            SELECT f.chunk_id, bm25(nonebot_plugin_knowledge_fts) AS rank
            FROM nonebot_plugin_knowledge_fts AS f
            JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = f.chunk_id
            JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
            WHERE nonebot_plugin_knowledge_fts MATCH :fts_query
              AND f.kb_id = :kb_id
              AND f.index_version_id = :ver_id
              AND d.status = 'active'
            ORDER BY rank ASC
            LIMIT :limit
            """,
            {
                "fts_query": fts_query,
                "kb_id": kb_id,
                "ver_id": index_version_id,
                "limit": int(limit),
            },
        )
        # bm25() returns smaller (more negative) values for better matches.
        return [
            ScoredChunkId(chunk_id=int(row[0]), score=float(-row[1]))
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
        import sqlite_vec

        table = _vec_table_name(index_version_id)
        # Over-fetch slightly so soft-deleted docs filtered in the join still yield enough hits.
        k_fetch = max(int(limit) * 2, 20)
        try:
            result = await exec_plugin_sql(
                session,
                f"""
                WITH knn AS (
                    SELECT chunk_id, distance
                    FROM {table}
                    WHERE embedding MATCH :qvec AND k = :k_fetch
                )
                SELECT knn.chunk_id, knn.distance
                FROM knn
                JOIN nonebot_plugin_knowledge_chunk AS c ON c.id = knn.chunk_id
                JOIN nonebot_plugin_knowledge_doc AS d ON d.id = c.doc_id
                WHERE c.kb_id = :kb_id
                  AND c.index_version_id = :ver_id
                  AND d.status = 'active'
                ORDER BY knn.distance ASC
                LIMIT :limit
                """,
                {
                    "qvec": sqlite_vec.serialize_float32(query_vector),
                    "k_fetch": k_fetch,
                    "kb_id": kb_id,
                    "ver_id": index_version_id,
                    "limit": int(limit),
                },
            )
        except Exception:
            return []

        return [
            ScoredChunkId(chunk_id=int(row[0]), score=max(0.0, 1.0 - float(row[1])))
            for row in result.fetchall()
        ]
