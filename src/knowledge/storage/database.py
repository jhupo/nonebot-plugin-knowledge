from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from nonebot_plugin_orm import get_session as get_session
from nonebot_plugin_orm import plugin_config as orm_plugin_config
from sqlalchemy import event, select, update
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncConnection, AsyncEngine, AsyncSession

from .tables import KnowledgeBase


async def connection(session: AsyncSession) -> AsyncConnection:
    return await session.connection(bind_arguments={"mapper": KnowledgeBase})


def _sqlite_pragmas(dbapi_conn: Any, record: Any, _proxy: Any) -> None:
    if record.info.get("knowledge_pragmas"):
        return
    cursor = dbapi_conn.cursor()
    try:
        cursor.execute("PRAGMA busy_timeout=5000")
        cursor.execute("PRAGMA journal_mode=WAL")
        cursor.execute("PRAGMA foreign_keys=ON")
        record.info["knowledge_pragmas"] = True
    finally:
        cursor.close()


def configure_database(engine: Engine | AsyncEngine) -> None:
    engine = engine.sync_engine if isinstance(engine, AsyncEngine) else engine
    if engine.dialect.name == "sqlite" and not event.contains(engine, "checkout", _sqlite_pragmas):
        event.listen(engine, "checkout", _sqlite_pragmas)


def get_plugin_engine(session: AsyncSession) -> Engine | AsyncEngine:
    return session.get_bind(mapper=KnowledgeBase)


async def lock_and_get_kb(
    session: AsyncSession, *, kb_slug: str | None = None, kb_id: int | None = None
) -> KnowledgeBase | None:
    """Serialize document writes and index switches in the database transaction."""
    key = KnowledgeBase.id == kb_id if kb_id is not None else KnowledgeBase.slug == kb_slug
    if get_plugin_engine(session).dialect.name == "sqlite":
        # SQLite takes its write lock before a concurrent request can read stale state.
        await session.execute(
            update(KnowledgeBase)
            .where(key)
            .values(updated_at=KnowledgeBase.updated_at)
            .execution_options(synchronize_session=False)
        )
    return await session.scalar(select(KnowledgeBase).where(key).with_for_update())


@asynccontextmanager
async def open_read_snapshot() -> AsyncIterator[AsyncSession]:
    """Use one database snapshot for all reads of a search."""
    async with get_session() as session, session.begin():
        mapper = {"mapper": KnowledgeBase}
        if get_plugin_engine(session).dialect.name == "sqlite":
            await (await connection(session)).exec_driver_sql("BEGIN")
        else:
            await session.connection(
                bind_arguments=mapper,
                execution_options={"isolation_level": "REPEATABLE READ"},
            )
        yield session


_VIRTUAL_TABLE_PREFIXES = (
    "nonebot_plugin_knowledge_vec_",
    "nonebot_plugin_knowledge_chunk_vec",
    "nonebot_plugin_knowledge_half_vec",
)


def register_alembic_virtual_table_filter() -> None:
    """Exclude extension-managed tables from Alembic autogenerate reflection."""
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
