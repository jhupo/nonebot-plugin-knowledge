import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from nonebot_plugin_orm import get_session as get_session
from sqlalchemy import select, text, update
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

from ..errors import StorageCapabilityError
from .tables import KnowledgeBase
from .vector_store import VectorStore


async def run_plugin_sql(
    session: AsyncSession,
    sql: str,
    params: dict[str, Any] | list[dict[str, Any]] | None = None,
):
    """Execute raw SQL explicitly bound to the plugin's mapped engine."""
    return await session.execute(
        text(sql),
        params or {},
        bind_arguments={"mapper": KnowledgeBase},
    )


def get_plugin_engine(session: AsyncSession) -> Engine | AsyncEngine:
    return session.get_bind(mapper=KnowledgeBase)


_kb_write_locks: dict[str, asyncio.Lock] = {}


def kb_write_lock(kb_slug: str) -> asyncio.Lock:
    """Serialize document writes of one knowledge base inside this process."""
    lock = _kb_write_locks.get(kb_slug)
    if lock is None:
        lock = _kb_write_locks[kb_slug] = asyncio.Lock()
    return lock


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


class StorageResolver:
    """Resolves and caches the active SQLite or PostgreSQL vector store."""

    def __init__(self) -> None:
        self._backend: VectorStore | None = None

    async def get(self) -> VectorStore:
        if self._backend is not None:
            return self._backend

        from .vectors.postgres import PostgresVectorStore
        from .vectors.sqlite import SqliteVectorStore

        async with get_session() as session:
            engine = get_plugin_engine(session)
            dialect = engine.dialect.name.lower()

        if dialect == "sqlite":
            backend: VectorStore = SqliteVectorStore()
        elif dialect.startswith("postgresql"):
            backend = PostgresVectorStore()
        else:
            raise StorageCapabilityError(
                f"Unsupported database dialect '{dialect}'. Expected sqlite or postgresql."
            )

        await backend.initialize(engine)
        self._backend = backend
        return backend


storage_resolver = StorageResolver()
resolve_storage_backend = storage_resolver.get


@asynccontextmanager
async def open_read_snapshot() -> AsyncIterator[AsyncSession]:
    """Use one database snapshot for all reads of a search."""
    async with get_session() as session, session.begin():
        mapper = {"mapper": KnowledgeBase}
        if get_plugin_engine(session).dialect.name == "sqlite":
            await run_plugin_sql(session, "BEGIN")
        else:
            await session.connection(
                bind_arguments=mapper,
                execution_options={"isolation_level": "REPEATABLE READ"},
            )
        yield session
