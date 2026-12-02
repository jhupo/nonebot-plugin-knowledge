from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from nonebot import require
from sqlalchemy import text
from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from ..exceptions import StorageCapabilityError
from .models import KnowledgeBase


@dataclass(frozen=True, slots=True)
class ScoredChunkId:
    chunk_id: int
    score: float


async def exec_plugin_sql(
    session: AsyncSession,
    sql: str,
    params: dict[str, Any] | None = None,
):
    """Execute raw SQL explicitly bound to the plugin's mapped engine."""
    return await session.execute(
        text(sql),
        params or {},
        bind_arguments={"mapper": KnowledgeBase},
    )


def get_plugin_engine(session: AsyncSession) -> Engine | AsyncEngine:
    return session.get_bind(mapper=KnowledgeBase)


class StorageBackend(ABC):
    """Abstract interface for dialect-specific FTS and vector index operations."""

    dialect_name: str = ""

    @abstractmethod
    async def initialize(self, engine: Engine | AsyncEngine) -> None:
        """Install connection hooks, verify required extensions, and ensure auxiliary tables."""

    @abstractmethod
    async def check_health(self, session: AsyncSession) -> tuple[bool, str]:
        """Return (ok, detail_message) describing database capability status."""

    @abstractmethod
    async def ensure_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
        dimension: int,
    ) -> None:
        """Create any per-version vector storage needed for an IndexVersion."""

    @abstractmethod
    async def drop_index_version_storage(
        self,
        session: AsyncSession,
        index_version_id: int,
    ) -> None:
        """Remove all FTS and vector data belonging to an IndexVersion."""

    @abstractmethod
    async def upsert_chunk_indexes(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        dimension: int,
        rows: list[tuple[int, str, list[float]]],
    ) -> None:
        """Insert (chunk_id, segmented_text, embedding) entries into FTS and vector indexes."""

    @abstractmethod
    async def delete_chunk_indexes(
        self,
        session: AsyncSession,
        *,
        index_version_id: int,
        chunk_ids: list[int],
    ) -> None:
        """Delete specific chunk IDs from FTS and vector indexes."""

    @abstractmethod
    async def search_keyword(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        segmented_query: str,
        limit: int,
    ) -> list[ScoredChunkId]:
        """Return top keyword-matched chunk IDs ordered best-first."""

    @abstractmethod
    async def search_vector(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        query_vector: list[float],
        limit: int,
    ) -> list[ScoredChunkId]:
        """Return top cosine-nearest chunk IDs ordered best-first."""


class StorageResolver:
    """Resolves and caches the active SQLite or PostgreSQL storage backend."""

    def __init__(self) -> None:
        self._backend: StorageBackend | None = None

    async def get(self, *, force_reinit: bool = False) -> StorageBackend:
        if self._backend is not None and not force_reinit:
            return self._backend

        from .postgres import PostgresStorageBackend
        from .sqlite import SqliteStorageBackend

        async with get_session() as session:
            engine = get_plugin_engine(session)
            dialect = engine.dialect.name.lower()

        if dialect == "sqlite":
            backend: StorageBackend = SqliteStorageBackend()
        elif dialect.startswith("postgresql"):
            backend = PostgresStorageBackend()
        else:
            raise StorageCapabilityError(
                f"Unsupported database dialect '{dialect}'. Expected sqlite or postgresql."
            )

        await backend.initialize(engine)
        self._backend = backend
        return backend

    def reset(self) -> None:
        self._backend = None


storage_resolver = StorageResolver()
resolve_storage_backend = storage_resolver.get
reset_storage_backend_cache = storage_resolver.reset
