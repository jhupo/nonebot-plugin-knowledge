from abc import ABC, abstractmethod
from dataclasses import dataclass

from sqlalchemy.engine import Engine
from sqlalchemy.ext.asyncio import AsyncEngine, AsyncSession


@dataclass(frozen=True, slots=True)
class ScoredIndexEntry:
    entry_id: int
    score: float


class VectorStore(ABC):
    """Abstract interface for dialect-specific vector index operations."""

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
        """Remove all vector data belonging to an IndexVersion."""

    @abstractmethod
    async def write_vectors(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        index_version_id: int,
        rows: list[tuple[int, list[float]]],
    ) -> None:
        """Write embeddings keyed by versioned index entry ID."""

    @abstractmethod
    async def delete_vectors(
        self,
        session: AsyncSession,
        *,
        index_version_id: int,
        entry_ids: list[int],
    ) -> None:
        """Delete vectors for specific index entries."""

    @abstractmethod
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
        """Return index entries ordered by descending cosine similarity."""
