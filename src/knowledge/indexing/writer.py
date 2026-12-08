from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..storage.database import resolve_storage_backend
from ..storage.tables import Chunk, IndexEntry, IndexVersion

MAX_WRITE_ATTEMPTS = 3


class StaleWriteError(Exception):
    """The observed source state changed before the write transaction started."""


class DocumentIndexer:
    """Write precomputed embeddings inside the caller's index transaction."""

    async def remove_document_index(
        self,
        session: AsyncSession,
        doc_id: int,
        *,
        version_id: int | None = None,
    ) -> None:
        backend = await resolve_storage_backend()
        stmt = (
            select(IndexEntry.id, IndexEntry.index_version_id)
            .join(Chunk, Chunk.id == IndexEntry.text_chunk_id)
            .where(Chunk.doc_id == doc_id)
        )
        if version_id is not None:
            stmt = stmt.where(IndexEntry.index_version_id == version_id)
        by_version: dict[int, list[int]] = {}
        for entry_id, index_id in await session.execute(stmt):
            by_version.setdefault(index_id, []).append(entry_id)
        for index_id, entry_ids in by_version.items():
            await backend.delete_vectors(session, index_version_id=index_id, entry_ids=entry_ids)
            await session.execute(delete(IndexEntry).where(IndexEntry.id.in_(entry_ids)))

    async def index_chunks(
        self,
        session: AsyncSession,
        *,
        kb_id: int,
        version: IndexVersion,
        chunk_ids: list[int],
        vectors: list[list[float]],
    ) -> None:
        """Store embeddings computed earlier, ordered like ``chunk_ids``."""
        if not chunk_ids:
            return
        entries = await session.execute(
            insert(IndexEntry).returning(IndexEntry.text_chunk_id, IndexEntry.id),
            [
                {"kb_id": kb_id, "index_version_id": version.id, "text_chunk_id": chunk_id}
                for chunk_id in chunk_ids
            ],
        )
        entry_ids = {chunk_id: entry_id for chunk_id, entry_id in entries}
        backend = await resolve_storage_backend()
        await backend.write_vectors(
            session,
            kb_id=kb_id,
            index_version_id=version.id,
            rows=[
                (entry_ids[chunk_id], vector)
                for chunk_id, vector in zip(chunk_ids, vectors, strict=True)
            ],
        )
