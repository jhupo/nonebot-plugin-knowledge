from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..storage.database import connection
from ..storage.tables import Chunk, IndexEntry, IndexVersion
from ..vector import VectorRow, index_for, require_store


async def remove_document_index(
    session: AsyncSession,
    doc_id: int,
) -> None:
    stmt = (
        select(IndexEntry.id, IndexVersion)
        .join(IndexVersion, IndexVersion.id == IndexEntry.index_version_id)
        .join(Chunk, Chunk.id == IndexEntry.text_chunk_id)
        .where(Chunk.doc_id == doc_id)
    )
    by_version: dict[IndexVersion, list[int]] = {}
    for entry_id, version in await session.execute(stmt):
        by_version.setdefault(version, []).append(entry_id)
    for version, entry_ids in by_version.items():
        await require_store().delete(await connection(session), index_for(version), entry_ids)
        await session.execute(delete(IndexEntry).where(IndexEntry.id.in_(entry_ids)))


async def index_chunks(
    session: AsyncSession,
    *,
    doc_id: int,
    version: IndexVersion,
    chunk_ids: list[int],
    vectors: list[list[float]],
) -> None:
    """Store embeddings computed earlier, ordered like ``chunk_ids``."""
    if not chunk_ids:
        return
    entries = await session.execute(
        insert(IndexEntry).returning(IndexEntry.text_chunk_id, IndexEntry.id),
        [{"kb_id": version.kb_id, "index_version_id": version.id, "text_chunk_id": chunk_id} for chunk_id in chunk_ids],
    )
    entry_ids = {chunk_id: entry_id for chunk_id, entry_id in entries}
    await require_store().write(
        await connection(session),
        index_for(version),
        [VectorRow(entry_ids[chunk_id], doc_id, vector) for chunk_id, vector in zip(chunk_ids, vectors, strict=True)],
    )
