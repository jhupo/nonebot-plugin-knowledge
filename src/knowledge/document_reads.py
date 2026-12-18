from datetime import timezone

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from .errors import DocumentNotFoundError, KBNotFoundError
from .storage.database import get_session
from .storage.tables import Chunk, Document, KnowledgeBase
from .types import ChunkInfo, DocumentInfo


def to_chunk_info(chunk: Chunk, doc: Document, kb_slug: str) -> ChunkInfo:
    return ChunkInfo(
        chunk_id=chunk.id,
        kb_id=doc.kb_id,
        kb_slug=kb_slug,
        doc_id=doc.id,
        doc_title=doc.title,
        ordinal=chunk.ordinal,
        section_path=chunk.section_path,
        page_no=chunk.page_no,
        content=chunk.content,
    )


async def require_active_document(
    session: AsyncSession, kb: KnowledgeBase, doc_id: int
) -> Document:
    doc = await session.get(Document, doc_id)
    if doc is None or doc.kb_id != kb.id or doc.status != "active":
        raise DocumentNotFoundError(kb.slug, doc_id)
    return doc


def to_document_info(doc: Document, kb_slug: str, count: int) -> DocumentInfo:
    return DocumentInfo(
        id=doc.id,
        kb_id=doc.kb_id,
        kb_slug=kb_slug,
        source_uri=doc.source_uri,
        title=doc.title,
        status=doc.status,
        doc_version=doc.doc_version,
        chunk_count=count,
        metadata=dict(doc.metadata_json),
        updated_at=(
            doc.updated_at.replace(tzinfo=timezone.utc)
            if doc.updated_at.tzinfo is None
            else doc.updated_at.astimezone(timezone.utc)
        ),
    )


async def count_chunks(session: AsyncSession, doc_id: int) -> int:
    return int(
        await session.scalar(select(func.count(Chunk.id)).where(Chunk.doc_id == doc_id))
        or 0
    )


async def get_document(kb_slug: str, doc_id: int) -> DocumentInfo | None:
    async with get_session() as session:
        row = (
            await session.execute(
                select(Document, KnowledgeBase.slug)
                .join(KnowledgeBase, KnowledgeBase.id == Document.kb_id)
                .where(
                    KnowledgeBase.slug == kb_slug,
                    Document.id == doc_id,
                    Document.status == "active",
                )
            )
        ).one_or_none()
        if row is None:
            return None
        doc, slug = row
        return to_document_info(doc, slug, await count_chunks(session, doc.id))


async def list_documents(
    kb_slug: str, *, limit: int = 50, offset: int = 0
) -> list[DocumentInfo]:
    async with get_session() as session:
        kb_id = await session.scalar(
            select(KnowledgeBase.id).where(KnowledgeBase.slug == kb_slug)
        )
        if kb_id is None:
            raise KBNotFoundError(kb_slug)
        count = (
            select(func.count(Chunk.id))
            .where(Chunk.doc_id == Document.id)
            .correlate(Document)
            .scalar_subquery()
        )
        rows = await session.execute(
            select(Document, count)
            .where(Document.kb_id == kb_id, Document.status == "active")
            .order_by(Document.id.desc())
            .limit(limit)
            .offset(offset)
        )
        return [to_document_info(doc, kb_slug, total) for doc, total in rows]


async def list_chunks(
    kb_slug: str,
    doc_id: int,
    *,
    limit: int = 50,
    offset: int = 0,
) -> list[ChunkInfo]:
    """Read stored chunks in document order."""
    async with get_session() as session:
        kb = await session.scalar(
            select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug)
        )
        if kb is None:
            raise KBNotFoundError(kb_slug)
        doc = await require_active_document(session, kb, doc_id)
        rows = await session.scalars(
            select(Chunk)
            .where(Chunk.doc_id == doc.id)
            .order_by(Chunk.ordinal)
            .limit(limit)
            .offset(offset)
        )
        return [to_chunk_info(chunk, doc, kb_slug) for chunk in rows]


async def get_chunk_window(
    chunk_id: int, *, before: int = 1, after: int = 1
) -> list[ChunkInfo]:
    async with get_session() as session:
        row = (
            await session.execute(
                select(Chunk, Document, KnowledgeBase.slug)
                .join(Document, Document.id == Chunk.doc_id)
                .join(KnowledgeBase, KnowledgeBase.id == Document.kb_id)
                .where(
                    Chunk.id == chunk_id,
                    Document.status == "active",
                    KnowledgeBase.status == "active",
                )
            )
        ).one_or_none()
        if row is None:
            return []
        anchor, doc, slug = row
        chunks = await session.scalars(
            select(Chunk)
            .where(
                Chunk.doc_id == doc.id,
                Chunk.ordinal.between(
                    anchor.ordinal - max(0, before), anchor.ordinal + max(0, after)
                ),
            )
            .order_by(Chunk.ordinal)
        )
        return [to_chunk_info(chunk, doc, slug) for chunk in chunks]
