from collections.abc import Awaitable, Callable, Sequence
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession

from .document_reads import count_chunks, require_active_document, to_document_info
from .embedder import BgeEmbedder
from .errors import EmptyDocumentError, InvalidOperationError, KBArchivedError, KBNotFoundError
from .indexing.versions import ensure_active_index, require_index_model
from .indexing.writer import MAX_WRITE_ATTEMPTS, DocumentIndexer, StaleWriteError
from .storage.database import get_session, kb_write_lock, lock_and_get_kb
from .storage.tables import Chunk, Document, KnowledgeBase
from .types import ChunkInput, DocumentInfo

ObservedState = tuple[Any, ...]
Observe = Callable[[AsyncSession, KnowledgeBase], Awaitable[ObservedState]]
WriteDocument = Callable[[AsyncSession, KnowledgeBase, list[list[float]]], Awaitable[DocumentInfo]]


def _require_length(value: str, limit: int, label: str) -> None:
    if len(value) > limit:
        raise InvalidOperationError(f"{label} cannot exceed {limit} characters")


class DocumentWriter:
    """Store caller-prepared chunks and maintain their indexes transactionally."""

    def __init__(self, index_writer: DocumentIndexer, embedder: BgeEmbedder) -> None:
        self._index_writer = index_writer
        self._embedder = embedder

    @staticmethod
    def _validate_chunks(chunks: Sequence[ChunkInput], title: str) -> list[ChunkInput]:
        if isinstance(chunks, (str, bytes)):
            raise TypeError("chunks must be a sequence of ChunkInput")
        inputs = list(chunks)
        if not inputs:
            raise EmptyDocumentError(title)
        if not all(isinstance(item, ChunkInput) for item in inputs):
            raise TypeError("chunks must contain only ChunkInput values")
        return inputs

    @staticmethod
    async def _require_active_kb(session: AsyncSession, kb_slug: str) -> KnowledgeBase:
        kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
        if kb is None:
            raise KBNotFoundError(kb_slug)
        if kb.status != "active":
            raise KBArchivedError(kb_slug)
        return kb

    @staticmethod
    async def _lock_active_kb(session: AsyncSession, kb_slug: str) -> KnowledgeBase:
        kb = await lock_and_get_kb(session, kb_slug=kb_slug)
        if kb is None:
            raise KBNotFoundError(kb_slug)
        if kb.status != "active":
            raise KBArchivedError(kb_slug)
        return kb

    async def _observe_source(
        self, session: AsyncSession, kb: KnowledgeBase, source_uri: str
    ) -> ObservedState:
        doc = await session.scalar(
            select(Document).where(Document.kb_id == kb.id, Document.source_uri == source_uri)
        )
        await require_index_model(session)
        return (doc.doc_version if doc is not None else None, kb.active_index_version_id)

    async def _observe_document(
        self, session: AsyncSession, kb: KnowledgeBase, doc_id: int
    ) -> ObservedState:
        doc = await require_active_document(session, kb, doc_id)
        await require_index_model(session)
        return (doc.doc_version, kb.active_index_version_id)

    async def _write_with_retry(
        self,
        kb_slug: str,
        *,
        texts: list[str],
        observe: Observe,
        write: WriteDocument,
    ) -> DocumentInfo:
        """Encode outside any transaction, then commit only if nothing changed."""
        async with kb_write_lock(kb_slug):
            for _ in range(MAX_WRITE_ATTEMPTS):
                async with get_session() as session:
                    kb = await self._require_active_kb(session, kb_slug)
                    state = await observe(session, kb)
                vectors = await self._embedder.embed_chunks(texts)
                try:
                    async with get_session() as session, session.begin():
                        kb = await self._lock_active_kb(session, kb_slug)
                        current = await observe(session, kb)
                        if current != state:
                            raise StaleWriteError
                        return await write(session, kb, vectors)
                except StaleWriteError:
                    continue
        raise InvalidOperationError(
            f"Document write to '{kb_slug}' kept conflicting with concurrent changes"
        )

    async def _replace_chunks(
        self,
        session: AsyncSession,
        kb: KnowledgeBase,
        doc: Document,
        chunks: list[ChunkInput],
        vectors: list[list[float]],
    ) -> None:
        await self._index_writer.remove_document_index(session, doc.id)
        await session.execute(delete(Chunk).where(Chunk.doc_id == doc.id))
        rows = await session.scalars(
            insert(Chunk).returning(Chunk),
            [
                {
                    "doc_id": doc.id,
                    "ordinal": ordinal,
                    "section_path": item.section_path,
                    "page_no": item.page_no,
                    "content": item.content,
                }
                for ordinal, item in enumerate(chunks)
            ],
        )
        ordered = sorted(rows, key=lambda row: row.ordinal)
        version = await ensure_active_index(session, kb)
        await self._index_writer.index_chunks(
            session,
            kb_id=doc.kb_id,
            version=version,
            chunk_ids=[row.id for row in ordered],
            vectors=vectors,
        )

    async def add_document(
        self,
        kb_slug: str,
        *,
        title: str,
        chunks: Sequence[ChunkInput],
        source_uri: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        """Store ordered chunks. A repeated source URI replaces that document."""
        inputs = self._validate_chunks(chunks, title)
        uri = source_uri or f"chunks://{uuid4().hex}"

        async def write(
            session: AsyncSession, kb: KnowledgeBase, vectors: list[list[float]]
        ) -> DocumentInfo:
            return await self.upsert_document_by_source(
                session,
                kb,
                title=title,
                chunks=inputs,
                vectors=vectors,
                source_uri=uri,
                metadata=metadata,
            )

        return await self._write_with_retry(
            kb_slug,
            texts=[item.content for item in inputs],
            observe=lambda session, kb: self._observe_source(session, kb, uri),
            write=write,
        )

    async def upsert_document_by_source(
        self,
        session: AsyncSession,
        kb: KnowledgeBase,
        *,
        title: str,
        chunks: list[ChunkInput],
        vectors: list[list[float]],
        source_uri: str,
        metadata: dict[str, Any] | None,
    ) -> DocumentInfo:
        """Insert or replace a document by its source URI in the caller's transaction."""
        _require_length(title, 512, "Document title")
        _require_length(source_uri, 512, "Document source URI")
        doc = await session.scalar(
            select(Document).where(Document.kb_id == kb.id, Document.source_uri == source_uri)
        )
        if doc is None:
            doc = Document(kb_id=kb.id, source_uri=source_uri, title=title, status="active")
            session.add(doc)
            await session.flush()
        else:
            doc.title = title
            doc.status = "active"
            doc.doc_version += 1
        if metadata is not None:
            doc.metadata_json = dict(metadata)
        kb.doc_revision += 1
        await self._replace_chunks(session, kb, doc, chunks, vectors)
        await session.flush()
        return to_document_info(doc, kb.slug, len(chunks))

    async def update_document(
        self,
        kb_slug: str,
        doc_id: int,
        *,
        title: str | None = None,
        chunks: Sequence[ChunkInput] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        """Update a document by ID. Supplying chunks replaces the whole ordered sequence."""
        inputs = self._validate_chunks(chunks, title or str(doc_id)) if chunks is not None else None
        if inputs is None:
            return await self._update_document_metadata(
                kb_slug, doc_id, title=title, metadata=metadata
            )

        async def write(
            session: AsyncSession, kb: KnowledgeBase, vectors: list[list[float]]
        ) -> DocumentInfo:
            doc = await require_active_document(session, kb, doc_id)
            if title is not None:
                _require_length(title, 512, "Document title")
                doc.title = title
            if metadata is not None:
                doc.metadata_json = dict(metadata)
            await self._replace_chunks(session, kb, doc, inputs, vectors)
            kb.doc_revision += 1
            doc.doc_version += 1
            await session.flush()
            return to_document_info(doc, kb_slug, len(inputs))

        return await self._write_with_retry(
            kb_slug,
            texts=[item.content for item in inputs],
            observe=lambda session, kb: self._observe_document(session, kb, doc_id),
            write=write,
        )

    async def _update_document_metadata(
        self,
        kb_slug: str,
        doc_id: int,
        *,
        title: str | None,
        metadata: dict[str, Any] | None,
    ) -> DocumentInfo:
        async with get_session() as session:
            kb = await self._lock_active_kb(session, kb_slug)
            doc = await require_active_document(session, kb, doc_id)
            if title is not None:
                _require_length(title, 512, "Document title")
                doc.title = title
            if metadata is not None:
                doc.metadata_json = dict(metadata)
            if title is not None or metadata is not None:
                doc.doc_version += 1
            count = await count_chunks(session, doc_id)
            await session.flush()
            result = to_document_info(doc, kb_slug, count)
            await session.commit()
            return result

    async def remove_document(self, kb_slug: str, doc_id: int) -> bool:
        async with get_session() as session:
            kb = await self._lock_active_kb(session, kb_slug)
            doc = await require_active_document(session, kb, doc_id)
            await self._index_writer.remove_document_index(session, doc.id)
            await session.delete(doc)
            kb.doc_revision += 1
            await session.commit()
            return True
