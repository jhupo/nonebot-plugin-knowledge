from collections.abc import Sequence
from typing import Any
from uuid import uuid4

from sqlalchemy import delete, insert, select
from sqlalchemy.ext.asyncio import AsyncSession
from tarina.lang.model import LangItem

from . import vector
from .bases import require_active_kb
from .document_reads import count_chunks, require_active_document, to_document_info
from .embedder import BgeEmbedder
from .errors import EmptyDocumentError, InvalidOperationError
from .i18n import Lang
from .indexing.versions import ensure_active_index, require_index_model, require_unindexed
from .indexing.writer import index_chunks, remove_document_index
from .storage.database import get_session, lock_and_get_kb
from .storage.tables import Chunk, Document, IndexVersion, KnowledgeBase
from .types import ChunkInput, DocumentInfo


def _require_length(value: str, limit: int, message: LangItem) -> None:
    if len(value) > limit:
        raise InvalidOperationError(message(limit=limit))


class DocumentWriter:
    """Store caller-prepared chunks and maintain their indexes transactionally."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self._embedder = embedder

    @staticmethod
    def _validate_chunks(chunks: Sequence[ChunkInput], title: str) -> list[ChunkInput]:
        if isinstance(chunks, (str, bytes)):
            raise TypeError(Lang.nbp_knowledge.validation.chunk_sequence())
        inputs = list(chunks)
        if not inputs:
            raise EmptyDocumentError(title)
        if not all(isinstance(item, ChunkInput) for item in inputs):
            raise TypeError(Lang.nbp_knowledge.validation.chunk_type())
        return inputs

    async def _embed(self, slug: str, chunks: list[ChunkInput], doc_id: int | None = None) -> list[list[float]]:
        async with get_session() as session:
            kb = require_active_kb(
                await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == slug)),
                slug,
            )
            if doc_id is not None:
                await require_active_document(session, kb, doc_id)
            if vector.store is None:
                await require_unindexed(session, kb)
                return []
            await require_index_model(session)
        return await self._embedder.embed_chunks([chunk.content for chunk in chunks])

    @staticmethod
    async def _lock_active_kb(session: AsyncSession, slug: str) -> KnowledgeBase:
        return require_active_kb(await lock_and_get_kb(session, kb_slug=slug), slug)

    async def _replace_chunks(
        self,
        session: AsyncSession,
        version: IndexVersion | None,
        doc: Document,
        chunks: list[ChunkInput],
        vectors: list[list[float]],
    ) -> None:
        if version is not None:
            await remove_document_index(session, doc.id)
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
        if version is None:
            return
        ordered = sorted(rows, key=lambda row: row.ordinal)
        await index_chunks(
            session,
            doc_id=doc.id,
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
        replace: bool = True,
    ) -> DocumentInfo:
        """Replace repeated source URIs unless replace=False requires a new document."""
        inputs = self._validate_chunks(chunks, title)
        uri = source_uri or f"chunks://{uuid4().hex}"

        vectors = await self._embed(kb_slug, inputs)
        async with get_session() as session, session.begin():
            kb = await self._lock_active_kb(session, kb_slug)
            return await self.upsert_document_by_source(
                session,
                kb,
                title=title,
                chunks=inputs,
                vectors=vectors,
                source_uri=uri,
                replace=replace,
                metadata=metadata,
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
        replace: bool = True,
    ) -> DocumentInfo:
        """Insert or replace a document by its source URI in the caller's transaction."""
        _require_length(title, 512, Lang.nbp_knowledge.validation.title_length)
        _require_length(source_uri, 512, Lang.nbp_knowledge.validation.uri_length)
        version = await ensure_active_index(session, kb)
        doc = await session.scalar(select(Document).where(Document.kb_id == kb.id, Document.source_uri == source_uri))
        if doc is None:
            doc = Document(kb_id=kb.id, source_uri=source_uri, title=title, status="active")
            session.add(doc)
            await session.flush()
        else:
            if not replace:
                raise InvalidOperationError(Lang.nbp_knowledge.archive.duplicate_source(slug=kb.slug))
            doc.title = title
            doc.status = "active"
            doc.doc_version += 1
        if metadata is not None:
            doc.metadata_json = dict(metadata)
        kb.doc_revision += 1
        await self._replace_chunks(session, version, doc, chunks, vectors)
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
        expected_version: int | None = None,
    ) -> DocumentInfo:
        """Replace supplied fields, rejecting stale writes when expected_version is given."""
        inputs = self._validate_chunks(chunks, title or str(doc_id)) if chunks is not None else None
        vectors = await self._embed(kb_slug, inputs, doc_id) if inputs is not None else []
        async with get_session() as session, session.begin():
            kb = await self._lock_active_kb(session, kb_slug)
            doc = await require_active_document(session, kb, doc_id)
            if expected_version is not None and doc.doc_version != expected_version:
                raise InvalidOperationError(Lang.nbp_knowledge.error.document_changed(doc_id=doc_id))
            if title is not None:
                _require_length(title, 512, Lang.nbp_knowledge.validation.title_length)
                doc.title = title
            if metadata is not None:
                doc.metadata_json = dict(metadata)
            if inputs is not None:
                version = await ensure_active_index(session, kb)
                await self._replace_chunks(session, version, doc, inputs, vectors)
                kb.doc_revision += 1
                count = len(inputs)
            else:
                count = await count_chunks(session, doc_id)
            if inputs is not None or title is not None or metadata is not None:
                doc.doc_version += 1
            await session.flush()
            return to_document_info(doc, kb_slug, count)

    async def remove_document(self, kb_slug: str, doc_id: int) -> None:
        async with get_session() as session:
            kb = await self._lock_active_kb(session, kb_slug)
            doc = await require_active_document(session, kb, doc_id)
            if vector.store is None:
                await require_unindexed(session, kb)
            else:
                await remove_document_index(session, doc.id)
            await session.delete(doc)
            kb.doc_revision += 1
            await session.commit()
