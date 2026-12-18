from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..embedder import BgeEmbedder
from ..errors import InvalidOperationError, JobNotFoundError
from ..i18n import Lang
from ..storage.database import get_session, lock_and_get_kb
from ..storage.tables import (
    Chunk,
    Document,
    IndexEntry,
    IndexVersion,
    Job,
    KnowledgeBase,
)
from .versions import activate_index_version, require_index_model
from .writer import index_chunks

MAX_WRITE_ATTEMPTS = 3


class StaleWriteError(Exception):
    """The source chunks changed during inference."""


PendingChunks = list[tuple[int, str]]
PendingDocument = tuple[int, PendingChunks]


def _missing_entry(version_id: int):
    return (
        ~select(IndexEntry.id)
        .where(
            IndexEntry.index_version_id == version_id,
            IndexEntry.text_chunk_id == Chunk.id,
        )
        .exists()
    )


class IndexRebuilder:
    """Fill a target index from immutable source chunks and atomically activate it."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self._embedder = embedder

    @staticmethod
    async def _pending_chunks(session: AsyncSession, doc_id: int, version_id: int) -> PendingChunks:
        rows = await session.execute(
            select(Chunk.id, Chunk.content)
            .where(Chunk.doc_id == doc_id, _missing_entry(version_id))
            .order_by(Chunk.ordinal)
        )
        return [(chunk_id, content) for chunk_id, content in rows]

    @staticmethod
    async def _pending_documents(session: AsyncSession, kb_id: int, version_id: int) -> list[PendingDocument]:
        doc_ids = await session.scalars(
            select(Document.id)
            .where(
                Document.kb_id == kb_id,
                Document.status == "active",
                select(Chunk.id).where(Chunk.doc_id == Document.id, _missing_entry(version_id)).exists(),
            )
            .order_by(Document.id)
        )
        pending: list[PendingDocument] = []
        for doc_id in doc_ids:
            chunks = await IndexRebuilder._pending_chunks(session, doc_id, version_id)
            if chunks:
                pending.append((doc_id, chunks))
        return pending

    @staticmethod
    async def _require_target(session: AsyncSession, job_id: str, version_id: int) -> tuple[Job, IndexVersion]:
        job = await session.get(Job, job_id)
        version = await session.get(IndexVersion, version_id)
        if (
            job is None
            or job.status != "running"
            or job.target_index_version_id != version_id
            or version is None
            or version.status != "building"
            or version.kb_id != job.kb_id
        ):
            raise InvalidOperationError(Lang.nbp_knowledge.index.target_missing(job_id=job_id))
        return job, version

    async def _index_document(
        self,
        job_id: str,
        kb_id: int,
        version_id: int,
        doc_id: int,
        done: int,
        total_docs: int,
    ) -> None:
        for _ in range(MAX_WRITE_ATTEMPTS):
            async with get_session() as session:
                doc = await session.get(Document, doc_id)
                if doc is None or doc.kb_id != kb_id or doc.status != "active":
                    return
                pending = await self._pending_chunks(session, doc_id, version_id)
            vectors = await self._embedder.embed_chunks([content for _, content in pending])
            try:
                async with get_session() as session, session.begin():
                    await lock_and_get_kb(session, kb_id=kb_id)
                    job, version = await self._require_target(session, job_id, version_id)
                    doc = await session.get(Document, doc_id)
                    if doc is not None and doc.kb_id == kb_id and doc.status == "active":
                        if await self._pending_chunks(session, doc_id, version_id) != pending:
                            raise StaleWriteError
                        await index_chunks(
                            session,
                            doc_id=doc_id,
                            version=version,
                            chunk_ids=[chunk_id for chunk_id, _ in pending],
                            vectors=vectors,
                        )
                    job.done_docs, job.total_docs = done, total_docs
                return
            except StaleWriteError:
                continue
        raise InvalidOperationError(Lang.nbp_knowledge.index.rebuild_conflict(job_id=job_id))

    async def run(self, job_id: str) -> None:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None or job.target_index_version_id is None:
                raise JobNotFoundError(job_id)
            kb_id = job.kb_id
            version_id = job.target_index_version_id
            await self._require_target(session, job_id, version_id)
            await require_index_model(session)
            progress = list(
                await session.execute(
                    select(
                        Document.id,
                        select(Chunk.id).where(Chunk.doc_id == Document.id, _missing_entry(version_id)).exists(),
                    )
                    .where(Document.kb_id == kb_id, Document.status == "active")
                    .order_by(Document.id)
                )
            )
        pending = [doc_id for doc_id, missing in progress if missing]
        completed = len(progress) - len(pending)
        for done, doc_id in enumerate(pending, completed + 1):
            await self._index_document(job_id, kb_id, version_id, doc_id, done, len(progress))

        await self._activate(job_id, kb_id, version_id)

    async def _activate(self, job_id: str, kb_id: int, version_id: int) -> None:
        for _ in range(MAX_WRITE_ATTEMPTS):
            async with get_session() as session:
                kb = await session.get(KnowledgeBase, kb_id)
                _, version = await self._require_target(session, job_id, version_id)
                if kb is None:
                    raise InvalidOperationError(Lang.nbp_knowledge.index.target_missing(job_id=job_id))
                await require_index_model(session)
                stale = kb.doc_revision != version.base_doc_revision
                pending = await self._pending_documents(session, kb_id, version_id) if stale else []
            vectors = [await self._embedder.embed_chunks([content for _, content in chunks]) for _, chunks in pending]
            try:
                async with get_session() as session, session.begin():
                    kb = await lock_and_get_kb(session, kb_id=kb_id)
                    job, version = await self._require_target(session, job_id, version_id)
                    if kb is None:
                        raise InvalidOperationError(Lang.nbp_knowledge.index.target_missing(job_id=job_id))
                    if kb.doc_revision != version.base_doc_revision:
                        if await self._pending_documents(session, kb_id, version_id) != pending:
                            raise StaleWriteError
                        for (doc_id, chunks), rows in zip(pending, vectors, strict=True):
                            await index_chunks(
                                session,
                                doc_id=doc_id,
                                version=version,
                                chunk_ids=[chunk_id for chunk_id, _ in chunks],
                                vectors=rows,
                            )
                        version.base_doc_revision = kb.doc_revision
                    await activate_index_version(session, kb, version)
                    count = await session.scalar(
                        select(func.count(Document.id)).where(Document.kb_id == kb.id, Document.status == "active")
                    )
                    job.done_docs = job.total_docs = count
                    job.status = "succeeded"
                    job.error_message = None
                return
            except StaleWriteError:
                continue
        raise InvalidOperationError(Lang.nbp_knowledge.index.rebuild_conflict(job_id=job_id))
