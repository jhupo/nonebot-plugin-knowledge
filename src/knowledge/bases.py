from typing import Any

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from .errors import (
    InvalidOperationError,
    KBAlreadyExistsError,
    KBArchivedError,
    KBNotFoundError,
)
from .i18n import Lang
from .indexing.versions import clear_indexes
from .storage.database import get_session, lock_and_get_kb
from .storage.tables import Chunk, Document, KnowledgeBase
from .types import KnowledgeBaseInfo


def require_active_kb(kb: KnowledgeBase | None, slug: str) -> KnowledgeBase:
    if kb is None:
        raise KBNotFoundError(slug)
    if kb.status != "active":
        raise KBArchivedError(kb.slug)
    return kb


def matches_metadata(actual: dict[str, Any], expected: dict[str, Any] | None) -> bool:
    if not expected:
        return True
    for k, v in expected.items():
        if k not in actual or actual[k] != v:
            return False
    return True


def _select_kb_with_counts():
    active_documents = Document.status == "active"
    documents = (
        select(func.count(Document.id))
        .where(Document.kb_id == KnowledgeBase.id, active_documents)
        .correlate(KnowledgeBase)
        .scalar_subquery()
    )
    chunks = (
        select(func.count(Chunk.id))
        .join(Document, Document.id == Chunk.doc_id)
        .where(
            Document.kb_id == KnowledgeBase.id,
            active_documents,
        )
        .correlate(KnowledgeBase)
        .scalar_subquery()
    )
    return select(KnowledgeBase, documents, chunks)


def _to_kb_info(kb: KnowledgeBase, doc_count: int, chunk_count: int) -> KnowledgeBaseInfo:
    return KnowledgeBaseInfo(
        id=kb.id,
        slug=kb.slug,
        name=kb.name,
        description=kb.description,
        status=kb.status,
        active_index_version_id=kb.active_index_version_id,
        metadata=dict(kb.metadata_json or {}),
        doc_revision=kb.doc_revision,
        doc_count=doc_count,
        chunk_count=chunk_count,
        created_at=kb.created_at,
        updated_at=kb.updated_at,
    )


async def insert_knowledge_base(session: AsyncSession, kb: KnowledgeBase) -> None:
    """Insert in the caller's transaction and translate a conflicting slug."""
    if await lock_and_get_kb(session, kb_slug=kb.slug) is not None:
        raise KBAlreadyExistsError(kb.slug)
    try:
        async with session.begin_nested():
            session.add(kb)
            await session.flush()
    except IntegrityError as exc:
        if await session.scalar(select(KnowledgeBase.id).where(KnowledgeBase.slug == kb.slug)) is not None:
            raise KBAlreadyExistsError(kb.slug) from exc
        raise


async def create_kb(
    kb_slug: str,
    *,
    name: str | None = None,
    description: str = "",
    metadata: dict[str, Any] | None = None,
) -> KnowledgeBaseInfo:
    clean_slug = kb_slug.strip()
    if not clean_slug:
        raise InvalidOperationError(Lang.nbp_knowledge.validation.empty_slug())
    if len(clean_slug) > 128:
        raise InvalidOperationError(Lang.nbp_knowledge.validation.slug_length())
    clean_name = (name or clean_slug).strip()
    if len(clean_name) > 256:
        raise InvalidOperationError(Lang.nbp_knowledge.validation.name_length())

    async with get_session() as session, session.begin():
        kb = KnowledgeBase(
            slug=clean_slug,
            name=clean_name,
            description=description,
            status="active",
            metadata_json=dict(metadata or {}),
            doc_revision=0,
        )
        await insert_knowledge_base(session, kb)
        row = (
            await session.execute(
                _select_kb_with_counts()
                .where(KnowledgeBase.slug == clean_slug)
                .execution_options(populate_existing=True)
            )
        ).one()
        return _to_kb_info(*row)


async def get_kb(kb_slug: str) -> KnowledgeBaseInfo | None:
    async with get_session() as session:
        row = (await session.execute(_select_kb_with_counts().where(KnowledgeBase.slug == kb_slug))).one_or_none()
        return _to_kb_info(*row) if row is not None else None


async def list_kbs(
    *,
    metadata_filter: dict[str, Any] | None = None,
    include_archived: bool = False,
) -> list[KnowledgeBaseInfo]:
    stmt = _select_kb_with_counts().order_by(KnowledgeBase.slug)
    if not include_archived:
        stmt = stmt.where(KnowledgeBase.status == "active")
    async with get_session() as session:
        return [
            _to_kb_info(kb, documents, chunks)
            for kb, documents, chunks in await session.execute(stmt)
            if matches_metadata(kb.metadata_json or {}, metadata_filter)
        ]


async def update_kb(
    kb_slug: str,
    *,
    name: str | None = None,
    description: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> KnowledgeBaseInfo:
    async with get_session() as session:
        kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
        if kb is None:
            raise KBNotFoundError(kb_slug)
        if name is not None:
            kb.name = name.strip()
            if len(kb.name) > 256:
                raise InvalidOperationError(Lang.nbp_knowledge.validation.name_length())
        if description is not None:
            kb.description = description
        if metadata is not None:
            kb.metadata_json = dict(metadata)
        await session.commit()
        row = (await session.execute(_select_kb_with_counts().where(KnowledgeBase.slug == kb_slug))).one()
        return _to_kb_info(*row)


async def delete_kb(kb_slug: str, *, purge: bool = False) -> None:
    async with get_session() as session:
        kb = await lock_and_get_kb(session, kb_slug=kb_slug)
        if kb is None:
            raise KBNotFoundError(kb_slug)
        if not purge:
            kb.status = "archived"
            await session.commit()
            return

        await clear_indexes(session, kb)
        await session.delete(kb)
        await session.commit()


async def restore_kb(kb_slug: str) -> KnowledgeBaseInfo:
    async with get_session() as session:
        kb = await lock_and_get_kb(session, kb_slug=kb_slug)
        if kb is None:
            raise KBNotFoundError(kb_slug)
        kb.status = "active"
        await session.commit()
        row = (await session.execute(_select_kb_with_counts().where(KnowledgeBase.slug == kb_slug))).one()
        return _to_kb_info(*row)
