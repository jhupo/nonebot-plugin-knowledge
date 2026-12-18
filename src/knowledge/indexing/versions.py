from sqlalchemy import delete, func, select, update
from sqlalchemy.ext.asyncio import AsyncSession

from .. import vector
from ..config import plugin_config
from ..embedder import DIMENSION, MODEL_ID, MODEL_REVISION
from ..errors import InvalidOperationError, JobConflictError, KBNotFoundError, VectorExtensionNotEnabledError
from ..i18n import Lang
from ..storage.database import connection, get_session, lock_and_get_kb
from ..storage.tables import (
    Document,
    IndexEntry,
    IndexMeta,
    IndexVersion,
    Job,
    KnowledgeBase,
    utcnow,
)
from ..types import IndexVersionInfo


async def init_index_meta() -> None:
    """Record the embedding model of this database when nothing recorded it yet."""
    async with get_session() as session, session.begin():
        if await session.get(IndexMeta, 1) is None:
            session.add(
                IndexMeta(
                    id=1,
                    model_name=MODEL_ID,
                    revision=MODEL_REVISION,
                    dimension=DIMENSION,
                )
            )


async def require_index_model(session: AsyncSession) -> None:
    """Reject stored indexes that were built with another embedding model."""
    meta = await session.get(IndexMeta, 1)
    if meta is None or (meta.model_name, meta.revision, meta.dimension) != (
        MODEL_ID,
        MODEL_REVISION,
        DIMENSION,
    ):
        raise InvalidOperationError(Lang.nbp_knowledge.index.model_mismatch())


async def require_unindexed(session: AsyncSession, kb: KnowledgeBase) -> None:
    if (
        kb.active_index_version_id is not None
        or await session.scalar(select(IndexVersion.id).where(IndexVersion.kb_id == kb.id).limit(1)) is not None
    ):
        raise VectorExtensionNotEnabledError()


async def ensure_active_index(session: AsyncSession, kb: KnowledgeBase) -> IndexVersion | None:
    """Only an empty base can initialize an index without a full rebuild."""
    if vector.store is None:
        await require_unindexed(session, kb)
        return None
    if kb.active_index_version_id is not None:
        version = await session.get(IndexVersion, kb.active_index_version_id)
        if version is not None and version.kb_id == kb.id and version.status == "active":
            await require_index_model(session)
            return version
    elif not await session.scalar(select(select(Document.id).where(Document.kb_id == kb.id).exists())):
        return await create_index_version(session, kb, active=True)
    raise InvalidOperationError(Lang.nbp_knowledge.index.rebuild_required(slug=kb.slug))


async def create_index_version(
    session: AsyncSession,
    kb: KnowledgeBase,
    *,
    active: bool = False,
) -> IndexVersion:
    backend = vector.require_store()
    await require_index_model(session)

    max_ver = await session.scalar(select(func.max(IndexVersion.version_no)).where(IndexVersion.kb_id == kb.id))
    ver = IndexVersion(
        kb_id=kb.id,
        extension=backend.name,
        encoding=plugin_config.knowledge_vector_encoding,
        version_no=int(max_ver or 0) + 1,
        base_doc_revision=kb.doc_revision,
        status="active" if active else "building",
        activated_at=utcnow() if active else None,
    )
    session.add(ver)
    await session.flush()

    await backend.create_index(await connection(session), vector.index_for(ver))
    if active:
        kb.active_index_version_id = ver.id
    return ver


async def list_index_versions(kb_slug: str) -> list[IndexVersionInfo]:
    async with get_session() as session:
        kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
        if kb is None:
            raise KBNotFoundError(kb_slug)
        vers = list(
            (
                await session.scalars(
                    select(IndexVersion).where(IndexVersion.kb_id == kb.id).order_by(IndexVersion.version_no.desc())
                )
            ).all()
        )
        return [
            IndexVersionInfo(
                id=v.id,
                kb_id=v.kb_id,
                version_no=v.version_no,
                extension=v.extension,
                encoding=v.encoding,
                base_doc_revision=v.base_doc_revision,
                status=v.status,
                created_at=v.created_at,
                activated_at=v.activated_at,
            )
            for v in vers
        ]


async def activate_index_version(session: AsyncSession, kb: KnowledgeBase, version: IndexVersion) -> None:
    previous_id = kb.active_index_version_id
    version.status = "active"
    version.activated_at = utcnow()
    kb.active_index_version_id = version.id
    if previous_id is None or previous_id == version.id:
        return

    previous = await session.get(IndexVersion, previous_id)
    if previous is None:
        return
    await vector.require_store().drop_index(await connection(session), vector.index_for(previous))
    await session.execute(delete(IndexEntry).where(IndexEntry.index_version_id == previous.id))
    await session.delete(previous)


async def clear_indexes(session: AsyncSession, kb: KnowledgeBase) -> None:
    versions = list(await session.scalars(select(IndexVersion).where(IndexVersion.kb_id == kb.id)))
    if not versions:
        return
    backend = vector.require_store()
    active = await session.scalar(select(Job.id).where(Job.kb_id == kb.id, Job.status.in_(["queued", "running"])))
    if active:
        raise JobConflictError(kb.slug, active)
    for version in versions:
        if version.status != "cancelled":
            await backend.drop_index(await connection(session), vector.index_for(version))
    await session.execute(update(Job).where(Job.kb_id == kb.id).values(target_index_version_id=None))
    await session.execute(delete(IndexVersion).where(IndexVersion.kb_id == kb.id))
    kb.active_index_version_id = None


async def drop_index(kb_slug: str) -> None:
    """Remove all vector versions, preserving source documents and job history."""
    vector.require_store()
    async with get_session() as session, session.begin():
        kb = await lock_and_get_kb(session, kb_slug=kb_slug)
        if kb is None:
            raise KBNotFoundError(kb_slug)
        await clear_indexes(session, kb)
