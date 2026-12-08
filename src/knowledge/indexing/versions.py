from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..embedder import DIMENSION, MODEL_ID, MODEL_REVISION
from ..errors import InvalidOperationError, KBNotFoundError
from ..storage.database import get_session, resolve_storage_backend
from ..storage.tables import IndexEntry, IndexMeta, IndexVersion, KnowledgeBase, utcnow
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
        raise InvalidOperationError(
            "Stored indexes use an unsupported embedding model. "
            "Migrate the database and rebuild every knowledge base with rebuild_kb."
        )


async def read_active_index(session: AsyncSession, kb: KnowledgeBase) -> IndexVersion | None:
    """Read the active index version without locking, if the base has one."""
    if kb.active_index_version_id is None:
        return None
    ver = await session.get(IndexVersion, kb.active_index_version_id)
    return ver if ver is not None and ver.status == "active" else None


async def ensure_active_index(
    session: AsyncSession,
    kb: KnowledgeBase,
) -> IndexVersion:
    ver = await read_active_index(session, kb)
    if ver is not None:
        return ver

    return await create_index_version(session, kb, active=True)


async def create_index_version(
    session: AsyncSession,
    kb: KnowledgeBase,
    *,
    active: bool = False,
) -> IndexVersion:
    await require_index_model(session)

    max_ver = await session.scalar(
        select(func.max(IndexVersion.version_no)).where(IndexVersion.kb_id == kb.id)
    )
    ver = IndexVersion(
        kb_id=kb.id,
        version_no=int(max_ver or 0) + 1,
        base_doc_revision=kb.doc_revision,
        status="active" if active else "building",
        activated_at=utcnow() if active else None,
    )
    session.add(ver)
    await session.flush()

    backend = await resolve_storage_backend()
    await backend.ensure_index_version_storage(session, ver.id, DIMENSION)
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
                    select(IndexVersion)
                    .where(IndexVersion.kb_id == kb.id)
                    .order_by(IndexVersion.version_no.desc())
                )
            ).all()
        )
        return [
            IndexVersionInfo(
                id=v.id,
                kb_id=v.kb_id,
                version_no=v.version_no,
                base_doc_revision=v.base_doc_revision,
                status=v.status,
                created_at=v.created_at,
                activated_at=v.activated_at,
            )
            for v in vers
        ]


async def activate_index_version(
    session: AsyncSession, kb: KnowledgeBase, version: IndexVersion
) -> None:
    previous_id = kb.active_index_version_id
    version.status = "active"
    version.activated_at = utcnow()
    kb.active_index_version_id = version.id
    if previous_id is None or previous_id == version.id:
        return

    previous = await session.get(IndexVersion, previous_id)
    if previous is None:
        return
    backend = await resolve_storage_backend()
    await backend.drop_index_version_storage(session, previous.id)
    await session.execute(delete(IndexEntry).where(IndexEntry.index_version_id == previous.id))
    await session.delete(previous)
