from typing import Any

from nonebot import require
from sqlalchemy import func, select

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from ..config import Config
from ..exceptions import (
    EmbedderConfigError,
    InvalidOperationError,
    KBAlreadyExistsError,
    KBNotFoundError,
)
from ..schemas import IndexVersionInfo, KBInfo
from ..storage.base import resolve_storage_backend
from ..storage.models import Chunk, Document, IndexVersion, KnowledgeBase


def matches_metadata(actual: dict[str, Any], expected: dict[str, Any] | None) -> bool:
    if not expected:
        return True
    for k, v in expected.items():
        if actual.get(k) != v:
            return False
    return True


class KBService:
    """Knowledge base lifecycle, metadata filtering, and index version inspection."""

    def __init__(self, config: Config) -> None:
        self.config = config

    async def _to_kb_info(self, session: Any, kb: KnowledgeBase) -> KBInfo:
        doc_count = int(
            (
                await session.scalar(
                    select(func.count(Document.id)).where(
                        Document.kb_id == kb.id,
                        Document.status == "active",
                    )
                )
            )
            or 0
        )
        chunk_count = 0
        active_dim: int | None = None
        if kb.active_index_version_id is not None:
            ver = await session.get(IndexVersion, kb.active_index_version_id)
            if ver is not None:
                active_dim = ver.dimension
            chunk_count = int(
                (
                    await session.scalar(
                        select(func.count(Chunk.id))
                        .join(Document, Document.id == Chunk.doc_id)
                        .where(
                            Chunk.kb_id == kb.id,
                            Chunk.index_version_id == kb.active_index_version_id,
                            Document.status == "active",
                        )
                    )
                )
                or 0
            )
        return KBInfo(
            id=kb.id,
            slug=kb.slug,
            name=kb.name,
            description=kb.description,
            status=kb.status,
            embedder_profile=kb.embedder_profile,
            active_index_version_id=kb.active_index_version_id,
            active_dimension=active_dim,
            chunk_max_tokens=kb.chunk_max_tokens,
            chunk_overlap_tokens=kb.chunk_overlap_tokens,
            chunk_delimiter=kb.chunk_delimiter,
            sync_dir=kb.sync_dir,
            metadata=dict(kb.metadata_json or {}),
            doc_revision=kb.doc_revision,
            doc_count=doc_count,
            chunk_count=chunk_count,
            created_at=kb.created_at,
            updated_at=kb.updated_at,
        )

    async def create_kb(
        self,
        slug: str,
        *,
        name: str | None = None,
        description: str = "",
        embedder: str | None = None,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        chunk_delimiter: str | None = None,
        sync_dir: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KBInfo:
        clean_slug = slug.strip()
        if not clean_slug:
            raise InvalidOperationError("Knowledge base slug cannot be empty")

        try:
            profile_key, emb_cfg = self.config.get_embedder_config(embedder)
        except KeyError as exc:
            raise EmbedderConfigError(embedder or "") from exc

        eff_max = chunk_max_tokens or emb_cfg.chunk_max_tokens
        eff_overlap = (
            chunk_overlap_tokens
            if chunk_overlap_tokens is not None
            else emb_cfg.chunk_overlap_tokens
        )
        if eff_overlap >= eff_max:
            raise InvalidOperationError(
                "chunk_overlap_tokens must be smaller than chunk_max_tokens"
            )

        async with get_session() as session:
            existing = await session.scalar(
                select(KnowledgeBase).where(KnowledgeBase.slug == clean_slug)
            )
            if existing is not None:
                raise KBAlreadyExistsError(clean_slug)

            kb = KnowledgeBase(
                slug=clean_slug,
                name=(name or clean_slug).strip(),
                description=description,
                status="active",
                embedder_profile=profile_key,
                chunk_max_tokens=chunk_max_tokens,
                chunk_overlap_tokens=chunk_overlap_tokens,
                chunk_delimiter=chunk_delimiter,
                sync_dir=sync_dir,
                metadata_json=dict(metadata or {}),
                doc_revision=0,
            )
            session.add(kb)
            await session.commit()
            await session.refresh(kb)
            return await self._to_kb_info(session, kb)

    async def get_kb(self, slug: str) -> KBInfo | None:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == slug))
            if kb is None:
                return None
            return await self._to_kb_info(session, kb)

    async def list_kbs(
        self,
        *,
        metadata_filter: dict[str, Any] | None = None,
        include_archived: bool = False,
    ) -> list[KBInfo]:
        async with get_session() as session:
            stmt = select(KnowledgeBase).order_by(KnowledgeBase.slug.asc())
            if not include_archived:
                stmt = stmt.where(KnowledgeBase.status == "active")
            kbs = list((await session.scalars(stmt)).all())
            results: list[KBInfo] = []
            for kb in kbs:
                if matches_metadata(kb.metadata_json or {}, metadata_filter):
                    results.append(await self._to_kb_info(session, kb))
            return results

    async def update_kb(
        self,
        slug: str,
        *,
        name: str | None = None,
        description: str | None = None,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        chunk_delimiter: str | None = None,
        sync_dir: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KBInfo:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == slug))
            if kb is None:
                raise KBNotFoundError(slug)
            if name is not None:
                kb.name = name.strip()
            if description is not None:
                kb.description = description
            if chunk_max_tokens is not None:
                kb.chunk_max_tokens = chunk_max_tokens
            if chunk_overlap_tokens is not None:
                kb.chunk_overlap_tokens = chunk_overlap_tokens
            if chunk_delimiter is not None:
                kb.chunk_delimiter = chunk_delimiter or None
            if sync_dir is not None:
                kb.sync_dir = sync_dir or None
            if metadata is not None:
                kb.metadata_json = dict(metadata)
            await session.commit()
            await session.refresh(kb)
            return await self._to_kb_info(session, kb)

    async def delete_kb(self, slug: str, *, purge: bool = False) -> None:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == slug))
            if kb is None:
                raise KBNotFoundError(slug)
            if not purge:
                kb.status = "archived"
                await session.commit()
                return

            backend = await resolve_storage_backend()
            ver_ids = list(
                (
                    await session.scalars(
                        select(IndexVersion.id).where(IndexVersion.kb_id == kb.id)
                    )
                ).all()
            )
            for ver_id in ver_ids:
                await backend.drop_index_version_storage(session, ver_id)
            await session.delete(kb)
            await session.commit()

    async def list_index_versions(self, kb_slug: str) -> list[IndexVersionInfo]:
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
                    embedder_profile=v.embedder_profile,
                    provider=v.provider,
                    model_name=v.model_name,
                    dimension=v.dimension,
                    base_doc_revision=v.base_doc_revision,
                    status=v.status,
                    created_at=v.created_at,
                    activated_at=v.activated_at,
                )
                for v in vers
            ]
