import time
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from nonebot import logger, require
from sqlalchemy import delete, func, select

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from ..config import Config
from ..embeddings.base import EmbedderManager
from ..exceptions import (
    DocumentNotFoundError,
    EmptyDocumentError,
    InvalidOperationError,
    KBArchivedError,
    KBNotFoundError,
)
from ..ingest import (
    ParsedBlock,
    chunk_blocks,
    compute_sha256,
    deserialize_blocks,
    infer_extension,
    parse_document_blocks,
    prepare_prebuilt_chunks,
    resolve_chunk_bounds,
    serialize_blocks,
)
from ..schemas import DocumentInfo
from ..storage.base import resolve_storage_backend
from ..storage.models import Chunk, Document, IndexVersion, KnowledgeBase, utcnow


class DocumentService:
    """Document loading, parsing, single-document indexing, and CRUD operations."""

    def __init__(self, config: Config, embedders: EmbedderManager) -> None:
        self.config = config
        self.embedders = embedders

    async def _ensure_active_index_version(
        self,
        session: Any,
        kb: KnowledgeBase,
    ) -> IndexVersion:
        if kb.active_index_version_id is not None:
            ver = await session.get(IndexVersion, kb.active_index_version_id)
            if ver is not None and ver.status == "active":
                return ver

        profile_key, emb_cfg = self.config.get_embedder_config(kb.embedder_profile)
        embedder = self.embedders.get(profile_key)
        dim = emb_cfg.dimensions or await embedder.probe_dimension()

        max_ver = await session.scalar(
            select(func.max(IndexVersion.version_no)).where(IndexVersion.kb_id == kb.id)
        )
        ver = IndexVersion(
            kb_id=kb.id,
            version_no=int(max_ver or 0) + 1,
            embedder_profile=profile_key,
            provider=emb_cfg.provider,
            model_name=emb_cfg.model,
            dimension=dim,
            config_snapshot_json={
                "query_prefix": emb_cfg.query_prefix,
                "doc_prefix": emb_cfg.doc_prefix,
                "normalize": emb_cfg.normalize,
                "chunk_max_tokens": kb.chunk_max_tokens or emb_cfg.chunk_max_tokens,
                "chunk_overlap_tokens": (
                    kb.chunk_overlap_tokens
                    if kb.chunk_overlap_tokens is not None
                    else emb_cfg.chunk_overlap_tokens
                ),
            },
            base_doc_revision=kb.doc_revision,
            status="active",
            activated_at=utcnow(),
        )
        session.add(ver)
        await session.flush()

        backend = await resolve_storage_backend()
        await backend.ensure_index_version_storage(session, ver.id, dim)
        kb.active_index_version_id = ver.id
        return ver

    async def _load_source_bytes(
        self,
        content: str | bytes | Path,
        *,
        title: str | None,
        doc_format: str | None,
    ) -> tuple[bytes, str, str, str]:
        if isinstance(content, Path):
            if not content.is_file():
                raise InvalidOperationError(f"File not found: '{content}'")
            raw = content.read_bytes()
            resolved_title = title or content.name
            ext = infer_extension(content.name, doc_format)
            return raw, resolved_title, ext, f"file://{content.resolve().as_posix()}"

        if isinstance(content, bytes):
            resolved_title = title or f"doc_{uuid.uuid4().hex[:8]}"
            ext = infer_extension(resolved_title, doc_format)
            return content, resolved_title, ext, f"bytes://{uuid.uuid4().hex}"

        raw = content.encode("utf-8")
        resolved_title = title or f"note_{uuid.uuid4().hex[:8]}"
        ext = infer_extension(resolved_title, doc_format or "md")
        return raw, resolved_title, ext, f"text://{uuid.uuid4().hex}"

    async def fetch_url_bytes(self, url: str) -> tuple[bytes, str]:
        async with httpx.AsyncClient(follow_redirects=True, timeout=30.0) as client:
            resp = await client.get(url)
            resp.raise_for_status()
            name = Path(resp.url.path).name or "remote_doc.txt"
            return resp.content, name

    async def add_document(
        self,
        kb_slug: str,
        *,
        content: str | bytes | Path,
        title: str | None = None,
        source_uri: str | None = None,
        source_type: str = "file",
        doc_format: str | None = None,
        delimiter: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            kb_delimiter = kb.chunk_delimiter
        effective_delimiter = delimiter if delimiter is not None else kb_delimiter

        raw_bytes, resolved_title, ext, default_uri = await self._load_source_bytes(
            content, title=title, doc_format=doc_format
        )
        blocks = parse_document_blocks(
            raw_bytes, ext=ext, title=resolved_title, delimiter=effective_delimiter
        )
        sha = compute_sha256(raw_bytes)
        return await self.upsert_parsed_document(
            kb_slug,
            title=resolved_title,
            ext=ext,
            source_type=source_type,
            source_uri=source_uri or default_uri,
            content_sha256=sha,
            serialized_blocks=serialize_blocks(blocks),
            metadata=metadata,
        )

    async def add_chunks(
        self,
        kb_slug: str,
        *,
        title: str,
        chunks: Sequence[str | ParsedBlock],
        source_uri: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        """Index caller-pre-chunked blocks directly without secondary text splitting."""
        blocks: list[ParsedBlock] = []
        for item in chunks:
            if isinstance(item, ParsedBlock):
                if item.text.strip():
                    blocks.append(item)
            else:
                text = str(item).strip()
                if text:
                    blocks.append(ParsedBlock(text=text))
        if not blocks:
            raise EmptyDocumentError(title)

        serialized = serialize_blocks(blocks)
        return await self.upsert_parsed_document(
            kb_slug,
            title=title,
            ext="chunks",
            source_type="chunks",
            source_uri=source_uri or f"chunks://{uuid.uuid4().hex}",
            content_sha256=compute_sha256(serialized),
            serialized_blocks=serialized,
            metadata=metadata,
        )

    async def upsert_parsed_document(
        self,
        kb_slug: str,
        *,
        title: str,
        ext: str,
        source_type: str,
        source_uri: str,
        content_sha256: str,
        serialized_blocks: str,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        started = time.perf_counter()
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            if kb.status != "active":
                raise KBArchivedError(kb_slug)

            ver = await self._ensure_active_index_version(session, kb)
            _, emb_cfg = self.config.get_embedder_config(ver.embedder_profile)

            doc = await session.scalar(
                select(Document).where(
                    Document.kb_id == kb.id,
                    Document.source_uri == source_uri,
                )
            )
            if doc is None:
                doc = Document(
                    kb_id=kb.id,
                    source_type=source_type,
                    source_uri=source_uri,
                    title=title,
                    ext=ext,
                    content_sha256=content_sha256,
                    raw_text=serialized_blocks,
                    metadata_json=dict(metadata or {}),
                    status="active",
                    doc_version=1,
                )
                session.add(doc)
                await session.flush()
            else:
                doc.title = title
                doc.ext = ext
                doc.content_sha256 = content_sha256
                doc.raw_text = serialized_blocks
                if metadata is not None:
                    doc.metadata_json = dict(metadata)
                doc.status = "active"
                doc.doc_version += 1

            kb.doc_revision += 1

            chunk_count = await self.index_document_in_session(
                session, kb=kb, doc=doc, ver=ver, emb_cfg=emb_cfg
            )
            await session.commit()
            await session.refresh(doc)
            elapsed_ms = int((time.perf_counter() - started) * 1000)
            logger.info(
                f"[knowledge] indexed doc id={doc.id} kb='{kb_slug}' title='{doc.title}' "
                f"ext='{doc.ext}' chunks={chunk_count} elapsed_ms={elapsed_ms}"
            )
            return DocumentInfo(
                id=doc.id,
                kb_id=doc.kb_id,
                kb_slug=kb_slug,
                source_type=doc.source_type,
                source_uri=doc.source_uri,
                title=doc.title,
                ext=doc.ext,
                content_sha256=doc.content_sha256,
                status=doc.status,
                doc_version=doc.doc_version,
                chunk_count=chunk_count,
                metadata=dict(doc.metadata_json or {}),
                updated_at=doc.updated_at,
            )

    async def index_document_in_session(
        self,
        session: Any,
        *,
        kb: KnowledgeBase,
        doc: Document,
        ver: IndexVersion,
        emb_cfg: Any,
    ) -> int:
        backend = await resolve_storage_backend()
        old_ids = list(
            (
                await session.scalars(
                    select(Chunk.id).where(
                        Chunk.doc_id == doc.id,
                        Chunk.index_version_id == ver.id,
                    )
                )
            ).all()
        )
        if old_ids:
            await backend.delete_chunk_indexes(
                session, index_version_id=ver.id, chunk_ids=old_ids
            )
            await session.execute(
                delete(Chunk).where(
                    Chunk.doc_id == doc.id,
                    Chunk.index_version_id == ver.id,
                )
            )

        if doc.status != "active":
            return 0

        snapshot = ver.config_snapshot_json or {}
        max_tokens, overlap = resolve_chunk_bounds(
            snapshot.get("chunk_max_tokens"),
            kb.chunk_max_tokens,
            overlap_candidates=(
                snapshot.get("chunk_overlap_tokens"),
                kb.chunk_overlap_tokens,
            ),
            default_max=emb_cfg.chunk_max_tokens,
            default_overlap=emb_cfg.chunk_overlap_tokens,
        )
        blocks = deserialize_blocks(doc.raw_text)
        if doc.source_type == "chunks":
            prepared = prepare_prebuilt_chunks(blocks)
        else:
            prepared = chunk_blocks(blocks, max_tokens=max_tokens, overlap_tokens=overlap)
        if not prepared:
            return 0

        embedder = self.embedders.get(ver.embedder_profile)
        vectors = await embedder.embed_documents(
            [c.content for c in prepared],
            expected_dim=ver.dimension,
        )

        rows: list[Chunk] = []
        for item in prepared:
            row = Chunk(
                kb_id=kb.id,
                index_version_id=ver.id,
                doc_id=doc.id,
                ordinal=item.ordinal,
                section_path=item.section_path,
                page_no=item.page_no,
                token_count=item.token_count,
                content=item.content,
                segmented_text=item.segmented_text,
            )
            session.add(row)
            rows.append(row)

        await session.flush()
        await backend.upsert_chunk_indexes(
            session,
            kb_id=kb.id,
            index_version_id=ver.id,
            dimension=ver.dimension,
            rows=[(r.id, r.segmented_text, v) for r, v in zip(rows, vectors, strict=True)],
        )
        return len(rows)

    async def update_document(
        self,
        kb_slug: str,
        doc_id: int,
        *,
        content: str | bytes | Path,
        title: str | None = None,
        doc_format: str | None = None,
        delimiter: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            doc = await session.scalar(
                select(Document).where(
                    Document.id == doc_id,
                    Document.kb_id == kb.id,
                    Document.status == "active",
                )
            )
            if doc is None:
                raise DocumentNotFoundError(kb_slug, doc_id)
            source_uri = doc.source_uri
            source_type = doc.source_type
            existing_title = doc.title
            effective_delimiter = delimiter if delimiter is not None else kb.chunk_delimiter

        raw_bytes, resolved_title, ext, _ = await self._load_source_bytes(
            content, title=title or existing_title, doc_format=doc_format
        )
        blocks = parse_document_blocks(
            raw_bytes, ext=ext, title=resolved_title, delimiter=effective_delimiter
        )
        sha = compute_sha256(raw_bytes)
        return await self.upsert_parsed_document(
            kb_slug,
            title=resolved_title,
            ext=ext,
            source_type=source_type,
            source_uri=source_uri,
            content_sha256=sha,
            serialized_blocks=serialize_blocks(blocks),
            metadata=metadata,
        )

    async def remove_document(self, kb_slug: str, doc_id: int) -> bool:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            doc = await session.scalar(
                select(Document).where(
                    Document.id == doc_id,
                    Document.kb_id == kb.id,
                    Document.status == "active",
                )
            )
            if doc is None:
                raise DocumentNotFoundError(kb_slug, doc_id)

            doc.status = "deleted"
            kb.doc_revision += 1

            if kb.active_index_version_id is not None:
                backend = await resolve_storage_backend()
                chunk_ids = list(
                    (
                        await session.scalars(
                            select(Chunk.id).where(
                                Chunk.doc_id == doc.id,
                                Chunk.index_version_id == kb.active_index_version_id,
                            )
                        )
                    ).all()
                )
                if chunk_ids:
                    await backend.delete_chunk_indexes(
                        session,
                        index_version_id=kb.active_index_version_id,
                        chunk_ids=chunk_ids,
                    )
            await session.commit()
            logger.info(f"[knowledge] removed doc id={doc_id} kb='{kb_slug}'")
            return True

    async def list_documents(
        self,
        kb_slug: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentInfo]:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)

            docs = list(
                (
                    await session.scalars(
                        select(Document)
                        .where(Document.kb_id == kb.id, Document.status == "active")
                        .order_by(Document.id.desc())
                        .offset(offset)
                        .limit(limit)
                    )
                ).all()
            )
            out: list[DocumentInfo] = []
            for doc in docs:
                cnt = 0
                if kb.active_index_version_id is not None:
                    cnt = int(
                        (
                            await session.scalar(
                                select(func.count(Chunk.id)).where(
                                    Chunk.doc_id == doc.id,
                                    Chunk.index_version_id == kb.active_index_version_id,
                                )
                            )
                        )
                        or 0
                    )
                out.append(
                    DocumentInfo(
                        id=doc.id,
                        kb_id=doc.kb_id,
                        kb_slug=kb.slug,
                        source_type=doc.source_type,
                        source_uri=doc.source_uri,
                        title=doc.title,
                        ext=doc.ext,
                        content_sha256=doc.content_sha256,
                        status=doc.status,
                        doc_version=doc.doc_version,
                        chunk_count=cnt,
                        metadata=dict(doc.metadata_json or {}),
                        updated_at=doc.updated_at,
                    )
                )
            return out

    async def get_document(
        self,
        kb_slug: str,
        doc_id: int,
        *,
        include_raw: bool = False,
    ) -> DocumentInfo | None:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            doc = await session.scalar(
                select(Document).where(Document.id == doc_id, Document.kb_id == kb.id)
            )
            if doc is None:
                return None
            return DocumentInfo(
                id=doc.id,
                kb_id=doc.kb_id,
                kb_slug=kb_slug,
                source_type=doc.source_type,
                source_uri=doc.source_uri,
                title=doc.title,
                ext=doc.ext,
                content_sha256=doc.content_sha256,
                status=doc.status,
                doc_version=doc.doc_version,
                metadata=dict(doc.metadata_json or {}),
                raw_text=doc.raw_text if include_raw else None,
                updated_at=doc.updated_at,
            )
