import asyncio
import json
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import httpx
from nonebot import require
from sqlalchemy import delete, func, select

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from .config import Config, plugin_config
from .embeddings.base import EmbedderManager
from .exceptions import (
    DocumentNotFoundError,
    EmbedderConfigError,
    EmbedderUnavailableError,
    EmbeddingValidationError,
    EmptyDocumentError,
    InvalidOperationError,
    KBAlreadyExistsError,
    KBArchivedError,
    KBNotFoundError,
)
from .ingest import (
    ParsedBlock,
    chunk_blocks,
    compute_sha256,
    count_tokens,
    deserialize_blocks,
    infer_extension,
    parse_document_blocks,
    prepare_prebuilt_chunks,
    resolve_chunk_bounds,
    segment_for_fts,
    serialize_blocks,
)
from .jobs import JobRunner
from .schemas import (
    ChunkHit,
    ChunkInfo,
    DocumentInfo,
    EditorGrantInfo,
    EmbedderCheckResult,
    HealthCheckResult,
    IndexVersionInfo,
    JobInfo,
    KBInfo,
    SearchResult,
)
from .storage.base import ScoredChunkId, resolve_storage_backend
from .storage.models import Chunk, Document, IndexVersion, KnowledgeBase, RoleGrant, utcnow


def _trigrams(text: str) -> set[str]:
    compact = " ".join(text.lower().split())
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


def _jaccard_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _matches_metadata(actual: dict[str, Any], expected: dict[str, Any] | None) -> bool:
    if not expected:
        return True
    for k, v in expected.items():
        if actual.get(k) != v:
            return False
    return True


_MAX_SECTION_TOKENS = 4096


def _merge_section_contents(contents: Sequence[str]) -> str:
    """Stitch ordered sibling chunk texts while stripping overlap duplicates at boundaries."""
    if not contents:
        return ""
    acc = contents[0].strip()
    for raw_nxt in contents[1:]:
        nxt = raw_nxt.strip()
        if not nxt:
            continue
        if not acc:
            acc = nxt
            continue

        acc_raw = acc.split("\n")
        nxt_raw = nxt.split("\n")
        acc_nonempty = [ln.strip() for ln in acc_raw if ln.strip()]
        nxt_indexed = [(idx, ln.strip()) for idx, ln in enumerate(nxt_raw) if ln.strip()]
        nxt_nonempty = [s for _, s in nxt_indexed]

        max_k = min(len(acc_nonempty), len(nxt_nonempty))
        overlap_k = 0
        for k in range(max_k, 0, -1):
            if acc_nonempty[-k:] == nxt_nonempty[:k]:
                overlap_k = k
                break

        if overlap_k == len(nxt_nonempty):
            continue

        if overlap_k > 0:
            cut_idx = nxt_indexed[overlap_k - 1][0] + 1
            rem_lines = nxt_raw[cut_idx:]
        elif (
            acc_nonempty
            and nxt_indexed
            and len(nxt_indexed[0][1]) >= 4
            and acc_nonempty[-1].endswith(nxt_indexed[0][1])
        ):
            cut_idx = nxt_indexed[0][0] + 1
            rem_lines = nxt_raw[cut_idx:]
        else:
            rem_lines = list(nxt_raw)

        blank_prefix = False
        while rem_lines and not rem_lines[0].strip():
            blank_prefix = True
            rem_lines.pop(0)
        if not rem_lines:
            continue
        sep = "\n\n" if blank_prefix else "\n"
        acc = f"{acc.rstrip()}{sep}" + "\n".join(rem_lines)
    return acc


def _select_section_window(
    section_rows: Sequence[Chunk],
    anchor_id: int,
    *,
    max_tokens: int = _MAX_SECTION_TOKENS,
) -> list[Chunk]:
    """Select contiguous sibling chunks in the same section around anchor_id up to max_tokens."""
    pos = next((i for i, r in enumerate(section_rows) if r.id == anchor_id), None)
    if pos is None:
        return []

    lo = pos
    while lo > 0 and section_rows[lo - 1].ordinal == section_rows[lo].ordinal - 1:
        lo -= 1
    hi = pos
    while (
        hi + 1 < len(section_rows)
        and section_rows[hi + 1].ordinal == section_rows[hi].ordinal + 1
    ):
        hi += 1

    contiguous = list(section_rows[lo : hi + 1])
    if len(contiguous) <= 1 or sum(r.token_count for r in contiguous) <= max_tokens:
        return contiguous

    anchor_rel = pos - lo
    win_lo = anchor_rel
    win_hi = anchor_rel
    used = contiguous[anchor_rel].token_count
    while win_lo > 0 or win_hi + 1 < len(contiguous):
        progressed = False
        if win_lo > 0 and used + contiguous[win_lo - 1].token_count <= max_tokens:
            win_lo -= 1
            used += contiguous[win_lo].token_count
            progressed = True
        if (
            win_hi + 1 < len(contiguous)
            and used + contiguous[win_hi + 1].token_count <= max_tokens
        ):
            win_hi += 1
            used += contiguous[win_hi].token_count
            progressed = True
        if not progressed:
            break
    return contiguous[win_lo : win_hi + 1]


class KnowledgeService:
    """Core adapter-agnostic multi-KB management and hybrid retrieval engine."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.embedders = EmbedderManager(config)
        self.jobs = JobRunner(config, self.embedders)

    async def startup(self) -> None:
        await resolve_storage_backend()
        await self.jobs.recover_pending_jobs()

    async def shutdown(self) -> None:
        await self.jobs.shutdown()
        await self.embedders.aclose()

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
                if _matches_metadata(kb.metadata_json or {}, metadata_filter):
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
        kb_info = await self.get_kb(kb_slug)
        if kb_info is None:
            raise KBNotFoundError(kb_slug)
        effective_delimiter = delimiter if delimiter is not None else kb_info.chunk_delimiter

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

            chunk_count = await self._reindex_single_doc_in_session(
                session, kb=kb, doc=doc, ver=ver, emb_cfg=emb_cfg
            )
            await session.commit()
            await session.refresh(doc)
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

    async def _reindex_single_doc_in_session(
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

    async def get_chunk_window(
        self,
        chunk_id: int,
        *,
        before: int = 1,
        after: int = 1,
    ) -> list[ChunkInfo]:
        async with get_session() as session:
            anchor = await session.get(Chunk, chunk_id)
            if anchor is None:
                return []
            kb = await session.get(KnowledgeBase, anchor.kb_id)
            doc = await session.get(Document, anchor.doc_id)
            if kb is None or doc is None or doc.status != "active":
                return []

            lo = max(0, anchor.ordinal - max(0, before))
            hi = anchor.ordinal + max(0, after)
            rows = list(
                (
                    await session.scalars(
                        select(Chunk)
                        .where(
                            Chunk.doc_id == anchor.doc_id,
                            Chunk.index_version_id == anchor.index_version_id,
                            Chunk.ordinal >= lo,
                            Chunk.ordinal <= hi,
                        )
                        .order_by(Chunk.ordinal.asc())
                    )
                ).all()
            )
            return [
                ChunkInfo(
                    chunk_id=r.id,
                    kb_id=kb.id,
                    kb_slug=kb.slug,
                    doc_id=doc.id,
                    doc_title=doc.title,
                    ordinal=r.ordinal,
                    section_path=r.section_path,
                    page_no=r.page_no,
                    token_count=r.token_count,
                    content=r.content,
                )
                for r in rows
            ]

    async def search(
        self,
        query: str,
        *,
        kb: str | Sequence[str] | None = None,
        kb_filter: dict[str, Any] | None = None,
        doc_filter: dict[str, Any] | None = None,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
        expand_section: bool = True,
    ) -> SearchResult:
        clean_query = query.strip()
        if not clean_query:
            return SearchResult(query=query, mode=mode)

        requested_slugs: list[str] | None = None
        if isinstance(kb, str):
            requested_slugs = [s.strip() for s in kb.split(",") if s.strip()]
        elif kb is not None:
            requested_slugs = [s.strip() for s in kb if s.strip()]

        async with get_session() as session:
            stmt = select(KnowledgeBase)
            if requested_slugs is not None:
                stmt = stmt.where(KnowledgeBase.slug.in_(requested_slugs))
            else:
                stmt = stmt.where(KnowledgeBase.status == "active")
            kbs = list((await session.scalars(stmt)).all())

            if requested_slugs is not None:
                found_map = {item.slug: item for item in kbs}
                for slug in requested_slugs:
                    if slug not in found_map:
                        raise KBNotFoundError(slug)
                    if found_map[slug].status != "active":
                        raise KBArchivedError(slug)

            targets: list[tuple[KnowledgeBase, IndexVersion]] = []
            for item in kbs:
                if not _matches_metadata(item.metadata_json or {}, kb_filter):
                    continue
                if item.active_index_version_id is None:
                    continue
                ver = await session.get(IndexVersion, item.active_index_version_id)
                if ver is not None and ver.status == "active":
                    targets.append((item, ver))

        searched_slugs = [item.slug for item, _ in targets]
        if not targets:
            return SearchResult(query=clean_query, mode=mode, searched_kbs=searched_slugs)

        # Group query vector encoding by (embedder_profile, dimension) to avoid duplicate calls.
        degraded_kbs: dict[str, str] = {}
        query_vectors: dict[tuple[str, int], list[float]] = {}
        if mode in ("hybrid", "vector"):
            groups: dict[tuple[str, int], list[str]] = {}
            for item, ver in targets:
                groups.setdefault((ver.embedder_profile, ver.dimension), []).append(item.slug)

            async def _encode_group(
                key: tuple[str, int],
            ) -> tuple[tuple[str, int], list[float] | Exception]:
                profile, dim = key
                try:
                    emb = self.embedders.get(profile)
                    vec = await emb.embed_query(clean_query, expected_dim=dim)
                    return key, vec
                except (
                    EmbedderUnavailableError,
                    EmbeddingValidationError,
                    EmbedderConfigError,
                ) as exc:
                    return key, exc

            encoded = await asyncio.gather(*(_encode_group(k) for k in groups))
            for key, outcome in encoded:
                if isinstance(outcome, Exception):
                    if mode == "vector":
                        raise outcome
                    for slug in groups[key]:
                        degraded_kbs[slug] = str(outcome)
                else:
                    query_vectors[key] = outcome

        segmented_query = segment_for_fts(clean_query)
        candidate_limit = max(top_k * 4, 20)
        backend = await resolve_storage_backend()

        async def _kw_task(kb_id: int, ver_id: int) -> list[ScoredChunkId]:
            async with get_session() as s:
                return await backend.search_keyword(
                    s,
                    kb_id=kb_id,
                    index_version_id=ver_id,
                    segmented_query=segmented_query,
                    limit=candidate_limit,
                )

        async def _vec_task(kb_id: int, ver_id: int, qvec: list[float]) -> list[ScoredChunkId]:
            async with get_session() as s:
                return await backend.search_vector(
                    s,
                    kb_id=kb_id,
                    index_version_id=ver_id,
                    query_vector=qvec,
                    limit=candidate_limit,
                )

        rrf_k = self.config.knowledge_rrf_k
        rrf_scores: dict[int, float] = {}
        vec_ranks: dict[int, int] = {}
        kw_ranks: dict[int, int] = {}

        async def _search_one_kb(item: KnowledgeBase, ver: IndexVersion) -> None:
            tasks: list[Any] = []
            run_kw = mode in ("hybrid", "keyword")
            qvec = query_vectors.get((ver.embedder_profile, ver.dimension))
            run_vec = mode in ("hybrid", "vector") and qvec is not None

            if run_kw:
                tasks.append(_kw_task(item.id, ver.id))
            if run_vec and qvec is not None:
                tasks.append(_vec_task(item.id, ver.id, qvec))

            if not tasks:
                return
            outputs = await asyncio.gather(*tasks)
            idx = 0
            if run_kw:
                kw_hits: list[ScoredChunkId] = outputs[idx]
                idx += 1
                for rank, hit in enumerate(kw_hits, start=1):
                    kw_ranks[hit.chunk_id] = rank
                    rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                        1.0 / (rrf_k + rank)
                    )
            if run_vec:
                vec_hits: list[ScoredChunkId] = outputs[idx]
                for rank, hit in enumerate(vec_hits, start=1):
                    vec_ranks[hit.chunk_id] = rank
                    rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                        1.0 / (rrf_k + rank)
                    )

        await asyncio.gather(*(_search_one_kb(item, ver) for item, ver in targets))
        if not rrf_scores:
            return SearchResult(
                query=clean_query,
                mode=mode,
                searched_kbs=searched_slugs,
                degraded_kbs=degraded_kbs,
            )

        ordered_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
        final_hits: list[ChunkHit] = []
        seen_trigrams_by_doc: dict[tuple[int, int], list[set[str]]] = {}
        expanded_chunk_ids: set[int] = set()
        section_cache: dict[tuple[int, int, str], list[Chunk]] = {}

        async with get_session() as session:
            rows = (
                await session.execute(
                    select(Chunk, Document, KnowledgeBase)
                    .join(Document, Document.id == Chunk.doc_id)
                    .join(KnowledgeBase, KnowledgeBase.id == Chunk.kb_id)
                    .where(
                        Chunk.id.in_(ordered_ids[: max(top_k * 5, 40)]),
                        Document.status == "active",
                    )
                )
            ).all()
            row_map = {chunk.id: (chunk, doc, kb_row) for chunk, doc, kb_row in rows}

            for cid in ordered_ids:
                if cid in expanded_chunk_ids:
                    continue
                entry = row_map.get(cid)
                if entry is None:
                    continue
                chunk, doc, kb_row = entry
                if not _matches_metadata(doc.metadata_json or {}, doc_filter):
                    continue

                hit_content = chunk.content
                hit_tokens = chunk.token_count
                hit_ordinal = chunk.ordinal

                if expand_section and chunk.section_path:
                    sec_key = (doc.id, chunk.index_version_id, chunk.section_path)
                    sec_rows = section_cache.get(sec_key)
                    if sec_rows is None:
                        sec_rows = list(
                            (
                                await session.scalars(
                                    select(Chunk)
                                    .where(
                                        Chunk.doc_id == doc.id,
                                        Chunk.index_version_id == chunk.index_version_id,
                                        Chunk.section_path == chunk.section_path,
                                    )
                                    .order_by(Chunk.ordinal.asc())
                                )
                            ).all()
                        )
                        section_cache[sec_key] = sec_rows

                    window = _select_section_window(sec_rows, chunk.id)
                    if window:
                        for member in window:
                            expanded_chunk_ids.add(member.id)
                        if len(window) > 1:
                            hit_content = _merge_section_contents([r.content for r in window])
                            hit_tokens = count_tokens(hit_content)
                            hit_ordinal = window[0].ordinal

                tri = _trigrams(hit_content)
                doc_key = (kb_row.id, doc.id)
                prior_list = seen_trigrams_by_doc.setdefault(doc_key, [])
                if any(_jaccard_overlap(tri, prev) > 0.75 for prev in prior_list):
                    continue
                prior_list.append(tri)

                final_hits.append(
                    ChunkHit(
                        chunk_id=chunk.id,
                        kb_id=kb_row.id,
                        kb_slug=kb_row.slug,
                        kb_name=kb_row.name,
                        doc_id=doc.id,
                        doc_title=doc.title,
                        ordinal=hit_ordinal,
                        section_path=chunk.section_path,
                        page_no=chunk.page_no,
                        token_count=hit_tokens,
                        content=hit_content,
                        score=rrf_scores[cid],
                        vector_rank=vec_ranks.get(cid),
                        keyword_rank=kw_ranks.get(cid),
                    )
                )
                if len(final_hits) >= top_k:
                    break

        return SearchResult(
            query=clean_query,
            mode=mode,
            hits=final_hits,
            searched_kbs=searched_slugs,
            degraded_kbs=degraded_kbs,
        )

    async def check_models(self) -> list[EmbedderCheckResult]:
        results: list[EmbedderCheckResult] = []
        for profile, cfg in self.embedders.profiles().items():
            try:
                emb = self.embedders.get(profile)
                dim = await emb.probe_dimension()
                results.append(
                    EmbedderCheckResult(
                        profile=profile,
                        provider=cfg.provider,
                        model=cfg.model,
                        available=True,
                        dimension=dim,
                    )
                )
            except Exception as exc:
                results.append(
                    EmbedderCheckResult(
                        profile=profile,
                        provider=cfg.provider,
                        model=cfg.model,
                        available=False,
                        error=str(exc),
                    )
                )
        return results

    async def check_health(self, kb_slug: str | None = None) -> HealthCheckResult:
        backend = await resolve_storage_backend()
        async with get_session() as session:
            ok, detail = await backend.check_health(session)
        models = await self.check_models()
        kb_info = await self.get_kb(kb_slug) if kb_slug else None
        if kb_slug and kb_info is None:
            raise KBNotFoundError(kb_slug)
        return HealthCheckResult(
            dialect=backend.dialect_name,
            storage_ok=ok,
            storage_detail=detail,
            embedders=models,
            kb_status=kb_info,
        )

    async def export_archive(self, output_path: Path) -> tuple[int, int]:
        async with get_session() as session:
            kbs = list((await session.scalars(select(KnowledgeBase))).all())
            bundle: dict[str, Any] = {"version": 1, "knowledge_bases": []}
            total_docs = 0
            for kb in kbs:
                docs = list(
                    (
                        await session.scalars(
                            select(Document).where(
                                Document.kb_id == kb.id,
                                Document.status == "active",
                            )
                        )
                    ).all()
                )
                total_docs += len(docs)
                bundle["knowledge_bases"].append(
                    {
                        "slug": kb.slug,
                        "name": kb.name,
                        "description": kb.description,
                        "status": kb.status,
                        "embedder_profile": kb.embedder_profile,
                        "chunk_max_tokens": kb.chunk_max_tokens,
                        "chunk_overlap_tokens": kb.chunk_overlap_tokens,
                        "chunk_delimiter": kb.chunk_delimiter,
                        "sync_dir": kb.sync_dir,
                        "metadata": kb.metadata_json or {},
                        "documents": [
                            {
                                "source_type": d.source_type,
                                "source_uri": d.source_uri,
                                "title": d.title,
                                "ext": d.ext,
                                "content_sha256": d.content_sha256,
                                "raw_text": d.raw_text,
                                "metadata": d.metadata_json or {},
                            }
                            for d in docs
                        ],
                    }
                )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return len(kbs), total_docs

    async def import_archive(self, input_path: Path) -> tuple[int, int]:
        if not input_path.is_file():
            raise InvalidOperationError(f"Archive file not found: '{input_path}'")
        bundle = json.loads(input_path.read_text(encoding="utf-8"))
        kb_items = bundle.get("knowledge_bases", [])
        imported_kbs = 0
        imported_docs = 0
        for item in kb_items:
            slug = str(item["slug"])
            existing = await self.get_kb(slug)
            if existing is None:
                profile = item.get("embedder_profile")
                if profile not in self.config.knowledge_embedders:
                    profile = self.config.knowledge_default_embedder
                await self.create_kb(
                    slug,
                    name=item.get("name"),
                    description=item.get("description", ""),
                    embedder=profile,
                    chunk_max_tokens=item.get("chunk_max_tokens"),
                    chunk_overlap_tokens=item.get("chunk_overlap_tokens"),
                    chunk_delimiter=item.get("chunk_delimiter"),
                    sync_dir=item.get("sync_dir"),
                    metadata=item.get("metadata"),
                )
            imported_kbs += 1
            for doc in item.get("documents", []):
                await self.upsert_parsed_document(
                    slug,
                    title=str(doc["title"]),
                    ext=str(doc["ext"]),
                    source_type=str(doc.get("source_type", "import")),
                    source_uri=str(doc["source_uri"]),
                    content_sha256=str(doc["content_sha256"]),
                    serialized_blocks=str(doc["raw_text"]),
                    metadata=doc.get("metadata"),
                )
                imported_docs += 1
        return imported_kbs, imported_docs

    async def grant_editor(
        self,
        user_id: str,
        *,
        role: str = "editor",
        granted_by: str = "",
    ) -> EditorGrantInfo:
        clean_uid = user_id.strip()
        if not clean_uid:
            raise InvalidOperationError("user_id cannot be empty")
        async with get_session() as session:
            grant = await session.scalar(select(RoleGrant).where(RoleGrant.user_id == clean_uid))
            if grant is None:
                grant = RoleGrant(user_id=clean_uid, role=role, granted_by=granted_by)
                session.add(grant)
            else:
                grant.role = role
                grant.granted_by = granted_by
            await session.commit()
            await session.refresh(grant)
            return EditorGrantInfo(
                user_id=grant.user_id,
                role=grant.role,
                granted_by=grant.granted_by,
                created_at=grant.created_at,
            )

    async def revoke_editor(self, user_id: str) -> bool:
        clean_uid = user_id.strip()
        async with get_session() as session:
            grant = await session.scalar(select(RoleGrant).where(RoleGrant.user_id == clean_uid))
            if grant is None:
                return False
            await session.delete(grant)
            await session.commit()
            return True

    async def list_editors(self) -> list[EditorGrantInfo]:
        async with get_session() as session:
            stmt = select(RoleGrant).order_by(RoleGrant.created_at.asc())
            rows = list((await session.scalars(stmt)).all())
            return [
                EditorGrantInfo(
                    user_id=r.user_id,
                    role=r.role,
                    granted_by=r.granted_by,
                    created_at=r.created_at,
                )
                for r in rows
            ]

    async def get_user_role(self, user_id: str) -> str | None:
        clean_uid = user_id.strip()
        if not clean_uid:
            return None
        async with get_session() as session:
            grant = await session.scalar(select(RoleGrant).where(RoleGrant.user_id == clean_uid))
            return grant.role if grant is not None else None


knowledge_service = KnowledgeService(plugin_config)


# Module-level public async functions for cross-plugin usage via require("knowledge")

async def create_kb(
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
    return await knowledge_service.create_kb(
        slug,
        name=name,
        description=description,
        embedder=embedder,
        chunk_max_tokens=chunk_max_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        chunk_delimiter=chunk_delimiter,
        sync_dir=sync_dir,
        metadata=metadata,
    )


async def get_kb(slug: str) -> KBInfo | None:
    return await knowledge_service.get_kb(slug)


async def list_kbs(
    *,
    metadata_filter: dict[str, Any] | None = None,
    include_archived: bool = False,
) -> list[KBInfo]:
    return await knowledge_service.list_kbs(
        metadata_filter=metadata_filter,
        include_archived=include_archived,
    )


async def update_kb(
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
    return await knowledge_service.update_kb(
        slug,
        name=name,
        description=description,
        chunk_max_tokens=chunk_max_tokens,
        chunk_overlap_tokens=chunk_overlap_tokens,
        chunk_delimiter=chunk_delimiter,
        sync_dir=sync_dir,
        metadata=metadata,
    )


async def delete_kb(slug: str, *, purge: bool = False) -> None:
    await knowledge_service.delete_kb(slug, purge=purge)


async def add_document(
    kb_slug: str,
    *,
    content: str | bytes | Path,
    title: str | None = None,
    source_uri: str | None = None,
    doc_format: str | None = None,
    delimiter: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DocumentInfo:
    return await knowledge_service.add_document(
        kb_slug,
        content=content,
        title=title,
        source_uri=source_uri,
        doc_format=doc_format,
        delimiter=delimiter,
        metadata=metadata,
    )


async def add_chunks(
    kb_slug: str,
    *,
    title: str,
    chunks: Sequence[str | ParsedBlock],
    source_uri: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DocumentInfo:
    return await knowledge_service.add_chunks(
        kb_slug,
        title=title,
        chunks=chunks,
        source_uri=source_uri,
        metadata=metadata,
    )


async def update_document(
    kb_slug: str,
    doc_id: int,
    *,
    content: str | bytes | Path,
    title: str | None = None,
    doc_format: str | None = None,
    delimiter: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> DocumentInfo:
    return await knowledge_service.update_document(
        kb_slug,
        doc_id,
        content=content,
        title=title,
        doc_format=doc_format,
        delimiter=delimiter,
        metadata=metadata,
    )


async def remove_document(kb_slug: str, doc_id: int) -> bool:
    return await knowledge_service.remove_document(kb_slug, doc_id)


async def list_documents(kb_slug: str, *, limit: int = 50, offset: int = 0) -> list[DocumentInfo]:
    return await knowledge_service.list_documents(kb_slug, limit=limit, offset=offset)


async def get_document(
    kb_slug: str,
    doc_id: int,
    *,
    include_raw: bool = False,
) -> DocumentInfo | None:
    return await knowledge_service.get_document(kb_slug, doc_id, include_raw=include_raw)


async def sync_kb_directory(kb_slug: str, *, wait: bool = False) -> JobInfo:
    return await knowledge_service.jobs.enqueue_sync_directory(kb_slug, wait=wait)


async def search(
    query: str,
    *,
    kb: str | Sequence[str] | None = None,
    kb_filter: dict[str, Any] | None = None,
    doc_filter: dict[str, Any] | None = None,
    top_k: int = 5,
    mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
    expand_section: bool = True,
) -> SearchResult:
    return await knowledge_service.search(
        query,
        kb=kb,
        kb_filter=kb_filter,
        doc_filter=doc_filter,
        top_k=top_k,
        mode=mode,
        expand_section=expand_section,
    )


async def get_chunk_window(
    chunk_id: int,
    *,
    before: int = 1,
    after: int = 1,
) -> list[ChunkInfo]:
    return await knowledge_service.get_chunk_window(chunk_id, before=before, after=after)


async def reindex_kb(
    kb_slug: str,
    *,
    embedder: str | None = None,
    wait: bool = False,
) -> JobInfo:
    return await knowledge_service.jobs.enqueue_reindex(
        kb_slug, embedder_profile=embedder, wait=wait
    )


async def get_job(job_id: str) -> JobInfo:
    return await knowledge_service.jobs.get_job(job_id)


async def list_jobs(
    kb_slug: str | None = None,
    *,
    status: str | None = None,
    limit: int = 20,
) -> list[JobInfo]:
    return await knowledge_service.jobs.list_jobs(kb_slug, status=status, limit=limit)


async def retry_job(job_id: str, *, wait: bool = False) -> JobInfo:
    return await knowledge_service.jobs.retry_job(job_id, wait=wait)


async def cancel_job(job_id: str) -> tuple[bool, JobInfo]:
    return await knowledge_service.jobs.cancel_job(job_id)


async def grant_editor(
    user_id: str,
    *,
    role: str = "editor",
    granted_by: str = "",
) -> EditorGrantInfo:
    return await knowledge_service.grant_editor(user_id, role=role, granted_by=granted_by)


async def revoke_editor(user_id: str) -> bool:
    return await knowledge_service.revoke_editor(user_id)


async def list_editors() -> list[EditorGrantInfo]:
    return await knowledge_service.list_editors()
