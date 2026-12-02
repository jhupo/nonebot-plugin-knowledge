import asyncio
import uuid
from pathlib import Path
from typing import Any

from nonebot import require
from sqlalchemy import delete, func, select

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from .config import Config, EmbedderConfig
from .embeddings.base import EmbedderManager
from .exceptions import (
    EmbedderConfigError,
    InvalidOperationError,
    JobConflictError,
    JobNotFoundError,
    KBArchivedError,
    KBNotFoundError,
)
from .ingest import (
    chunk_blocks,
    compute_sha256,
    deserialize_blocks,
    get_supported_extensions,
    infer_extension,
    parse_document_blocks,
    prepare_prebuilt_chunks,
    resolve_chunk_bounds,
    serialize_blocks,
)
from .schemas import JobInfo
from .storage.base import resolve_storage_backend
from .storage.models import Chunk, Document, IndexVersion, Job, KnowledgeBase, utcnow


def _new_job_id() -> str:
    return f"job_{uuid.uuid4().hex[:12]}"


def _to_job_info(job: Job, kb_slug: str) -> JobInfo:
    return JobInfo(
        id=job.id,
        kb_id=job.kb_id,
        kb_slug=kb_slug,
        job_type=job.job_type,
        status=job.status,
        target_index_version_id=job.target_index_version_id,
        checkpoint=dict(job.checkpoint_json or {}),
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


class JobRunner:
    """Manages per-KB serialized background write jobs with checkpoint recovery."""

    def __init__(self, config: Config, embedders: EmbedderManager) -> None:
        self._config = config
        self._embedders = embedders
        self._kb_locks: dict[int, asyncio.Lock] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_flags: set[str] = set()

    def _get_kb_lock(self, kb_id: int) -> asyncio.Lock:
        lock = self._kb_locks.get(kb_id)
        if lock is None:
            lock = asyncio.Lock()
            self._kb_locks[kb_id] = lock
        return lock

    async def recover_pending_jobs(self) -> None:
        """Resume queued or interrupted jobs after process restart."""
        async with get_session() as session:
            result = await session.scalars(
                select(Job)
                .where(Job.status.in_(["queued", "running"]))
                .order_by(Job.created_at.asc())
            )
            jobs = list(result.all())
            for job in jobs:
                if job.status == "running":
                    job.status = "queued"
            if jobs:
                await session.commit()

        for job in jobs:
            self._schedule_task(job.id)

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    def _schedule_task(self, job_id: str) -> asyncio.Task[None]:
        task = asyncio.create_task(self._run_job(job_id), name=f"kb-{job_id}")
        self._tasks[job_id] = task
        task.add_done_callback(lambda _t: self._tasks.pop(job_id, None))
        return task

    async def wait_for_job(self, job_id: str) -> JobInfo:
        task = self._tasks.get(job_id)
        if task is not None:
            await task
        return await self.get_job(job_id)

    async def _assert_no_active_job(self, session: Any, kb: KnowledgeBase) -> None:
        existing = await session.scalar(
            select(Job)
            .where(Job.kb_id == kb.id, Job.status.in_(["queued", "running"]))
            .limit(1)
        )
        if existing is not None:
            raise JobConflictError(kb.slug, existing.id)

    async def enqueue_reindex(
        self,
        kb_slug: str,
        *,
        embedder_profile: str | None = None,
        wait: bool = False,
    ) -> JobInfo:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            if kb.status != "active":
                raise KBArchivedError(kb_slug)
            await self._assert_no_active_job(session, kb)

            target_profile = embedder_profile or kb.embedder_profile
            try:
                profile_key, emb_cfg = self._config.get_embedder_config(target_profile)
            except KeyError as exc:
                raise EmbedderConfigError(target_profile) from exc

            embedder = self._embedders.get(profile_key)
            dim = emb_cfg.dimensions or await embedder.probe_dimension()

            max_ver = await session.scalar(
                select(func.max(IndexVersion.version_no)).where(IndexVersion.kb_id == kb.id)
            )
            next_ver_no = int(max_ver or 0) + 1

            snapshot = {
                "query_prefix": emb_cfg.query_prefix,
                "doc_prefix": emb_cfg.doc_prefix,
                "normalize": emb_cfg.normalize,
                "chunk_max_tokens": kb.chunk_max_tokens or emb_cfg.chunk_max_tokens,
                "chunk_overlap_tokens": (
                    kb.chunk_overlap_tokens
                    if kb.chunk_overlap_tokens is not None
                    else emb_cfg.chunk_overlap_tokens
                ),
            }
            new_ver = IndexVersion(
                kb_id=kb.id,
                version_no=next_ver_no,
                embedder_profile=profile_key,
                provider=emb_cfg.provider,
                model_name=emb_cfg.model,
                dimension=dim,
                config_snapshot_json=snapshot,
                base_doc_revision=kb.doc_revision,
                status="building",
            )
            session.add(new_ver)
            await session.flush()

            backend = await resolve_storage_backend()
            await backend.ensure_index_version_storage(session, new_ver.id, dim)

            job = Job(
                id=_new_job_id(),
                kb_id=kb.id,
                job_type="reindex",
                status="queued",
                target_index_version_id=new_ver.id,
                payload_json={"embedder_profile": profile_key},
                checkpoint_json={"done_doc_ids": [], "done_docs": 0, "total_docs": 0},
            )
            session.add(job)
            kb_slug_val = kb.slug
            await session.commit()
            await session.refresh(job)
            info = _to_job_info(job, kb_slug_val)

        self._schedule_task(info.id)
        if wait:
            return await self.wait_for_job(info.id)
        return info

    async def enqueue_sync_directory(self, kb_slug: str, *, wait: bool = False) -> JobInfo:
        async with get_session() as session:
            kb = await session.scalar(select(KnowledgeBase).where(KnowledgeBase.slug == kb_slug))
            if kb is None:
                raise KBNotFoundError(kb_slug)
            if kb.status != "active":
                raise KBArchivedError(kb_slug)
            if not kb.sync_dir:
                raise InvalidOperationError(f"Knowledge base '{kb_slug}' has no sync_dir set")
            sync_path = Path(kb.sync_dir)
            if not sync_path.is_dir():
                raise InvalidOperationError(f"Sync directory does not exist: '{kb.sync_dir}'")
            await self._assert_no_active_job(session, kb)

            job = Job(
                id=_new_job_id(),
                kb_id=kb.id,
                job_type="sync",
                status="queued",
                payload_json={"sync_dir": str(sync_path)},
                checkpoint_json={"done_files": [], "done_docs": 0, "total_docs": 0},
            )
            session.add(job)
            kb_slug_val = kb.slug
            await session.commit()
            await session.refresh(job)
            info = _to_job_info(job, kb_slug_val)

        self._schedule_task(info.id)
        if wait:
            return await self.wait_for_job(info.id)
        return info

    async def get_job(self, job_id: str) -> JobInfo:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            kb = await session.get(KnowledgeBase, job.kb_id)
            return _to_job_info(job, kb.slug if kb else str(job.kb_id))

    async def list_jobs(
        self,
        kb_slug: str | None = None,
        *,
        status: str | None = None,
        limit: int = 20,
    ) -> list[JobInfo]:
        async with get_session() as session:
            stmt = select(Job, KnowledgeBase.slug).join(
                KnowledgeBase, KnowledgeBase.id == Job.kb_id
            )
            if kb_slug:
                stmt = stmt.where(KnowledgeBase.slug == kb_slug)
            if status:
                stmt = stmt.where(Job.status == status)
            stmt = stmt.order_by(Job.created_at.desc()).limit(limit)
            rows = (await session.execute(stmt)).all()
            return [_to_job_info(job, slug) for job, slug in rows]

    async def retry_job(self, job_id: str, *, wait: bool = False) -> JobInfo:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            if job.status not in ("failed", "cancelled"):
                raise InvalidOperationError(
                    f"Job '{job_id}' cannot be retried in status '{job.status}'"
                )
            kb = await session.get(KnowledgeBase, job.kb_id)
            if kb is None:
                raise KBNotFoundError(str(job.kb_id))
            await self._assert_no_active_job(session, kb)

            if job.job_type == "reindex" and job.target_index_version_id is not None:
                ver = await session.get(IndexVersion, job.target_index_version_id)
                if ver is not None:
                    ver.status = "building"
                    backend = await resolve_storage_backend()
                    await backend.ensure_index_version_storage(session, ver.id, ver.dimension)

            job.status = "queued"
            job.error_message = None
            kb_slug_val = kb.slug
            await session.commit()
            await session.refresh(job)
            info = _to_job_info(job, kb_slug_val)

        self._cancel_flags.discard(job_id)
        self._schedule_task(job_id)
        if wait:
            return await self.wait_for_job(job_id)
        return info

    async def cancel_job(self, job_id: str) -> tuple[bool, JobInfo]:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            kb = await session.get(KnowledgeBase, job.kb_id)
            slug = kb.slug if kb else str(job.kb_id)
            if job.status in ("succeeded", "failed", "cancelled"):
                return False, _to_job_info(job, slug)

            self._cancel_flags.add(job_id)
            if job.status == "queued":
                job.status = "cancelled"
                if job.target_index_version_id is not None:
                    ver = await session.get(IndexVersion, job.target_index_version_id)
                    if ver is not None and ver.status == "building":
                        ver.status = "cancelled"
                        backend = await resolve_storage_backend()
                        await backend.drop_index_version_storage(session, ver.id)
                await session.commit()
            info = _to_job_info(job, slug)

        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return True, info

    async def _run_job(self, job_id: str) -> None:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None or job.status not in ("queued", "running"):
                return
            kb_id = job.kb_id
            job_type = job.job_type

        lock = self._get_kb_lock(kb_id)
        async with lock:
            try:
                async with get_session() as session:
                    job = await session.get(Job, job_id)
                    if job is None or job.status == "cancelled":
                        return
                    job.status = "running"
                    await session.commit()

                if job_type == "reindex":
                    await self._execute_reindex(job_id)
                elif job_type == "sync":
                    await self._execute_sync(job_id)
                else:
                    raise InvalidOperationError(f"Unsupported job type '{job_type}'")
            except asyncio.CancelledError:
                await self._mark_job_terminal(job_id, "cancelled", None)
                raise
            except Exception as exc:
                await self._mark_job_terminal(job_id, "failed", str(exc))

    async def _mark_job_terminal(
        self,
        job_id: str,
        status: str,
        error_message: str | None,
    ) -> None:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None:
                return
            job.status = status
            job.error_message = error_message
            if job.job_type == "reindex" and job.target_index_version_id is not None:
                ver = await session.get(IndexVersion, job.target_index_version_id)
                if ver is not None and ver.status == "building":
                    ver.status = status
                    if status == "cancelled":
                        backend = await resolve_storage_backend()
                        await backend.drop_index_version_storage(session, ver.id)
            await session.commit()

    async def _index_document_for_version(
        self,
        session: Any,
        *,
        kb: KnowledgeBase,
        doc: Document,
        ver: IndexVersion,
        emb_cfg: EmbedderConfig,
    ) -> int:
        backend = await resolve_storage_backend()
        old_chunk_ids = list(
            (
                await session.scalars(
                    select(Chunk.id).where(
                        Chunk.doc_id == doc.id,
                        Chunk.index_version_id == ver.id,
                    )
                )
            ).all()
        )
        if old_chunk_ids:
            await backend.delete_chunk_indexes(
                session, index_version_id=ver.id, chunk_ids=old_chunk_ids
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

        embedder = self._embedders.get(ver.embedder_profile)
        vectors = await embedder.embed_documents(
            [c.content for c in prepared],
            expected_dim=ver.dimension,
        )

        db_chunks: list[Chunk] = []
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
            db_chunks.append(row)

        await session.flush()
        index_rows = [
            (chunk_row.id, chunk_row.segmented_text, vec)
            for chunk_row, vec in zip(db_chunks, vectors, strict=True)
        ]
        await backend.upsert_chunk_indexes(
            session,
            kb_id=kb.id,
            index_version_id=ver.id,
            dimension=ver.dimension,
            rows=index_rows,
        )
        return len(db_chunks)

    async def _execute_reindex(self, job_id: str) -> None:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            assert job is not None and job.target_index_version_id is not None
            kb = await session.get(KnowledgeBase, job.kb_id)
            ver = await session.get(IndexVersion, job.target_index_version_id)
            assert kb is not None and ver is not None
            kb_id = kb.id
            ver_id = ver.id
            _, emb_cfg = self._config.get_embedder_config(ver.embedder_profile)

            active_doc_ids = list(
                (
                    await session.scalars(
                        select(Document.id)
                        .where(Document.kb_id == kb_id, Document.status == "active")
                        .order_by(Document.id.asc())
                    )
                ).all()
            )
            cp = dict(job.checkpoint_json or {})
            done_set: set[int] = {int(x) for x in cp.get("done_doc_ids", [])}
            cp["total_docs"] = len(active_doc_ids)
            cp["done_docs"] = len(done_set)
            job.checkpoint_json = cp
            await session.commit()

        for doc_id in active_doc_ids:
            if job_id in self._cancel_flags:
                raise asyncio.CancelledError()
            if doc_id in done_set:
                continue

            async with get_session() as session:
                kb = await session.get(KnowledgeBase, kb_id)
                ver = await session.get(IndexVersion, ver_id)
                doc = await session.get(Document, doc_id)
                job = await session.get(Job, job_id)
                assert kb is not None and ver is not None and job is not None
                if doc is not None:
                    await self._index_document_for_version(
                        session, kb=kb, doc=doc, ver=ver, emb_cfg=emb_cfg
                    )
                done_set.add(doc_id)
                job.checkpoint_json = {
                    "done_doc_ids": sorted(done_set),
                    "done_docs": len(done_set),
                    "total_docs": len(active_doc_ids),
                }
                await session.commit()

        # Final verification & delta catch-up before atomic version switch.
        for _attempt in range(3):
            async with get_session() as session:
                kb = await session.get(KnowledgeBase, kb_id)
                ver = await session.get(IndexVersion, ver_id)
                job = await session.get(Job, job_id)
                assert kb is not None and ver is not None and job is not None

                if kb.doc_revision != ver.base_doc_revision:
                    current_docs = list(
                        (
                            await session.scalars(
                                select(Document).where(Document.kb_id == kb_id)
                            )
                        ).all()
                    )
                    for doc in current_docs:
                        await self._index_document_for_version(
                            session, kb=kb, doc=doc, ver=ver, emb_cfg=emb_cfg
                        )
                    ver.base_doc_revision = kb.doc_revision
                    await session.commit()
                    continue

                old_ver_id = kb.active_index_version_id
                if old_ver_id is not None and old_ver_id != ver.id:
                    old_ver = await session.get(IndexVersion, old_ver_id)
                    if old_ver is not None:
                        old_ver.status = "superseded"

                ver.status = "active"
                ver.activated_at = utcnow()
                kb.active_index_version_id = ver.id
                kb.embedder_profile = ver.embedder_profile
                job.status = "succeeded"
                job.error_message = None
                await session.commit()
                return

        raise InvalidOperationError("Concurrent document updates prevented atomic index switch")

    async def _execute_sync(self, job_id: str) -> None:
        from .service import knowledge_service as svc
        async with get_session() as session:
            job = await session.get(Job, job_id)
            assert job is not None
            kb = await session.get(KnowledgeBase, job.kb_id)
            assert kb is not None
            sync_root = Path(job.payload_json["sync_dir"])
            kb_id = kb.id
            kb_slug = kb.slug
            kb_delimiter = kb.chunk_delimiter

        supported = get_supported_extensions()
        discovered: dict[str, Path] = {}
        for path in sorted(sync_root.rglob("*")):
            if not path.is_file():
                continue
            ext = infer_extension(path.name)
            if ext not in supported:
                continue
            rel_uri = f"sync://{path.relative_to(sync_root).as_posix()}"
            discovered[rel_uri] = path

        async with get_session() as session:
            existing_docs = list(
                (
                    await session.scalars(
                        select(Document).where(
                            Document.kb_id == kb_id,
                            Document.source_type == "sync_dir",
                            Document.status == "active",
                        )
                    )
                ).all()
            )
            existing_map: dict[str, tuple[int, str]] = {
                doc.source_uri: (doc.id, doc.content_sha256) for doc in existing_docs
            }
            job = await session.get(Job, job_id)
            assert job is not None
            job.checkpoint_json = {
                "done_docs": 0,
                "total_docs": len(discovered),
            }
            await session.commit()

        # Soft-delete files removed from sync directory immediately.
        for uri, (doc_id, _sha) in existing_map.items():
            if uri not in discovered:
                await svc.remove_document(kb_slug, doc_id)

        processed = 0
        for rel_uri, file_path in discovered.items():
            if job_id in self._cancel_flags:
                raise asyncio.CancelledError()
            raw_bytes = file_path.read_bytes()
            sha = compute_sha256(raw_bytes)
            existing = existing_map.get(rel_uri)
            if existing is not None and existing[1] == sha:
                processed += 1
                continue

            ext = infer_extension(file_path.name)
            blocks = parse_document_blocks(
                raw_bytes, ext=ext, title=file_path.name, delimiter=kb_delimiter
            )
            await svc.upsert_parsed_document(
                kb_slug,
                title=file_path.name,
                ext=ext,
                source_type="sync_dir",
                source_uri=rel_uri,
                content_sha256=sha,
                serialized_blocks=serialize_blocks(blocks),
            )
            processed += 1
            async with get_session() as session:
                job = await session.get(Job, job_id)
                if job is not None:
                    job.checkpoint_json = {
                        "done_docs": processed,
                        "total_docs": len(discovered),
                    }
                    await session.commit()

        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is not None:
                job.status = "succeeded"
                job.checkpoint_json = {
                    "done_docs": processed,
                    "total_docs": len(discovered),
                }
                await session.commit()
