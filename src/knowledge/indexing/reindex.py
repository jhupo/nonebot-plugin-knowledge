import asyncio
import uuid

from nonebot import logger
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..embedder import DIMENSION, BgeEmbedder
from ..errors import (
    InvalidOperationError,
    JobConflictError,
    JobNotFoundError,
    KBArchivedError,
    KBNotFoundError,
)
from ..storage.database import get_session, lock_and_get_kb, resolve_storage_backend
from ..storage.tables import IndexEntry, IndexVersion, Job, KnowledgeBase
from ..types import JobInfo
from .job_records import get_job, to_job_info
from .rebuild import IndexRebuilder
from .versions import create_index_version
from .writer import DocumentIndexer


def _new_job_id() -> str:
    return f"job_{uuid.uuid4().hex[:12]}"


class RebuildScheduler:
    """Schedules, resumes, and runs background index rebuilds."""

    def __init__(
        self,
        writer: DocumentIndexer,
        embedder: BgeEmbedder,
    ) -> None:
        self._rebuilder = IndexRebuilder(writer, embedder)
        self._kb_locks: dict[int, asyncio.Lock] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._cancel_flags: set[str] = set()

    def _get_reindex_lock(self, kb_id: int) -> asyncio.Lock:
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
                .where(Job.job_type == "reindex", Job.status.in_(["queued", "running"]))
                .order_by(Job.created_at.asc())
            )
            jobs = list(result.all())
            for job in jobs:
                if job.status == "running":
                    job.status = "queued"
            job_ids = [job.id for job in jobs]
            if job_ids:
                await session.commit()

        for job_id in job_ids:
            self._schedule_reindex(job_id)

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    def _schedule_reindex(self, job_id: str) -> asyncio.Task[None]:
        def cleanup(task: asyncio.Task[None]) -> None:
            if self._tasks.get(job_id) is task:
                self._tasks.pop(job_id, None)
                self._cancel_flags.discard(job_id)

        task = asyncio.create_task(self._run_reindex_job(job_id), name=f"kb-{job_id}")
        self._tasks[job_id] = task

        task.add_done_callback(cleanup)
        return task

    async def wait_for_job(self, job_id: str) -> JobInfo:
        task = self._tasks.get(job_id)
        if task is not None:
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError:
                if not task.cancelled():
                    raise
        return await get_job(job_id)

    async def _assert_no_active_job(self, session: AsyncSession, kb: KnowledgeBase) -> None:
        existing = await session.scalar(
            select(Job).where(Job.kb_id == kb.id, Job.status.in_(["queued", "running"])).limit(1)
        )
        if existing is not None:
            raise JobConflictError(kb.slug, existing.id)

    async def rebuild_kb(
        self,
        kb_slug: str,
        *,
        wait: bool = False,
    ) -> JobInfo:
        async with get_session() as session:
            kb = await lock_and_get_kb(session, kb_slug=kb_slug)
            if kb is None:
                raise KBNotFoundError(kb_slug)
            if kb.status != "active":
                raise KBArchivedError(kb_slug)
            await self._assert_no_active_job(session, kb)

            new_ver = await create_index_version(session, kb)

            job = Job(
                id=_new_job_id(),
                kb_id=kb.id,
                job_type="reindex",
                status="queued",
                target_index_version_id=new_ver.id,
                payload_json={},
                checkpoint_json={"done_doc_ids": [], "done_docs": 0, "total_docs": 0},
            )
            session.add(job)
            slug = kb.slug
            await session.commit()
            await session.refresh(job)
            info = to_job_info(job, slug)

        self._schedule_reindex(info.id)
        if wait:
            return await self.wait_for_job(info.id)
        return info

    async def retry_job(self, job_id: str, *, wait: bool = False) -> JobInfo:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            kb = await lock_and_get_kb(session, kb_id=job.kb_id)
            if kb is None:
                raise KBNotFoundError(str(job.kb_id))
            if kb.status != "active":
                raise KBArchivedError(kb.slug)
            await session.refresh(job)
            if job.status not in ("failed", "cancelled"):
                raise InvalidOperationError(
                    f"Job '{job_id}' cannot be retried in status '{job.status}'"
                )
            await self._assert_no_active_job(session, kb)

            if job.target_index_version_id is not None:
                ver = await session.get(IndexVersion, job.target_index_version_id)
                if ver is None:
                    raise InvalidOperationError(
                        f"Reindex target version {job.target_index_version_id} "
                        "was already superseded"
                    )
                ver.status = "building"
                backend = await resolve_storage_backend()
                await backend.ensure_index_version_storage(session, ver.id, DIMENSION)

            job.status = "queued"
            job.error_message = None
            slug = kb.slug
            await session.commit()
            await session.refresh(job)
            info = to_job_info(job, slug)

        self._cancel_flags.discard(job_id)
        self._schedule_reindex(job_id)
        if wait:
            return await self.wait_for_job(job_id)
        return info

    async def cancel_job(self, job_id: str) -> tuple[bool, JobInfo]:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            kb = await session.get(KnowledgeBase, job.kb_id)
            kb_slug = kb.slug if kb else str(job.kb_id)
            if job.status in ("succeeded", "failed", "cancelled"):
                return False, to_job_info(job, kb_slug)

            self._cancel_flags.add(job_id)
            if job.status == "queued":
                job.status = "cancelled"
                if job.target_index_version_id is not None:
                    ver = await session.get(IndexVersion, job.target_index_version_id)
                    if ver is not None and ver.status == "building":
                        ver.status = "cancelled"
                        backend = await resolve_storage_backend()
                        await backend.drop_index_version_storage(session, ver.id)
                        await session.execute(
                            delete(IndexEntry).where(IndexEntry.index_version_id == ver.id)
                        )
                        job.checkpoint_json = {}
                await session.commit()
                await session.refresh(job)
            info = to_job_info(job, kb_slug)

        task = self._tasks.get(job_id)
        if task is not None and not task.done():
            task.cancel()
        return True, info

    async def _run_reindex_job(self, job_id: str) -> None:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None or job.status not in ("queued", "running"):
                return
            kb_id = job.kb_id
            job_type = job.job_type

        lock = self._get_reindex_lock(kb_id)
        async with lock:
            try:
                async with get_session() as session:
                    job = await session.get(Job, job_id)
                    if job is None or job.status == "cancelled":
                        return
                    job.status = "running"
                    await session.commit()

                logger.info(
                    f"[knowledge] starting job id='{job_id}' type='{job_type}' kb_id={kb_id}"
                )
                await self._rebuilder.run(job_id)
                logger.info(f"[knowledge] job id='{job_id}' type='{job_type}' succeeded")
            except asyncio.CancelledError:
                if job_id not in self._cancel_flags:
                    raise
                logger.info(f"[knowledge] job id='{job_id}' type='{job_type}' cancelled")
                await self._finish_unsuccessful_job(job_id, "cancelled", None)
            except Exception as exc:
                logger.opt(exception=exc).error(
                    f"[knowledge] job id='{job_id}' type='{job_type}' failed: {exc}"
                )
                await self._finish_unsuccessful_job(job_id, "failed", str(exc))

    async def _finish_unsuccessful_job(
        self,
        job_id: str,
        status: str,
        error_message: str | None,
    ) -> None:
        async with get_session() as session:
            job = await session.get(Job, job_id)
            if job is None or job.status not in ("queued", "running"):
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
                        await session.execute(
                            delete(IndexEntry).where(IndexEntry.index_version_id == ver.id)
                        )
                        job.checkpoint_json = {}
            await session.commit()
