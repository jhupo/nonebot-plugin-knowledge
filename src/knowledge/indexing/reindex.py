import asyncio
import uuid

from nonebot import logger
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from ..bases import require_active_kb
from ..embedder import BgeEmbedder
from ..errors import (
    InvalidOperationError,
    JobConflictError,
    JobNotFoundError,
)
from ..i18n import Lang
from ..storage.database import connection, get_session, lock_and_get_kb
from ..storage.tables import IndexEntry, IndexVersion, Job, KnowledgeBase
from ..types import JobInfo
from ..vector import index_for, require_store
from .job_records import get_job, to_job_info
from .rebuild import IndexRebuilder
from .versions import create_index_version


def _new_job_id() -> str:
    return f"job_{uuid.uuid4().hex[:12]}"


class RebuildScheduler:
    """Schedules, resumes, and runs background index rebuilds."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self._rebuilder = IndexRebuilder(embedder)
        self._tasks: dict[str, asyncio.Task[None]] = {}

    async def recover_pending_jobs(self) -> None:
        """Resume queued or interrupted jobs after process restart."""
        async with get_session() as session:
            job_ids = list(
                await session.scalars(
                    select(Job.id)
                    .where(Job.job_type == "reindex", Job.status.in_(["queued", "running"]))
                    .order_by(Job.created_at.asc())
                )
            )
        for job_id in job_ids:
            if job_id not in self._tasks:
                self._schedule_reindex(job_id, recovering=True)

    async def shutdown(self) -> None:
        tasks = list(self._tasks.values())
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._tasks.clear()

    def _schedule_reindex(self, job_id: str, *, recovering: bool = False) -> None:
        def cleanup(task: asyncio.Task[None]) -> None:
            if self._tasks.get(job_id) is task:
                self._tasks.pop(job_id, None)

        task = asyncio.create_task(self._run_reindex_job(job_id, recovering=recovering), name=f"kb-{job_id}")
        self._tasks[job_id] = task

        task.add_done_callback(cleanup)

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
            kb = require_active_kb(await lock_and_get_kb(session, kb_slug=kb_slug), kb_slug)
            await self._assert_no_active_job(session, kb)

            new_ver = await create_index_version(session, kb)

            job = Job(
                id=_new_job_id(),
                kb_id=kb.id,
                job_type="reindex",
                status="queued",
                target_index_version_id=new_ver.id,
            )
            session.add(job)
            await session.flush()
            info = to_job_info(job, kb.slug)
            await session.commit()

        self._schedule_reindex(info.id)
        if wait:
            return await self.wait_for_job(info.id)
        return info

    async def retry_job(self, job_id: str, *, wait: bool = False) -> JobInfo:
        async with get_session() as session:
            require_store()
            job, base = await self._lock_job(session, job_id)
            if job is None:
                raise JobNotFoundError(job_id)
            kb = require_active_kb(base, str(job.kb_id))
            if job.status not in ("failed", "cancelled"):
                raise InvalidOperationError(Lang.nbp_knowledge.index.retry_status(job_id=job_id, status=job.status))
            await self._assert_no_active_job(session, kb)

            target = job.target_index_version_id
            ver = await session.get(IndexVersion, target) if target is not None else None
            if ver is None or ver.kb_id != kb.id or ver.status != job.status:
                raise InvalidOperationError(Lang.nbp_knowledge.index.superseded(version=target))
            ver.status = "building"
            await require_store().create_index(await connection(session), index_for(ver))

            job.status = "queued"
            job.error_message = None
            await session.flush()
            info = to_job_info(job, kb.slug)
            await session.commit()

        self._schedule_reindex(job_id)
        if wait:
            return await self.wait_for_job(job_id)
        return info

    async def cancel_job(self, job_id: str) -> tuple[bool, JobInfo]:
        async with get_session() as session, session.begin():
            job, kb = await self._lock_job(session, job_id)
            if job is None or kb is None:
                raise JobNotFoundError(job_id)
            if job.status not in ("queued", "running"):
                return False, to_job_info(job, kb.slug)
            task = self._tasks.get(job_id)
            job.status = "cancelled"
            job.done_docs = job.total_docs = 0
            if job.target_index_version_id is not None:
                ver = await session.get(IndexVersion, job.target_index_version_id)
                if ver is not None and ver.kb_id == kb.id and ver.status == "building":
                    ver.status = "cancelled"
                    await require_store().drop_index(await connection(session), index_for(ver))
                    await session.execute(delete(IndexEntry).where(IndexEntry.index_version_id == ver.id))
            await session.flush()
            info = to_job_info(job, kb.slug)
        if task is not None and not task.done():
            task.cancel()
        logger.info(Lang.nbp_knowledge.log.job_cancelled(job_id=job_id, job_type=info.job_type))
        return True, info

    @staticmethod
    async def _lock_job(session: AsyncSession, job_id: str) -> tuple[Job | None, KnowledgeBase | None]:
        # Lock in the same order as document writes and index activation.
        kb_id = await session.scalar(select(Job.kb_id).where(Job.id == job_id))
        if kb_id is None:
            return None, None
        kb = await lock_and_get_kb(session, kb_id=kb_id)
        return await session.get(Job, job_id), kb

    async def _run_reindex_job(self, job_id: str, *, recovering: bool) -> None:
        async with get_session() as session, session.begin():
            job, kb = await self._lock_job(session, job_id)
            if job is None or kb is None:
                return
            if job.status != "queued" and not (recovering and job.status == "running"):
                return
            job.status = "running"
            kb_id, job_type = kb.id, job.job_type
        try:
            logger.info(Lang.nbp_knowledge.log.job_started(job_id=job_id, job_type=job_type, kb_id=kb_id))
            await self._rebuilder.run(job_id)
            logger.info(Lang.nbp_knowledge.log.job_succeeded(job_id=job_id, job_type=job_type))
        except Exception as exc:
            logger.opt(exception=exc).error(
                Lang.nbp_knowledge.log.job_failed(job_id=job_id, job_type=job_type, reason=exc)
            )
            async with get_session() as session, session.begin():
                job, kb = await self._lock_job(session, job_id)
                if job is None or job.status != "running":
                    return
                job.status = "failed"
                job.error_message = str(exc)
                if job.target_index_version_id is not None:
                    ver = await session.get(IndexVersion, job.target_index_version_id)
                    if ver is not None and ver.kb_id == kb_id and ver.status == "building":
                        ver.status = "failed"
