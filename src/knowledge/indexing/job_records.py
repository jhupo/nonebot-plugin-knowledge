from sqlalchemy import select

from ..errors import JobNotFoundError
from ..storage.database import get_session
from ..storage.tables import Job, KnowledgeBase
from ..types import JobInfo


def to_job_info(job: Job, kb_slug: str) -> JobInfo:
    return JobInfo(
        id=job.id,
        kb_id=job.kb_id,
        kb_slug=kb_slug,
        job_type=job.job_type,
        status=job.status,
        target_index_version_id=job.target_index_version_id,
        done_docs=job.done_docs,
        total_docs=job.total_docs,
        error_message=job.error_message,
        created_at=job.created_at,
        updated_at=job.updated_at,
    )


async def get_job(job_id: str) -> JobInfo:
    async with get_session() as session:
        job = await session.get(Job, job_id)
        if job is None:
            raise JobNotFoundError(job_id)
        kb = await session.get(KnowledgeBase, job.kb_id)
        return to_job_info(job, kb.slug if kb else str(job.kb_id))


async def list_jobs(
    kb_slug: str | None = None,
    *,
    status: str | None = None,
    limit: int = 20,
) -> list[JobInfo]:
    async with get_session() as session:
        stmt = select(Job, KnowledgeBase.slug).join(KnowledgeBase, KnowledgeBase.id == Job.kb_id)
        if kb_slug:
            stmt = stmt.where(KnowledgeBase.slug == kb_slug)
        if status:
            stmt = stmt.where(Job.status == status)
        stmt = stmt.order_by(Job.created_at.desc()).limit(limit)
        rows = (await session.execute(stmt)).all()
        return [to_job_info(job, slug) for job, slug in rows]
