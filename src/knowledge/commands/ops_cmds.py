from pathlib import Path

from arclet.alconna import Arparma
from nonebot.adapters import Event
from nonebot.matcher import Matcher
from uniperm import perm_guard

from ..i18n import t
from ..services import knowledge_service
from .definition import PERM_KB_ADMIN, PERM_KB_READ, kb_cmd
from .formatting import (
    format_embedder_checks,
    localize_job_type,
    localize_status,
    run_command,
)


async def exec_status(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("status.slug"))
    kb = await knowledge_service.get_kb(slug)
    if kb is None:
        return t("error.kb_not_found", slug=slug)
    vers = await knowledge_service.list_index_versions(slug)
    lines = [t("reply.status_header", slug=kb.slug, active_ver=kb.active_index_version_id or "-")]
    for ver in vers:
        lines.append(
            t(
                "reply.status_ver_item",
                ver_no=ver.version_no,
                id=ver.id,
                status=localize_status(ver.status),
                embedder=ver.embedder_profile,
                provider=ver.provider,
                model=ver.model_name,
                dim=ver.dimension,
            )
        )
    return "\n".join(lines)


async def exec_reindex(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("reindex.slug"))
    embedder = arp.query("reindex.embedder.embedder")
    job = await knowledge_service.jobs.enqueue_reindex(slug, embedder_profile=embedder)
    return t(
        "reply.job_queued",
        job_id=job.id,
        job_type=localize_job_type(job.job_type),
        slug=slug,
    )


async def exec_jobs(arp: Arparma, _event: Event) -> str:
    slug = arp.query("jobs.slug")
    jobs = await knowledge_service.jobs.list_jobs(slug)
    if not jobs:
        return t("reply.jobs_empty")
    lines = [t("reply.jobs_header", count=len(jobs))]
    for item in jobs:
        lines.append(
            t(
                "reply.jobs_item",
                id=item.id,
                slug=item.kb_slug,
                job_type=localize_job_type(item.job_type),
                status=localize_status(item.status),
                done=item.checkpoint.get("done_docs", 0),
                total=item.checkpoint.get("total_docs", 0),
            )
        )
    return "\n".join(lines)


async def exec_job(arp: Arparma, _event: Event) -> str:
    job_id = str(arp.query("job.job_id"))
    item = await knowledge_service.jobs.get_job(job_id)
    return t(
        "reply.job_detail",
        id=item.id,
        slug=item.kb_slug,
        job_type=localize_job_type(item.job_type),
        status=localize_status(item.status),
        done=item.checkpoint.get("done_docs", 0),
        total=item.checkpoint.get("total_docs", 0),
        error=item.error_message or "-",
    )


async def exec_retry(arp: Arparma, _event: Event) -> str:
    job_id = str(arp.query("retry.job_id"))
    item = await knowledge_service.jobs.retry_job(job_id)
    return t("reply.job_retried", job_id=item.id)


async def exec_cancel(arp: Arparma, _event: Event) -> str:
    job_id = str(arp.query("cancel.job_id"))
    ok, item = await knowledge_service.jobs.cancel_job(job_id)
    if ok:
        return t("reply.job_cancelled", job_id=item.id)
    return t("reply.job_not_cancellable", job_id=item.id, status=localize_status(item.status))


async def exec_models(_arp: Arparma, _event: Event) -> str:
    checks = await knowledge_service.check_models()
    header = t("reply.models_header", count=len(checks))
    return "\n".join([header, *format_embedder_checks(checks)])


async def exec_check(arp: Arparma, _event: Event) -> str:
    slug = arp.query("check.slug")
    health = await knowledge_service.check_health(slug)
    header = t(
        "reply.check_header",
        dialect=health.dialect,
        storage_ok=localize_status("ok" if health.storage_ok else "error"),
        storage_detail=health.storage_detail,
    )
    return "\n".join([header, *format_embedder_checks(health.embedders)])


async def exec_export(arp: Arparma, _event: Event) -> str:
    output = str(arp.query("export.output"))
    kb_count, doc_count = await knowledge_service.export_archive(Path(output))
    return t("reply.exported", kb_count=kb_count, doc_count=doc_count, path=output)


async def exec_import(arp: Arparma, _event: Event) -> str:
    input_path = str(arp.query("import.input_path"))
    kb_count, doc_count = await knowledge_service.import_archive(Path(input_path))
    return t("reply.imported", kb_count=kb_count, doc_count=doc_count, path=input_path)


@kb_cmd.assign("status", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_status(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "status", lambda: exec_status(arp, event))


@kb_cmd.assign("reindex", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_reindex(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "reindex", lambda: exec_reindex(arp, event))


@kb_cmd.assign("jobs", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_jobs(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "jobs", lambda: exec_jobs(arp, event))


@kb_cmd.assign("job", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_job(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "job", lambda: exec_job(arp, event))


@kb_cmd.assign("retry", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_retry(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "retry", lambda: exec_retry(arp, event))


@kb_cmd.assign("cancel", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_cancel(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "cancel", lambda: exec_cancel(arp, event))


@kb_cmd.assign("models", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_models(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "models", lambda: exec_models(arp, event))


@kb_cmd.assign("check", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_check(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "check", lambda: exec_check(arp, event))


@kb_cmd.assign("export", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_export(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "export", lambda: exec_export(arp, event))


@kb_cmd.assign("import", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_import(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "import", lambda: exec_import(arp, event))
