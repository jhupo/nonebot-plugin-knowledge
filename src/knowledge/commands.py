from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from nonebot import on_shell_command
from nonebot.adapters import Bot, Event
from nonebot.exception import MatcherException, ParserExit
from nonebot.matcher import Matcher
from nonebot.params import ShellCommandArgs
from nonebot.permission import SUPERUSER, Permission
from nonebot.rule import ArgumentParser, Namespace

from .exceptions import KnowledgeError, PermissionDeniedError
from .i18n import t, t_list
from .schemas import EmbedderCheckResult
from .service import knowledge_service

RoleLevel = Literal["read", "write", "admin", "superuser"]
SubcommandHandler = Callable[[Namespace, Event], Awaitable[str]]
PermissionChecker = Callable[[Bot, Event, str, RoleLevel, Namespace], Awaitable[bool]]
ArgSpec = tuple[tuple[str, ...], dict[str, Any]]

ROLE_RANK: dict[str, int] = {"read": 1, "write": 2, "editor": 2, "admin": 3, "superuser": 4}


class PermissionGate:
    """Encapsulates default SUPERUSER + DB RoleGrant checks and optional custom overrides."""

    def __init__(self) -> None:
        self.checker: PermissionChecker | None = None

    def set_checker(self, checker: PermissionChecker | None) -> None:
        self.checker = checker


permission_gate = PermissionGate()
set_permission_checker = permission_gate.set_checker

kb_parser = ArgumentParser("kb", description=t("cmd.kb.desc"))
_SUBPARSERS = kb_parser.add_subparsers(dest="subcommand")


def _arg(*flags: str, **kwargs: Any) -> ArgSpec:
    return (flags, kwargs)


def subcommand(
    name: str,
    *,
    help_key: str,
    role: RoleLevel = "admin",
    args: tuple[ArgSpec, ...] = (),
):
    """Register a /kb subcommand parser together with its required role and async handler."""

    def decorator(fn: SubcommandHandler) -> SubcommandHandler:
        parser = _SUBPARSERS.add_parser(name, help=t(help_key))
        for flags, raw_opts in args:
            opts = dict(raw_opts)
            help_id = opts.pop("help_key", None)
            if help_id is not None:
                opts["help"] = t(help_id)
            parser.add_argument(*flags, **opts)
        parser.set_defaults(handler=fn, required_role=role)
        return fn

    return decorator


def _extract_attachment_source(event: Event) -> str | None:
    """Adapter-agnostic scan for a readable file path or URL in message segments."""
    try:
        msg = event.get_message()
    except Exception:
        return None
    for seg in msg:
        if seg.is_text():
            continue
        data = seg.data or {}
        for key in ("path", "url", "file"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                candidate = val.strip()
                if candidate.startswith(("http://", "https://")) or Path(candidate).is_file():
                    return candidate
    return None


async def _resolve_document_input(
    source: str | None,
    event: Event,
    title: str | None,
) -> tuple[bytes | Path, str | None, str | None]:
    svc = knowledge_service
    effective = source or _extract_attachment_source(event)
    if not effective:
        raise KnowledgeError("Missing source", code="missing_source")

    if effective.startswith(("http://", "https://")):
        raw, remote_name = await svc.fetch_url_bytes(effective)
        return raw, title or remote_name, effective

    return Path(effective), title, None


def _format_embedder_checks(checks: list[EmbedderCheckResult]) -> list[str]:
    lines: list[str] = []
    for item in checks:
        if item.available:
            lines.append(
                t(
                    "reply.models_item_ok",
                    profile=item.profile,
                    provider=item.provider,
                    model=item.model,
                    dim=item.dimension,
                )
            )
        else:
            lines.append(
                t(
                    "reply.models_item_err",
                    profile=item.profile,
                    provider=item.provider,
                    model=item.model,
                    error=item.error,
                )
            )
    return lines


@subcommand(
    "list",
    help_key="cmd.list.help",
    role="read",
    args=(_arg("--all", action="store_true", help_key="cmd.list.arg_all"),),
)
async def _cmd_list(ns: Namespace, _event: Event) -> str:
    kbs = await knowledge_service.list_kbs(include_archived=bool(ns.all))
    if not kbs:
        return t("reply.kb_list_empty")
    lines = [t("reply.kb_list_header", count=len(kbs))]
    for item in kbs:
        lines.append(
            t(
                "reply.kb_list_item",
                slug=item.slug,
                name=item.name,
                status=item.status,
                embedder=item.embedder_profile,
                docs=item.doc_count,
                chunks=item.chunk_count,
            )
        )
    return "\n".join(lines)


@subcommand(
    "create",
    help_key="cmd.create.help",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("--name", default=None, help_key="cmd.create.arg_name"),
        _arg("--desc", default="", help_key="cmd.create.arg_desc"),
        _arg("--embedder", default=None, help_key="cmd.arg.embedder"),
        _arg("--chunk-tokens", type=int, default=None, help_key="cmd.arg.chunk_tokens"),
        _arg("--chunk-overlap", type=int, default=None, help_key="cmd.arg.chunk_overlap"),
        _arg("--sync-dir", default=None, help_key="cmd.arg.sync_dir"),
    ),
)
async def _cmd_create(ns: Namespace, _event: Event) -> str:
    kb = await knowledge_service.create_kb(
        ns.slug,
        name=ns.name,
        description=ns.desc,
        embedder=ns.embedder,
        chunk_max_tokens=ns.chunk_tokens,
        chunk_overlap_tokens=ns.chunk_overlap,
        sync_dir=ns.sync_dir,
    )
    return t("reply.kb_created", slug=kb.slug, name=kb.name, embedder=kb.embedder_profile)


@subcommand(
    "info",
    help_key="cmd.info.help",
    role="read",
    args=(_arg("slug", help_key="cmd.arg.slug"),),
)
async def _cmd_info(ns: Namespace, _event: Event) -> str:
    kb = await knowledge_service.get_kb(ns.slug)
    if kb is None:
        return t("error.kb_not_found", slug=ns.slug)
    return t(
        "reply.kb_info",
        slug=kb.slug,
        name=kb.name,
        status=kb.status,
        desc=kb.description or "-",
        embedder=kb.embedder_profile,
        dim=kb.active_dimension or "-",
        ver=kb.active_index_version_id or "-",
        max_tokens=kb.chunk_max_tokens or "default",
        overlap=kb.chunk_overlap_tokens if kb.chunk_overlap_tokens is not None else "default",
        sync_dir=kb.sync_dir or "-",
        docs=kb.doc_count,
        chunks=kb.chunk_count,
        rev=kb.doc_revision,
    )


@subcommand(
    "update",
    help_key="cmd.update.help",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("--name", default=None, help_key="cmd.update.arg_name"),
        _arg("--desc", default=None, help_key="cmd.update.arg_desc"),
        _arg("--chunk-tokens", type=int, default=None, help_key="cmd.arg.chunk_tokens"),
        _arg("--chunk-overlap", type=int, default=None, help_key="cmd.arg.chunk_overlap"),
        _arg("--sync-dir", default=None, help_key="cmd.arg.sync_dir"),
    ),
)
async def _cmd_update(ns: Namespace, _event: Event) -> str:
    kb = await knowledge_service.update_kb(
        ns.slug,
        name=ns.name,
        description=ns.desc,
        chunk_max_tokens=ns.chunk_tokens,
        chunk_overlap_tokens=ns.chunk_overlap,
        sync_dir=ns.sync_dir,
    )
    return t("reply.kb_updated", slug=kb.slug)


@subcommand(
    "delete",
    help_key="cmd.delete.help",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("--purge", action="store_true", help_key="cmd.delete.arg_purge"),
    ),
)
async def _cmd_delete(ns: Namespace, _event: Event) -> str:
    await knowledge_service.delete_kb(ns.slug, purge=bool(ns.purge))
    return t("reply.kb_purged" if ns.purge else "reply.kb_archived", slug=ns.slug)


@subcommand(
    "docs",
    help_key="cmd.docs.help",
    role="read",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("--limit", type=int, default=20, help_key="cmd.arg.limit"),
        _arg("--offset", type=int, default=0, help_key="cmd.arg.offset"),
    ),
)
async def _cmd_docs(ns: Namespace, _event: Event) -> str:
    docs = await knowledge_service.list_documents(
        ns.slug, limit=ns.limit, offset=ns.offset
    )
    if not docs:
        return t("reply.docs_empty", slug=ns.slug)
    lines = [t("reply.docs_header", slug=ns.slug, count=len(docs))]
    for item in docs:
        lines.append(
            t(
                "reply.docs_item",
                id=item.id,
                ext=item.ext,
                title=item.title,
                chunks=item.chunk_count,
                ver=item.doc_version,
            )
        )
    return "\n".join(lines)


@subcommand(
    "add",
    help_key="cmd.add.help",
    role="write",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("source", nargs="?", default=None, help_key="cmd.arg.source"),
        _arg("--title", default=None, help_key="cmd.arg.title"),
    ),
)
async def _cmd_add(ns: Namespace, event: Event) -> str:
    content, resolved_title, uri = await _resolve_document_input(ns.source, event, ns.title)
    doc = await knowledge_service.add_document(
        ns.slug,
        content=content,
        title=resolved_title,
        source_uri=uri,
    )
    return t(
        "reply.doc_added",
        doc_id=doc.id,
        title=doc.title,
        slug=ns.slug,
        chunks=doc.chunk_count,
    )


@subcommand(
    "add-text",
    help_key="cmd.add_text.help",
    role="write",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("--title", required=True, help_key="cmd.arg.title"),
        _arg("content", nargs="+", help_key="cmd.add_text.arg_content"),
    ),
)
async def _cmd_add_text(ns: Namespace, _event: Event) -> str:
    doc = await knowledge_service.add_document(
        ns.slug,
        content=" ".join(ns.content),
        title=ns.title,
        source_type="text",
        doc_format="md",
    )
    return t(
        "reply.doc_added",
        doc_id=doc.id,
        title=doc.title,
        slug=ns.slug,
        chunks=doc.chunk_count,
    )


@subcommand(
    "replace",
    help_key="cmd.replace.help",
    role="write",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("doc_id", type=int, help_key="cmd.arg.doc_id"),
        _arg("source", nargs="?", default=None, help_key="cmd.arg.source"),
        _arg("--title", default=None, help_key="cmd.arg.title"),
    ),
)
async def _cmd_replace(ns: Namespace, event: Event) -> str:
    content, resolved_title, _ = await _resolve_document_input(ns.source, event, ns.title)
    doc = await knowledge_service.update_document(
        ns.slug,
        ns.doc_id,
        content=content,
        title=resolved_title,
    )
    return t(
        "reply.doc_replaced",
        doc_id=doc.id,
        title=doc.title,
        slug=ns.slug,
        chunks=doc.chunk_count,
    )


@subcommand(
    "remove",
    help_key="cmd.remove.help",
    role="write",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("doc_id", type=int, help_key="cmd.arg.doc_id"),
    ),
)
async def _cmd_remove(ns: Namespace, _event: Event) -> str:
    await knowledge_service.remove_document(ns.slug, ns.doc_id)
    return t("reply.doc_removed", doc_id=ns.doc_id, slug=ns.slug)


@subcommand(
    "sync",
    help_key="cmd.sync.help",
    role="write",
    args=(_arg("slug", help_key="cmd.arg.slug"),),
)
async def _cmd_sync(ns: Namespace, _event: Event) -> str:
    job = await knowledge_service.jobs.enqueue_sync_directory(ns.slug)
    return t("reply.job_queued", job_id=job.id, job_type=job.job_type, slug=ns.slug)


@subcommand(
    "search",
    help_key="cmd.search.help",
    role="read",
    args=(
        _arg("kbs", help_key="cmd.search.arg_kbs"),
        _arg("query", nargs="+", help_key="cmd.search.arg_query"),
        _arg("--top-k", type=int, default=5, help_key="cmd.search.arg_top_k"),
        _arg(
            "--mode",
            choices=["hybrid", "vector", "keyword"],
            default="hybrid",
            help_key="cmd.search.arg_mode",
        ),
    ),
)
async def _cmd_search(ns: Namespace, _event: Event) -> str:
    query_text = " ".join(ns.query).strip()
    result = await knowledge_service.search(
        query_text,
        kb=ns.kbs,
        top_k=ns.top_k,
        mode=ns.mode,
    )
    lines: list[str] = []
    if result.degraded_kbs:
        lines.append(t("reply.search_degraded", kbs=", ".join(sorted(result.degraded_kbs))))
    if not result.hits:
        lines.append(t("reply.search_empty", query=query_text))
        return "\n".join(lines)

    lines.append(
        t(
            "reply.search_header",
            query=query_text,
            count=len(result.hits),
            mode=result.mode,
        )
    )
    for idx, hit in enumerate(result.hits, start=1):
        loc_parts = [p for p in (hit.section_path, f"p.{hit.page_no}" if hit.page_no else "") if p]
        loc = f" [{' / '.join(loc_parts)}]" if loc_parts else ""
        snippet = hit.content.strip().replace("\n", " ")
        if len(snippet) > 220:
            snippet = snippet[:217] + "..."
        lines.append(
            t(
                "reply.search_hit",
                idx=idx,
                kb_slug=hit.kb_slug,
                title=hit.doc_title,
                loc=loc,
                score=hit.score,
                snippet=snippet,
            )
        )
    return "\n".join(lines)


@subcommand(
    "status",
    help_key="cmd.status.help",
    role="read",
    args=(_arg("slug", help_key="cmd.arg.slug"),),
)
async def _cmd_status(ns: Namespace, _event: Event) -> str:
    svc = knowledge_service
    kb = await svc.get_kb(ns.slug)
    if kb is None:
        return t("error.kb_not_found", slug=ns.slug)
    vers = await svc.list_index_versions(ns.slug)
    lines = [t("reply.status_header", slug=kb.slug, active_ver=kb.active_index_version_id or "-")]
    for ver in vers:
        lines.append(
            t(
                "reply.status_ver_item",
                ver_no=ver.version_no,
                id=ver.id,
                status=ver.status,
                embedder=ver.embedder_profile,
                provider=ver.provider,
                model=ver.model_name,
                dim=ver.dimension,
            )
        )
    return "\n".join(lines)


@subcommand(
    "reindex",
    help_key="cmd.reindex.help",
    args=(
        _arg("slug", help_key="cmd.arg.slug"),
        _arg("--embedder", default=None, help_key="cmd.arg.embedder"),
    ),
)
async def _cmd_reindex(ns: Namespace, _event: Event) -> str:
    job = await knowledge_service.jobs.enqueue_reindex(
        ns.slug, embedder_profile=ns.embedder
    )
    return t("reply.job_queued", job_id=job.id, job_type=job.job_type, slug=ns.slug)


@subcommand(
    "jobs",
    help_key="cmd.jobs.help",
    role="read",
    args=(_arg("slug", nargs="?", default=None, help_key="cmd.arg.slug"),),
)
async def _cmd_jobs(ns: Namespace, _event: Event) -> str:
    jobs = await knowledge_service.jobs.list_jobs(ns.slug)
    if not jobs:
        return t("reply.jobs_empty")
    lines = [t("reply.jobs_header", count=len(jobs))]
    for item in jobs:
        lines.append(
            t(
                "reply.jobs_item",
                id=item.id,
                slug=item.kb_slug,
                job_type=item.job_type,
                status=item.status,
                done=item.checkpoint.get("done_docs", 0),
                total=item.checkpoint.get("total_docs", 0),
            )
        )
    return "\n".join(lines)


@subcommand(
    "job",
    help_key="cmd.job.help",
    role="read",
    args=(_arg("job_id", help_key="cmd.arg.job_id"),),
)
async def _cmd_job(ns: Namespace, _event: Event) -> str:
    item = await knowledge_service.jobs.get_job(ns.job_id)
    return t(
        "reply.job_detail",
        id=item.id,
        slug=item.kb_slug,
        job_type=item.job_type,
        status=item.status,
        done=item.checkpoint.get("done_docs", 0),
        total=item.checkpoint.get("total_docs", 0),
        error=item.error_message or "-",
    )


@subcommand("retry", help_key="cmd.retry.help", args=(_arg("job_id", help_key="cmd.arg.job_id"),))
async def _cmd_retry(ns: Namespace, _event: Event) -> str:
    item = await knowledge_service.jobs.retry_job(ns.job_id)
    return t("reply.job_retried", job_id=item.id)


@subcommand("cancel", help_key="cmd.cancel.help", args=(_arg("job_id", help_key="cmd.arg.job_id"),))
async def _cmd_cancel(ns: Namespace, _event: Event) -> str:
    ok, item = await knowledge_service.jobs.cancel_job(ns.job_id)
    if ok:
        return t("reply.job_cancelled", job_id=item.id)
    return t("reply.job_not_cancellable", job_id=item.id, status=item.status)


@subcommand("models", help_key="cmd.models.help")
async def _cmd_models(_ns: Namespace, _event: Event) -> str:
    checks = await knowledge_service.check_models()
    header = t("reply.models_header", count=len(checks))
    return "\n".join([header, *_format_embedder_checks(checks)])


@subcommand(
    "check",
    help_key="cmd.check.help",
    args=(_arg("slug", nargs="?", default=None, help_key="cmd.arg.slug"),),
)
async def _cmd_check(ns: Namespace, _event: Event) -> str:
    health = await knowledge_service.check_health(ns.slug)
    header = t(
        "reply.check_header",
        dialect=health.dialect,
        storage_ok="OK" if health.storage_ok else "ERROR",
        storage_detail=health.storage_detail,
    )
    return "\n".join([header, *_format_embedder_checks(health.embedders)])


@subcommand(
    "export",
    help_key="cmd.export.help",
    args=(_arg("output", help_key="cmd.export.arg_output"),),
)
async def _cmd_export(ns: Namespace, _event: Event) -> str:
    kb_count, doc_count = await knowledge_service.export_archive(Path(ns.output))
    return t("reply.exported", kb_count=kb_count, doc_count=doc_count, path=ns.output)


@subcommand(
    "import",
    help_key="cmd.import.help",
    args=(_arg("input", help_key="cmd.import.arg_input"),),
)
async def _cmd_import(ns: Namespace, _event: Event) -> str:
    kb_count, doc_count = await knowledge_service.import_archive(Path(ns.input))
    return t("reply.imported", kb_count=kb_count, doc_count=doc_count, path=ns.input)


@subcommand(
    "editor-add",
    help_key="cmd.editor_add.help",
    role="superuser",
    args=(
        _arg("user_id", help_key="cmd.arg.user_id"),
        _arg(
            "--role",
            choices=["editor", "admin"],
            default="editor",
            help_key="cmd.editor_add.arg_role",
        ),
    ),
)
async def _cmd_editor_add(ns: Namespace, event: Event) -> str:
    try:
        operator = event.get_user_id()
    except Exception:
        operator = "superuser"
    grant = await knowledge_service.grant_editor(
        ns.user_id, role=ns.role, granted_by=operator
    )
    return t("reply.editor_added", user_id=grant.user_id, role=grant.role)


@subcommand(
    "editor-remove",
    help_key="cmd.editor_remove.help",
    role="superuser",
    args=(_arg("user_id", help_key="cmd.arg.user_id"),),
)
async def _cmd_editor_remove(ns: Namespace, _event: Event) -> str:
    removed = await knowledge_service.revoke_editor(ns.user_id)
    key = "reply.editor_removed" if removed else "reply.editor_not_found"
    return t(key, user_id=ns.user_id)


@subcommand("editor-list", help_key="cmd.editor_list.help", role="superuser")
async def _cmd_editor_list(_ns: Namespace, _event: Event) -> str:
    grants = await knowledge_service.list_editors()
    if not grants:
        return t("reply.editors_empty")
    lines = [t("reply.editors_header", count=len(grants))]
    for item in grants:
        lines.append(
            t(
                "reply.editors_item",
                user_id=item.user_id,
                role=item.role,
                granted_by=item.granted_by or "-",
            )
        )
    return "\n".join(lines)


async def _resolve_user_role_rank(user_id: str) -> int:
    role = await knowledge_service.get_user_role(user_id)
    if role is None:
        return 0
    return ROLE_RANK.get(role, 0)


async def _allow_kb_entry(bot: Bot, event: Event) -> bool:
    if permission_gate.checker is not None:
        return True
    if await SUPERUSER(bot, event):
        return True
    try:
        user_id = event.get_user_id()
    except Exception:
        return False
    return (await _resolve_user_role_rank(user_id)) >= ROLE_RANK["read"]


async def authorize_subcommand(bot: Bot, event: Event, ns: Namespace) -> None:
    subcmd = str(getattr(ns, "subcommand", "") or "")
    required: RoleLevel = getattr(ns, "required_role", "admin")

    if permission_gate.checker is not None:
        allowed = await permission_gate.checker(bot, event, subcmd, required, ns)
        if not allowed:
            raise PermissionDeniedError(subcmd, required)
        return

    if await SUPERUSER(bot, event):
        return

    try:
        user_id = event.get_user_id()
    except Exception:
        user_id = ""
    if (await _resolve_user_role_rank(user_id)) < ROLE_RANK[required]:
        raise PermissionDeniedError(subcmd, required)


async def dispatch_subcommand(
    ns: Namespace,
    event: Event,
    *,
    bot: Bot | None = None,
) -> str:
    handler: SubcommandHandler | None = getattr(ns, "handler", None)
    if handler is None:
        return kb_parser.format_help()
    if bot is not None:
        await authorize_subcommand(bot, event, ns)
    return await handler(ns, event)


kb_cmd = on_shell_command(
    "kb",
    aliases=set(t_list("cmd.kb.aliases")),
    parser=kb_parser,
    permission=Permission(_allow_kb_entry),
    priority=5,
    block=True,
)


@kb_cmd.handle()
async def handle_kb_parse_exit(
    matcher: Matcher,
    err: Annotated[ParserExit, ShellCommandArgs()],
) -> None:
    await matcher.finish(err.message)


@kb_cmd.handle()
async def handle_kb_exec(
    bot: Bot,
    event: Event,
    matcher: Matcher,
    ns: Annotated[Namespace, ShellCommandArgs()],
) -> None:
    try:
        output = await dispatch_subcommand(ns, event, bot=bot)
    except MatcherException:
        raise
    except KnowledgeError as exc:
        if exc.code == "missing_source":
            await matcher.finish(t("reply.missing_source"))
        await matcher.finish(t(f"error.{exc.code}", **exc.params))
    await matcher.finish(output)
