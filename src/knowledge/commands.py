import difflib
import re
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal

from nonebot import on_shell_command
from nonebot.adapters import Bot, Event
from nonebot.exception import MatcherException, ParserExit
from nonebot.matcher import Matcher
from nonebot.params import ShellCommandArgs, ShellCommandArgv
from nonebot.permission import SUPERUSER, Permission
from nonebot.rule import ArgumentParser, Namespace

from .exceptions import KnowledgeError, PermissionDeniedError
from .i18n import t, t_list
from .schemas import EmbedderCheckResult
from .service import knowledge_service

RoleLevel = Literal["read", "write", "admin", "superuser"]
HelpCategory = Literal["kb", "doc", "search", "index", "admin"]
SubcommandHandler = Callable[[Namespace, Event], Awaitable[str]]
PermissionChecker = Callable[[Bot, Event, str, RoleLevel, Namespace], Awaitable[bool]]
ArgSpec = tuple[tuple[str, ...], dict[str, Any]]

ROLE_RANK: dict[str, int] = {"read": 1, "write": 2, "editor": 2, "admin": 3, "superuser": 4}
_CATEGORY_ORDER: tuple[tuple[HelpCategory, str], ...] = (
    ("kb", "cmd.help.cat_kb"),
    ("doc", "cmd.help.cat_doc"),
    ("search", "cmd.help.cat_search"),
    ("index", "cmd.help.cat_index"),
    ("admin", "cmd.help.cat_admin"),
)


@dataclass(frozen=True, slots=True)
class _SubcommandSpec:
    name: str
    help_key: str
    role: RoleLevel
    category: HelpCategory
    args: tuple[ArgSpec, ...]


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
_SUBCOMMAND_SPECS: dict[str, _SubcommandSpec] = {}


def _arg(*flags: str, **kwargs: Any) -> ArgSpec:
    return (flags, kwargs)


def _infer_category(name: str) -> HelpCategory:
    if name in {"list", "create", "info", "update", "delete"}:
        return "kb"
    if name in {"docs", "add", "add-text", "replace", "remove", "sync"}:
        return "doc"
    if name == "search":
        return "search"
    if name in {"status", "reindex", "jobs", "job", "retry", "cancel"}:
        return "index"
    return "admin"


def subcommand(
    name: str,
    *,
    help_key: str,
    role: RoleLevel = "admin",
    category: HelpCategory | None = None,
    args: tuple[ArgSpec, ...] = (),
):
    """Register a /kb subcommand parser together with its required role and async handler."""

    def decorator(fn: SubcommandHandler) -> SubcommandHandler:
        resolved_cat = category or _infer_category(name)
        _SUBCOMMAND_SPECS[name] = _SubcommandSpec(
            name=name,
            help_key=help_key,
            role=role,
            category=resolved_cat,
            args=args,
        )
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


def render_main_help() -> str:
    """Render a clean, categorized, localized help overview for /kb."""
    lines = [t("cmd.kb.desc"), t("cmd.help.usage_line")]
    pad_width = max((len(n) for n in _SUBCOMMAND_SPECS), default=12) + 2

    for cat_id, cat_title_key in _CATEGORY_ORDER:
        items = [spec for spec in _SUBCOMMAND_SPECS.values() if spec.category == cat_id]
        if not items:
            continue
        lines.append("")
        lines.append(f"[{t(cat_title_key)}]")
        for spec in items:
            lines.append(f"  {spec.name.ljust(pad_width)}{t(spec.help_key)}")
    return "\n".join(lines)


_MISSING_ARGS_RE = re.compile(r"the following arguments are required:\s*(.+)$")
_UNKNOWN_ARGS_RE = re.compile(r"unrecognized arguments:\s*(.+)$")
_INVALID_CHOICE_RE = re.compile(r"invalid choice:\s*(.+?)\s*\(choose from\s*(.+)\)$")
_INVALID_VAL_RE = re.compile(r"argument\s+(.+?):\s+invalid\s+\w+\s+value:\s*(.+)$")
_EXPECTED_ARG_RE = re.compile(r"argument\s+(.+?):\s+expected\s+.+\s+argument")


def _localize_role(role: str) -> str:
    key = f"cmd.role.{role}"
    translated = t(key)
    return role if translated == key else translated


def _localize_status(status: str) -> str:
    key = f"cmd.status_label.{status}"
    translated = t(key)
    return status if translated == key else translated


def _localize_mode(mode: str) -> str:
    return _localize_status(f"mode_{mode}")


def _localize_job_type(job_type: str) -> str:
    return _localize_status(f"job_{job_type}")


def _localize_parse_detail(detail: str) -> str:
    m = _MISSING_ARGS_RE.search(detail)
    if m:
        return t("cmd.help.err_missing_args", args=m.group(1).strip())
    m = _UNKNOWN_ARGS_RE.search(detail)
    if m:
        return t("cmd.help.err_unknown_args", args=m.group(1).strip())
    m = _INVALID_CHOICE_RE.search(detail)
    if m:
        return t("cmd.help.err_invalid_choice", val=m.group(1).strip(), choices=m.group(2).strip())
    m = _INVALID_VAL_RE.search(detail)
    if m:
        return t("cmd.help.err_invalid_value", arg=m.group(1).strip(), val=m.group(2).strip())
    m = _EXPECTED_ARG_RE.search(detail)
    if m:
        return t("cmd.help.err_expected_arg", arg=m.group(1).strip())
    return detail


def _format_arg_usage_token(flags: tuple[str, ...], opts: dict[str, Any]) -> str:
    label = "/".join(flags)
    is_opt = label.startswith("-")
    action = opts.get("action")
    nargs = opts.get("nargs")
    choices = opts.get("choices")

    if not is_opt:
        if nargs == "?":
            return f"[{label}]"
        if nargs in ("+", "*"):
            return f"<{label}...>"
        return f"<{label}>"

    if action in ("store_true", "store_false"):
        return f"[{label}]"

    placeholder = t("cmd.help.value_placeholder")
    val_hint = f"{{{'|'.join(str(c) for c in choices)}}}" if choices else placeholder
    token = f"{label} {val_hint}"
    return token if opts.get("required") else f"[{token}]"


def render_subcommand_help(name: str) -> str:
    """Render a clean, localized detail card for a specific /kb subcommand."""
    spec = _SUBCOMMAND_SPECS.get(name)
    if spec is None:
        return render_main_help()

    usage_tokens = [f"/kb {spec.name}"]
    arg_rows: list[tuple[str, str]] = []

    for flags, opts in spec.args:
        usage_tokens.append(_format_arg_usage_token(flags, opts))
        label = ", ".join(flags)
        help_id = opts.get("help_key")
        desc = t(help_id) if isinstance(help_id, str) else ""
        default_val = opts.get("default")
        if (
            default_val is not None
            and default_val != ""
            and opts.get("action") not in ("store_true", "store_false")
        ):
            desc += t("cmd.help.default_suffix", default=default_val)
        arg_rows.append((label, desc))

    lines = [
        t("cmd.help.sub_usage", usage=" ".join(usage_tokens)),
        t("cmd.help.sub_desc", desc=t(spec.help_key), role=_localize_role(spec.role)),
    ]
    if arg_rows:
        pad_width = max(len(lbl) for lbl, _ in arg_rows) + 2
        lines.append("")
        lines.append(t("cmd.help.sub_args_header"))
        for lbl, desc in arg_rows:
            lines.append(f"  {lbl.ljust(pad_width)}{desc}")
    return "\n".join(lines)


def format_parse_exit(err: ParserExit, argv: list[Any] | None = None) -> str:
    """Format argparse help or error exit into clean localized chat text."""
    str_tokens = [str(tok).strip() for tok in (argv or []) if str(tok).strip()]
    first = str_tokens[0] if str_tokens else ""

    if err.status == 0:
        if first in _SUBCOMMAND_SPECS:
            return render_subcommand_help(first)
        return render_main_help()

    if first and not first.startswith("-") and first not in _SUBCOMMAND_SPECS:
        matches = difflib.get_close_matches(first, list(_SUBCOMMAND_SPECS), n=3, cutoff=0.5)
        if matches:
            headline = t(
                "cmd.help.err_unknown_subcmd_suggest",
                name=first,
                suggestions=", ".join(matches),
            )
        else:
            headline = t("cmd.help.err_unknown_subcmd", name=first)
        return f"{headline}\n{t('cmd.help.parse_hint')}"

    raw_msg = (err.message or "").strip()
    detail = raw_msg.splitlines()[-1].strip() if raw_msg else "invalid syntax"
    for prefix in ("kb: error:", "error:"):
        if prefix in detail:
            detail = detail.split(prefix, 1)[-1].strip()

    error_line = t("cmd.help.parse_error", detail=_localize_parse_detail(detail))
    if first in _SUBCOMMAND_SPECS:
        return f"{error_line}\n\n{render_subcommand_help(first)}"
    return f"{error_line}\n{t('cmd.help.parse_hint')}"


_SNIPPET_FENCE_RE = re.compile(r"^\s*(```+|---+|\*\*\*+)\s*$")


def _format_search_snippet(content: str, *, max_chars: int = 260, max_lines: int = 6) -> str:
    """Clean markdown noise and preserve readable line structure for chat display."""
    cleaned_lines: list[str] = []
    prev_blank = False
    for raw_line in content.replace("\r\n", "\n").split("\n"):
        if _SNIPPET_FENCE_RE.match(raw_line):
            continue
        line = raw_line.strip()
        if not line:
            if cleaned_lines and not prev_blank:
                cleaned_lines.append("")
                prev_blank = True
            continue
        cleaned_lines.append(line)
        prev_blank = False

    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()

    truncated = False
    if len(cleaned_lines) > max_lines:
        cleaned_lines = cleaned_lines[:max_lines]
        truncated = True

    text = "\n".join(cleaned_lines)
    if len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    elif truncated:
        text = text.rstrip() + "\n..."
    return text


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
                status=_localize_status(item.status),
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
        _arg("--delimiter", default=None, help_key="cmd.arg.delimiter"),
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
        chunk_delimiter=ns.delimiter,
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
    default_lbl = t("cmd.status_label.default")
    return t(
        "reply.kb_info",
        slug=kb.slug,
        name=kb.name,
        status=_localize_status(kb.status),
        desc=kb.description or "-",
        embedder=kb.embedder_profile,
        dim=kb.active_dimension or "-",
        ver=kb.active_index_version_id or "-",
        max_tokens=kb.chunk_max_tokens or default_lbl,
        overlap=kb.chunk_overlap_tokens if kb.chunk_overlap_tokens is not None else default_lbl,
        delimiter=kb.chunk_delimiter or default_lbl,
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
        _arg("--delimiter", default=None, help_key="cmd.arg.delimiter"),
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
        chunk_delimiter=ns.delimiter,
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
        _arg("--delimiter", default=None, help_key="cmd.arg.delimiter"),
    ),
)
async def _cmd_add(ns: Namespace, event: Event) -> str:
    content, resolved_title, uri = await _resolve_document_input(ns.source, event, ns.title)
    doc = await knowledge_service.add_document(
        ns.slug,
        content=content,
        title=resolved_title,
        source_uri=uri,
        delimiter=ns.delimiter,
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
        _arg("--delimiter", default=None, help_key="cmd.arg.delimiter"),
    ),
)
async def _cmd_replace(ns: Namespace, event: Event) -> str:
    content, resolved_title, _ = await _resolve_document_input(ns.source, event, ns.title)
    doc = await knowledge_service.update_document(
        ns.slug,
        ns.doc_id,
        content=content,
        title=resolved_title,
        delimiter=ns.delimiter,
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
    return t(
        "reply.job_queued",
        job_id=job.id,
        job_type=_localize_job_type(job.job_type),
        slug=ns.slug,
    )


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
    sections: list[str] = []
    if result.degraded_kbs:
        sections.append(t("reply.search_degraded", kbs=", ".join(sorted(result.degraded_kbs))))
    if not result.hits:
        sections.append(t("reply.search_empty", query=query_text))
        return "\n".join(sections)

    sections.append(
        t(
            "reply.search_header",
            query=query_text,
            count=len(result.hits),
            mode=_localize_mode(result.mode),
        )
    )
    for idx, hit in enumerate(result.hits, start=1):
        page_lbl = t("cmd.status_label.page_fmt", page=hit.page_no) if hit.page_no else ""
        loc_parts = [p for p in (hit.section_path, page_lbl) if p]
        loc = f" [{' / '.join(loc_parts)}]" if loc_parts else ""
        snippet = _format_search_snippet(hit.content)
        sections.append(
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
    return "\n\n".join(sections)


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
                status=_localize_status(ver.status),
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
    return t(
        "reply.job_queued",
        job_id=job.id,
        job_type=_localize_job_type(job.job_type),
        slug=ns.slug,
    )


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
                job_type=_localize_job_type(item.job_type),
                status=_localize_status(item.status),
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
        job_type=_localize_job_type(item.job_type),
        status=_localize_status(item.status),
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
    return t("reply.job_not_cancellable", job_id=item.id, status=_localize_status(item.status))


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
        storage_ok=_localize_status("ok" if health.storage_ok else "error"),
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
    return t("reply.editor_added", user_id=grant.user_id, role=_localize_role(grant.role))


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
                role=_localize_role(item.role),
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
        return render_main_help()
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
    argv: Annotated[list[Any] | None, ShellCommandArgv()] = None,
) -> None:
    await matcher.finish(format_parse_exit(err, argv))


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
        params = dict(exc.params)
        if exc.code == "permission_denied" and "role" in params:
            params["role"] = _localize_role(str(params["role"]))
        await matcher.finish(t(f"error.{exc.code}", **params))
    await matcher.finish(output)
