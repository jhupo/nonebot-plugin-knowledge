from collections.abc import Awaitable, Callable

from arclet.alconna import Arparma
from nonebot.adapters import Event
from nonebot.matcher import Matcher

from .definition import (
    PERM_KB_ADMIN,
    PERM_KB_READ,
    PERM_KB_WRITE,
    format_kb_help,
    kb_alc,
    kb_cmd,
)
from .doc_cmds import (
    exec_add,
    exec_add_text,
    exec_docs,
    exec_remove,
    exec_replace,
    exec_search,
    exec_sync,
)
from .formatting import finish_text, split_message_by_utf8_bytes
from .kb_cmds import exec_create, exec_delete, exec_info, exec_list, exec_update
from .ops_cmds import (
    exec_cancel,
    exec_check,
    exec_export,
    exec_import,
    exec_job,
    exec_jobs,
    exec_models,
    exec_reindex,
    exec_retry,
    exec_status,
)

_EXECUTORS: dict[str, Callable[[Arparma, Event], Awaitable[str]]] = {
    "list": exec_list,
    "create": exec_create,
    "info": exec_info,
    "update": exec_update,
    "delete": exec_delete,
    "docs": exec_docs,
    "add": exec_add,
    "add-text": exec_add_text,
    "replace": exec_replace,
    "remove": exec_remove,
    "sync": exec_sync,
    "search": exec_search,
    "status": exec_status,
    "reindex": exec_reindex,
    "jobs": exec_jobs,
    "job": exec_job,
    "retry": exec_retry,
    "cancel": exec_cancel,
    "models": exec_models,
    "check": exec_check,
    "export": exec_export,
    "import": exec_import,
}


async def dispatch_arparma(arp: Arparma, event: Event) -> str:
    """Dispatch a parsed Alconna Arparma result to its subcommand executor."""
    for name, fn in _EXECUTORS.items():
        if arp.find(name):
            return await fn(arp, event)
    return format_kb_help()


@kb_cmd.handle()
async def _on_kb_help(matcher: Matcher) -> None:
    """Fallback returning compact grouped help when bare `/kb` is invoked."""
    await finish_text(matcher, format_kb_help())


__all__ = [
    "PERM_KB_ADMIN",
    "PERM_KB_READ",
    "PERM_KB_WRITE",
    "dispatch_arparma",
    "finish_text",
    "format_kb_help",
    "kb_alc",
    "kb_cmd",
    "split_message_by_utf8_bytes",
]
