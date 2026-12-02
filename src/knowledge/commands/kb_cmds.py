from arclet.alconna import Arparma
from nonebot.adapters import Event
from nonebot.matcher import Matcher
from uniperm import perm_guard

from ..i18n import t
from ..services import knowledge_service
from .definition import PERM_KB_ADMIN, PERM_KB_READ, kb_cmd
from .formatting import localize_status, run_command


async def exec_list(arp: Arparma, _event: Event) -> str:
    include_archived = bool(arp.query("list.all.value", False))
    kbs = await knowledge_service.list_kbs(include_archived=include_archived)
    if not kbs:
        return t("reply.kb_list_empty")
    lines = [t("reply.kb_list_header", count=len(kbs))]
    for item in kbs:
        lines.append(
            t(
                "reply.kb_list_item",
                slug=item.slug,
                name=item.name,
                status=localize_status(item.status),
                embedder=item.embedder_profile,
                docs=item.doc_count,
                chunks=item.chunk_count,
            )
        )
    return "\n".join(lines)


async def exec_create(arp: Arparma, _event: Event) -> str:
    kb = await knowledge_service.create_kb(
        str(arp.query("create.slug")),
        name=arp.query("create.name.name"),
        description=str(arp.query("create.desc.desc") or ""),
        embedder=arp.query("create.embedder.embedder"),
        chunk_max_tokens=arp.query("create.chunk-tokens.chunk_tokens"),
        chunk_overlap_tokens=arp.query("create.chunk-overlap.chunk_overlap"),
        chunk_delimiter=arp.query("create.delimiter.delimiter"),
        sync_dir=arp.query("create.sync-dir.sync_dir"),
    )
    return t("reply.kb_created", slug=kb.slug, name=kb.name, embedder=kb.embedder_profile)


async def exec_info(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("info.slug"))
    kb = await knowledge_service.get_kb(slug)
    if kb is None:
        return t("error.kb_not_found", slug=slug)
    default_lbl = t("cmd.status_label.default")
    return t(
        "reply.kb_info",
        slug=kb.slug,
        name=kb.name,
        status=localize_status(kb.status),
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


async def exec_update(arp: Arparma, _event: Event) -> str:
    kb = await knowledge_service.update_kb(
        str(arp.query("update.slug")),
        name=arp.query("update.name.name"),
        description=arp.query("update.desc.desc"),
        chunk_max_tokens=arp.query("update.chunk-tokens.chunk_tokens"),
        chunk_overlap_tokens=arp.query("update.chunk-overlap.chunk_overlap"),
        chunk_delimiter=arp.query("update.delimiter.delimiter"),
        sync_dir=arp.query("update.sync-dir.sync_dir"),
    )
    return t("reply.kb_updated", slug=kb.slug)


async def exec_delete(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("delete.slug"))
    purge = bool(arp.query("delete.purge.value", False))
    await knowledge_service.delete_kb(slug, purge=purge)
    return t("reply.kb_purged" if purge else "reply.kb_archived", slug=slug)


@kb_cmd.assign("list", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_list(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "list", lambda: exec_list(arp, event))


@kb_cmd.assign("create", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_create(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "create", lambda: exec_create(arp, event))


@kb_cmd.assign("info", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_info(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "info", lambda: exec_info(arp, event))


@kb_cmd.assign("update", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_update(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "update", lambda: exec_update(arp, event))


@kb_cmd.assign("delete", parameterless=[perm_guard(PERM_KB_ADMIN)])
async def _on_delete(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "delete", lambda: exec_delete(arp, event))
