from typing import Literal, cast

from arclet.alconna import Arparma
from nonebot.adapters import Bot, Event
from nonebot.matcher import Matcher
from uniperm import perm_guard

from ..exceptions import InvalidOperationError
from ..i18n import t
from ..services import knowledge_service
from .definition import PERM_KB_READ, PERM_KB_WRITE, kb_cmd
from .formatting import (
    format_search_snippet,
    localize_job_type,
    localize_mode,
    resolve_document_input,
    run_command,
)


async def exec_docs(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("docs.slug"))
    limit = int(arp.query("docs.limit.limit") or 20)
    offset = int(arp.query("docs.offset.offset") or 0)
    docs = await knowledge_service.list_documents(slug, limit=limit, offset=offset)
    if not docs:
        return t("reply.docs_empty", slug=slug)
    lines = [t("reply.docs_header", slug=slug, count=len(docs))]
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


async def exec_add(arp: Arparma, event: Event, bot: Bot | None = None) -> str:
    slug = str(arp.query("add.slug"))
    source = arp.query("add.source")
    title = arp.query("add.title.title")
    delimiter = arp.query("add.delimiter.delimiter")
    content, resolved_title, uri = await resolve_document_input(source, event, title, bot=bot)
    doc = await knowledge_service.add_document(
        slug,
        content=content,
        title=resolved_title,
        source_uri=uri,
        delimiter=delimiter,
    )
    return t(
        "reply.doc_added",
        doc_id=doc.id,
        title=doc.title,
        slug=slug,
        chunks=doc.chunk_count,
    )


async def exec_add_text(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("add-text.slug"))
    title = arp.query("add-text.title.title")
    if not title:
        raise InvalidOperationError("Option --title is required for add-text")
    parts = arp.query("add-text.content") or ()
    doc = await knowledge_service.add_document(
        slug,
        content=" ".join(str(p) for p in parts),
        title=str(title),
        source_type="text",
        doc_format="md",
    )
    return t(
        "reply.doc_added",
        doc_id=doc.id,
        title=doc.title,
        slug=slug,
        chunks=doc.chunk_count,
    )


async def exec_replace(arp: Arparma, event: Event, bot: Bot | None = None) -> str:
    slug = str(arp.query("replace.slug"))
    doc_id = int(arp.query("replace.doc_id"))
    source = arp.query("replace.source")
    title = arp.query("replace.title.title")
    delimiter = arp.query("replace.delimiter.delimiter")
    content, resolved_title, _ = await resolve_document_input(source, event, title, bot=bot)
    doc = await knowledge_service.update_document(
        slug,
        doc_id,
        content=content,
        title=resolved_title,
        delimiter=delimiter,
    )
    return t(
        "reply.doc_replaced",
        doc_id=doc.id,
        title=doc.title,
        slug=slug,
        chunks=doc.chunk_count,
    )


async def exec_remove(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("remove.slug"))
    doc_id = int(arp.query("remove.doc_id"))
    await knowledge_service.remove_document(slug, doc_id)
    return t("reply.doc_removed", doc_id=doc_id, slug=slug)


async def exec_sync(arp: Arparma, _event: Event) -> str:
    slug = str(arp.query("sync.slug"))
    job = await knowledge_service.jobs.enqueue_sync_directory(slug)
    return t(
        "reply.job_queued",
        job_id=job.id,
        job_type=localize_job_type(job.job_type),
        slug=slug,
    )


async def exec_search(arp: Arparma, _event: Event) -> str:
    kbs = str(arp.query("search.kbs"))
    query_parts = arp.query("search.query") or ()
    query_text = " ".join(str(p) for p in query_parts).strip()
    top_k = int(arp.query("search.top-k.top_k") or 5)
    mode = cast(
        Literal["hybrid", "vector", "keyword"],
        arp.query("search.mode.mode") or "hybrid",
    )
    result = await knowledge_service.search(
        query_text,
        kb=kbs,
        top_k=top_k,
        mode=mode,
        expand_section=True,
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
            mode=localize_mode(result.mode),
        )
    )
    for idx, hit in enumerate(result.hits, start=1):
        page_lbl = t("cmd.status_label.page_fmt", page=hit.page_no) if hit.page_no else ""
        loc_parts = [p for p in (hit.section_path, page_lbl) if p]
        loc = f" [{' / '.join(loc_parts)}]" if loc_parts else ""
        snippet = format_search_snippet(hit.content)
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


@kb_cmd.assign("docs", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_docs(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "docs", lambda: exec_docs(arp, event))


@kb_cmd.assign("add", parameterless=[perm_guard(PERM_KB_WRITE)])
async def _on_add(arp: Arparma, bot: Bot, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "add", lambda: exec_add(arp, event, bot))


@kb_cmd.assign("add-text", parameterless=[perm_guard(PERM_KB_WRITE)])
async def _on_add_text(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "add-text", lambda: exec_add_text(arp, event))


@kb_cmd.assign("replace", parameterless=[perm_guard(PERM_KB_WRITE)])
async def _on_replace(arp: Arparma, bot: Bot, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "replace", lambda: exec_replace(arp, event, bot))


@kb_cmd.assign("remove", parameterless=[perm_guard(PERM_KB_WRITE)])
async def _on_remove(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "remove", lambda: exec_remove(arp, event))


@kb_cmd.assign("sync", parameterless=[perm_guard(PERM_KB_WRITE)])
async def _on_sync(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "sync", lambda: exec_sync(arp, event))


@kb_cmd.assign("search", parameterless=[perm_guard(PERM_KB_READ)])
async def _on_search(arp: Arparma, event: Event, matcher: Matcher) -> None:
    await run_command(matcher, "search", lambda: exec_search(arp, event))
