from typing import Any

from arclet.alconna import Args, Option, Subcommand

import knowledge as kb

from ....errors import DocumentNotFoundError, KBNotFoundError
from ....i18n import Lang
from ...commands import confirm, invalid

commands = [
    Subcommand("list"),
    *(Subcommand(name, Args["slug", str]) for name in ("info", "create", "archive", "restore", "purge")),
    Subcommand("rename", Args["slug", str]["title", str]),
    Subcommand(
        "doc",
        Subcommand("list", Args["slug", str]),
        Subcommand("add", Args["slug", str]["title", str]["content", str]),
        *(Subcommand(name, Args["slug", str]["doc_id", int]) for name in ("info", "remove", "chunks")),
    ),
    Subcommand("search", Args["slug", str]["query", str], Option("--top", Args["count", int])),
    Subcommand("index", *(Subcommand(name, Args["slug", str]) for name in ("list", "rebuild", "drop"))),
    Subcommand(
        "job",
        Subcommand("list", Args["slug?", str]),
        *(Subcommand(name, Args["job_id", str]) for name in ("info", "cancel", "retry")),
    ),
    Subcommand("health"),
    Subcommand("model"),
]


async def execute(name: str, action: str, **args: Any) -> Any:
    slug = args.get("slug", "")
    match name, action:
        case "list", "":
            return await kb.list_kbs(include_archived=True)
        case "info", "":
            if (base := await kb.get_kb(slug)) is None:
                raise KBNotFoundError(slug)
            return base
        case "create", "":
            return await kb.create_kb(slug)
        case "rename", "":
            return await kb.update_kb(slug, name=args["title"])
        case "restore", "":
            return await kb.restore_kb(slug)
        case (("archive" | "purge"), ""):
            await confirm(f"{name} {slug}", lambda: kb.get_kb(slug))
            await kb.delete_kb(slug, purge=name == "purge")
        case "doc", "list":
            return await kb.list_documents(slug)
        case "doc", "add":
            return await kb.add_document(slug, title=args["title"], chunks=[kb.ChunkInput(content=args["content"])])
        case "doc", "info":
            if (doc := await kb.get_document(slug, args["doc_id"])) is None:
                raise DocumentNotFoundError(slug, args["doc_id"])
            return doc
        case "doc", "chunks":
            return await kb.list_chunks(slug, args["doc_id"])
        case "doc", "remove":
            doc_id = args["doc_id"]
            await confirm(f"doc remove {slug} {doc_id}", lambda: kb.get_document(slug, doc_id))
            await kb.remove_document(slug, doc_id)
        case "search", "":
            return await kb.search(args["query"], kb_slugs=[slug], top_k=args.get("count", 5))
        case "index", "list":
            return await kb.list_index_versions(slug)
        case "index", "rebuild":
            return await kb.rebuild_kb(slug)
        case "index", "drop":
            await confirm(f"index drop {slug}", lambda: kb.list_index_versions(slug))
            await kb.drop_index(slug)
        case "job", "list":
            return await kb.list_jobs(slug or None)
        case "job", "info":
            return await kb.get_job(args["job_id"])
        case "job", "cancel":
            job_id = args["job_id"]
            await confirm(f"job cancel {job_id}", lambda: kb.get_job(job_id))
            return await kb.cancel_job(job_id)
        case "job", "retry":
            return await kb.retry_job(args["job_id"])
        case "health", "":
            return await kb.check_health()
        case "model", "":
            return await kb.check_model() or Lang.nbp_knowledge.vector.disabled()
        case _:
            raise invalid()
