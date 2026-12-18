import asyncio
import hashlib
from pathlib import Path
from typing import Any
from urllib.parse import quote

from arclet.alconna import Args, Subcommand
from nonebot import get_plugin_config, logger
from pydantic import BaseModel, Field

import knowledge as kb

from ....errors import InvalidOperationError
from ...commands import invalid, messages, schedule


class Source(BaseModel):
    kb: str = Field(min_length=1)
    path: Path


class Config(BaseModel):
    knowledge_sync_sources: list[Source] = Field(default_factory=list)
    knowledge_sync_interval: int = Field(default=0, ge=0)


config = get_plugin_config(Config)
sources = {source.kb: source.path for source in config.knowledge_sync_sources}
if len(sources) != len(config.knowledge_sync_sources):
    raise invalid()
commands = [
    Subcommand(
        "sync", Subcommand("list"), Subcommand("run", Args["slug", str]), Subcommand("status", Args["slug", str])
    )
]
_running: set[str] = set()
_status: dict[str, str] = {}


def _files(root: Path) -> list[Path]:
    if not root.is_dir() or root.is_symlink():
        raise invalid()
    base = root.resolve(strict=True)
    files = []
    pending = [root]
    while pending:
        for path in pending.pop().iterdir():
            if path.is_symlink() or path.resolve(strict=True) != base / path.relative_to(root):
                continue
            if path.is_dir():
                pending.append(path)
            elif path.is_file() and path.suffix.lower() in {".txt", ".md"}:
                files.append(path)
    return sorted(files)


def _read(root: Path, path: Path) -> tuple[str, str]:
    if path.is_symlink() or not path.resolve(strict=True).is_relative_to(root.resolve(strict=True)):
        raise invalid()
    raw = path.read_bytes()
    return hashlib.sha256(raw).hexdigest(), raw.decode("utf-8-sig")


async def _sync(slug: str, root: Path) -> str:
    paths = await asyncio.to_thread(_files, root)
    docs: dict[str, kb.DocumentInfo] = {}
    offset = 0
    while page := await kb.list_documents(slug, offset=offset):
        docs.update((doc.source_uri, doc) for doc in page)
        offset += len(page)
    added = updated = skipped = 0
    owner = hashlib.sha256(str(root.resolve()).encode()).hexdigest()
    for path in paths:
        uri = "sync://" + quote(path.relative_to(root).as_posix())
        previous = docs.get(uri)
        if previous and previous.metadata.get("sync_owner") != owner:
            raise invalid()
        digest, text = await asyncio.to_thread(_read, root, path)
        if previous and previous.metadata.get("sha256") == digest:
            skipped += 1
            continue
        chunks = [kb.ChunkInput(content=part) for i in range(0, len(text), 512) if (part := text[i : i + 512]).strip()]
        metadata = {"sync_owner": owner, "sha256": digest}
        if previous:
            await kb.update_document(
                slug,
                previous.id,
                chunks=chunks,
                metadata=previous.metadata | metadata,
                expected_version=previous.doc_version,
            )
            updated += 1
        else:
            await kb.add_document(
                slug, title=path.name, chunks=chunks, source_uri=uri, metadata=metadata, replace=False
            )
            added += 1
    return messages.sync(added=added, updated=updated, skipped=skipped)


async def run(slug: str) -> str:
    if slug not in sources:
        raise invalid()
    if slug in _running:
        raise InvalidOperationError(messages.busy())
    _running.add(slug)
    _status[slug] = messages.failed()
    try:
        _status[slug] = await _sync(slug, sources[slug])
        return _status[slug]
    finally:
        _running.remove(slug)


async def periodic_sync() -> None:
    for slug in sources:
        if slug not in _running:
            try:
                await run(slug)
            except Exception:
                logger.exception(messages.failure(name=f"sync {slug}"))


schedule("sync", config.knowledge_sync_interval, periodic_sync)


async def execute(name: str, action: str, slug: str = "") -> Any:
    if action == "list":
        return sorted(sources)
    if action == "run":
        return await run(slug)
    if action == "status" and slug in sources:
        return messages.busy() if slug in _running else _status.get(slug, messages.idle())
    raise invalid()
