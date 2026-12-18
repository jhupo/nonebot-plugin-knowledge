import asyncio
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

from arclet.alconna import Args, Subcommand
from nonebot import get_plugin_config
from nonebot_plugin_localstore import get_data_dir
from pydantic import BaseModel, Field

import knowledge as kb

from ....backups import KnowledgeArchive
from ...commands import confirm, invalid, schedule


class Config(BaseModel):
    knowledge_backup_interval: int = Field(default=0, ge=0)
    knowledge_backup_keep: int = Field(default=7, ge=1)


config = get_plugin_config(Config)
directory = get_data_dir("knowledge") / "backups"
_lock = asyncio.Lock()
_name = re.compile(r"(auto|manual)-[0-9]{8}T[0-9]{12}-[0-9a-f]{8}")
commands = [
    Subcommand(
        "backup",
        Subcommand("create"),
        Subcommand("list"),
        *(Subcommand(action, Args["archive", str]) for action in ("info", "restore", "delete")),
    )
]


def _check_directory() -> None:
    if directory.resolve() != directory.parent.resolve() / directory.name:
        raise invalid()


def _path(name: str) -> Path:
    if not _name.fullmatch(name):
        raise invalid()
    path = directory / f"{name}.json"
    _check_directory()
    if path.is_symlink():
        raise invalid()
    return path


def archives() -> list[str]:
    _check_directory()
    return sorted(
        (p.stem for p in directory.glob("*.json") if _name.fullmatch(p.stem) and not p.is_symlink() and p.is_file()),
        reverse=True,
    )


async def create(*, automatic: bool = False) -> str:
    async with _lock:
        prefix = "auto" if automatic else "manual"
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%f")
        name = f"{prefix}-{stamp}-{uuid4().hex[:8]}"
        await kb.export_archive(_path(name))
        if automatic:
            old = [item for item in archives() if item.startswith("auto-")]
            for item in old[config.knowledge_backup_keep :]:
                _path(item).unlink()
        return name


async def periodic_backup() -> None:
    await create(automatic=True)


schedule("backup", config.knowledge_backup_interval, periodic_backup)


async def execute(name: str, action: str, archive: str = "") -> Any:
    if action == "create":
        return await create()
    if action == "list":
        return archives()
    path = _path(archive)
    if action == "info":
        data = await asyncio.to_thread(lambda: KnowledgeArchive.model_validate_json(path.read_bytes()))
        return {base.slug: len(base.documents) for base in data.knowledge_bases}
    if action not in ("delete", "restore"):
        raise invalid()

    async def fingerprint() -> tuple[int, int, int]:
        stat = _path(archive).stat()
        return stat.st_ino, stat.st_size, stat.st_mtime_ns

    await confirm(f"backup {action} {archive}", fingerprint)
    if action == "restore":
        return await kb.import_archive(path)
    path.unlink()
