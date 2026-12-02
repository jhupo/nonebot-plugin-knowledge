from nonebot import get_driver, require
from nonebot.plugin import PluginMetadata

require("nonebot_plugin_orm")
require("nonebot_plugin_localstore")

from .config import Config, EmbedderConfig, plugin_config
from .i18n import i18n, t

__plugin_meta__ = PluginMetadata(
    name=t("plugin.name"),
    description=t("plugin.description"),
    usage=t("plugin.usage"),
    type="application",
    homepage="https://github.com/jhupo/nonebot-plugin-knowledge",
    config=Config,
    supported_adapters=None,
)

from . import commands as _commands  # noqa: E402, F401
from .commands import set_permission_checker  # noqa: E402
from .embeddings.base import register_embedder_provider  # noqa: E402
from .ingest import ParsedBlock, register_document_parser  # noqa: E402
from .schemas import (  # noqa: E402
    ChunkHit,
    ChunkInfo,
    DocumentInfo,
    EditorGrantInfo,
    EmbedderCheckResult,
    HealthCheckResult,
    IndexVersionInfo,
    JobInfo,
    KBInfo,
    SearchResult,
)
from .service import (  # noqa: E402
    add_chunks,
    add_document,
    cancel_job,
    create_kb,
    delete_kb,
    get_chunk_window,
    get_document,
    get_job,
    get_kb,
    grant_editor,
    knowledge_service,
    list_documents,
    list_editors,
    list_jobs,
    list_kbs,
    reindex_kb,
    remove_document,
    retry_job,
    revoke_editor,
    search,
    sync_kb_directory,
    update_document,
    update_kb,
)

driver = get_driver()


@driver.on_startup
async def _on_startup() -> None:
    await knowledge_service.startup()


@driver.on_shutdown
async def _on_shutdown() -> None:
    await knowledge_service.shutdown()


__all__ = [
    "ChunkHit",
    "ChunkInfo",
    "Config",
    "DocumentInfo",
    "EditorGrantInfo",
    "EmbedderCheckResult",
    "EmbedderConfig",
    "HealthCheckResult",
    "IndexVersionInfo",
    "JobInfo",
    "KBInfo",
    "ParsedBlock",
    "SearchResult",
    "add_chunks",
    "add_document",
    "cancel_job",
    "create_kb",
    "delete_kb",
    "get_chunk_window",
    "get_document",
    "get_job",
    "get_kb",
    "grant_editor",
    "i18n",
    "knowledge_service",
    "list_documents",
    "list_editors",
    "list_jobs",
    "list_kbs",
    "plugin_config",
    "register_document_parser",
    "register_embedder_provider",
    "reindex_kb",
    "remove_document",
    "retry_job",
    "revoke_editor",
    "search",
    "set_permission_checker",
    "sync_kb_directory",
    "t",
    "update_document",
    "update_kb",
]
