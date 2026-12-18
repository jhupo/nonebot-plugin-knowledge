from nonebot import get_driver, logger, require
from nonebot.plugin import PluginMetadata

require("nonebot_plugin_orm")

from .config import Config, plugin_config
from .i18n import Lang

__plugin_meta__ = PluginMetadata(
    name="Knowledge",
    description=Lang.nbp_knowledge.plugin.description(),
    usage=Lang.nbp_knowledge.plugin.usage(),
    type="library",
    homepage="https://github.com/jhupo/nonebot-plugin-knowledge",
    config=Config,
    supported_adapters=None,
)

from sqlalchemy import select

from . import vector
from .backups import ArchiveStore
from .bases import create_kb, delete_kb, get_kb, list_kbs, restore_kb, update_kb
from .document_reads import get_chunk_window, get_document, list_chunks, list_documents
from .documents import DocumentWriter
from .embedder import MODEL_ID, BgeEmbedder
from .errors import KnowledgeError, StorageCapabilityError, VectorExtensionNotEnabledError
from .health import HealthChecker
from .indexing.job_records import get_job, list_jobs
from .indexing.reindex import RebuildScheduler
from .indexing.versions import drop_index, init_index_meta, list_index_versions
from .search import SearchService
from .storage.database import (
    configure_database,
    connection,
    get_plugin_engine,
    get_session,
    register_alembic_virtual_table_filter,
)
from .storage.tables import IndexVersion
from .types import (
    ChunkHit,
    ChunkInfo,
    ChunkInput,
    DocumentInfo,
    HealthCheckResult,
    IndexVersionInfo,
    JobInfo,
    KnowledgeBaseInfo,
    ModelCheckResult,
    SearchResult,
)

register_alembic_virtual_table_filter()
vector.store = vector.load_store(plugin_config.knowledge_vector_extension)

_driver = get_driver()
_embedder = BgeEmbedder(plugin_config)
_documents = DocumentWriter(_embedder)
_search = SearchService(_embedder)
_archive = ArchiveStore(_documents, _embedder)
_diagnostics = HealthChecker(_embedder)
_rebuild_jobs = RebuildScheduler(_embedder)


@_driver.on_startup
async def _start_knowledge() -> None:
    backend = vector.store
    async with get_session() as session, session.begin():
        configure_database(get_plugin_engine(session))
        if backend is None:
            logger.info(Lang.nbp_knowledge.vector.disabled())
            return
        conn = await connection(session)
        await backend.initialize(conn)
        ok, detail = await backend.check_health(conn)
        if not ok:
            raise StorageCapabilityError(detail)
        encoding = plugin_config.knowledge_vector_encoding
        if encoding not in backend.encodings:
            raise StorageCapabilityError(Lang.nbp_knowledge.vector.encoding(name=backend.name, encoding=encoding))
        for version in await session.scalars(select(IndexVersion)):
            vector.index_for(version)
    await init_index_meta()
    await _rebuild_jobs.recover_pending_jobs()
    logger.info(Lang.nbp_knowledge.log.started(backend=backend.name, model=MODEL_ID))


@_driver.on_shutdown
async def _stop_knowledge() -> None:
    await _rebuild_jobs.shutdown()
    logger.info(Lang.nbp_knowledge.log.stopped())


add_document = _documents.add_document
update_document = _documents.update_document
remove_document = _documents.remove_document

search = _search.search

rebuild_kb = _rebuild_jobs.rebuild_kb
retry_job = _rebuild_jobs.retry_job
cancel_job = _rebuild_jobs.cancel_job

check_health = _diagnostics.check_health
check_model = _diagnostics.check_model
export_archive = _archive.export_archive
import_archive = _archive.import_archive


__all__ = [
    "ChunkHit",
    "ChunkInfo",
    "ChunkInput",
    "Config",
    "DocumentInfo",
    "HealthCheckResult",
    "IndexVersionInfo",
    "JobInfo",
    "KnowledgeBaseInfo",
    "KnowledgeError",
    "ModelCheckResult",
    "SearchResult",
    "VectorExtensionNotEnabledError",
    "drop_index",
    "add_document",
    "cancel_job",
    "check_health",
    "check_model",
    "create_kb",
    "delete_kb",
    "export_archive",
    "get_chunk_window",
    "get_document",
    "get_job",
    "get_kb",
    "import_archive",
    "list_chunks",
    "list_documents",
    "list_index_versions",
    "list_jobs",
    "list_kbs",
    "rebuild_kb",
    "remove_document",
    "restore_kb",
    "retry_job",
    "search",
    "update_document",
    "update_kb",
]

if plugin_config.knowledge_builtin_plugins:
    from nonebot import load_all_plugins

    require("nonebot_plugin_alconna")
    from .builtins.commands import register

    _paths = {f"knowledge.builtins.plugins.{name}" for name in plugin_config.knowledge_builtin_plugins}
    _plugins = load_all_plugins(_paths, [])
    if missing := _paths - {plugin.module_name for plugin in _plugins}:
        raise RuntimeError(Lang.nbp_knowledge.command.missing(name=", ".join(sorted(missing))))
    register([plugin.module for plugin in sorted(_plugins, key=lambda item: item.module_name)])
