from nonebot import get_driver, logger, require
from nonebot.plugin import PluginMetadata

require("nonebot_plugin_orm")

from .config import Config, plugin_config

__plugin_meta__ = PluginMetadata(
    name="Knowledge",
    description="Multi-knowledge-base management and vector retrieval.",
    usage='Load with require("knowledge") and call the public Python API.',
    type="library",
    homepage="https://github.com/jhupo/nonebot-plugin-knowledge",
    config=Config,
    supported_adapters=None,
)

from .backups import ArchiveStore
from .bases import create_kb, delete_kb, get_kb, list_kbs, restore_kb, update_kb
from .document_reads import get_chunk_window, get_document, list_chunks, list_documents
from .documents import DocumentWriter
from .embedder import MODEL_ID, BgeEmbedder
from .errors import KnowledgeError
from .health import HealthChecker
from .indexing.job_records import get_job, list_jobs
from .indexing.reindex import RebuildScheduler
from .indexing.versions import init_index_meta, list_index_versions
from .indexing.writer import DocumentIndexer
from .search import SearchService
from .storage.database import resolve_storage_backend
from .storage.sqlite_hooks import register_alembic_virtual_table_filter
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

_driver = get_driver()
_embedder = BgeEmbedder(plugin_config)
_writer = DocumentIndexer()
_documents = DocumentWriter(_writer, _embedder)
_search = SearchService(_embedder)
_archive = ArchiveStore(_documents, _embedder)
_diagnostics = HealthChecker(_embedder)
_rebuild_jobs = RebuildScheduler(_writer, _embedder)


@_driver.on_startup
async def _start_knowledge() -> None:
    backend = await resolve_storage_backend()
    await init_index_meta()
    await _rebuild_jobs.recover_pending_jobs()
    logger.info(
        f"[knowledge] started with storage backend '{backend.dialect_name}' (model='{MODEL_ID}')"
    )


@_driver.on_shutdown
async def _stop_knowledge() -> None:
    await _rebuild_jobs.shutdown()
    logger.info("[knowledge] shutdown complete")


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
