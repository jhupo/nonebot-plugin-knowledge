from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

from nonebot import logger

from ..config import Config, plugin_config
from ..embeddings.base import EmbedderManager
from ..ingest import ParsedBlock
from ..jobs import JobRunner
from ..schemas import (
    ChunkInfo,
    DocumentInfo,
    EmbedderCheckResult,
    HealthCheckResult,
    IndexVersionInfo,
    JobInfo,
    KBInfo,
    SearchResult,
)
from ..storage.base import resolve_storage_backend
from .admin import AdminService
from .document import DocumentService
from .kb import KBService
from .search import SearchService


class KnowledgeService:
    """Facade composing KB, document, search, admin, and background job services."""

    def __init__(self, config: Config) -> None:
        self.config = config
        self.embedders = EmbedderManager(config)
        self.kbs = KBService(config)
        self.documents = DocumentService(config, self.embedders)
        self.retrieval = SearchService(config, self.embedders)
        self.admin = AdminService(config, self.embedders, self.kbs, self.documents)
        self.jobs = JobRunner(config, self.embedders, self.documents)

    async def startup(self) -> None:
        backend = await resolve_storage_backend()
        await self.jobs.recover_pending_jobs()
        logger.info(
            f"[knowledge] started with storage backend '{backend.dialect_name}' "
            f"(default_embedder='{self.config.knowledge_default_embedder}')"
        )

    async def shutdown(self) -> None:
        await self.jobs.shutdown()
        await self.embedders.aclose()
        logger.info("[knowledge] shutdown complete")

    # Knowledge base management
    async def create_kb(
        self,
        slug: str,
        *,
        name: str | None = None,
        description: str = "",
        embedder: str | None = None,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        chunk_delimiter: str | None = None,
        sync_dir: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KBInfo:
        return await self.kbs.create_kb(
            slug,
            name=name,
            description=description,
            embedder=embedder,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            chunk_delimiter=chunk_delimiter,
            sync_dir=sync_dir,
            metadata=metadata,
        )

    async def get_kb(self, slug: str) -> KBInfo | None:
        return await self.kbs.get_kb(slug)

    async def list_kbs(
        self,
        *,
        metadata_filter: dict[str, Any] | None = None,
        include_archived: bool = False,
    ) -> list[KBInfo]:
        return await self.kbs.list_kbs(
            metadata_filter=metadata_filter,
            include_archived=include_archived,
        )

    async def update_kb(
        self,
        slug: str,
        *,
        name: str | None = None,
        description: str | None = None,
        chunk_max_tokens: int | None = None,
        chunk_overlap_tokens: int | None = None,
        chunk_delimiter: str | None = None,
        sync_dir: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> KBInfo:
        return await self.kbs.update_kb(
            slug,
            name=name,
            description=description,
            chunk_max_tokens=chunk_max_tokens,
            chunk_overlap_tokens=chunk_overlap_tokens,
            chunk_delimiter=chunk_delimiter,
            sync_dir=sync_dir,
            metadata=metadata,
        )

    async def delete_kb(self, slug: str, *, purge: bool = False) -> None:
        await self.kbs.delete_kb(slug, purge=purge)

    async def list_index_versions(self, kb_slug: str) -> list[IndexVersionInfo]:
        return await self.kbs.list_index_versions(kb_slug)

    # Document management
    async def fetch_url_bytes(self, url: str) -> tuple[bytes, str]:
        return await self.documents.fetch_url_bytes(url)

    async def add_document(
        self,
        kb_slug: str,
        *,
        content: str | bytes | Path,
        title: str | None = None,
        source_uri: str | None = None,
        source_type: str = "file",
        doc_format: str | None = None,
        delimiter: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        return await self.documents.add_document(
            kb_slug,
            content=content,
            title=title,
            source_uri=source_uri,
            source_type=source_type,
            doc_format=doc_format,
            delimiter=delimiter,
            metadata=metadata,
        )

    async def add_chunks(
        self,
        kb_slug: str,
        *,
        title: str,
        chunks: Sequence[str | ParsedBlock],
        source_uri: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        return await self.documents.add_chunks(
            kb_slug,
            title=title,
            chunks=chunks,
            source_uri=source_uri,
            metadata=metadata,
        )

    async def update_document(
        self,
        kb_slug: str,
        doc_id: int,
        *,
        content: str | bytes | Path,
        title: str | None = None,
        doc_format: str | None = None,
        delimiter: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> DocumentInfo:
        return await self.documents.update_document(
            kb_slug,
            doc_id,
            content=content,
            title=title,
            doc_format=doc_format,
            delimiter=delimiter,
            metadata=metadata,
        )

    async def remove_document(self, kb_slug: str, doc_id: int) -> bool:
        return await self.documents.remove_document(kb_slug, doc_id)

    async def list_documents(
        self,
        kb_slug: str,
        *,
        limit: int = 50,
        offset: int = 0,
    ) -> list[DocumentInfo]:
        return await self.documents.list_documents(kb_slug, limit=limit, offset=offset)

    async def get_document(
        self,
        kb_slug: str,
        doc_id: int,
        *,
        include_raw: bool = False,
    ) -> DocumentInfo | None:
        return await self.documents.get_document(kb_slug, doc_id, include_raw=include_raw)

    # Search & context window
    async def search(
        self,
        query: str,
        *,
        kb: str | Sequence[str] | None = None,
        kb_filter: dict[str, Any] | None = None,
        doc_filter: dict[str, Any] | None = None,
        top_k: int = 5,
        mode: Literal["hybrid", "vector", "keyword"] = "hybrid",
        expand_section: bool = True,
    ) -> SearchResult:
        return await self.retrieval.search(
            query,
            kb=kb,
            kb_filter=kb_filter,
            doc_filter=doc_filter,
            top_k=top_k,
            mode=mode,
            expand_section=expand_section,
        )

    async def get_chunk_window(
        self,
        chunk_id: int,
        *,
        before: int = 1,
        after: int = 1,
    ) -> list[ChunkInfo]:
        return await self.retrieval.get_chunk_window(chunk_id, before=before, after=after)

    # Admin, diagnostics, and archive
    async def check_models(self) -> list[EmbedderCheckResult]:
        return await self.admin.check_models()

    async def check_health(self, kb_slug: str | None = None) -> HealthCheckResult:
        return await self.admin.check_health(kb_slug)

    async def export_archive(self, output_path: Path) -> tuple[int, int]:
        return await self.admin.export_archive(output_path)

    async def import_archive(self, input_path: Path) -> tuple[int, int]:
        return await self.admin.import_archive(input_path)


knowledge_service = KnowledgeService(plugin_config)

# Module-level public async API for cross-plugin usage via require("knowledge")
create_kb = knowledge_service.create_kb
get_kb = knowledge_service.get_kb
list_kbs = knowledge_service.list_kbs
update_kb = knowledge_service.update_kb
delete_kb = knowledge_service.delete_kb
add_document = knowledge_service.add_document
add_chunks = knowledge_service.add_chunks
update_document = knowledge_service.update_document
remove_document = knowledge_service.remove_document
list_documents = knowledge_service.list_documents
get_document = knowledge_service.get_document
search = knowledge_service.search
get_chunk_window = knowledge_service.get_chunk_window


async def sync_kb_directory(kb_slug: str, *, wait: bool = False) -> JobInfo:
    return await knowledge_service.jobs.enqueue_sync_directory(kb_slug, wait=wait)


async def reindex_kb(
    kb_slug: str,
    *,
    embedder: str | None = None,
    wait: bool = False,
) -> JobInfo:
    return await knowledge_service.jobs.enqueue_reindex(
        kb_slug, embedder_profile=embedder, wait=wait
    )


async def get_job(job_id: str) -> JobInfo:
    return await knowledge_service.jobs.get_job(job_id)


async def list_jobs(
    kb_slug: str | None = None,
    *,
    status: str | None = None,
    limit: int = 20,
) -> list[JobInfo]:
    return await knowledge_service.jobs.list_jobs(kb_slug, status=status, limit=limit)


async def retry_job(job_id: str, *, wait: bool = False) -> JobInfo:
    return await knowledge_service.jobs.retry_job(job_id, wait=wait)


async def cancel_job(job_id: str) -> tuple[bool, JobInfo]:
    return await knowledge_service.jobs.cancel_job(job_id)


__all__ = [
    "AdminService",
    "DocumentService",
    "KBService",
    "KnowledgeService",
    "SearchService",
    "add_chunks",
    "add_document",
    "cancel_job",
    "create_kb",
    "delete_kb",
    "get_chunk_window",
    "get_document",
    "get_job",
    "get_kb",
    "knowledge_service",
    "list_documents",
    "list_jobs",
    "list_kbs",
    "reindex_kb",
    "remove_document",
    "retry_job",
    "search",
    "sync_kb_directory",
    "update_document",
    "update_kb",
]
