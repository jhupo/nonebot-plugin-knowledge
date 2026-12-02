import json
from pathlib import Path
from typing import Any

from nonebot import require
from sqlalchemy import select

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from ..config import Config
from ..embeddings.base import EmbedderManager
from ..exceptions import InvalidOperationError, KBNotFoundError
from ..schemas import EmbedderCheckResult, HealthCheckResult
from ..storage.base import resolve_storage_backend
from ..storage.models import Document, KnowledgeBase
from .document import DocumentService
from .kb import KBService


class AdminService:
    """Health diagnostics and archive export/import operations."""

    def __init__(
        self,
        config: Config,
        embedders: EmbedderManager,
        kb_service: KBService,
        doc_service: DocumentService,
    ) -> None:
        self.config = config
        self.embedders = embedders
        self.kb_service = kb_service
        self.doc_service = doc_service

    async def check_models(self) -> list[EmbedderCheckResult]:
        results: list[EmbedderCheckResult] = []
        for profile, cfg in self.embedders.profiles().items():
            try:
                emb = self.embedders.get(profile)
                dim = await emb.probe_dimension()
                results.append(
                    EmbedderCheckResult(
                        profile=profile,
                        provider=cfg.provider,
                        model=cfg.model,
                        available=True,
                        dimension=dim,
                    )
                )
            except Exception as exc:
                results.append(
                    EmbedderCheckResult(
                        profile=profile,
                        provider=cfg.provider,
                        model=cfg.model,
                        available=False,
                        error=str(exc),
                    )
                )
        return results

    async def check_health(self, kb_slug: str | None = None) -> HealthCheckResult:
        backend = await resolve_storage_backend()
        async with get_session() as session:
            ok, detail = await backend.check_health(session)
        models = await self.check_models()
        kb_info = await self.kb_service.get_kb(kb_slug) if kb_slug else None
        if kb_slug and kb_info is None:
            raise KBNotFoundError(kb_slug)
        return HealthCheckResult(
            dialect=backend.dialect_name,
            storage_ok=ok,
            storage_detail=detail,
            embedders=models,
            kb_status=kb_info,
        )

    async def export_archive(self, output_path: Path) -> tuple[int, int]:
        async with get_session() as session:
            kbs = list((await session.scalars(select(KnowledgeBase))).all())
            bundle: dict[str, Any] = {"version": 1, "knowledge_bases": []}
            total_docs = 0
            for kb in kbs:
                docs = list(
                    (
                        await session.scalars(
                            select(Document).where(
                                Document.kb_id == kb.id,
                                Document.status == "active",
                            )
                        )
                    ).all()
                )
                total_docs += len(docs)
                bundle["knowledge_bases"].append(
                    {
                        "slug": kb.slug,
                        "name": kb.name,
                        "description": kb.description,
                        "status": kb.status,
                        "embedder_profile": kb.embedder_profile,
                        "chunk_max_tokens": kb.chunk_max_tokens,
                        "chunk_overlap_tokens": kb.chunk_overlap_tokens,
                        "chunk_delimiter": kb.chunk_delimiter,
                        "sync_dir": kb.sync_dir,
                        "metadata": kb.metadata_json or {},
                        "documents": [
                            {
                                "source_type": d.source_type,
                                "source_uri": d.source_uri,
                                "title": d.title,
                                "ext": d.ext,
                                "content_sha256": d.content_sha256,
                                "raw_text": d.raw_text,
                                "metadata": d.metadata_json or {},
                            }
                            for d in docs
                        ],
                    }
                )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(bundle, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return len(kbs), total_docs

    async def import_archive(self, input_path: Path) -> tuple[int, int]:
        if not input_path.is_file():
            raise InvalidOperationError(f"Archive file not found: '{input_path}'")
        bundle = json.loads(input_path.read_text(encoding="utf-8"))
        kb_items = bundle.get("knowledge_bases", [])
        imported_kbs = 0
        imported_docs = 0
        for item in kb_items:
            slug = str(item["slug"])
            existing = await self.kb_service.get_kb(slug)
            if existing is None:
                profile = item.get("embedder_profile")
                if profile not in self.config.knowledge_embedders:
                    profile = self.config.knowledge_default_embedder
                await self.kb_service.create_kb(
                    slug,
                    name=item.get("name"),
                    description=item.get("description", ""),
                    embedder=profile,
                    chunk_max_tokens=item.get("chunk_max_tokens"),
                    chunk_overlap_tokens=item.get("chunk_overlap_tokens"),
                    chunk_delimiter=item.get("chunk_delimiter"),
                    sync_dir=item.get("sync_dir"),
                    metadata=item.get("metadata"),
                )
            imported_kbs += 1
            for doc in item.get("documents", []):
                await self.doc_service.upsert_parsed_document(
                    slug,
                    title=str(doc["title"]),
                    ext=str(doc["ext"]),
                    source_type=str(doc.get("source_type", "import")),
                    source_uri=str(doc["source_uri"]),
                    content_sha256=str(doc["content_sha256"]),
                    serialized_blocks=str(doc["raw_text"]),
                    metadata=doc.get("metadata"),
                )
                imported_docs += 1
        return imported_kbs, imported_docs
