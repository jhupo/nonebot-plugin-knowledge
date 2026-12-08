from asyncio import to_thread
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import and_, select

from .bases import insert_knowledge_base
from .documents import DocumentWriter
from .embedder import BgeEmbedder
from .errors import (
    InvalidOperationError,
)
from .storage.database import get_session
from .storage.tables import Chunk, Document, KnowledgeBase
from .types import ChunkInput


class ArchiveDocument(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    source_uri: str = Field(min_length=1, max_length=512)
    title: str = Field(max_length=512)
    metadata: dict[str, Any]
    chunks: list[ChunkInput] = Field(min_length=1)


class ArchiveKnowledgeBase(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    slug: str = Field(min_length=1, max_length=128)
    name: str = Field(max_length=256)
    description: str
    status: Literal["active", "archived"]
    metadata: dict[str, Any]
    documents: list[ArchiveDocument]


class KnowledgeArchive(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    version: Literal[2]
    knowledge_bases: list[ArchiveKnowledgeBase]


class ArchiveStore:
    """Export and restore structured knowledge archives."""

    def __init__(self, documents: DocumentWriter, embedder: BgeEmbedder) -> None:
        self.documents = documents
        self._embedder = embedder

    async def export_archive(self, output_path: Path) -> tuple[int, int]:
        statement = (
            select(KnowledgeBase, Document, Chunk)
            .select_from(KnowledgeBase)
            .outerjoin(
                Document,
                and_(Document.kb_id == KnowledgeBase.id, Document.status == "active"),
            )
            .outerjoin(Chunk, Chunk.doc_id == Document.id)
            .order_by(KnowledgeBase.slug, Document.id, Chunk.ordinal)
            .execution_options(yield_per=500)
        )
        bases: dict[int, dict[str, Any]] = {}
        documents: dict[int, dict[str, Any]] = {}
        async with get_session() as session:
            async for kb, doc, chunk in await session.stream(statement):
                if kb.id not in bases:
                    bases[kb.id] = {
                        "slug": kb.slug,
                        "name": kb.name,
                        "description": kb.description,
                        "status": kb.status,
                        "metadata": kb.metadata_json,
                        "documents": [],
                    }
                if doc is None:
                    continue
                if doc.id not in documents:
                    documents[doc.id] = {
                        "source_uri": doc.source_uri,
                        "title": doc.title,
                        "metadata": doc.metadata_json,
                        "chunks": [],
                    }
                    bases[kb.id]["documents"].append(documents[doc.id])
                if chunk is not None:
                    documents[doc.id]["chunks"].append(
                        {
                            "content": chunk.content,
                            "section_path": chunk.section_path,
                            "page_no": chunk.page_no,
                        }
                    )
        bundle = KnowledgeArchive.model_validate(
            {"version": 2, "knowledge_bases": list(bases.values())}
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        await to_thread(output_path.write_text, bundle.model_dump_json(indent=2), encoding="utf-8")
        return len(bases), len(documents)

    def _validate_archive(self, archive: KnowledgeArchive) -> None:
        slugs: set[str] = set()
        for base in archive.knowledge_bases:
            if base.slug != base.slug.strip() or base.slug in slugs:
                raise InvalidOperationError(
                    f"Invalid or duplicate knowledge base slug {base.slug!r}"
                )
            slugs.add(base.slug)
            sources = {doc.source_uri for doc in base.documents}
            if len(sources) != len(base.documents):
                raise InvalidOperationError(f"Duplicate document source URI in '{base.slug}'")

    async def import_archive(self, input_path: Path) -> tuple[int, int]:
        """Restore a v2 archive in one transaction, rejecting existing slugs."""
        try:
            payload = await to_thread(input_path.read_bytes)
            archive = KnowledgeArchive.model_validate_json(payload)
        except (OSError, ValidationError) as exc:
            raise InvalidOperationError(f"Invalid knowledge archive: {exc}") from exc
        self._validate_archive(archive)

        prepared: list[
            tuple[ArchiveKnowledgeBase, list[tuple[ArchiveDocument, list[list[float]]]]]
        ] = []
        for base in sorted(archive.knowledge_bases, key=lambda item: item.slug):
            documents = []
            for doc in base.documents:
                vectors = await self._embedder.embed_chunks([chunk.content for chunk in doc.chunks])
                documents.append((doc, vectors))
            prepared.append((base, documents))

        created: list[tuple[ArchiveKnowledgeBase, KnowledgeBase]] = []
        async with get_session() as session, session.begin():
            for base, documents in prepared:
                kb = KnowledgeBase(
                    slug=base.slug,
                    name=base.name,
                    description=base.description,
                    status=base.status,
                    metadata_json=base.metadata,
                )
                await insert_knowledge_base(session, kb)
                created.append((base, kb))
                for doc, vectors in documents:
                    await self.documents.upsert_document_by_source(
                        session,
                        kb,
                        title=doc.title,
                        chunks=doc.chunks,
                        vectors=vectors,
                        source_uri=doc.source_uri,
                        metadata=doc.metadata,
                    )
        return len(created), sum(len(base.documents) for base, _ in created)
