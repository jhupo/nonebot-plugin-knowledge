from array import array
from asyncio import to_thread
from collections.abc import AsyncGenerator
from contextlib import aclosing, nullcontext
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryFile
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError
from sqlalchemy import and_, select

from . import vector
from .bases import insert_knowledge_base
from .documents import DocumentWriter
from .embedder import DIMENSION, BgeEmbedder
from .errors import InvalidOperationError
from .i18n import Lang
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


def _serialize_base(base: dict[str, Any]) -> str:
    return ArchiveKnowledgeBase.model_validate(base).model_dump_json()


class ArchiveStore:
    """Export and restore structured knowledge archives."""

    def __init__(self, documents: DocumentWriter, embedder: BgeEmbedder) -> None:
        self.documents = documents
        self._embedder = embedder

    @staticmethod
    async def _export_bases() -> AsyncGenerator[dict[str, Any], None]:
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
        base: dict[str, Any] | None = None
        last_doc_id = None
        async with get_session() as session:
            async for kb, doc, chunk in await session.stream(statement):
                if base is None or kb.slug != base["slug"]:
                    if base is not None:
                        yield base
                    base = {
                        "slug": kb.slug,
                        "name": kb.name,
                        "description": kb.description,
                        "status": kb.status,
                        "metadata": kb.metadata_json,
                        "documents": [],
                    }
                if doc is None:
                    continue
                if doc.id != last_doc_id:
                    last_doc_id = doc.id
                    base["documents"].append(
                        {
                            "source_uri": doc.source_uri,
                            "title": doc.title,
                            "metadata": doc.metadata_json,
                            "chunks": [],
                        }
                    )
                if chunk is not None:
                    base["documents"][-1]["chunks"].append(
                        {
                            "content": chunk.content,
                            "section_path": chunk.section_path,
                            "page_no": chunk.page_no,
                        }
                    )
            if base is not None:
                yield base

    async def export_archive(self, output_path: Path) -> tuple[int, int]:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        stream = NamedTemporaryFile(mode="w", encoding="utf-8", dir=output_path.parent, delete=False)
        temporary = Path(stream.name)
        bases = documents = 0
        try:
            with stream:
                stream.write('{"version":2,"knowledge_bases":[')
                async with aclosing(self._export_bases()) as records:
                    async for base in records:
                        if bases:
                            stream.write(",")
                        payload = await to_thread(_serialize_base, base)
                        await to_thread(stream.write, payload)
                        bases += 1
                        documents += len(base["documents"])
                stream.write("]}")
            temporary.replace(output_path)
        finally:
            temporary.unlink(missing_ok=True)
        return bases, documents

    def _validate_archive(self, archive: KnowledgeArchive) -> None:
        slugs: set[str] = set()
        for base in archive.knowledge_bases:
            if base.slug != base.slug.strip() or base.slug in slugs:
                raise InvalidOperationError(Lang.nbp_knowledge.archive.invalid_slug(slug=base.slug))
            slugs.add(base.slug)
            sources = {doc.source_uri for doc in base.documents}
            if len(sources) != len(base.documents):
                raise InvalidOperationError(Lang.nbp_knowledge.archive.duplicate_source(slug=base.slug))

    async def import_archive(self, input_path: Path) -> tuple[int, int]:
        """Restore a v2 archive in one transaction, rejecting existing slugs."""
        try:
            archive = await to_thread(lambda: KnowledgeArchive.model_validate_json(input_path.read_bytes()))
        except (OSError, ValidationError) as exc:
            raise InvalidOperationError(Lang.nbp_knowledge.archive.invalid(reason=exc)) from exc
        self._validate_archive(archive)

        bases = sorted(archive.knowledge_bases, key=lambda item: item.slug)
        # Stage embeddings outside the write transaction without retaining every vector in RAM.
        with TemporaryFile() if vector.store is not None else nullcontext() as staged:
            for base in bases if staged is not None else ():
                for doc in base.documents:
                    rows = await self._embedder.embed_chunks([chunk.content for chunk in doc.chunks])
                    await to_thread(
                        array("d", (value for row in rows for value in row)).tofile,
                        staged,
                    )
            if staged is not None:
                staged.seek(0)
            async with get_session() as session, session.begin():
                for base in bases:
                    kb = KnowledgeBase(
                        slug=base.slug,
                        name=base.name,
                        description=base.description,
                        status=base.status,
                        metadata_json=base.metadata,
                    )
                    await insert_knowledge_base(session, kb)
                    for doc in base.documents:
                        values = array("d")
                        if staged is not None:
                            await to_thread(values.fromfile, staged, DIMENSION * len(doc.chunks))
                        await self.documents.upsert_document_by_source(
                            session,
                            kb,
                            title=doc.title,
                            chunks=doc.chunks,
                            vectors=[values[i : i + DIMENSION].tolist() for i in range(0, len(values), DIMENSION)],
                            source_uri=doc.source_uri,
                            metadata=doc.metadata,
                        )
        return len(bases), sum(len(base.documents) for base in bases)
