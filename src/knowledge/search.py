import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from .bases import matches_metadata
from .document_reads import to_chunk_info
from .embedder import BgeEmbedder
from .errors import InvalidOperationError, KBArchivedError, KBNotFoundError, StorageCapabilityError
from .i18n import Lang
from .indexing.versions import require_index_model
from .storage.database import connection, open_read_snapshot
from .storage.tables import Chunk, Document, IndexEntry, IndexVersion, KnowledgeBase
from .types import ChunkHit, SearchResult
from .vector import ScoredEntry, index_for, require_store


@dataclass(frozen=True, slots=True)
class SearchTarget:
    kb_id: int
    kb_slug: str
    version: IndexVersion


async def select_search_targets(
    session: AsyncSession,
    requested: Sequence[str] | None,
    metadata_filter: dict[str, Any] | None,
) -> tuple[list[SearchTarget], list[str]]:
    statement = (
        select(KnowledgeBase, IndexVersion)
        .outerjoin(
            IndexVersion,
            and_(
                IndexVersion.id == KnowledgeBase.active_index_version_id,
                IndexVersion.kb_id == KnowledgeBase.id,
                IndexVersion.status == "active",
            ),
        )
        .order_by(KnowledgeBase.slug)
    )
    if requested is None:
        statement = statement.where(KnowledgeBase.status == "active")
    else:
        statement = statement.where(KnowledgeBase.slug.in_(requested))

    bases = {kb.slug: (kb, version) for kb, version in await session.execute(statement)}
    for kb_slug in requested or ():
        row = bases.get(kb_slug)
        if row is None:
            raise KBNotFoundError(kb_slug)
        if row[0].status != "active":
            raise KBArchivedError(kb_slug)
    ordered = bases.values() if requested is None else (bases[kb_slug] for kb_slug in requested)

    targets: list[SearchTarget] = []
    skipped: list[str] = []
    for kb, version in ordered:
        if not matches_metadata(kb.metadata_json, metadata_filter):
            continue
        if version is None:
            skipped.append(kb.slug)
            continue
        targets.append(SearchTarget(kb_id=kb.id, kb_slug=kb.slug, version=version))
    return targets, skipped


async def select_matching_document_ids(
    session: AsyncSession, targets: list[SearchTarget], metadata_filter: dict[str, Any]
) -> dict[int, list[int]]:
    if not targets:
        return {}
    statement = select(Document.kb_id, Document.id, Document.metadata_json).where(
        Document.kb_id.in_([target.kb_id for target in targets]),
        Document.status == "active",
    )
    eligible: dict[int, list[int]] = {}
    for kb_id, doc_id, metadata in await session.execute(statement):
        if matches_metadata(metadata, metadata_filter):
            eligible.setdefault(kb_id, []).append(doc_id)
    return eligible


async def load_chunk_hits(
    session: AsyncSession, scores: dict[int, float], owners: dict[int, SearchTarget], eligible: dict[int, list[int]]
) -> list[ChunkHit]:
    if not scores:
        return []
    rows = await session.execute(
        select(IndexEntry.id, IndexEntry.index_version_id, Chunk, Document, KnowledgeBase.slug, KnowledgeBase.name)
        .join(Chunk, Chunk.id == IndexEntry.text_chunk_id)
        .join(Document, Document.id == Chunk.doc_id)
        .join(KnowledgeBase, KnowledgeBase.id == Document.kb_id)
        .where(
            IndexEntry.id.in_(list(scores)),
            Document.status == "active",
            KnowledgeBase.status == "active",
            KnowledgeBase.active_index_version_id == IndexEntry.index_version_id,
        )
    )
    hits = {
        entry_id: ChunkHit(
            **to_chunk_info(chunk, doc, slug).model_dump(),
            kb_name=name,
            score=scores[entry_id],
        )
        for entry_id, version_id, chunk, doc, slug, name in rows
        if owners[entry_id].version.id == version_id
        and owners[entry_id].kb_id == doc.kb_id
        and (doc.kb_id not in eligible or doc.id in eligible[doc.kb_id])
    }
    if len(hits) != len(scores):
        raise StorageCapabilityError(Lang.nbp_knowledge.vector.results())
    return [hits[entry_id] for entry_id in scores]


class SearchService:
    """Retrieve exact stored chunks by cosine similarity."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self._embedder = embedder

    async def search(
        self,
        query: str,
        *,
        kb_slugs: Sequence[str] | None = None,
        kb_filter: dict[str, Any] | None = None,
        doc_filter: dict[str, Any] | None = None,
        top_k: int = 5,
    ) -> SearchResult:
        backend = require_store()
        if not 1 <= top_k <= 1000:
            raise InvalidOperationError(Lang.nbp_knowledge.validation.top_k())
        query = query.strip()
        if not query:
            return SearchResult(query=query)
        requested = None if kb_slugs is None else list(dict.fromkeys(kb_slugs))

        async with open_read_snapshot() as session:
            await require_index_model(session)
            targets, skipped = await select_search_targets(session, requested, kb_filter)
            searched = [target.kb_slug for target in targets]
            eligible_docs = {}
            if doc_filter:
                eligible_docs = await select_matching_document_ids(session, targets, doc_filter)
                targets = [target for target in targets if target.kb_id in eligible_docs]

            if not targets:
                return SearchResult(query=query, searched_kbs=searched, skipped_kbs=skipped)
            vector = await self._embedder.embed_query(query)
            owners: dict[int, SearchTarget] = {}
            candidates: list[ScoredEntry] = []
            for target in targets:
                matches = await backend.search(
                    await connection(session),
                    index_for(target.version),
                    vector,
                    limit=top_k,
                    doc_ids=eligible_docs.get(target.kb_id),
                )
                if len(matches) > top_k:
                    raise StorageCapabilityError(Lang.nbp_knowledge.vector.results())
                for hit in matches:
                    if (
                        not isinstance(hit, ScoredEntry)
                        or not isinstance(hit.entry_id, int)
                        or hit.entry_id in owners
                        or not isinstance(hit.score, (int, float))
                        or not math.isfinite(hit.score)
                    ):
                        raise StorageCapabilityError(Lang.nbp_knowledge.vector.results())
                    owners[hit.entry_id] = target
                candidates.extend(matches)
            candidates.sort(key=lambda hit: (-hit.score, hit.entry_id))
            scores = {hit.entry_id: hit.score for hit in candidates[:top_k]}
            hits = await load_chunk_hits(session, scores, owners, eligible_docs)
        return SearchResult(query=query, searched_kbs=searched, skipped_kbs=skipped, hits=hits)
