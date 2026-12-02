import asyncio
from collections.abc import Sequence
from typing import Any, Literal

from nonebot import logger, require
from sqlalchemy import select

require("nonebot_plugin_orm")

from nonebot_plugin_orm import get_session

from ..config import Config
from ..embeddings.base import EmbedderManager
from ..exceptions import (
    EmbedderConfigError,
    EmbedderUnavailableError,
    EmbeddingValidationError,
    KBArchivedError,
    KBNotFoundError,
)
from ..ingest import count_tokens, deserialize_blocks, segment_for_fts
from ..schemas import ChunkHit, ChunkInfo, SearchResult
from ..storage.base import ScoredChunkId, resolve_storage_backend
from ..storage.models import Chunk, Document, IndexVersion, KnowledgeBase
from .kb import matches_metadata

_MAX_SECTION_TOKENS = 4096


def _trigrams(text: str) -> set[str]:
    compact = " ".join(text.lower().split())
    if len(compact) < 3:
        return {compact} if compact else set()
    return {compact[i : i + 3] for i in range(len(compact) - 2)}


def _jaccard_overlap(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _merge_section_contents(
    contents: Sequence[str],
    *,
    dedup_overlap: bool = True,
) -> str:
    """Stitch ordered sibling chunk texts, optionally stripping overlap duplicates."""
    if not contents:
        return ""
    acc = contents[0].strip()
    for raw_nxt in contents[1:]:
        nxt = raw_nxt.strip()
        if not nxt:
            continue
        if not acc:
            acc = nxt
            continue

        if not dedup_overlap:
            acc = f"{acc.rstrip()}\n{nxt}"
            continue

        acc_raw = acc.split("\n")
        nxt_raw = nxt.split("\n")
        acc_nonempty = [ln.strip() for ln in acc_raw if ln.strip()]
        nxt_indexed = [(idx, ln.strip()) for idx, ln in enumerate(nxt_raw) if ln.strip()]
        nxt_nonempty = [s for _, s in nxt_indexed]

        max_k = min(len(acc_nonempty), len(nxt_nonempty))
        overlap_k = 0
        for k in range(max_k, 0, -1):
            if acc_nonempty[-k:] == nxt_nonempty[:k]:
                overlap_k = k
                break

        if overlap_k == len(nxt_nonempty):
            continue

        if overlap_k > 0:
            cut_idx = nxt_indexed[overlap_k - 1][0] + 1
            rem_lines = nxt_raw[cut_idx:]
        elif (
            acc_nonempty
            and nxt_indexed
            and len(nxt_indexed[0][1]) >= 4
            and acc_nonempty[-1].endswith(nxt_indexed[0][1])
        ):
            cut_idx = nxt_indexed[0][0] + 1
            rem_lines = nxt_raw[cut_idx:]
        else:
            rem_lines = list(nxt_raw)

        blank_prefix = False
        while rem_lines and not rem_lines[0].strip():
            blank_prefix = True
            rem_lines.pop(0)
        if not rem_lines:
            continue
        sep = "\n\n" if blank_prefix else "\n"
        acc = f"{acc.rstrip()}{sep}" + "\n".join(rem_lines)
    return acc


def _extract_raw_section_runs(
    raw_text: str,
) -> dict[tuple[str, int | None], list[str]]:
    """Group consecutive parsed blocks sharing (section_path, page_no) verbatim."""
    blocks = deserialize_blocks(raw_text)
    grouped: dict[tuple[str, int | None], list[str]] = {}
    cur_key: tuple[str, int | None] | None = None
    cur_parts: list[str] = []

    def flush() -> None:
        if cur_key is None or not cur_parts:
            return
        body = "\n\n".join(cur_parts).strip()
        if body:
            grouped.setdefault(cur_key, []).append(body)

    for blk in blocks:
        key = (blk.section_path, blk.page_no)
        if key != cur_key:
            flush()
            cur_key = key
            cur_parts = [blk.text.strip()] if blk.text.strip() else []
        elif blk.text.strip():
            cur_parts.append(blk.text.strip())
    flush()
    return grouped


def _resolve_raw_section_text(
    raw_runs: dict[tuple[str, int | None], list[str]],
    *,
    section_path: str,
    page_no: int | None,
    anchor_content: str,
    max_tokens: int = _MAX_SECTION_TOKENS,
) -> str | None:
    """Recover verbatim section text from stored document blocks when within token budget."""
    candidates = raw_runs.get((section_path, page_no))
    if not candidates:
        return None

    matched: str | None = None
    if len(candidates) == 1:
        matched = candidates[0]
    else:
        needle = anchor_content.strip()
        for cand in candidates:
            if needle and needle in cand:
                matched = cand
                break
        if matched is None:
            anchor_lines = [ln.strip() for ln in needle.splitlines() if ln.strip()]
            probe = anchor_lines[0] if anchor_lines else ""
            for cand in candidates:
                if probe and probe in cand:
                    matched = cand
                    break

    if matched is None or count_tokens(matched) > max_tokens:
        return None
    return matched


def _select_section_window(
    section_rows: Sequence[Chunk],
    anchor_id: int,
    *,
    max_tokens: int = _MAX_SECTION_TOKENS,
) -> list[Chunk]:
    """Select contiguous sibling chunks in the same section around anchor_id up to max_tokens."""
    pos = next((i for i, r in enumerate(section_rows) if r.id == anchor_id), None)
    if pos is None:
        return []

    lo = pos
    while lo > 0 and section_rows[lo - 1].ordinal == section_rows[lo].ordinal - 1:
        lo -= 1
    hi = pos
    while (
        hi + 1 < len(section_rows)
        and section_rows[hi + 1].ordinal == section_rows[hi].ordinal + 1
    ):
        hi += 1

    contiguous = list(section_rows[lo : hi + 1])
    if len(contiguous) <= 1 or sum(r.token_count for r in contiguous) <= max_tokens:
        return contiguous

    anchor_rel = pos - lo
    win_lo = anchor_rel
    win_hi = anchor_rel
    used = contiguous[anchor_rel].token_count
    while win_lo > 0 or win_hi + 1 < len(contiguous):
        progressed = False
        if win_lo > 0 and used + contiguous[win_lo - 1].token_count <= max_tokens:
            win_lo -= 1
            used += contiguous[win_lo].token_count
            progressed = True
        if (
            win_hi + 1 < len(contiguous)
            and used + contiguous[win_hi + 1].token_count <= max_tokens
        ):
            win_hi += 1
            used += contiguous[win_hi].token_count
            progressed = True
        if not progressed:
            break
    return contiguous[win_lo : win_hi + 1]


class SearchService:
    """Multi-KB hybrid retrieval, RRF fusion, section expansion, and context windows."""

    def __init__(self, config: Config, embedders: EmbedderManager) -> None:
        self.config = config
        self.embedders = embedders

    async def get_chunk_window(
        self,
        chunk_id: int,
        *,
        before: int = 1,
        after: int = 1,
    ) -> list[ChunkInfo]:
        async with get_session() as session:
            anchor = await session.get(Chunk, chunk_id)
            if anchor is None:
                return []
            kb = await session.get(KnowledgeBase, anchor.kb_id)
            doc = await session.get(Document, anchor.doc_id)
            if kb is None or doc is None or doc.status != "active":
                return []

            lo = max(0, anchor.ordinal - max(0, before))
            hi = anchor.ordinal + max(0, after)
            rows = list(
                (
                    await session.scalars(
                        select(Chunk)
                        .where(
                            Chunk.doc_id == anchor.doc_id,
                            Chunk.index_version_id == anchor.index_version_id,
                            Chunk.ordinal >= lo,
                            Chunk.ordinal <= hi,
                        )
                        .order_by(Chunk.ordinal.asc())
                    )
                ).all()
            )
            return [
                ChunkInfo(
                    chunk_id=r.id,
                    kb_id=kb.id,
                    kb_slug=kb.slug,
                    doc_id=doc.id,
                    doc_title=doc.title,
                    ordinal=r.ordinal,
                    section_path=r.section_path,
                    page_no=r.page_no,
                    token_count=r.token_count,
                    content=r.content,
                )
                for r in rows
            ]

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
        clean_query = query.strip()
        if not clean_query:
            return SearchResult(query=query, mode=mode)

        requested_slugs: list[str] | None = None
        if isinstance(kb, str):
            requested_slugs = [s.strip() for s in kb.split(",") if s.strip()]
        elif kb is not None:
            requested_slugs = [s.strip() for s in kb if s.strip()]

        async with get_session() as session:
            stmt = select(KnowledgeBase)
            if requested_slugs is not None:
                stmt = stmt.where(KnowledgeBase.slug.in_(requested_slugs))
            else:
                stmt = stmt.where(KnowledgeBase.status == "active")
            kbs = list((await session.scalars(stmt)).all())

            if requested_slugs is not None:
                found_map = {item.slug: item for item in kbs}
                for slug in requested_slugs:
                    if slug not in found_map:
                        raise KBNotFoundError(slug)
                    if found_map[slug].status != "active":
                        raise KBArchivedError(slug)

            targets: list[tuple[KnowledgeBase, IndexVersion]] = []
            for item in kbs:
                if not matches_metadata(item.metadata_json or {}, kb_filter):
                    continue
                if item.active_index_version_id is None:
                    continue
                ver = await session.get(IndexVersion, item.active_index_version_id)
                if ver is not None and ver.status == "active":
                    targets.append((item, ver))

        searched_slugs = [item.slug for item, _ in targets]
        if not targets:
            return SearchResult(query=clean_query, mode=mode, searched_kbs=searched_slugs)

        # Group query vector encoding by (embedder_profile, dimension) to avoid duplicate calls.
        degraded_kbs: dict[str, str] = {}
        query_vectors: dict[tuple[str, int], list[float]] = {}
        if mode in ("hybrid", "vector"):
            groups: dict[tuple[str, int], list[str]] = {}
            for item, ver in targets:
                groups.setdefault((ver.embedder_profile, ver.dimension), []).append(item.slug)

            async def _encode_group(
                key: tuple[str, int],
            ) -> tuple[tuple[str, int], list[float] | Exception]:
                profile, dim = key
                try:
                    emb = self.embedders.get(profile)
                    vec = await emb.embed_query(clean_query, expected_dim=dim)
                    return key, vec
                except (
                    EmbedderUnavailableError,
                    EmbeddingValidationError,
                    EmbedderConfigError,
                ) as exc:
                    return key, exc

            encoded = await asyncio.gather(*(_encode_group(k) for k in groups))
            for key, outcome in encoded:
                if isinstance(outcome, Exception):
                    if mode == "vector":
                        raise outcome
                    logger.warning(
                        f"[knowledge] embedder '{key[0]}' failed during hybrid search; "
                        f"degrading kbs={groups[key]} to keyword-only: {outcome}"
                    )
                    for slug in groups[key]:
                        degraded_kbs[slug] = str(outcome)
                else:
                    query_vectors[key] = outcome

        segmented_query = segment_for_fts(clean_query)
        candidate_limit = max(top_k * 4, 20)
        backend = await resolve_storage_backend()

        async def _kw_task(kb_id: int, ver_id: int) -> list[ScoredChunkId]:
            async with get_session() as s:
                return await backend.search_keyword(
                    s,
                    kb_id=kb_id,
                    index_version_id=ver_id,
                    segmented_query=segmented_query,
                    limit=candidate_limit,
                )

        async def _vec_task(kb_id: int, ver_id: int, qvec: list[float]) -> list[ScoredChunkId]:
            async with get_session() as s:
                return await backend.search_vector(
                    s,
                    kb_id=kb_id,
                    index_version_id=ver_id,
                    query_vector=qvec,
                    limit=candidate_limit,
                )

        rrf_k = self.config.knowledge_rrf_k
        rrf_scores: dict[int, float] = {}
        vec_ranks: dict[int, int] = {}
        kw_ranks: dict[int, int] = {}

        async def _search_one_kb(item: KnowledgeBase, ver: IndexVersion) -> None:
            tasks: list[Any] = []
            run_kw = mode in ("hybrid", "keyword")
            qvec = query_vectors.get((ver.embedder_profile, ver.dimension))
            run_vec = mode in ("hybrid", "vector") and qvec is not None

            if run_kw:
                tasks.append(_kw_task(item.id, ver.id))
            if run_vec and qvec is not None:
                tasks.append(_vec_task(item.id, ver.id, qvec))

            if not tasks:
                return
            outputs = await asyncio.gather(*tasks)
            idx = 0
            if run_kw:
                kw_hits: list[ScoredChunkId] = outputs[idx]
                idx += 1
                for rank, hit in enumerate(kw_hits, start=1):
                    kw_ranks[hit.chunk_id] = rank
                    rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                        1.0 / (rrf_k + rank)
                    )
            if run_vec:
                vec_hits: list[ScoredChunkId] = outputs[idx]
                for rank, hit in enumerate(vec_hits, start=1):
                    vec_ranks[hit.chunk_id] = rank
                    rrf_scores[hit.chunk_id] = rrf_scores.get(hit.chunk_id, 0.0) + (
                        1.0 / (rrf_k + rank)
                    )

        await asyncio.gather(*(_search_one_kb(item, ver) for item, ver in targets))
        if not rrf_scores:
            return SearchResult(
                query=clean_query,
                mode=mode,
                searched_kbs=searched_slugs,
                degraded_kbs=degraded_kbs,
            )

        ordered_ids = sorted(rrf_scores, key=lambda cid: rrf_scores[cid], reverse=True)
        final_hits: list[ChunkHit] = []
        seen_trigrams_by_doc: dict[tuple[int, int], list[set[str]]] = {}
        expanded_chunk_ids: set[int] = set()
        section_cache: dict[tuple[int, int, str, int | None], list[Chunk]] = {}
        raw_section_cache: dict[int, dict[tuple[str, int | None], list[str]]] = {}
        ver_overlap_map: dict[int, int] = {
            ver.id: int((ver.config_snapshot_json or {}).get("chunk_overlap_tokens", 0) or 0)
            for _, ver in targets
        }

        async with get_session() as session:
            rows = (
                await session.execute(
                    select(Chunk, Document, KnowledgeBase)
                    .join(Document, Document.id == Chunk.doc_id)
                    .join(KnowledgeBase, KnowledgeBase.id == Chunk.kb_id)
                    .where(
                        Chunk.id.in_(ordered_ids[: max(top_k * 5, 40)]),
                        Document.status == "active",
                    )
                )
            ).all()
            row_map = {chunk.id: (chunk, doc, kb_row) for chunk, doc, kb_row in rows}

            for cid in ordered_ids:
                if cid in expanded_chunk_ids:
                    continue
                entry = row_map.get(cid)
                if entry is None:
                    continue
                chunk, doc, kb_row = entry
                if not matches_metadata(doc.metadata_json or {}, doc_filter):
                    continue

                hit_content = chunk.content
                hit_tokens = chunk.token_count
                hit_ordinal = chunk.ordinal

                if expand_section and chunk.section_path:
                    sec_key = (
                        doc.id,
                        chunk.index_version_id,
                        chunk.section_path,
                        chunk.page_no,
                    )
                    sec_rows = section_cache.get(sec_key)
                    if sec_rows is None:
                        page_cond = (
                            Chunk.page_no.is_(None)
                            if chunk.page_no is None
                            else Chunk.page_no == chunk.page_no
                        )
                        sec_rows = list(
                            (
                                await session.scalars(
                                    select(Chunk)
                                    .where(
                                        Chunk.doc_id == doc.id,
                                        Chunk.index_version_id == chunk.index_version_id,
                                        Chunk.section_path == chunk.section_path,
                                        page_cond,
                                    )
                                    .order_by(Chunk.ordinal.asc())
                                )
                            ).all()
                        )
                        section_cache[sec_key] = sec_rows

                    window = _select_section_window(sec_rows, chunk.id)
                    if window:
                        for member in window:
                            expanded_chunk_ids.add(member.id)
                        if len(window) > 1:
                            hit_ordinal = window[0].ordinal
                            raw_runs = raw_section_cache.get(doc.id)
                            if raw_runs is None:
                                raw_runs = _extract_raw_section_runs(doc.raw_text)
                                raw_section_cache[doc.id] = raw_runs
                            verbatim = _resolve_raw_section_text(
                                raw_runs,
                                section_path=chunk.section_path,
                                page_no=chunk.page_no,
                                anchor_content=chunk.content,
                            )
                            if verbatim is not None:
                                hit_content = verbatim
                            else:
                                has_overlap = ver_overlap_map.get(chunk.index_version_id, 0) > 0
                                hit_content = _merge_section_contents(
                                    [r.content for r in window],
                                    dedup_overlap=has_overlap,
                                )
                            hit_tokens = count_tokens(hit_content)

                tri = _trigrams(hit_content)
                doc_key = (kb_row.id, doc.id)
                prior_list = seen_trigrams_by_doc.setdefault(doc_key, [])
                if any(_jaccard_overlap(tri, prev) > 0.75 for prev in prior_list):
                    continue
                prior_list.append(tri)

                final_hits.append(
                    ChunkHit(
                        chunk_id=chunk.id,
                        kb_id=kb_row.id,
                        kb_slug=kb_row.slug,
                        kb_name=kb_row.name,
                        doc_id=doc.id,
                        doc_title=doc.title,
                        ordinal=hit_ordinal,
                        section_path=chunk.section_path,
                        page_no=chunk.page_no,
                        token_count=hit_tokens,
                        content=hit_content,
                        score=rrf_scores[cid],
                        vector_rank=vec_ranks.get(cid),
                        keyword_rank=kw_ranks.get(cid),
                    )
                )
                if len(final_hits) >= top_k:
                    break

        logger.debug(
            f"[knowledge] search mode='{mode}' kbs={searched_slugs} "
            f"hits={len(final_hits)} degraded={list(degraded_kbs)}"
        )
        return SearchResult(
            query=clean_query,
            mode=mode,
            hits=final_hits,
            searched_kbs=searched_slugs,
            degraded_kbs=degraded_kbs,
        )
