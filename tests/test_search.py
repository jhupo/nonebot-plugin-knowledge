import asyncio

import pytest

import knowledge as kb
from knowledge.errors import EmbedderUnavailableError, InvalidOperationError, KBNotFoundError


async def test_doc_filter_applies_before_vector_top_k() -> None:
    await kb.create_kb("filtered")
    await kb.add_document(
        "filtered",
        title="Other",
        chunks=[kb.ChunkInput(content="shared keyword")] * 65,
        metadata={"team": "other"},
    )
    eligible = await kb.add_document(
        "filtered",
        title="Eligible",
        chunks=[kb.ChunkInput(content="shared keyword words")],
        metadata={"team": "target"},
    )
    result = await kb.search(
        "shared keyword",
        kb_slugs=["filtered"],
        doc_filter={"team": "target"},
        top_k=1,
    )
    assert [hit.doc_id for hit in result.hits] == [eligible.id]
    assert (await kb.search("shared keyword", kb_slugs=["filtered"], doc_filter={"team": "missing"})).hits == []


async def test_metadata_null_filter_requires_key_to_exist() -> None:
    slug = "filter-explicit-null"
    await kb.create_kb(slug, metadata={"owner": None})
    await kb.add_document(slug, title="Missing", chunks=[kb.ChunkInput(content="network")])
    explicit = await kb.add_document(
        slug, title="Explicit", chunks=[kb.ChunkInput(content="network")], metadata={"owner": None}
    )
    result = await kb.search("network", kb_slugs=[slug], kb_filter={"owner": None}, doc_filter={"owner": None})
    assert [hit.doc_id for hit in result.hits] == [explicit.id]
    assert (await kb.search("network", kb_slugs=[slug], kb_filter={"missing": None})).hits == []


async def test_cross_kb_search_and_neighbor_chunks() -> None:
    await kb.create_kb("search-it", metadata={"topic": "network"})
    await kb.create_kb("search-prod", metadata={"topic": "product"})
    doc = await kb.add_document(
        "search-it",
        title="VPN Setup",
        chunks=[
            kb.ChunkInput(content="VPN Setup", section_path="Setup", page_no=1),
            kb.ChunkInput(content="Install WireGuard", section_path="Install", page_no=2),
            kb.ChunkInput(content="Check DNS", section_path="Troubleshooting", page_no=3),
        ],
    )
    await kb.add_document(
        "search-prod",
        title="Gateway",
        chunks=[kb.ChunkInput(content="Gateway rate limits")],
    )
    result = await kb.search("Install WireGuard", kb_slugs=["search-it", "search-prod"], top_k=4)
    assert set(result.searched_kbs) == {"search-it", "search-prod"}
    assert {hit.kb_slug for hit in result.hits} == {"search-it", "search-prod"}
    target = next(hit for hit in result.hits if hit.content == "Install WireGuard")
    assert (target.doc_id, target.ordinal, target.section_path, target.page_no) == (
        doc.id,
        1,
        "Install",
        2,
    )
    window = await kb.get_chunk_window(target.chunk_id)
    assert [item.content for item in window] == ["VPN Setup", "Install WireGuard", "Check DNS"]
    filtered = await kb.search(
        "Check DNS",
        kb_slugs=["search-prod", "search-it"],
        kb_filter={"topic": "network"},
        top_k=1,
    )
    assert filtered.searched_kbs == ["search-it"]
    assert [item.content for item in filtered.hits] == ["Check DNS"]


async def test_search_validates_scope_limits_and_model_failure(fail_model) -> None:
    await kb.create_kb("search-outage")
    await kb.add_document(
        "search-outage",
        title="Guide",
        chunks=[kb.ChunkInput(content="diagram")],
    )
    assert (await kb.search(" ", kb_slugs=["search-outage"])).hits == []
    assert (await kb.search("diagram", kb_slugs=[])).hits == []
    with pytest.raises(KBNotFoundError):
        await kb.search("diagram", kb_slugs=["no-such-kb"])
    with pytest.raises(InvalidOperationError):
        await kb.search("diagram", kb_slugs=["search-outage"], top_k=0)
    fail_model()
    with pytest.raises(EmbedderUnavailableError):
        await kb.search("diagram", kb_slugs=["search-outage"])


@pytest.mark.parametrize("change", ["replace-document", "switch-index"])
async def test_search_reads_matching_vectors_and_text_from_one_snapshot(monkeypatch, change) -> None:
    from knowledge.vector import require_store

    slug = f"search-snapshot-{change}"
    await kb.create_kb(slug)
    document = await kb.add_document(slug, title="Guide", chunks=[kb.ChunkInput(content="Original instructions")])
    [original] = await kb.list_chunks(slug, document.id)
    backend = require_store()
    find_entries = backend.search
    dropping = asyncio.Event()
    drop = backend.drop_index
    jobs = []

    async def drop_during_read(*args):
        dropping.set()
        await drop(*args)

    async def change_after_recall(*args, **kwargs):
        entries = await find_entries(*args, **kwargs)
        if change == "switch-index":
            # PostgreSQL cannot drop a partial index until this reader releases its snapshot.
            jobs.append(await kb.rebuild_kb(slug))
            await asyncio.wait_for(dropping.wait(), timeout=5)
            if backend.name == "sqlite":
                assert (await kb._rebuild_jobs.wait_for_job(jobs[0].id)).status == "succeeded"
        else:
            await kb.update_document(slug, document.id, chunks=[kb.ChunkInput(content="Updated instructions")])
        return entries

    with monkeypatch.context() as patch:
        patch.setattr(backend, "search", change_after_recall)
        patch.setattr(backend, "drop_index", drop_during_read)
        result = await kb.search("instructions", kb_slugs=[slug])
    for job in jobs:
        assert (await asyncio.wait_for(kb._rebuild_jobs.wait_for_job(job.id), 5)).status == "succeeded"
    assert [(hit.chunk_id, hit.content) for hit in result.hits] == [(original.chunk_id, original.content)]
    refreshed = await kb.search("instructions", kb_slugs=[slug])
    expected = original.content if change == "switch-index" else "Updated instructions"
    assert [hit.content for hit in refreshed.hits] == [expected]


async def test_cross_kb_ranking_merges_scores_of_every_base(monkeypatch):
    from knowledge.vector import ScoredEntry, require_store

    scopes = [await kb.create_kb(f"rank-{index}") for index in range(3)]
    for scope in scopes:
        await kb.add_document(scope.slug, title="Guide", chunks=[kb.ChunkInput(content="DNS")])
    backend = require_store()
    find = backend.search
    scores = {scope.id: value for scope, value in zip(scopes, (0.8, 0.9, 0.4), strict=True)}

    async def recall(*args, **kwargs):
        [hit] = await find(*args, **kwargs)
        return [ScoredEntry(hit.entry_id, scores[args[1].kb_id])]

    monkeypatch.setattr(backend, "search", recall)
    slugs = [scope.slug for scope in scopes]
    result = await kb.search("DNS", kb_slugs=slugs, top_k=2)
    assert [hit.kb_slug for hit in result.hits] == [slugs[1], slugs[0]]
    reversed_scope = await kb.search("DNS", kb_slugs=list(reversed(slugs)), top_k=1)
    assert [hit.kb_slug for hit in reversed_scope.hits] == [slugs[1]]


async def test_empty_targets_skip_unavailable_model(fail_model):
    slug = "empty-targets"
    await kb.create_kb(slug)
    await kb.create_kb("empty-unindexed")
    await kb.add_document(slug, title="A", chunks=[kb.ChunkInput(content="text")])
    fail_model()
    assert not (await kb.search("query", kb_slugs=[])).hits
    result = await kb.search("query", kb_slugs=[slug, "empty-unindexed"], doc_filter={"x": 1})
    assert not result.hits
    assert result.searched_kbs == [slug]
    assert result.skipped_kbs == ["empty-unindexed"]
