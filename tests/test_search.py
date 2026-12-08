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
    assert (
        await kb.search("shared keyword", kb_slugs=["filtered"], doc_filter={"team": "missing"})
    ).hits == []


async def test_metadata_null_filter_requires_key_to_exist() -> None:
    slug = "filter-explicit-null"
    await kb.create_kb(slug, metadata={"owner": None})
    await kb.add_document(slug, title="Missing", chunks=[kb.ChunkInput(content="network")])
    explicit = await kb.add_document(
        slug, title="Explicit", chunks=[kb.ChunkInput(content="network")], metadata={"owner": None}
    )
    result = await kb.search(
        "network", kb_slugs=[slug], kb_filter={"owner": None}, doc_filter={"owner": None}
    )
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
async def test_search_reads_matching_vectors_and_text_from_one_snapshot(
    monkeypatch, change
) -> None:
    from knowledge.storage.database import resolve_storage_backend

    slug = f"search-snapshot-{change}"
    await kb.create_kb(slug)
    document = await kb.add_document(
        slug, title="Guide", chunks=[kb.ChunkInput(content="Original instructions")]
    )
    [original] = await kb.list_chunks(slug, document.id)
    backend = await resolve_storage_backend()
    find_entries = backend.find_nearest_entries

    async def change_after_recall(*args, **kwargs):
        entries = await find_entries(*args, **kwargs)
        if change == "switch-index":
            job = await kb.rebuild_kb(slug, wait=True)
            assert job.status == "succeeded"
        else:
            await kb.update_document(
                slug, document.id, chunks=[kb.ChunkInput(content="Updated instructions")]
            )
        return entries

    with monkeypatch.context() as patch:
        patch.setattr(backend, "find_nearest_entries", change_after_recall)
        result = await kb.search("instructions", kb_slugs=[slug])
    assert [(hit.chunk_id, hit.content) for hit in result.hits] == [
        (original.chunk_id, original.content)
    ]
    refreshed = await kb.search("instructions", kb_slugs=[slug])
    expected = original.content if change == "switch-index" else "Updated instructions"
    assert [hit.content for hit in refreshed.hits] == [expected]


async def test_cross_kb_ranking_merges_scores_of_every_base(monkeypatch):
    from knowledge.storage.database import resolve_storage_backend
    from knowledge.storage.vector_store import ScoredIndexEntry

    scopes = [await kb.create_kb(f"rank-{index}") for index in range(3)]
    for scope in scopes:
        await kb.add_document(scope.slug, title="Guide", chunks=[kb.ChunkInput(content="DNS")])
    backend = await resolve_storage_backend()
    find = backend.find_nearest_entries
    scores = {scope.id: value for scope, value in zip(scopes, (0.8, 0.9, 0.4), strict=True)}

    async def recall(*args, **kwargs):
        [hit] = await find(*args, **kwargs)
        return [ScoredIndexEntry(hit.entry_id, scores[kwargs["kb_id"]])]

    monkeypatch.setattr(backend, "find_nearest_entries", recall)
    slugs = [scope.slug for scope in scopes]
    result = await kb.search("DNS", kb_slugs=slugs, top_k=2)
    assert [hit.kb_slug for hit in result.hits] == [slugs[1], slugs[0]]
    reversed_scope = await kb.search("DNS", kb_slugs=list(reversed(slugs)), top_k=1)
    assert [hit.kb_slug for hit in reversed_scope.hits] == [slugs[1]]
