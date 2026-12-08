import asyncio

import pytest

import knowledge as kb
from knowledge.errors import KBAlreadyExistsError, KBArchivedError, KBNotFoundError


async def test_kb_lifecycle_and_listing() -> None:
    created = await kb.create_kb(
        "catalog", name="Operations", description="How-to notes", metadata={"team": "ops"}
    )
    assert await kb.get_kb(created.slug) == created
    listed = await kb.list_kbs(metadata_filter={"team": "ops"})
    assert [(item.slug, item.name, item.description) for item in listed] == [
        ("catalog", "Operations", "How-to notes")
    ]

    updated = await kb.update_kb("catalog", name="Support", description="")
    assert (updated.id, updated.name, updated.description, updated.metadata) == (
        created.id,
        "Support",
        "",
        {"team": "ops"},
    )
    await kb.delete_kb("catalog")
    assert await kb.list_kbs(metadata_filter={"team": "ops"}) == []
    [archived] = await kb.list_kbs(metadata_filter={"team": "ops"}, include_archived=True)
    assert archived.status == "archived"
    with pytest.raises(KBArchivedError) as err:
        await kb.search("support", kb_slugs=["catalog"])
    assert err.value.params == {"slug": "catalog"}
    assert (await kb.restore_kb("catalog")).status == "active"
    await kb.delete_kb("catalog", purge=True)
    assert await kb.get_kb("catalog") is None
    with pytest.raises(KBNotFoundError):
        await kb.search("support", kb_slugs=["catalog"])


async def test_duplicate_slug_returns_domain_error() -> None:
    await kb.create_kb("duplicate-slug")
    with pytest.raises(KBAlreadyExistsError) as err:
        await kb.create_kb(" duplicate-slug ")
    assert err.value.code == "kb_already_exists"
    assert err.value.params == {"slug": "duplicate-slug"}


async def test_concurrent_initial_writes_share_one_index() -> None:
    await kb.create_kb("concurrent-writes")
    first, second = await asyncio.gather(
        kb.add_document(
            "concurrent-writes", title="First", chunks=[kb.ChunkInput(content="alpha")]
        ),
        kb.add_document(
            "concurrent-writes", title="Second", chunks=[kb.ChunkInput(content="beta")]
        ),
    )
    assert first.id != second.id
    info = await kb.get_kb("concurrent-writes")
    assert info is not None
    assert (info.doc_revision, info.doc_count, info.chunk_count) == (2, 2, 2)
    [version] = await kb.list_index_versions("concurrent-writes")
    assert version.id == info.active_index_version_id
    for query, doc_id in (("alpha", first.id), ("beta", second.id)):
        result = await kb.search(query, kb_slugs=["concurrent-writes"], top_k=1)
        assert [hit.doc_id for hit in result.hits] == [doc_id]


async def test_concurrent_creators_receive_one_domain_conflict() -> None:
    attempts = await asyncio.gather(
        *(kb.create_kb("same-unique-slug") for _ in range(8)), return_exceptions=True
    )
    assert sum(isinstance(item, kb.KnowledgeBaseInfo) for item in attempts) == 1
    assert sum(isinstance(item, KBAlreadyExistsError) for item in attempts) == 7
