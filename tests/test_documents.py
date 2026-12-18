import pytest
from hypothesis import example, given, settings
from hypothesis import strategies as st
from pydantic import ValidationError

import knowledge as kb
from knowledge.errors import DocumentNotFoundError, EmbedderUnavailableError, EmptyDocumentError

UTF8 = st.text(
    alphabet=st.characters(codec="utf-8", exclude_characters="\0"),
    min_size=1,
    max_size=60,
).filter(lambda value: bool(value.strip()))


@settings(max_examples=15, deadline=None)
@given(
    st.lists(
        st.tuples(UTF8, st.sampled_from(["Guide", "Details", ""]), st.sampled_from([1, 2, None])),
        min_size=1,
        max_size=5,
    )
)
@example([(" \u4e2d\n\U0001f600  ", "Guide", 1), ("repeat", "Guide", 1), ("repeat", "Guide", 2)])
async def test_chunk_roundtrip_preserves_content_order_and_positions(rows) -> None:
    slug = "property-chunk-roundtrip"
    if await kb.get_kb(slug) is None:
        await kb.create_kb(slug)
    chunks = [
        kb.ChunkInput(content=content, section_path=section, page_no=page)
        for content, section, page in rows
    ]
    document = await kb.add_document(slug, title="Guide", source_uri="guide", chunks=chunks)
    actual = await kb.list_chunks(slug, document.id)
    assert [(item.content, item.section_path, item.page_no) for item in actual] == rows
    assert [item.ordinal for item in actual] == list(range(len(rows)))
    assert await kb.list_chunks(slug, document.id, offset=1, limit=1) == actual[1:2]


@pytest.mark.parametrize("content", ["", " \n ", "with\0nul", "\ud800"])
def test_invalid_chunk_content_is_rejected(content: str) -> None:
    with pytest.raises(ValidationError):
        kb.ChunkInput(content=content)


@pytest.mark.parametrize("page_no", [-1, 0])
def test_invalid_page_number_is_rejected(page_no: int) -> None:
    with pytest.raises(ValidationError):
        kb.ChunkInput(content="Guide", page_no=page_no)


async def test_save_replace_and_remove_one_document() -> None:
    await kb.create_kb("document-crud")
    await kb.create_kb("document-crud-separate")
    with pytest.raises(EmptyDocumentError):
        await kb.add_document("document-crud", title="Guide", chunks=[])

    first = await kb.add_document(
        "document-crud",
        source_uri="doc/guide",
        title="Guide",
        chunks=[kb.ChunkInput(content="First"), kb.ChunkInput(content="Second")],
    )
    original_chunks = await kb.list_chunks("document-crud", first.id)
    renamed = await kb.update_document("document-crud", first.id, title="Renamed")
    assert (renamed.id, renamed.title, renamed.doc_version) == (first.id, "Renamed", 2)
    unchanged = await kb.list_chunks("document-crud", first.id)
    assert [chunk.chunk_id for chunk in unchanged] == [chunk.chunk_id for chunk in original_chunks]

    replaced = await kb.add_document(
        "document-crud",
        source_uri="doc/guide",
        title="Replacement",
        chunks=[kb.ChunkInput(content="Replacement content")],
    )
    assert (replaced.id, replaced.doc_version, replaced.chunk_count) == (first.id, 3, 1)
    updated = await kb.update_document(
        "document-crud",
        replaced.id,
        chunks=[kb.ChunkInput(content="Final content")],
        metadata={"language": "en"},
    )
    assert (updated.doc_version, updated.metadata) == (4, {"language": "en"})
    assert await kb.list_documents("document-crud") == [updated]
    assert await kb.get_document("document-crud-separate", updated.id) is None
    with pytest.raises(DocumentNotFoundError):
        await kb.remove_document("document-crud-separate", updated.id)
    assert await kb.remove_document("document-crud", updated.id) is None
    assert await kb.get_document("document-crud", updated.id) is None
    assert (await kb.search("Final content", kb_slugs=["document-crud"])).hits == []


async def test_failed_replacement_preserves_document_and_active_index(
    monkeypatch, fail_model
) -> None:
    await kb.create_kb("replacement-rollback")
    original = await kb.add_document(
        "replacement-rollback",
        title="Original",
        source_uri="rollback",
        chunks=[kb.ChunkInput(content="legacy wording")],
    )
    original_chunks = await kb.list_chunks("replacement-rollback", original.id)
    with monkeypatch.context() as scoped:
        fail_model(patch=scoped)
        with pytest.raises(EmbedderUnavailableError):
            await kb.add_document(
                "replacement-rollback",
                title="Replacement",
                source_uri="rollback",
                chunks=[kb.ChunkInput(content="new wording")],
            )

    assert await kb.get_document("replacement-rollback", original.id) == original
    assert await kb.list_chunks("replacement-rollback", original.id) == original_chunks
    result = await kb.search("legacy wording", kb_slugs=["replacement-rollback"])
    assert [(hit.chunk_id, hit.content) for hit in result.hits] == [
        (original_chunks[0].chunk_id, "legacy wording")
    ]


async def test_deleted_document_id_cannot_address_a_new_document():
    slug = "stable-document-id"
    await kb.create_kb(slug)
    chunks = [kb.ChunkInput(content="text")]
    first = await kb.add_document(slug, title="A", chunks=chunks)
    await kb.remove_document(slug, first.id)
    second = await kb.add_document(slug, title="B", chunks=chunks)
    assert second.id != first.id
    with pytest.raises(DocumentNotFoundError):
        await kb.update_document(slug, first.id, title="stale")


async def test_unindexed_existing_documents_require_rebuild():
    from knowledge.errors import InvalidOperationError
    from knowledge.storage.database import get_session
    from knowledge.storage.tables import Chunk, Document

    slug = "migrated-documents"
    base = await kb.create_kb(slug)
    async with get_session() as session, session.begin():
        doc = Document(kb_id=base.id, source_uri="old", title="Old")
        session.add(doc)
        await session.flush()
        doc_id = doc.id
        session.add(Chunk(doc_id=doc_id, ordinal=0, content="old"))
    chunks = [kb.ChunkInput(content="new")]
    with pytest.raises(InvalidOperationError, match="rebuild_kb"):
        await kb.add_document(slug, title="New", chunks=chunks)
    with pytest.raises(InvalidOperationError, match="rebuild_kb"):
        await kb.update_document(slug, doc_id, chunks=chunks)
    assert not await kb.list_index_versions(slug)
    assert (await kb.rebuild_kb(slug, wait=True)).status == "succeeded"
    await kb.add_document(slug, title="New", chunks=chunks)
    assert {hit.content for hit in (await kb.search("old", kb_slugs=[slug])).hits} == {"old", "new"}


async def test_write_reuses_embedding_after_index_switch(monkeypatch):
    slug = "write-during-index-switch"
    await kb.create_kb(slug)
    await kb.add_document(slug, title="First", chunks=[kb.ChunkInput(content="first")])
    embed = kb._embedder.embed_chunks
    calls = 0

    async def switch(texts):
        nonlocal calls
        vectors = await embed(texts)
        if texts == ["second"]:
            calls += 1
            if calls == 1:
                assert (await kb.rebuild_kb(slug, wait=True)).status == "succeeded"
        return vectors

    monkeypatch.setattr(kb._embedder, "embed_chunks", switch)
    await kb.add_document(slug, title="Second", chunks=[kb.ChunkInput(content="second")])
    assert calls == 1
    result = await kb.search("second", kb_slugs=[slug])
    assert {hit.content for hit in result.hits} == {"first", "second"}
