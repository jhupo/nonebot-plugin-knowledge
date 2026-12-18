import math

import pytest

import knowledge as kb
from knowledge import vector
from knowledge.config import plugin_config
from knowledge.errors import InvalidOperationError, StorageCapabilityError


async def test_document_mode_enable_rebuild_disable_and_drop(monkeypatch):
    slug = "document-mode"
    chunks = [kb.ChunkInput(content="source document")]
    await kb.create_kb(slug)
    with monkeypatch.context() as patch:
        patch.setattr(vector, "store", None)
        doc = await kb.add_document(slug, title="original", chunks=chunks)
        assert not await kb.list_index_versions(slug)
        assert (await kb.check_health()).model is None
        with pytest.raises(kb.VectorExtensionNotEnabledError):
            await kb.search("source")
        with pytest.raises(kb.VectorExtensionNotEnabledError):
            await kb.rebuild_kb(slug)
    with pytest.raises(InvalidOperationError):
        await kb.update_document(slug, doc.id, chunks=chunks)
    job = await kb.rebuild_kb(slug, wait=True)
    assert job.status == "succeeded"
    with monkeypatch.context() as patch:
        patch.setattr(vector, "store", None)
        assert (await kb.list_chunks(slug, doc.id))[0].content == "source document"
        for operation in (kb.remove_document(slug, doc.id), kb.delete_kb(slug, purge=True), kb.drop_index(slug)):
            with pytest.raises(kb.VectorExtensionNotEnabledError):
                await operation
    await kb.drop_index(slug)
    assert not await kb.list_index_versions(slug)
    assert (await kb.get_job(job.id)).target_index_version_id is None
    assert (await kb.search("source", kb_slugs=[slug])).skipped_kbs == [slug]
    monkeypatch.setattr(vector, "store", None)
    await kb.update_document(slug, doc.id, chunks=chunks)
    await kb.remove_document(slug, doc.id)
    await kb.delete_kb(slug, purge=True)


async def test_encoding_is_persisted_until_rebuild(monkeypatch):
    slug = "change-encoding"
    await kb.create_kb(slug)
    chunks = [kb.ChunkInput(content="one two three")]
    await kb.add_document(slug, title="first", chunks=chunks)
    original = plugin_config.knowledge_vector_encoding
    other = next(iter(vector.require_store().encodings - {original}), None)
    if not other:
        pytest.skip("Only one encoding available")
    monkeypatch.setattr(plugin_config, "knowledge_vector_encoding", other)
    await kb.add_document(slug, title="second", chunks=chunks)
    assert (await kb.list_index_versions(slug))[0].encoding == original
    assert len((await kb.search("one", kb_slugs=[slug])).hits) == 2
    assert (await kb.rebuild_kb(slug, wait=True)).status == "succeeded"
    assert (await kb.list_index_versions(slug))[0].encoding == other
    assert len((await kb.search("one", kb_slugs=[slug])).hits) == 2


async def test_extension_failure_rolls_back_and_invalid_recall_is_rejected(monkeypatch):
    backend = vector.require_store()
    slug = "extension-failure"
    await kb.create_kb(slug)
    chunks = [kb.ChunkInput(content="private")]
    write = backend.write

    async def fail(*args):
        await write(*args)
        raise RuntimeError("rollback")

    with monkeypatch.context() as patch:
        patch.setattr(backend, "write", fail)
        with pytest.raises(RuntimeError, match="rollback"):
            await kb.add_document(slug, title="test", chunks=chunks)
    assert not await kb.list_documents(slug)
    assert not await kb.list_index_versions(slug)
    await kb.add_document(slug, title="test", chunks=chunks)
    await kb.create_kb("extension-other")
    await kb.add_document("extension-other", title="other", chunks=chunks)
    search = backend.search
    foreign = []

    async def record(*args, **kwargs):
        foreign.extend(await search(*args, **kwargs))
        return foreign

    monkeypatch.setattr(backend, "search", record)
    await kb.search("private", kb_slugs=["extension-other"])

    async def invalid(*args, **kwargs):
        return foreign

    monkeypatch.setattr(backend, "search", invalid)
    for score in (1.0, math.nan):
        foreign[0] = vector.ScoredEntry(foreign[0].entry_id, score)
        with pytest.raises(StorageCapabilityError):
            await kb.search("private", kb_slugs=[slug])


async def test_extension_resolution(monkeypatch):
    monkeypatch.setattr(plugin_config, "knowledge_vector_encoding", "float32")
    assert vector.load_store("@postgres").name == "postgres"
    assert vector.load_store("knowledge.builtins.extensions.sqlite:SQLiteVectorStore").name == "sqlite"
    with pytest.raises(StorageCapabilityError):
        vector.load_store("builtins:dict")
    monkeypatch.setattr(plugin_config, "knowledge_vector_encoding", "bad")
    with pytest.raises(StorageCapabilityError):
        await kb._start_knowledge()


async def test_conflicting_source_and_stale_sync_write_leave_document_untouched():
    slug = "source-conflict"
    await kb.create_kb(slug)
    chunks = [kb.ChunkInput(content="first")]
    doc = await kb.add_document(slug, title="original", source_uri="sync://a.md", chunks=chunks, replace=False)
    with pytest.raises(InvalidOperationError):
        await kb.add_document(slug, title="collision", source_uri=doc.source_uri, chunks=chunks, replace=False)
    current = await kb.update_document(slug, doc.id, metadata={"owner": "other"}, expected_version=doc.doc_version)
    with pytest.raises(InvalidOperationError):
        await kb.update_document(slug, doc.id, title="stale", expected_version=doc.doc_version)
    stored = await kb.get_document(slug, doc.id)
    assert stored is not None and stored.title == "original" and stored.doc_version == current.doc_version


async def test_external_factory_and_persisted_owner(monkeypatch):
    import sys
    from types import ModuleType

    backend = vector.require_store()
    external = ModuleType("kb_test_provider")
    external.__extension__ = type("CustomStore", (type(backend),), {"name": "custom"})
    monkeypatch.setitem(sys.modules, external.__name__, external)
    custom = vector.load_store(external.__name__)
    assert custom is not None
    slug = "external-provider"
    await kb.create_kb(slug)
    with monkeypatch.context() as patch:
        patch.setattr(vector, "store", custom)
        doc = await kb.add_document(slug, title="example", chunks=[kb.ChunkInput(content="external")])
        assert (await kb.list_index_versions(slug))[0].extension == "custom"
        assert (await kb.search("external", kb_slugs=[slug])).hits[0].doc_id == doc.id
    with pytest.raises(StorageCapabilityError):
        await kb._start_knowledge()
    with pytest.raises(StorageCapabilityError):
        await kb.drop_index(slug)
    monkeypatch.setattr(vector, "store", custom)
    await kb.drop_index(slug)
