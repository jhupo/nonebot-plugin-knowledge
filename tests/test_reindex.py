import asyncio

import pytest

import knowledge as kb
from knowledge.errors import JobConflictError


async def test_rebuild_supersedes_the_previous_index_without_rewriting_chunks() -> None:
    await kb.create_kb("rebuild-dimension")
    doc = await kb.add_document(
        "rebuild-dimension",
        title="Guide",
        chunks=[
            kb.ChunkInput(content="Check DNS", section_path="Troubleshooting"),
            kb.ChunkInput(content="Install WireGuard", section_path="Install", page_no=2),
        ],
    )
    original = await kb.list_chunks("rebuild-dimension", doc.id)
    job = await kb.rebuild_kb("rebuild-dimension", wait=True)
    info = await kb.get_kb("rebuild-dimension")
    assert job.status == "succeeded"
    assert info is not None and info.active_index_version_id == job.target_index_version_id
    assert await kb.get_job(job.id) == job
    assert [item.id for item in await kb.list_jobs("rebuild-dimension")] == [job.id]
    assert await kb.list_chunks("rebuild-dimension", doc.id) == original
    assert [version.status for version in await kb.list_index_versions("rebuild-dimension")] == [
        "active"
    ]
    result = await kb.search("Install WireGuard", kb_slugs=["rebuild-dimension"], top_k=1)
    assert [hit.chunk_id for hit in result.hits] == [original[1].chunk_id]


async def test_failed_rebuild_preserves_current_index_and_can_retry() -> None:
    slug = "rebuild-failed"
    await kb.create_kb(slug)
    doc = await kb.add_document(
        slug,
        title="Guide",
        chunks=[kb.ChunkInput(content="Gateway DNS")],
    )
    before = await kb.get_kb(slug)
    assert before is not None
    with pytest.MonkeyPatch.context() as temporary_failure:

        def unavailable(_texts):
            raise OSError("simulated local model failure")

        temporary_failure.setattr(kb._embedder, "_encode_texts", unavailable)
        failed = await kb.rebuild_kb(slug, wait=True)
    assert failed.status == "failed"
    assert failed.error_message and "simulated local model failure" in failed.error_message
    after = await kb.get_kb(slug)
    assert after is not None and after.active_index_version_id == before.active_index_version_id
    result = await kb.search("Gateway DNS", kb_slugs=[slug])
    assert [item.doc_id for item in result.hits] == [doc.id]
    retried = await kb.retry_job(failed.id, wait=True)
    assert retried.status == "succeeded"
    assert after.active_index_version_id != retried.target_index_version_id
    assert (await kb.get_kb(slug)).active_index_version_id == retried.target_index_version_id
    result = await kb.search("Gateway DNS", kb_slugs=[slug])
    assert [hit.doc_id for hit in result.hits] == [doc.id]


async def test_cancelled_rebuild_cannot_supersede_live_index(monkeypatch) -> None:
    slug = "rebuild-cancelled"
    await kb.create_kb(slug)
    await kb.add_document(slug, title="Guide", chunks=[kb.ChunkInput(content="original content")])
    active = await kb.get_kb(slug)
    assert active is not None
    started = asyncio.Event()
    release = asyncio.Event()
    jobs = kb._rebuild_jobs
    execute = jobs._rebuilder.run

    async def pause(job_id: str) -> None:
        started.set()
        await release.wait()
        await execute(job_id)

    monkeypatch.setattr(jobs._rebuilder, "run", pause)
    job = await kb.rebuild_kb(slug)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        assert (await kb.search("original content", kb_slugs=[slug])).hits
        with pytest.raises(JobConflictError):
            await asyncio.wait_for(kb.rebuild_kb(slug), timeout=5)
        with pytest.raises(JobConflictError):
            await kb.drop_index(slug)
        cancelled, state = await asyncio.wait_for(kb.cancel_job(job.id), timeout=5)
    finally:
        release.set()
    assert cancelled
    assert state.id == job.id
    finished = await kb._rebuild_jobs.wait_for_job(job.id)
    assert finished.status == "cancelled"
    current = await kb.get_kb(slug)
    assert current is not None and current.active_index_version_id == active.active_index_version_id


async def test_rebuild_catches_up_with_concurrent_document_replacement(monkeypatch) -> None:
    slug = "rebuild-with-write"
    await kb.create_kb(slug)
    document = await kb.add_document(
        slug,
        title="Guide",
        chunks=[kb.ChunkInput(content="Old content")],
    )
    [old_chunk] = await kb.list_chunks(slug, document.id)
    jobs = kb._rebuild_jobs
    run = jobs._rebuilder.run
    started = asyncio.Event()
    release = asyncio.Event()

    async def pause(job_id: str) -> None:
        started.set()
        await release.wait()
        await run(job_id)

    monkeypatch.setattr(jobs._rebuilder, "run", pause)
    job = await kb.rebuild_kb(slug)
    try:
        await asyncio.wait_for(started.wait(), timeout=5)
        await kb.update_document(slug, document.id, chunks=[kb.ChunkInput(content="New content")])
        [new_chunk] = await kb.list_chunks(slug, document.id)
        during = await kb.search("New content", kb_slugs=[slug], top_k=1)
        assert [hit.content for hit in during.hits] == ["New content"]
    finally:
        release.set()

    assert (await asyncio.wait_for(jobs.wait_for_job(job.id), timeout=5)).status == "succeeded"
    after = await kb.search("New content", kb_slugs=[slug], top_k=1)
    assert [hit.chunk_id for hit in after.hits] == [new_chunk.chunk_id]
    assert [hit.content for hit in after.hits] == ["New content"]
    assert await kb.get_chunk_window(old_chunk.chunk_id) == []


async def test_restart_recovers_interrupted_rebuild(monkeypatch) -> None:
    slug = "rebuild-restart"
    await kb.create_kb(slug)
    await kb.add_document(slug, title="Guide", chunks=[kb.ChunkInput(content="Restart test")])
    jobs = kb._rebuild_jobs
    run = jobs._rebuilder.run
    running = asyncio.Event()

    async def pause(job_id: str) -> None:
        running.set()
        await asyncio.Future()

    monkeypatch.setattr(jobs._rebuilder, "run", pause)
    job = await kb.rebuild_kb(slug)
    await asyncio.wait_for(running.wait(), timeout=5)
    await jobs.shutdown()
    assert (await kb.get_job(job.id)).status == "running"

    monkeypatch.setattr(jobs._rebuilder, "run", run)
    await jobs.recover_pending_jobs()
    resumed = await asyncio.wait_for(jobs.wait_for_job(job.id), timeout=5)
    assert resumed.status == "succeeded"
    assert (await kb.search("Restart test", kb_slugs=[slug])).hits


@pytest.mark.parametrize("phase", ["run", "_activate"])
async def test_rebuild_encodes_each_current_chunk_once_when_revision_changes(
    monkeypatch, phase
) -> None:
    slug = f"rebuild-encoding-{phase}"
    await kb.create_kb(slug)
    await kb.add_document(slug, title="Unchanged", chunks=[kb.ChunkInput(content="original")])
    rebuilder = kb._rebuild_jobs._rebuilder
    proceed = getattr(rebuilder, phase)
    encoded: list[str] = []

    class Recorder:
        async def embed_chunks(self, texts):
            encoded.extend(texts)
            return await kb._embedder.embed_chunks(texts)

    async def add_after_version_created(*args):
        await kb.add_document(slug, title="Added", chunks=[kb.ChunkInput(content="additional")])
        await proceed(*args)

    monkeypatch.setattr(rebuilder, phase, add_after_version_created)
    monkeypatch.setattr(rebuilder, "_embedder", Recorder())
    job = await kb.rebuild_kb(slug, wait=True)
    assert job.status == "succeeded"
    assert sorted(encoded) == ["additional", "original"]
    result = await kb.search("additional", kb_slugs=[slug], top_k=1)
    assert [hit.content for hit in result.hits] == ["additional"]


async def test_cancelled_target_rejects_late_worker(monkeypatch):
    from knowledge.errors import InvalidOperationError

    slug = "late-worker"
    await kb.create_kb(slug)
    jobs = kb._rebuild_jobs
    monkeypatch.setattr(jobs, "_schedule_reindex", lambda job_id: None)
    job = await kb.rebuild_kb(slug)
    cancelled, info = await kb.cancel_job(job.id)
    assert cancelled and info.status == "cancelled"
    with pytest.raises(InvalidOperationError):
        await jobs._rebuilder.run(job.id)
    assert (await kb.get_job(job.id)).status == "cancelled"
    assert (await kb.get_kb(slug)).active_index_version_id is None


async def test_rebuild_resumes_from_entries_without_rewriting_all_ids(monkeypatch):
    from knowledge.storage.database import get_session
    from knowledge.storage.tables import Job

    slug = "compact-rebuild"
    await kb.create_kb(slug)
    docs = [
        await kb.add_document(slug, title=text, chunks=[kb.ChunkInput(content=text)])
        for text in ("first", "second", "third")
    ]
    encode = kb._embedder.embed_chunks
    calls = []

    async def interrupt(texts):
        calls.extend(texts)
        if len(calls) == 2:
            raise OSError("interrupted")
        return await encode(texts)

    monkeypatch.setattr(kb._embedder, "embed_chunks", interrupt)
    job = await kb.rebuild_kb(slug, wait=True)
    assert job.status == "failed"
    assert (job.done_docs, job.total_docs) == (1, len(docs))
    async with get_session() as session:
        stored = await session.get(Job, job.id)
        assert (stored.done_docs, stored.total_docs) == (1, 3)
    resumed = await kb.retry_job(job.id, wait=True)
    assert resumed.status == "succeeded"
    assert calls == ["first", "second", "second", "third"]
    assert resumed.done_docs == resumed.total_docs == len(docs)


async def test_running_cancel_is_durable_and_retryable(monkeypatch):
    slug = "cancel-and-retry"
    await kb.create_kb(slug)
    await kb.add_document(slug, title="A", chunks=[kb.ChunkInput(content="original")])
    scheduler = kb._rebuild_jobs
    started = asyncio.Event()

    async def pause(*args):
        started.set()
        await asyncio.Future()

    with monkeypatch.context() as patch:
        patch.setattr(scheduler._rebuilder, "_activate", pause)
        job = await kb.rebuild_kb(slug)
        await asyncio.wait_for(started.wait(), timeout=5)
        await scheduler.recover_pending_jobs()
        assert (await kb.get_job(job.id)).status == "running"
        outcomes = await asyncio.gather(kb.cancel_job(job.id), kb.cancel_job(job.id))
        assert sorted(changed for changed, _ in outcomes) == [False, True]
        assert all(info.status == "cancelled" for _, info in outcomes)
        assert (await kb.get_job(job.id)).done_docs == 0
    assert (await kb.retry_job(job.id, wait=True)).status == "succeeded"
    assert (await kb.search("original", kb_slugs=[slug])).hits
