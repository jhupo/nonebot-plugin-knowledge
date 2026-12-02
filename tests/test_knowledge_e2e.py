from pathlib import Path

from nonebot import require

require("nonebot_plugin_orm")
require("knowledge")

from nonebot_plugin_orm import init_orm

import knowledge as kb
from knowledge.commands import dispatch_arparma, kb_alc
from knowledge.services import knowledge_service
from knowledge.storage.base import reset_storage_backend_cache


class DummyEvent:
    def get_message(self):
        return []


async def test_multi_kb_hybrid_search_degradation_and_reindex(tmp_path: Path) -> None:
    reset_storage_backend_cache()
    await init_orm()
    await knowledge_service.startup()

    # 1. Create two KBs with heterogeneous vector dimensions (8d vs 16d).
    kb_it = await kb.create_kb("it", name="IT Manual", embedder="emb8")
    kb_prod = await kb.create_kb("prod", name="Product Docs", embedder="emb16")
    assert kb_it.slug == "it"
    assert kb_prod.slug == "prod"

    # 2. Add markdown and plain text documents.
    doc_vpn = await kb.add_document(
        "it",
        title="vpn_guide.md",
        content=(
            "# Network Access\n\n"
            "## VPN Setup\n\n"
            "Install the WireGuard client and import the corporate tunnel profile.\n\n"
            "## Troubleshooting\n\n"
            "Check DNS resolution if internal hosts fail to resolve."
        ),
    )
    assert doc_vpn.chunk_count >= 1

    doc_api = await kb.add_document(
        "prod",
        title="gateway.txt",
        content="The API gateway enforces rate limits of 1000 requests per minute per token.",
    )
    assert doc_api.chunk_count >= 1

    # 3. Single-KB and cross-multi-KB hybrid search.
    res_single = await kb.search("WireGuard VPN profile", kb="it", top_k=3)
    assert res_single.hits
    assert res_single.hits[0].kb_slug == "it"
    assert "WireGuard" in res_single.hits[0].content

    res_multi = await kb.search("gateway rate limits WireGuard", kb=["it", "prod"], top_k=5)
    hit_kbs = {h.kb_slug for h in res_multi.hits}
    assert "it" in hit_kbs and "prod" in hit_kbs

    # 4. Chunk window retrieval.
    window = await kb.get_chunk_window(res_single.hits[0].chunk_id, before=1, after=1)
    assert len(window) >= 1

    # 5. Immediate exclusion on document removal.
    removed = await kb.remove_document("prod", doc_api.id)
    assert removed is True
    res_after_remove = await kb.search("gateway rate limits", kb="prod", top_k=3)
    assert res_after_remove.hits == []

    # 6. Background reindex switching 'it' from 8-dim to 16-dim embedder.
    job = await kb.reindex_kb("it", embedder="emb16", wait=True)
    assert job.status == "succeeded"
    updated_it = await kb.get_kb("it")
    assert updated_it is not None
    assert updated_it.embedder_profile == "emb16"
    assert updated_it.active_dimension == 16

    res_after_reindex = await kb.search("WireGuard VPN", kb="it", top_k=3)
    assert res_after_reindex.hits
    assert "WireGuard" in res_after_reindex.hits[0].content

    # 7. Simulate online embedder outage -> hybrid search degrades gracefully to keyword-only.
    knowledge_service.embedders._instances["emb16"]._fail = True
    try:
        res_degraded = await kb.search("WireGuard DNS", kb="it", top_k=3, mode="hybrid")
        assert "it" in res_degraded.degraded_kbs
        assert res_degraded.hits
    finally:
        knowledge_service.embedders._instances["emb16"]._fail = False

    # 8. Directory incremental sync.
    sync_folder = tmp_path / "sync_src"
    sync_folder.mkdir()
    f1 = sync_folder / "onboarding.md"
    f1.write_text("# Onboarding\n\nRequest badge at reception desk.", encoding="utf-8")
    await kb.update_kb("it", sync_dir=str(sync_folder))
    sync_job = await kb.sync_kb_directory("it", wait=True)
    assert sync_job.status == "succeeded"
    res_sync = await kb.search("reception desk badge", kb="it", top_k=3)
    assert res_sync.hits

    # Remove file from disk and re-sync -> disappears from search.
    f1.unlink()
    sync_job2 = await kb.sync_kb_directory("it", wait=True)
    assert sync_job2.status == "succeeded"
    res_sync_removed = await kb.search("reception desk badge", kb="it", top_k=3)
    assert all("reception desk" not in h.content for h in res_sync_removed.hits)

    # 9. Test /kb Alconna command parser, help, and dispatch end-to-end.
    dummy_event = DummyEvent()

    arp_list = kb_alc.parse("/kb list")
    assert arp_list.matched
    out_list = await dispatch_arparma(arp_list, dummy_event)
    assert "it" in out_list

    arp_search = kb_alc.parse("/kb search it WireGuard --top-k 2")
    assert arp_search.matched
    out_search = await dispatch_arparma(arp_search, dummy_event)
    assert "WireGuard" in out_search

    archive_path = tmp_path / "backup.json"
    arp_export = kb_alc.parse(f"/kb export {archive_path}")
    assert arp_export.matched
    out_export = await dispatch_arparma(arp_export, dummy_event)
    assert archive_path.is_file()
    assert "Exported" in out_export

    arp_check = kb_alc.parse("/kb check it")
    assert arp_check.matched
    out_check = await dispatch_arparma(arp_check, dummy_event)
    assert "sqlite" in out_check.lower()

    help_text = kb_alc.get_help()
    assert "search" in help_text
    assert "create" in help_text

    # 10. Clean shutdown.
    await knowledge_service.shutdown()
