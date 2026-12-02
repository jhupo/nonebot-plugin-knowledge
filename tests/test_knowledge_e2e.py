from pathlib import Path

from nonebot import require

require("nonebot_plugin_orm")
require("knowledge")

from nonebot_plugin_orm import init_orm

import knowledge as kb
from knowledge.commands import (
    dispatch_subcommand,
    format_parse_exit,
    kb_parser,
    render_main_help,
    render_subcommand_help,
)
from knowledge.service import knowledge_service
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

    # 9. Test /kb shell command parser & dispatch end-to-end.
    dummy_event = DummyEvent()

    ns_list = kb_parser.parse_args(["list"])
    out_list = await dispatch_subcommand(ns_list, dummy_event)
    assert "it" in out_list

    ns_search = kb_parser.parse_args(["search", "it", "WireGuard", "--top-k", "2"])
    out_search = await dispatch_subcommand(ns_search, dummy_event)
    assert "WireGuard" in out_search

    archive_path = tmp_path / "backup.json"
    ns_export = kb_parser.parse_args(["export", str(archive_path)])
    out_export = await dispatch_subcommand(ns_export, dummy_event)
    assert archive_path.is_file()
    assert "Exported" in out_export

    ns_check = kb_parser.parse_args(["check", "it"])
    out_check = await dispatch_subcommand(ns_check, dummy_event)
    assert "sqlite" in out_check.lower()

    # Verify clean formatted help (no raw 'positional arguments:' or '{list,create,...}' dump).
    from nonebot.exception import ParserExit

    main_help = render_main_help()
    assert "[Knowledge Bases]" in main_help
    assert "positional arguments:" not in main_help
    assert "{list,create" not in main_help

    sub_help = render_subcommand_help("search")
    assert "/kb search <kbs> <query...>" in sub_help
    assert "--mode" in sub_help

    err_help = format_parse_exit(
        ParserExit(
            status=2,
            message="kb create: error: the following arguments are required: slug",
        ),
        ["create"],
    )
    assert "missing required arguments: slug" in err_help
    assert "/kb create <slug>" in err_help

    unknown_help = format_parse_exit(
        ParserExit(status=2, message="kb: error: invalid choice: 'demo' (choose from 'list')"),
        ["demo"],
    )
    assert "Unknown subcommand: 'demo'" in unknown_help
    assert "choose from" not in unknown_help

    typo_help = format_parse_exit(
        ParserExit(status=2, message="kb: error: invalid choice: 'serch' (choose from 'list')"),
        ["serch"],
    )
    assert "search" in typo_help

    # 10. Clean shutdown.
    await knowledge_service.shutdown()
