import asyncio
import sys
from pathlib import Path
from unittest.mock import AsyncMock, Mock

import nonebot
from nonebot.adapters import Bot, Event
from nonebot.matcher import current_bot, current_event

plugins = sys.argv[1].split(",") if sys.argv[1] else []
root = Path.cwd()
nonebot.init(
    driver="~none",
    localstore_data_dir=root,
    alembic_startup_check=False,
    sqlalchemy_database_url=f"sqlite+aiosqlite:///{root.as_posix()}/docs.db",
    knowledge_builtin_plugins=plugins,
    knowledge_backup_keep=1,
    knowledge_sync_sources=[{"kb": "guides", "path": str(root / "docs")}],
    knowledge_backup_interval=1 if plugins == ["backup"] else 3600,
    knowledge_sync_interval=3600,
)
plugin = nonebot.load_plugin("knowledge")
assert plugin is not None
assert {p.name for p in plugin.sub_plugins} == set(plugins)
import knowledge as kb


async def main():
    async with nonebot.get_driver()._lifespan:
        await kb.create_kb("guides")
        await kb.add_document("guides", title="intro", chunks=[kb.ChunkInput(content="intro")])
        assert not (await kb.check_health()).extension
        assert not {"sentence_transformers", "huggingface_hub", "sqlite_vec"}.intersection(sys.modules)
        if not plugins:
            assert not plugin.matcher and "nonebot_plugin_alconna" not in sys.modules
            return
        (matcher,) = plugin.matcher
        from knowledge.builtins import commands

        bot, event = Mock(spec=Bot), Mock(spec=Event)
        bot.adapter = Mock()
        bot.config = Mock()
        bot.adapter.get_name.return_value = "test"
        bot.config.superusers = {"admin"}
        event.get_user_id.return_value = "visitor"
        assert not await matcher.permission(bot, event)
        event.get_user_id.return_value = "admin"
        assert await matcher.permission(bot, event)
        current_bot.set(bot)
        current_event.set(event)
        parse = matcher.command().parse
        if "management" not in plugins:
            assert not parse("/kb create test").matched
        else:
            assert parse('/kb doc add guides test "hello world"').all_matched_args["content"] == "hello world"
            assert parse("/kb search guides word --top 3").all_matched_args["count"] == 3
            from knowledge.builtins.plugins import management

            matcher.finish = AsyncMock()
            await matcher.handlers[0].call(parse("/kb info guides"))
            assert '"slug":"guides"' in matcher.finish.await_args.args[0]

            async def change_target(message, *, timeout, rule):
                assert timeout == 30 and await rule(bot, event)
                event.get_user_id.return_value = "another"
                assert not await rule(bot, event)
                event.get_user_id.return_value = "admin"
                await kb.update_kb("guides", name="changed")
                return "YES"

            commands.prompt = change_target
            try:
                await management.execute("purge", "", slug="guides")
            except kb.KnowledgeError:
                pass
            else:
                raise AssertionError("changed target must abort")
            commands.prompt = AsyncMock(return_value=None)
            try:
                await management.execute("purge", "", slug="guides")
            except kb.KnowledgeError:
                pass
            else:
                raise AssertionError("timeout must abort")
            assert await kb.get_kb("guides")
        if "sync" in plugins:
            from knowledge.builtins.plugins import sync

            assert parse("/kb sync run guides").matched
            path = root / "docs" / "a.md"
            path.parent.mkdir()
            path.write_text("first")
            outside = root / "outside.txt"
            outside.write_text("not indexed")
            try:
                (path.parent / "linked.txt").symlink_to(outside)
            except OSError:
                pass
            await sync.run("guides")
            await sync.run("guides")
            doc = next(d for d in await kb.list_documents("guides") if d.source_uri.startswith("sync://"))
            assert doc.doc_version == 1 and len(await kb.list_documents("guides")) == 2
            path.write_text("second")
            await sync.run("guides")
            path.unlink()
            await sync.run("guides")
            assert (await kb.list_chunks("guides", doc.id))[0].content == "second"
            path.write_text("third")
            await kb.update_document("guides", doc.id, metadata={})
            try:
                await sync.run("guides")
            except kb.KnowledgeError:
                pass
            else:
                raise AssertionError("foreign source replaced")
        if "backup" in plugins:
            from knowledge.builtins.plugins import backup

            assert parse("/kb backup create").matched
            if plugins == ["backup"]:

                async def wait_for_archive():
                    while not backup.archives():
                        await asyncio.sleep(0.05)

                await asyncio.wait_for(wait_for_archive(), timeout=5)
            manual = await backup.create()
            await backup.periodic_backup()
            await backup.periodic_backup()
            assert manual in backup.archives() and len(backup.archives()) == 2
            assert "guides" in await backup.execute("backup", "info", manual)
            commands.prompt = AsyncMock(return_value="YES")
            for action, name in [("restore", manual), ("delete", "../docs.db")]:
                try:
                    await backup.execute("backup", action, name)
                except kb.KnowledgeError:
                    pass
                else:
                    raise AssertionError("unsafe operation")
            await kb.delete_kb("guides", purge=True)
            await backup.execute("backup", "restore", manual)
            assert await kb.list_documents("guides")
            await backup.execute("backup", "delete", manual)
            assert manual not in backup.archives()


asyncio.run(main())
