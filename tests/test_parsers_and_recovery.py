from pathlib import Path

import nonebot
import pytest
from docx import Document as DocxDocument
from nonebot.adapters import Bot, Event
from nonebot.internal.adapter import Adapter

import knowledge as kb
from knowledge.commands import (
    authorize_subcommand,
    dispatch_subcommand,
    kb_parser,
    set_permission_checker,
)
from knowledge.exceptions import EmptyDocumentError, PermissionDeniedError
from knowledge.ingest import parse_document_blocks


class DummyAdapter(Adapter):
    @classmethod
    def get_name(cls) -> str:
        return "test"

    def __init__(self) -> None:
        super().__init__(nonebot.get_driver())

    async def _call_api(self, bot: Bot, api: str, **data):
        return None


class DummyBot(Bot):
    def __init__(self) -> None:
        super().__init__(DummyAdapter(), "bot1")

    async def send(self, event: Event, message, **kwargs):
        return None


class DummyEvent(Event):
    user_id: str = "admin1"

    def get_type(self) -> str:
        return "message"

    def get_event_name(self) -> str:
        return "message"

    def get_event_description(self) -> str:
        return "dummy"

    def get_user_id(self) -> str:
        return self.user_id

    def get_session_id(self) -> str:
        return self.user_id

    def get_message(self):
        return []

    def is_tome(self) -> bool:
        return True


def test_docx_parser_preserves_headings_and_tables(tmp_path: Path) -> None:
    docx_path = tmp_path / "handbook.docx"
    doc = DocxDocument()
    doc.add_heading("Security Policy", level=1)
    doc.add_paragraph("All laptops must enable full-disk encryption.")
    table = doc.add_table(rows=2, cols=2)
    table.cell(0, 0).text = "Role"
    table.cell(0, 1).text = "Access"
    table.cell(1, 0).text = "Admin"
    table.cell(1, 1).text = "Full"
    doc.save(docx_path)

    blocks = parse_document_blocks(docx_path.read_bytes(), ext="docx", title="handbook.docx")
    assert any(b.section_path == "Security Policy" for b in blocks)
    assert any("full-disk encryption" in b.text for b in blocks)
    assert any(b.section_path == "Table" and "Admin | Full" in b.text for b in blocks)


def test_empty_document_raises_structured_error() -> None:
    with pytest.raises(EmptyDocumentError) as exc_info:
        parse_document_blocks(b"   \n\n  ", ext="txt", title="blank.txt")
    assert exc_info.value.code == "empty_document"


async def test_failed_reindex_preserves_old_index_and_import_roundtrip(tmp_path: Path) -> None:
    await kb.create_kb("ops", name="Ops Guide", embedder="emb8")
    await kb.add_document(
        "ops",
        title="runbook.md",
        content="# Database Failover\n\nPromote standby replica when primary is unreachable.",
    )

    # Attempting to reindex to a broken embedder fails cleanly without breaking live search.
    job = await kb.reindex_kb("ops", embedder="broken", wait=True)
    assert job.status == "failed"

    info = await kb.get_kb("ops")
    assert info is not None
    assert info.embedder_profile == "emb8"

    res = await kb.search("standby replica failover", kb="ops", top_k=3)
    assert res.hits
    assert "standby replica" in res.hits[0].content

    # Export, purge KB, then import via /kb command and verify search works again.
    archive = tmp_path / "ops_backup.json"
    dummy = DummyEvent()

    await dispatch_subcommand(kb_parser.parse_args(["export", str(archive)]), dummy)
    await dispatch_subcommand(kb_parser.parse_args(["delete", "ops", "--purge"]), dummy)
    assert await kb.get_kb("ops") is None

    out_import = await dispatch_subcommand(kb_parser.parse_args(["import", str(archive)]), dummy)
    assert "Imported" in out_import
    res_restored = await kb.search("standby replica failover", kb="ops", top_k=3)
    assert res_restored.hits


async def test_subcommand_role_permissions_and_custom_checker() -> None:
    bot = DummyBot()
    su_event = DummyEvent(user_id="admin1")
    try:
        ns_search = kb_parser.parse_args(["search", "ops", "failover"])
        ns_add = kb_parser.parse_args(["add-text", "ops", "--title", "t1", "body"])
        ns_delete = kb_parser.parse_args(["delete", "ops"])
        ns_editor_add = kb_parser.parse_args(["editor-add", "editor1"])

        # Stranger is blocked from all subcommands.
        with pytest.raises(PermissionDeniedError):
            await authorize_subcommand(bot, DummyEvent(user_id="stranger"), ns_search)

        # SUPERUSER ("admin1") adds 'editor1' via /kb editor-add command.
        out_add = await dispatch_subcommand(ns_editor_add, su_event, bot=bot)
        assert "editor1" in out_add

        out_list = await dispatch_subcommand(
            kb_parser.parse_args(["editor-list"]), su_event, bot=bot
        )
        assert "editor1" in out_list

        # Granted editor can search and add, but cannot delete or grant other editors.
        await authorize_subcommand(bot, DummyEvent(user_id="editor1"), ns_search)
        await authorize_subcommand(bot, DummyEvent(user_id="editor1"), ns_add)
        with pytest.raises(PermissionDeniedError):
            await authorize_subcommand(bot, DummyEvent(user_id="editor1"), ns_delete)
        with pytest.raises(PermissionDeniedError):
            await authorize_subcommand(bot, DummyEvent(user_id="editor1"), ns_editor_add)

        # SUPERUSER revokes 'editor1' via /kb editor-remove -> immediately loses access.
        out_rm = await dispatch_subcommand(
            kb_parser.parse_args(["editor-remove", "editor1"]), su_event, bot=bot
        )
        assert "editor1" in out_rm
        with pytest.raises(PermissionDeniedError):
            await authorize_subcommand(bot, DummyEvent(user_id="editor1"), ns_search)

        # Custom checker overrides default logic cleanly.
        async def allow_only_custom(_bot, ev, subcmd, _role, _ns) -> bool:
            return ev.get_user_id() == "vip" and subcmd == "search"

        set_permission_checker(allow_only_custom)
        await authorize_subcommand(bot, DummyEvent(user_id="vip"), ns_search)
        with pytest.raises(PermissionDeniedError):
            await authorize_subcommand(bot, DummyEvent(user_id="vip"), ns_delete)
    finally:
        set_permission_checker(None)
