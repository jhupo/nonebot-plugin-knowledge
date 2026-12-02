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
from knowledge.ingest import chunk_blocks, parse_document_blocks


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


def test_markdown_hr_splitting_and_utf8_safe_chunking() -> None:
    # Build multi-byte UTF-8 CJK text via UTF-8 hex to keep test source pure ASCII.
    cjk_phrase = bytes.fromhex("e9a9b1e58aa8e5ae89e8a385e5a4b1e8b4a5").decode("utf-8")
    md_text = (
        f"```\n* {cjk_phrase} 1-5 *\n"
        + (f"{cjk_phrase} " * 40)
        + "\n```\n---\n```\n* Error 2-3-2 *\nCheck network connection.\n```"
    )
    blocks = parse_document_blocks(md_text.encode("utf-8"), ext="md", title="faq.md")
    assert len(blocks) == 2
    assert blocks[0].section_path == f"{cjk_phrase} 1-5"
    assert blocks[1].section_path == "Error 2-3-2"
    assert "```" not in blocks[0].text

    chunks = chunk_blocks(blocks, max_tokens=40, overlap_tokens=10)
    assert len(chunks) >= 3
    for chunk in chunks:
        assert "\ufffd" not in chunk.content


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


async def test_custom_delimiter_and_prebuilt_chunks_preserve_boundaries() -> None:
    await kb.create_kb("faq", name="FAQ", embedder="emb8", chunk_delimiter="===END===")

    # 1. Custom KB-level delimiter splits arbitrary document structure cleanly.
    doc_delim = await kb.add_document(
        "faq",
        title="custom_faq.txt",
        content=(
            "Q: Reset password\nA: Visit portal.example.com/reset"
            "===END==="
            "Q: Request GPU quota\nA: File a ticket under Infra."
        ),
    )
    assert doc_delim.chunk_count == 2

    res_gpu = await kb.search("GPU quota ticket", kb="faq", top_k=2)
    assert res_gpu.hits
    assert "GPU quota" in res_gpu.hits[0].content

    # 2. Pre-chunked ingestion via add_chunks never re-splits even across model reindex.
    long_qa = "Q: Billing cycle\nA: " + ("Monthly invoice on the 1st. " * 25)
    doc_pre = await kb.add_chunks(
        "faq",
        title="structured_qa",
        chunks=[
            kb.ParsedBlock(text=long_qa, section_path="Billing"),
            "Q: Refund window\nA: Within 14 calendar days.",
        ],
    )
    assert doc_pre.chunk_count == 2

    # Switch embedder from emb8 -> emb16 and verify prebuilt chunk count remains 2.
    job = await kb.reindex_kb("faq", embedder="emb16", wait=True)
    assert job.status == "succeeded"

    docs = await kb.list_documents("faq")
    pre_info = next(d for d in docs if d.id == doc_pre.id)
    assert pre_info.chunk_count == 2
    res_bill = await kb.search("Monthly invoice billing", kb="faq", top_k=2)
    assert res_bill.hits
    assert res_bill.hits[0].section_path == "Billing"


async def test_multi_chunk_section_expansion_returns_complete_answer() -> None:
    await kb.create_kb(
        "troubleshoot",
        name="Troubleshooting",
        embedder="emb8",
        chunk_max_tokens=70,
        chunk_overlap_tokens=15,
    )
    section_doc = (
        "```\n"
        "* Driver Error 1-5 *\n"
        "Possible cause:\n"
        "Antivirus or Windows Firewall blocked kernel driver registration during setup.\n\n"
        "Resolution steps:\n"
        "1. Disable third-party security software and pause Windows Firewall temporarily.\n"
        "2. Open Control Panel > Programs and uninstall conflicting kernel guards.\n"
        "3. Reboot Windows completely and run the installer as Administrator.\n"
        "4. Contact support with setup logs if error 1-5 persists after reboot.\n"
        "```\n"
        "---\n"
        "```\n"
        "* Driver Error 2-3-2 *\n"
        "Background download interrupted by unstable network.\n"
        "```"
    )
    doc = await kb.add_document("troubleshoot", title="solutions.md", content=section_doc)
    # Tight chunk_max_tokens=70 forces the 1-5 section into multiple indexed chunks.
    assert doc.chunk_count >= 3

    # Raw chunk search (expand_section=False) returns only a single partial chunk.
    raw_res = await kb.search(
        "Driver Error 1-5", kb="troubleshoot", top_k=1, expand_section=False
    )
    assert len(raw_res.hits) == 1
    assert "4. Contact support" not in raw_res.hits[0].content

    # Default search (expand_section=True) and /kb search return the entire 1-5 section cleanly.
    full_res = await kb.search("Driver Error 1-5", kb="troubleshoot", top_k=1)
    assert len(full_res.hits) == 1
    merged = full_res.hits[0].content
    assert "Possible cause:" in merged
    assert "1. Disable third-party security software" in merged
    assert "4. Contact support with setup logs" in merged
    assert merged.count("1. Disable third-party security software") == 1
    assert "Driver Error 2-3-2" not in merged

    cmd_out = await dispatch_subcommand(
        kb_parser.parse_args(["search", "troubleshoot", "Driver", "Error", "1-5", "--top-k", "1"]),
        DummyEvent(),
    )
    assert "4. Contact support with setup logs" in cmd_out
    assert "..." not in cmd_out
