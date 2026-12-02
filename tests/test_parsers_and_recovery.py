from pathlib import Path

import nonebot
import pytest
from docx import Document as DocxDocument
from nonebot.adapters import Bot, Event
from nonebot.internal.adapter import Adapter

import knowledge as kb
from knowledge.commands import (
    PERM_KB_ADMIN,
    PERM_KB_READ,
    PERM_KB_WRITE,
    dispatch_arparma,
    finish_text,
    kb_alc,
    split_message_by_utf8_bytes,
)
from knowledge.exceptions import EmptyDocumentError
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

    # Export, purge KB, then import via /kb Alconna command and verify search works again.
    archive = tmp_path / "ops_backup.json"
    dummy = DummyEvent()

    await dispatch_arparma(kb_alc.parse(f"/kb export {archive}"), dummy)
    await dispatch_arparma(kb_alc.parse("/kb delete ops --purge"), dummy)
    assert await kb.get_kb("ops") is None

    out_import = await dispatch_arparma(kb_alc.parse(f"/kb import {archive}"), dummy)
    assert "Imported" in out_import
    res_restored = await kb.search("standby replica failover", kb="ops", top_k=3)
    assert res_restored.hits


async def test_uniperm_nodes_and_authorization() -> None:
    import uniperm

    assert PERM_KB_READ == "knowledge.read"
    assert PERM_KB_WRITE == "knowledge.write"
    assert PERM_KB_ADMIN == "knowledge.admin"
    registered = {spec.node for spec in uniperm.list_nodes("knowledge")}
    assert registered == {PERM_KB_READ, PERM_KB_WRITE, PERM_KB_ADMIN}

    bot = DummyBot()
    ev_admin = DummyEvent(user_id="admin1")
    ev_guest = DummyEvent(user_id="guest1")
    assert await uniperm.check_perm(bot, ev_admin, PERM_KB_ADMIN) is True
    assert await uniperm.check_perm(bot, ev_guest, PERM_KB_READ) is False
    await uniperm.grant_subject("user:test:guest1", PERM_KB_READ)
    assert await uniperm.check_perm(bot, ev_guest, PERM_KB_READ) is True
    assert await uniperm.check_perm(bot, ev_guest, PERM_KB_WRITE) is False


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

    cmd_out = await dispatch_arparma(
        kb_alc.parse("/kb search troubleshoot Driver Error 1-5 --top-k 1"),
        DummyEvent(),
    )
    assert "4. Contact support with setup logs" in cmd_out
    assert "..." not in cmd_out


async def test_overlap_zero_repeated_lines_preserved_via_raw_section() -> None:
    await kb.create_kb(
        "repeat_kb",
        name="Repeat Test",
        embedder="emb8",
        chunk_max_tokens=70,
        chunk_overlap_tokens=0,
    )
    repeated_line = "Verify kernel driver signature status before retry."
    body = "# Repeat Check\n" + "\n".join([repeated_line] * 19)
    doc = await kb.add_document("repeat_kb", title="repeat.md", content=body)
    assert doc.chunk_count >= 3

    res = await kb.search("Verify kernel driver signature", kb="repeat_kb", top_k=1)
    assert len(res.hits) == 1
    assert res.hits[0].content.count(repeated_line) == 19


async def test_same_heading_across_adjacent_pages_does_not_bleed() -> None:
    await kb.create_kb("paged_kb", name="Paged Manual", embedder="emb8")
    await kb.add_chunks(
        "paged_kb",
        title="manual.pdf",
        chunks=[
            kb.ParsedBlock(
                text="Alpha page one intro about turbine calibration.",
                section_path="Chapter 1",
                page_no=1,
            ),
            kb.ParsedBlock(
                text="Alpha page one conclusion step.",
                section_path="Chapter 1",
                page_no=1,
            ),
            kb.ParsedBlock(
                text="Beta page two cooling system checklist.",
                section_path="Chapter 1",
                page_no=2,
            ),
        ],
    )

    res = await kb.search("turbine calibration", kb="paged_kb", top_k=1)
    assert len(res.hits) == 1
    hit = res.hits[0]
    assert hit.page_no == 1
    assert "Alpha page one intro" in hit.content
    assert "Alpha page one conclusion step." in hit.content
    assert "Beta page two" not in hit.content


async def test_utf8_byte_split_and_chunked_matcher_delivery() -> None:
    cjk_word = bytes.fromhex("e9a9b1e58aa8e5ae89e8a385e5a4b1e8b4a5").decode("utf-8")
    long_reply = "\n\n".join(f"[{i}] {cjk_word} " + ("detail " * 8) for i in range(1, 6))
    parts = split_message_by_utf8_bytes(long_reply, max_bytes=160)
    assert len(parts) >= 3
    for part in parts:
        assert len(part.encode("utf-8")) <= 160
        assert "\ufffd" not in part
    assert "[1]" in parts[0]
    assert "[5]" in parts[-1]

    class RecordingMatcher:
        def __init__(self) -> None:
            self.sent: list[str] = []
            self.finished: list[str] = []

        async def send(self, message: str) -> None:
            self.sent.append(message)

        async def finish(self, message: str) -> None:
            self.finished.append(message)

    from knowledge.config import plugin_config

    prev_limit = plugin_config.knowledge_reply_max_bytes
    plugin_config.knowledge_reply_max_bytes = 160
    try:
        matcher = RecordingMatcher()
        await finish_text(matcher, long_reply)  # type: ignore[arg-type]
        assert len(matcher.sent) >= 2
        assert len(matcher.finished) == 1
        assert all(len(m.encode("utf-8")) <= 160 for m in [*matcher.sent, *matcher.finished])
    finally:
        plugin_config.knowledge_reply_max_bytes = prev_limit


async def test_dingtalk_attachment_download_and_size_limit() -> None:
    from knowledge.commands.formatting import resolve_document_input
    from knowledge.config import plugin_config
    from knowledge.exceptions import InvalidOperationError

    class _FakeSeg:
        def __init__(self, data: dict) -> None:
            self.data = data

        def is_text(self) -> bool:
            return False

    class _AttachEvent(DummyEvent):
        attach_size: int = 12

        def get_message(self):
            return [
                _FakeSeg({"download_code": "dl_123", "name": "guide.md", "size": self.attach_size})
            ]

    class _DownloadBot(DummyBot):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[str, int]] = []

        async def download_file(self, code: str, *, max_bytes: int = 0) -> bytes:
            self.calls.append((code, max_bytes))
            return b"# Hello Docs"

    bot = _DownloadBot()
    prev_max = plugin_config.knowledge_max_file_bytes
    plugin_config.knowledge_max_file_bytes = 1024
    try:
        raw, resolved_title, uri = await resolve_document_input(
            None, _AttachEvent(attach_size=12), None, bot=bot
        )
        assert raw == b"# Hello Docs"
        assert resolved_title == "guide.md"
        assert uri is None
        assert bot.calls == [("dl_123", 1024)]

        bot.calls.clear()
        with pytest.raises(InvalidOperationError, match="exceeds max allowed"):
            await resolve_document_input(None, _AttachEvent(attach_size=4096), None, bot=bot)
        assert bot.calls == []
    finally:
        plugin_config.knowledge_max_file_bytes = prev_max
