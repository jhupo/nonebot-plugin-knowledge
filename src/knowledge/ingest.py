import hashlib
import io
import json
import re
import unicodedata
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import jieba
import tiktoken

from .exceptions import EmptyDocumentError, UnsupportedFormatError

_FTS_TOKENIZER = jieba.Tokenizer()
_TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass(frozen=True, slots=True)
class ParsedBlock:
    text: str
    section_path: str = ""
    page_no: int | None = None


@dataclass(frozen=True, slots=True)
class PreparedChunk:
    ordinal: int
    section_path: str
    page_no: int | None
    token_count: int
    content: str
    segmented_text: str


DocumentParser = Callable[[bytes, str], list[ParsedBlock]]

_PARSERS: dict[str, DocumentParser] = {}


def register_document_parser(ext: str, parser: DocumentParser) -> None:
    """Register a custom document parser for a file extension (e.g. 'html')."""
    normalized = ext.lower().lstrip(".")
    _PARSERS[normalized] = parser


def get_supported_extensions() -> set[str]:
    return set(_PARSERS)


def compute_sha256(data: bytes | str) -> str:
    raw = data.encode("utf-8") if isinstance(data, str) else data
    return hashlib.sha256(raw).hexdigest()


def count_tokens(text: str) -> int:
    if not text:
        return 0
    return len(_TIKTOKEN_ENC.encode(text, disallowed_special=()))


def segment_for_fts(text: str) -> str:
    """Unified multi-script FTS preprocessor shared by SQLite FTS5 and PostgreSQL tsvector."""
    normalized = unicodedata.normalize("NFKC", text).casefold()
    tokens = (tok.strip() for tok in _FTS_TOKENIZER.lcut_for_search(normalized))
    return " ".join(tok for tok in tokens if tok and any(ch.isalnum() for ch in tok))


def _decode_text_bytes(data: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "latin-1"):
        try:
            return data.decode(enc)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _parse_markdown(data: bytes, _title: str) -> list[ParsedBlock]:
    text = _decode_text_bytes(data).replace("\r\n", "\n")
    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if body:
            path = " > ".join(h for _, h in heading_stack)
            blocks.append(ParsedBlock(text=body, section_path=path))

    for line in text.split("\n"):
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, heading))
            buf.append(line)
        else:
            buf.append(line)
    flush()
    return blocks


def _parse_txt(data: bytes, _title: str) -> list[ParsedBlock]:
    text = _decode_text_bytes(data).replace("\r\n", "\n")
    paragraphs = [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
    return [ParsedBlock(text=p) for p in paragraphs]


def _parse_docx(data: bytes, _title: str) -> list[ParsedBlock]:
    from docx import Document as DocxDocument

    doc = DocxDocument(io.BytesIO(data))
    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []

    def flush() -> None:
        body = "\n".join(buf).strip()
        buf.clear()
        if body:
            path = " > ".join(h for _, h in heading_stack)
            blocks.append(ParsedBlock(text=body, section_path=path))

    for para in doc.paragraphs:
        text = para.text.strip()
        if not text:
            continue
        style_name = (para.style.name or "") if para.style else ""
        if style_name.lower().startswith("heading"):
            flush()
            digits = "".join(ch for ch in style_name if ch.isdigit())
            level = int(digits) if digits else 1
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, text))
            buf.append(text)
        else:
            buf.append(text)
    flush()

    for table in doc.tables:
        rows_text: list[str] = []
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            if any(cells):
                rows_text.append(" | ".join(cells))
        if rows_text:
            blocks.append(ParsedBlock(text="\n".join(rows_text), section_path="Table"))

    return blocks


def _parse_pdf(data: bytes, _title: str) -> list[ParsedBlock]:
    from pypdf import PdfReader

    reader = PdfReader(io.BytesIO(data))
    blocks: list[ParsedBlock] = []
    for idx, page in enumerate(reader.pages, start=1):
        extracted = (page.extract_text() or "").strip()
        if extracted:
            blocks.append(ParsedBlock(text=extracted, page_no=idx))
    return blocks


register_document_parser("md", _parse_markdown)
register_document_parser("markdown", _parse_markdown)
register_document_parser("txt", _parse_txt)
register_document_parser("docx", _parse_docx)
register_document_parser("pdf", _parse_pdf)


def parse_document_blocks(data: bytes, *, ext: str, title: str) -> list[ParsedBlock]:
    normalized = ext.lower().lstrip(".")
    parser = _PARSERS.get(normalized)
    if parser is None:
        raise UnsupportedFormatError(normalized)
    blocks = parser(data, title)
    if not blocks or not any(b.text.strip() for b in blocks):
        raise EmptyDocumentError(title)
    return blocks


def serialize_blocks(blocks: list[ParsedBlock]) -> str:
    return json.dumps(
        [
            {"text": b.text, "section_path": b.section_path, "page_no": b.page_no}
            for b in blocks
        ],
        ensure_ascii=False,
    )


def deserialize_blocks(raw_text: str) -> list[ParsedBlock]:
    try:
        items = json.loads(raw_text)
        if isinstance(items, list):
            return [
                ParsedBlock(
                    text=str(item["text"]),
                    section_path=str(item.get("section_path", "")),
                    page_no=item.get("page_no"),
                )
                for item in items
                if isinstance(item, dict) and item.get("text")
            ]
    except (ValueError, KeyError, TypeError):
        pass
    return [ParsedBlock(text=raw_text)] if raw_text.strip() else []


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    token_ids = _TIKTOKEN_ENC.encode(text, disallowed_special=())
    if len(token_ids) <= max_tokens:
        return [text]

    step = max(1, max_tokens - overlap_tokens)
    pieces: list[str] = []
    for start in range(0, len(token_ids), step):
        window = token_ids[start : start + max_tokens]
        decoded = _TIKTOKEN_ENC.decode(window).strip()
        if decoded:
            pieces.append(decoded)
        if start + max_tokens >= len(token_ids):
            break
    return pieces


def chunk_blocks(
    blocks: list[ParsedBlock],
    *,
    max_tokens: int,
    overlap_tokens: int,
) -> list[PreparedChunk]:
    """Group and split parsed document blocks into token-bounded chunks preserving metadata."""
    chunks: list[PreparedChunk] = []
    ordinal = 0

    cur_texts: list[str] = []
    cur_tokens = 0
    cur_section = ""
    cur_page: int | None = None

    def emit(content: str, section_path: str, page_no: int | None) -> None:
        nonlocal ordinal
        text = content.strip()
        if not text:
            return
        chunks.append(
            PreparedChunk(
                ordinal=ordinal,
                section_path=section_path,
                page_no=page_no,
                token_count=count_tokens(text),
                content=text,
                segmented_text=segment_for_fts(text),
            )
        )
        ordinal += 1

    def flush_current() -> None:
        nonlocal cur_texts, cur_tokens
        if not cur_texts:
            return
        combined = "\n\n".join(cur_texts)
        emit(combined, cur_section, cur_page)
        if overlap_tokens > 0:
            ids = _TIKTOKEN_ENC.encode(combined, disallowed_special=())
            tail = _TIKTOKEN_ENC.decode(ids[-overlap_tokens:]).strip()
            cur_texts = [tail] if tail else []
            cur_tokens = count_tokens(tail) if tail else 0
        else:
            cur_texts = []
            cur_tokens = 0

    for block in blocks:
        same_scope = (
            bool(cur_texts)
            and block.section_path == cur_section
            and block.page_no == cur_page
        )
        if cur_texts and not same_scope:
            emit("\n\n".join(cur_texts), cur_section, cur_page)
            cur_texts = []
            cur_tokens = 0

        cur_section = block.section_path
        cur_page = block.page_no

        block_tokens = count_tokens(block.text)
        if block_tokens > max_tokens:
            if cur_texts:
                emit("\n\n".join(cur_texts), cur_section, cur_page)
                cur_texts = []
                cur_tokens = 0
            for piece in _split_long_text(block.text, max_tokens, overlap_tokens):
                emit(piece, cur_section, cur_page)
            continue

        if cur_tokens + block_tokens > max_tokens and cur_texts:
            flush_current()
            if cur_tokens + block_tokens > max_tokens:
                cur_texts = []
                cur_tokens = 0

        cur_texts.append(block.text)
        cur_tokens += block_tokens

    if cur_texts:
        emit("\n\n".join(cur_texts), cur_section, cur_page)

    return chunks


def infer_extension(source_name: str, explicit_ext: str | None = None) -> str:
    if explicit_ext:
        return explicit_ext.lower().lstrip(".")
    suffix = Path(source_name).suffix.lower().lstrip(".")
    return suffix or "txt"
