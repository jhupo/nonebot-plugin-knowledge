import hashlib
import csv
import io
import json
import re
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import jieba
import tiktoken

from .exceptions import EmptyDocumentError, UnsupportedFormatError

_FTS_TOKENIZER = jieba.Tokenizer()
_TIKTOKEN_ENC = tiktoken.get_encoding("cl100k_base")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_HR_RE = re.compile(r"^\s*([-*_])\1{2,}\s*$")
_FENCE_RE = re.compile(r"^\s*```")
_EMPH_TITLE_RE = re.compile(r"^\*+\s*(.+?)\s*\*+$")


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


def _infer_block_title(lines: list[str]) -> str:
    for line in lines:
        stripped = line.strip()
        if not stripped or _FENCE_RE.match(stripped) or _HR_RE.match(stripped):
            continue
        emph = _EMPH_TITLE_RE.match(stripped)
        if emph:
            return emph.group(1).strip()[:120]
        if len(stripped) <= 80:
            return stripped
        break
    return ""


def _parse_markdown(data: bytes, _title: str) -> list[ParsedBlock]:
    text = _decode_text_bytes(data).replace("\r\n", "\n")
    blocks: list[ParsedBlock] = []
    heading_stack: list[tuple[int, str]] = []
    buf: list[str] = []
    in_fence = False

    def flush() -> None:
        if not buf:
            return
        cleaned_lines = [ln for ln in buf if not _FENCE_RE.match(ln)]
        body = "\n".join(cleaned_lines).strip()
        fallback_title = _infer_block_title(cleaned_lines)
        buf.clear()
        if body:
            path = " > ".join(h for _, h in heading_stack) or fallback_title
            blocks.append(ParsedBlock(text=body, section_path=path))

    for line in text.split("\n"):
        stripped = line.strip()
        if _FENCE_RE.match(stripped):
            in_fence = not in_fence
            buf.append(line)
            continue

        if not in_fence and _HR_RE.match(stripped):
            flush()
            continue

        if not in_fence:
            match = _HEADING_RE.match(stripped)
            if match:
                flush()
                level = len(match.group(1))
                heading = match.group(2).strip()
                while heading_stack and heading_stack[-1][0] >= level:
                    heading_stack.pop()
                heading_stack.append((level, heading))
                buf.append(line)
                continue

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


def _clean_cell(value: object) -> str:
    if value is None:
        return ""
    return str(value).replace("\r\n", " ").replace("\n", " ").replace("|", "\\|").strip()


def _format_table_blocks(
    rows: list[list[str]],
    *,
    section_path: str,
    rows_per_block: int = 50,
) -> list[ParsedBlock]:
    non_empty = [r for r in rows if any(cell for cell in r)]
    if not non_empty:
        return []
    width = max(len(r) for r in non_empty)
    padded = [r + [""] * (width - len(r)) for r in non_empty]
    header = padded[0]
    body = padded[1:]
    sep = ["---"] * width
    header_md = "| " + " | ".join(header) + " |\n| " + " | ".join(sep) + " |"
    if not body:
        return [ParsedBlock(text=header_md, section_path=section_path)]
    blocks: list[ParsedBlock] = []
    for start in range(0, len(body), rows_per_block):
        batch = body[start : start + rows_per_block]
        lines = [header_md, *("| " + " | ".join(r) + " |" for r in batch)]
        blocks.append(ParsedBlock(text="\n".join(lines), section_path=section_path))
    return blocks


_MAX_XLSX_ROWS = 20_000
_MAX_XLSX_COLS = 200
_MAX_XLSX_MERGED_CELLS = 50_000


def _parse_delimited(data: bytes, title: str, *, delimiter: str = ",") -> list[ParsedBlock]:
    text = _decode_text_bytes(data).replace("\r\n", "\n")
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    rows = [[_clean_cell(cell) for cell in row[:_MAX_XLSX_COLS]] for _, row in zip(range(_MAX_XLSX_ROWS), reader)]
    return _format_table_blocks(rows, section_path=title)


def _parse_csv(data: bytes, title: str) -> list[ParsedBlock]:
    return _parse_delimited(data, title, delimiter=",")


def _parse_tsv(data: bytes, title: str) -> list[ParsedBlock]:
    return _parse_delimited(data, title, delimiter="\t")


def _parse_xlsx(data: bytes, _title: str) -> list[ParsedBlock]:
    from openpyxl import load_workbook

    wb = load_workbook(io.BytesIO(data), data_only=True)
    blocks: list[ParsedBlock] = []
    try:
        for sheet in wb.worksheets:
            max_r = min(sheet.max_row or 0, _MAX_XLSX_ROWS)
            max_c = min(sheet.max_column or 0, _MAX_XLSX_COLS)
            if max_r <= 0 or max_c <= 0:
                continue
            merged_values: dict[tuple[int, int], object] = {}
            expanded = 0
            for rng in sheet.merged_cells.ranges:
                r1, c1 = rng.min_row, rng.min_col
                r2, c2 = min(rng.max_row, max_r), min(rng.max_col, max_c)
                if r1 > max_r or c1 > max_c:
                    continue
                span = (r2 - r1 + 1) * (c2 - c1 + 1)
                if expanded + span > _MAX_XLSX_MERGED_CELLS:
                    break
                top_val = sheet.cell(r1, c1).value
                for r in range(r1, r2 + 1):
                    for c in range(c1, c2 + 1):
                        merged_values[(r, c)] = top_val
                expanded += span
            rows: list[list[str]] = []
            for r_idx, row in enumerate(
                sheet.iter_rows(max_row=max_r, max_col=max_c, values_only=True),
                start=1,
            ):
                cleaned_row = [
                    _clean_cell(
                        merged_values[(r_idx, c_idx)]
                        if (r_idx, c_idx) in merged_values
                        else val
                    )
                    for c_idx, val in enumerate(row, start=1)
                ]
                rows.append(cleaned_row)
            blocks.extend(_format_table_blocks(rows, section_path=sheet.title))
    finally:
        wb.close()
    return blocks


register_document_parser("md", _parse_markdown)
register_document_parser("markdown", _parse_markdown)
register_document_parser("txt", _parse_txt)
register_document_parser("docx", _parse_docx)
register_document_parser("pdf", _parse_pdf)
register_document_parser("csv", _parse_csv)
register_document_parser("tsv", _parse_tsv)
register_document_parser("xlsx", _parse_xlsx)
register_document_parser("xlsm", _parse_xlsx)


def _decode_delimiter(raw: str) -> str:
    return raw.replace("\\r\\n", "\n").replace("\\n", "\n").replace("\\t", "\t")


def _split_blocks_by_delimiter(blocks: list[ParsedBlock], delimiter: str) -> list[ParsedBlock]:
    sep = _decode_delimiter(delimiter)
    if not sep:
        return blocks

    out: list[ParsedBlock] = []
    for block in blocks:
        for part in block.text.split(sep):
            cleaned_lines = [ln for ln in part.split("\n") if not _FENCE_RE.match(ln)]
            body = "\n".join(cleaned_lines).strip()
            if not body:
                continue
            section = block.section_path or _infer_block_title(cleaned_lines)
            out.append(ParsedBlock(text=body, section_path=section, page_no=block.page_no))
    return out


def parse_document_blocks(
    data: bytes,
    *,
    ext: str,
    title: str,
    delimiter: str | None = None,
) -> list[ParsedBlock]:
    normalized = ext.lower().lstrip(".")
    if delimiter and normalized in ("md", "markdown", "txt"):
        text = _decode_text_bytes(data).replace("\r\n", "\n")
        blocks = _split_blocks_by_delimiter([ParsedBlock(text=text)], delimiter)
    else:
        parser = _PARSERS.get(normalized)
        if parser is None:
            raise UnsupportedFormatError(normalized)
        blocks = parser(data, title)
        if delimiter:
            blocks = _split_blocks_by_delimiter(blocks, delimiter)

    if not blocks or not any(b.text.strip() for b in blocks):
        raise EmptyDocumentError(title)
    return blocks


def prepare_prebuilt_chunks(items: Sequence[str | ParsedBlock]) -> list[PreparedChunk]:
    """Convert caller-supplied pre-chunked blocks directly into PreparedChunks without splitting."""
    chunks: list[PreparedChunk] = []
    for item in items:
        if isinstance(item, ParsedBlock):
            text = item.text.strip()
            section_path = item.section_path
            page_no = item.page_no
        else:
            text = str(item).strip()
            section_path = ""
            page_no = None
        if not text:
            continue
        chunks.append(
            PreparedChunk(
                ordinal=len(chunks),
                section_path=section_path,
                page_no=page_no,
                token_count=count_tokens(text),
                content=text,
                segmented_text=segment_for_fts(text),
            )
        )
    return chunks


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


def _tail_by_tokens(text: str, overlap_tokens: int) -> str:
    """Return a clean UTF-8 suffix of text bounded by overlap_tokens without splitting chars."""
    if overlap_tokens <= 0 or not text:
        return ""
    if count_tokens(text) <= overlap_tokens:
        return text.strip()

    lines = [ln for ln in text.split("\n") if ln.strip()]
    kept: list[str] = []
    used = 0
    for line in reversed(lines):
        toks = count_tokens(line)
        if kept and used + toks > overlap_tokens:
            break
        if toks > overlap_tokens:
            if not kept:
                # Take trailing characters cleanly without slicing BPE bytes.
                lo, hi = 0, len(line)
                while lo < hi:
                    mid = (lo + hi) // 2
                    if count_tokens(line[mid:]) <= overlap_tokens:
                        hi = mid
                    else:
                        lo = mid + 1
                return line[lo:].strip()
            break
        kept.append(line)
        used += toks
    return "\n".join(reversed(kept)).strip()


def _split_long_text(text: str, max_tokens: int, overlap_tokens: int) -> list[str]:
    """Split text along line/character boundaries so multi-byte UTF-8 chars are never corrupted."""
    if count_tokens(text) <= max_tokens:
        return [text]

    units: list[str] = []
    for line in text.split("\n"):
        if count_tokens(line) <= max_tokens:
            units.append(line)
            continue
        # Split an overly long single line on character boundaries via binary search.
        start = 0
        while start < len(line):
            lo, hi = start + 1, len(line)
            best = start + 1
            while lo <= hi:
                mid = (lo + hi) // 2
                if count_tokens(line[start:mid]) <= max_tokens:
                    best = mid
                    lo = mid + 1
                else:
                    hi = mid - 1
            seg = line[start:best].strip()
            if seg:
                units.append(seg)
            start = best

    pieces: list[str] = []
    cur: list[str] = []
    cur_tokens = 0
    for unit in units:
        u_tokens = count_tokens(unit)
        if cur and cur_tokens + u_tokens > max_tokens:
            combined = "\n".join(cur).strip()
            if combined:
                pieces.append(combined)
            tail = _tail_by_tokens(combined, overlap_tokens)
            cur = [tail] if tail and count_tokens(tail) + u_tokens <= max_tokens else []
            cur_tokens = count_tokens(cur[0]) if cur else 0
        cur.append(unit)
        cur_tokens += u_tokens

    if cur:
        combined = "\n".join(cur).strip()
        if combined:
            pieces.append(combined)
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
            tail = _tail_by_tokens(combined, overlap_tokens)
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


def resolve_chunk_bounds(
    *max_candidates: Any,
    overlap_candidates: Sequence[Any],
    default_max: int,
    default_overlap: int,
) -> tuple[int, int]:
    """Resolve effective (max_tokens, overlap_tokens) with type safety and bounds clamping."""
    max_tokens = default_max
    for val in max_candidates:
        if val is not None:
            max_tokens = int(val)
            break

    overlap = default_overlap
    for val in overlap_candidates:
        if val is not None:
            overlap = int(val)
            break

    overlap = max(0, min(overlap, max(0, max_tokens - 1)))
    return max_tokens, overlap


def infer_extension(source_name: str, explicit_ext: str | None = None) -> str:
    if explicit_ext:
        return explicit_ext.lower().lstrip(".")
    suffix = Path(source_name).suffix.lower().lstrip(".")
    return suffix or "txt"
