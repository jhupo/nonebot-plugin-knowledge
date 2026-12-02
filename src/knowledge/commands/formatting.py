import re
from collections.abc import Awaitable, Callable
from pathlib import Path

from nonebot import logger
from nonebot.adapters import Bot, Event
from nonebot.exception import MatcherException
from nonebot.matcher import Matcher

from ..config import plugin_config
from ..exceptions import InvalidOperationError, KnowledgeError
from ..i18n import t
from ..schemas import EmbedderCheckResult
from ..services import knowledge_service

_SNIPPET_FENCE_RE = re.compile(r"^\s*(```+|---+|\*\*\*+)\s*$")


def localize_status(status: str) -> str:
    try:
        return t(f"cmd.status_label.{status}")
    except KeyError:
        return status


def localize_mode(mode: str) -> str:
    return localize_status(f"mode_{mode}")


def localize_job_type(job_type: str) -> str:
    return localize_status(f"job_{job_type}")


def format_search_snippet(content: str, *, max_chars: int | None = None) -> str:
    """Clean markdown fence noise while preserving full readable paragraph structure."""
    cleaned_lines: list[str] = []
    prev_blank = False
    for raw_line in content.replace("\r\n", "\n").split("\n"):
        if _SNIPPET_FENCE_RE.match(raw_line):
            continue
        line = raw_line.strip()
        if not line:
            if cleaned_lines and not prev_blank:
                cleaned_lines.append("")
                prev_blank = True
            continue
        cleaned_lines.append(line)
        prev_blank = False

    while cleaned_lines and not cleaned_lines[-1]:
        cleaned_lines.pop()

    text = "\n".join(cleaned_lines)
    if max_chars is not None and max_chars > 3 and len(text) > max_chars:
        text = text[: max_chars - 3].rstrip() + "..."
    return text


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def _split_oversized_line(line: str, max_bytes: int) -> list[str]:
    pieces: list[str] = []
    buf: list[str] = []
    used = 0
    for ch in line:
        ch_bytes = len(ch.encode("utf-8"))
        if buf and used + ch_bytes > max_bytes:
            pieces.append("".join(buf))
            buf = [ch]
            used = ch_bytes
        else:
            buf.append(ch)
            used += ch_bytes
    if buf:
        pieces.append("".join(buf))
    return pieces


def split_message_by_utf8_bytes(text: str, max_bytes: int = 3500) -> list[str]:
    """Split long replies into UTF-8 byte-bounded segments preferring paragraph/line breaks."""
    if not text:
        return [""]
    if max_bytes <= 0 or _utf8_len(text) <= max_bytes:
        return [text]

    units: list[tuple[str, str]] = []
    for para in text.split("\n\n"):
        if _utf8_len(para) <= max_bytes:
            units.append(("\n\n", para))
            continue
        for idx, line in enumerate(para.split("\n")):
            sep = "\n\n" if idx == 0 else "\n"
            if _utf8_len(line) <= max_bytes:
                units.append((sep, line))
            else:
                for seg_idx, seg in enumerate(_split_oversized_line(line, max_bytes)):
                    units.append((sep if seg_idx == 0 else "", seg))

    parts: list[str] = []
    cur = ""
    for sep, piece in units:
        if not cur:
            cur = piece
            continue
        candidate = f"{cur}{sep}{piece}"
        if _utf8_len(candidate) <= max_bytes:
            cur = candidate
        else:
            parts.append(cur)
            cur = piece
    if cur:
        parts.append(cur)
    return parts or [text]


async def finish_text(matcher: Matcher, text: str) -> None:
    """Send long replies in UTF-8 byte-bounded chunks, finishing on the last chunk."""
    parts = split_message_by_utf8_bytes(text, max_bytes=plugin_config.knowledge_reply_max_bytes)
    for part in parts[:-1]:
        await matcher.send(part)
    await matcher.finish(parts[-1] if parts else "")


async def run_command(
    matcher: Matcher,
    subcmd: str,
    action: Callable[[], Awaitable[str]],
) -> None:
    """Execute a subcommand coroutine and map KnowledgeError to localized replies."""
    try:
        output = await action()
    except MatcherException:
        raise
    except KnowledgeError as exc:
        logger.warning(f"[knowledge] /kb {subcmd} error code='{exc.code}': {exc}")
        if exc.code == "missing_source":
            await finish_text(matcher, t("reply.missing_source"))
        await finish_text(matcher, t(f"error.{exc.code}", **exc.params))
    await finish_text(matcher, output)


def _extract_attachment_source(event: Event) -> str | None:
    """Adapter-agnostic scan for a readable file path or URL in message segments."""
    try:
        msg = event.get_message()
    except Exception:
        return None
    for seg in msg:
        if seg.is_text():
            continue
        data = seg.data or {}
        for key in ("path", "url", "file"):
            val = data.get(key)
            if isinstance(val, str) and val.strip():
                candidate = val.strip()
                if candidate.startswith(("http://", "https://")) or Path(candidate).is_file():
                    return candidate
    return None


def _extract_download_code_attachment(
    event: Event,
) -> tuple[str, str | None, int | None] | None:
    """Scan message segments for an adapter attachment exposing download_code."""
    try:
        msg = event.get_message()
    except Exception:
        return None
    for seg in msg:
        if seg.is_text():
            continue
        data = seg.data or {}
        code = data.get("download_code")
        if isinstance(code, str) and code.strip():
            name = data.get("name")
            size = data.get("size")
            return (
                code.strip(),
                name if isinstance(name, str) and name.strip() else None,
                int(size) if isinstance(size, int) else None,
            )
    return None


async def resolve_document_input(
    source: str | None,
    event: Event,
    title: str | None,
    *,
    bot: Bot | None = None,
) -> tuple[bytes | Path, str | None, str | None]:
    max_bytes = plugin_config.knowledge_max_file_bytes
    effective = source or _extract_attachment_source(event)
    if effective:
        if effective.startswith(("http://", "https://")):
            raw, remote_name = await knowledge_service.fetch_url_bytes(effective)
            if max_bytes > 0 and len(raw) > max_bytes:
                raise InvalidOperationError(
                    f"File size ({len(raw)} bytes) exceeds max allowed ({max_bytes} bytes)."
                )
            return raw, title or remote_name, effective

        path = Path(effective)
        if max_bytes > 0 and path.is_file() and path.stat().st_size > max_bytes:
            raise InvalidOperationError(
                f"File size ({path.stat().st_size} bytes) exceeds max allowed ({max_bytes} bytes)."
            )
        return path, title, None

    dl = _extract_download_code_attachment(event)
    if dl is not None and bot is not None and hasattr(bot, "download_file"):
        code, remote_name, size = dl
        if max_bytes > 0 and size is not None and size > max_bytes:
            raise InvalidOperationError(
                f"Attachment size ({size} bytes) exceeds max allowed ({max_bytes} bytes)."
            )
        try:
            raw = await bot.download_file(code, max_bytes=max_bytes)  # type: ignore[attr-defined]
        except ValueError as exc:
            raise InvalidOperationError(str(exc)) from exc
        return raw, title or remote_name, None

    raise KnowledgeError("Missing source", code="missing_source")


def format_embedder_checks(checks: list[EmbedderCheckResult]) -> list[str]:
    lines: list[str] = []
    for item in checks:
        if item.available:
            lines.append(
                t(
                    "reply.models_item_ok",
                    profile=item.profile,
                    provider=item.provider,
                    model=item.model,
                    dim=item.dimension,
                )
            )
        else:
            lines.append(
                t(
                    "reply.models_item_err",
                    profile=item.profile,
                    provider=item.provider,
                    model=item.model,
                    error=item.error,
                )
            )
    return lines
