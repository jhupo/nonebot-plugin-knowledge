from datetime import datetime, timezone
from typing import Any

from nonebot_plugin_orm import Model
from sqlalchemy import (
    JSON,
    DateTime,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.orm import Mapped, mapped_column


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class KnowledgeBase(Model):
    __tablename__ = "nonebot_plugin_knowledge_kb"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    slug: Mapped[str] = mapped_column(String(128), unique=True, index=True, nullable=False)
    name: Mapped[str] = mapped_column(String(256), nullable=False)
    description: Mapped[str] = mapped_column(Text, default="", nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", index=True, nullable=False)
    active_index_version_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    doc_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class Document(Model):
    __tablename__ = "nonebot_plugin_knowledge_doc"
    __table_args__ = (
        UniqueConstraint("kb_id", "source_uri", name="uq_kb_doc_source_uri"),
        Index("idx_kb_doc_status", "kb_id", "status"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_kb.id", ondelete="CASCADE"),
        nullable=False,
    )
    source_uri: Mapped[str] = mapped_column(String(512), nullable=False)
    title: Mapped[str] = mapped_column(String(512), nullable=False)
    metadata_json: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="active", nullable=False)
    doc_version: Mapped[int] = mapped_column(Integer, default=1, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )


class IndexVersion(Model):
    __tablename__ = "nonebot_plugin_knowledge_index"
    __table_args__ = (
        UniqueConstraint("kb_id", "version_no", name="uq_kb_index_version_no"),
        Index("idx_kb_index_status", "kb_id", "status"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_kb.id", ondelete="CASCADE"),
        nullable=False,
    )
    extension: Mapped[str] = mapped_column(String(128))
    encoding: Mapped[str] = mapped_column(String(64))
    version_no: Mapped[int] = mapped_column(Integer, nullable=False)
    base_doc_revision: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="building", nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class IndexMeta(Model):
    """Single row recording the embedding model that built every stored index."""

    __tablename__ = "nonebot_plugin_knowledge_index_meta"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    model_name: Mapped[str] = mapped_column(String(256), nullable=False)
    revision: Mapped[str] = mapped_column(String(64), nullable=False)
    dimension: Mapped[int] = mapped_column(Integer, nullable=False)


class Chunk(Model):
    __tablename__ = "nonebot_plugin_knowledge_chunk"
    __table_args__ = (
        UniqueConstraint("doc_id", "ordinal", name="uq_kb_text_chunk_doc_ord"),
        {"sqlite_autoincrement": True},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    doc_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_doc.id", ondelete="CASCADE"),
        nullable=False,
    )
    ordinal: Mapped[int] = mapped_column(Integer, nullable=False)
    section_path: Mapped[str] = mapped_column(String(512), default="", nullable=False)
    page_no: Mapped[int | None] = mapped_column(Integer, nullable=True)
    content: Mapped[str] = mapped_column(Text, nullable=False)


class IndexEntry(Model):
    __tablename__ = "nonebot_plugin_knowledge_index_entry"
    __table_args__ = (
        Index("idx_kb_chunk_scope", "kb_id", "index_version_id"),
        UniqueConstraint("index_version_id", "text_chunk_id", name="uq_kb_index_entry_chunk"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    kb_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_kb.id", ondelete="CASCADE"),
        nullable=False,
    )
    index_version_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_index.id", ondelete="CASCADE"),
        nullable=False,
    )
    text_chunk_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_chunk.id", ondelete="CASCADE"),
        nullable=False,
    )


class Job(Model):
    __tablename__ = "nonebot_plugin_knowledge_job"
    __table_args__ = (Index("idx_kb_job_scope", "kb_id", "status"),)

    id: Mapped[str] = mapped_column(String(64), primary_key=True)
    kb_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("nonebot_plugin_knowledge_kb.id", ondelete="CASCADE"),
        nullable=False,
    )
    job_type: Mapped[str] = mapped_column(String(32), nullable=False)
    status: Mapped[str] = mapped_column(String(32), default="queued", nullable=False)
    target_index_version_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    done_docs: Mapped[int] = mapped_column(Integer, default=0)
    total_docs: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utcnow, nullable=False)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, onupdate=utcnow, nullable=False
    )
