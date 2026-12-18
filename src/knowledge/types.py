from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .i18n import Lang


class IndexVersionInfo(BaseModel):
    id: int
    kb_id: int
    extension: str
    encoding: str
    version_no: int
    base_doc_revision: int
    status: str
    created_at: datetime
    activated_at: datetime | None = None


class KnowledgeBaseInfo(BaseModel):
    id: int
    slug: str
    name: str
    description: str
    status: str
    active_index_version_id: int | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    doc_revision: int = 0
    doc_count: int = 0
    chunk_count: int = 0
    created_at: datetime
    updated_at: datetime


class DocumentInfo(BaseModel):
    id: int
    kb_id: int
    kb_slug: str
    source_uri: str
    title: str
    status: str
    doc_version: int
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime


class ChunkInput(BaseModel):
    """One caller-prepared text chunk with optional section and page references."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    content: str = Field(min_length=1)
    section_path: str = Field(default="", max_length=512)
    page_no: int | None = Field(default=None, ge=1)

    @field_validator("content")
    @classmethod
    def _nonblank_content(cls, value: str) -> str:
        if not value.strip() or "\x00" in value:
            raise ValueError(Lang.nbp_knowledge.validation.chunk_content())
        value.encode("utf-8")
        return value


class ChunkInfo(BaseModel):
    chunk_id: int
    kb_id: int
    kb_slug: str
    doc_id: int
    doc_title: str
    ordinal: int
    section_path: str
    page_no: int | None = None
    content: str


class ChunkHit(ChunkInfo):
    kb_name: str
    score: float


class SearchResult(BaseModel):
    query: str
    hits: list[ChunkHit] = Field(default_factory=list)
    searched_kbs: list[str] = Field(default_factory=list)
    skipped_kbs: list[str] = Field(default_factory=list)


class JobInfo(BaseModel):
    id: str
    kb_id: int
    kb_slug: str
    job_type: str
    status: str
    target_index_version_id: int | None = None
    done_docs: int
    total_docs: int
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class ModelCheckResult(BaseModel):
    model: str
    available: bool
    dimension: int | None = None
    error: str | None = None


class HealthCheckResult(BaseModel):
    """Encoding is the deployment default for new indexes, not the active version."""

    dialect: str
    storage_ok: bool
    storage_detail: str
    extension: str | None
    encoding: str | None
    model: ModelCheckResult | None
    kb_status: KnowledgeBaseInfo | None = None
