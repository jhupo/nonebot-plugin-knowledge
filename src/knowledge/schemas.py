from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class IndexVersionInfo(BaseModel):
    id: int
    kb_id: int
    version_no: int
    embedder_profile: str
    provider: str
    model_name: str
    dimension: int
    base_doc_revision: int
    status: str
    created_at: datetime
    activated_at: datetime | None = None


class KBInfo(BaseModel):
    id: int
    slug: str
    name: str
    description: str
    status: str
    embedder_profile: str
    active_index_version_id: int | None = None
    active_dimension: int | None = None
    chunk_max_tokens: int | None = None
    chunk_overlap_tokens: int | None = None
    chunk_delimiter: str | None = None
    sync_dir: str | None = None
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
    source_type: str
    source_uri: str
    title: str
    ext: str
    content_sha256: str
    status: str
    doc_version: int
    chunk_count: int = 0
    metadata: dict[str, Any] = Field(default_factory=dict)
    raw_text: str | None = None
    updated_at: datetime


class ChunkInfo(BaseModel):
    chunk_id: int
    kb_id: int
    kb_slug: str
    doc_id: int
    doc_title: str
    ordinal: int
    section_path: str
    page_no: int | None = None
    token_count: int
    content: str


class ChunkHit(ChunkInfo):
    kb_name: str
    score: float
    vector_rank: int | None = None
    keyword_rank: int | None = None


class SearchResult(BaseModel):
    query: str
    mode: Literal["hybrid", "vector", "keyword"]
    hits: list[ChunkHit] = Field(default_factory=list)
    searched_kbs: list[str] = Field(default_factory=list)
    degraded_kbs: dict[str, str] = Field(default_factory=dict)


class JobInfo(BaseModel):
    id: str
    kb_id: int
    kb_slug: str
    job_type: str
    status: str
    target_index_version_id: int | None = None
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    error_message: str | None = None
    created_at: datetime
    updated_at: datetime


class EmbedderCheckResult(BaseModel):
    profile: str
    provider: str
    model: str
    available: bool
    dimension: int | None = None
    error: str | None = None


class HealthCheckResult(BaseModel):
    dialect: str
    storage_ok: bool
    storage_detail: str
    embedders: list[EmbedderCheckResult] = Field(default_factory=list)
    kb_status: KBInfo | None = None


class EditorGrantInfo(BaseModel):
    user_id: str
    role: str
    granted_by: str
    created_at: datetime
