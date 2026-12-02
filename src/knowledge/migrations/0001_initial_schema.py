"""initial schema for nonebot_plugin_knowledge

Revision ID: 9c4e2b1a8f01
Revises:
Create Date: 2026-12-02 11:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "9c4e2b1a8f01"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = ("knowledge",)
depends_on: str | Sequence[str] | None = None


def _is_target_bind(name: str) -> bool:
    from nonebot_plugin_orm import plugin_config as orm_config

    has_dedicated = "knowledge" in orm_config.sqlalchemy_binds
    return (name == "knowledge") if has_dedicated else (name == "")


def upgrade(name: str = "") -> None:
    if not _is_target_bind(name):
        return

    op.create_table(
        "nonebot_plugin_knowledge_kb",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("slug", sa.String(length=128), nullable=False),
        sa.Column("name", sa.String(length=256), nullable=False),
        sa.Column("description", sa.Text(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("embedder_profile", sa.String(length=128), nullable=False),
        sa.Column("active_index_version_id", sa.Integer(), nullable=True),
        sa.Column("chunk_max_tokens", sa.Integer(), nullable=True),
        sa.Column("chunk_overlap_tokens", sa.Integer(), nullable=True),
        sa.Column("chunk_delimiter", sa.String(length=128), nullable=True),
        sa.Column("sync_dir", sa.Text(), nullable=True),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("doc_revision", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_nonebot_plugin_knowledge_kb")),
    )
    op.create_index(
        op.f("ix_nonebot_plugin_knowledge_kb_slug"),
        "nonebot_plugin_knowledge_kb",
        ["slug"],
        unique=True,
    )
    op.create_index(
        op.f("ix_nonebot_plugin_knowledge_kb_status"),
        "nonebot_plugin_knowledge_kb",
        ["status"],
        unique=False,
    )

    op.create_table(
        "nonebot_plugin_knowledge_doc",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("kb_id", sa.Integer(), nullable=False),
        sa.Column("source_type", sa.String(length=32), nullable=False),
        sa.Column("source_uri", sa.String(length=512), nullable=False),
        sa.Column("title", sa.String(length=512), nullable=False),
        sa.Column("ext", sa.String(length=32), nullable=False),
        sa.Column("content_sha256", sa.String(length=64), nullable=False),
        sa.Column("raw_text", sa.Text(), nullable=False),
        sa.Column("metadata_json", sa.JSON(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("doc_version", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["kb_id"],
            ["nonebot_plugin_knowledge_kb.id"],
            name=op.f("fk_nonebot_plugin_knowledge_doc_kb_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_nonebot_plugin_knowledge_doc")),
        sa.UniqueConstraint("kb_id", "source_uri", name="uq_kb_doc_source_uri"),
    )
    op.create_index("idx_kb_doc_status", "nonebot_plugin_knowledge_doc", ["kb_id", "status"])
    op.create_index(
        op.f("ix_nonebot_plugin_knowledge_doc_content_sha256"),
        "nonebot_plugin_knowledge_doc",
        ["content_sha256"],
        unique=False,
    )

    op.create_table(
        "nonebot_plugin_knowledge_index_version",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("kb_id", sa.Integer(), nullable=False),
        sa.Column("version_no", sa.Integer(), nullable=False),
        sa.Column("embedder_profile", sa.String(length=128), nullable=False),
        sa.Column("provider", sa.String(length=64), nullable=False),
        sa.Column("model_name", sa.String(length=256), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
        sa.Column("config_snapshot_json", sa.JSON(), nullable=False),
        sa.Column("base_doc_revision", sa.Integer(), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("activated_at", sa.DateTime(timezone=True), nullable=True),
        sa.ForeignKeyConstraint(
            ["kb_id"],
            ["nonebot_plugin_knowledge_kb.id"],
            name=op.f("fk_nonebot_plugin_knowledge_index_version_kb_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_nonebot_plugin_knowledge_index_version")),
        sa.UniqueConstraint("kb_id", "version_no", name="uq_kb_index_version_no"),
    )
    op.create_index(
        "idx_kb_index_status",
        "nonebot_plugin_knowledge_index_version",
        ["kb_id", "status"],
    )

    op.create_table(
        "nonebot_plugin_knowledge_chunk",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("kb_id", sa.Integer(), nullable=False),
        sa.Column("index_version_id", sa.Integer(), nullable=False),
        sa.Column("doc_id", sa.Integer(), nullable=False),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section_path", sa.String(length=512), nullable=False),
        sa.Column("page_no", sa.Integer(), nullable=True),
        sa.Column("token_count", sa.Integer(), nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("segmented_text", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(
            ["kb_id"],
            ["nonebot_plugin_knowledge_kb.id"],
            name=op.f("fk_nonebot_plugin_knowledge_chunk_kb_id"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["index_version_id"],
            ["nonebot_plugin_knowledge_index_version.id"],
            name=op.f("fk_nonebot_plugin_knowledge_chunk_index_version_id"),
            ondelete="CASCADE",
        ),
        sa.ForeignKeyConstraint(
            ["doc_id"],
            ["nonebot_plugin_knowledge_doc.id"],
            name=op.f("fk_nonebot_plugin_knowledge_chunk_doc_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_nonebot_plugin_knowledge_chunk")),
    )
    op.create_index(
        "idx_kb_chunk_scope",
        "nonebot_plugin_knowledge_chunk",
        ["kb_id", "index_version_id"],
    )
    op.create_index(
        "idx_kb_chunk_doc_ord",
        "nonebot_plugin_knowledge_chunk",
        ["doc_id", "index_version_id", "ordinal"],
    )

    op.create_table(
        "nonebot_plugin_knowledge_job",
        sa.Column("id", sa.String(length=64), nullable=False),
        sa.Column("kb_id", sa.Integer(), nullable=False),
        sa.Column("job_type", sa.String(length=32), nullable=False),
        sa.Column("status", sa.String(length=32), nullable=False),
        sa.Column("target_index_version_id", sa.Integer(), nullable=True),
        sa.Column("payload_json", sa.JSON(), nullable=False),
        sa.Column("checkpoint_json", sa.JSON(), nullable=False),
        sa.Column("error_message", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(
            ["kb_id"],
            ["nonebot_plugin_knowledge_kb.id"],
            name=op.f("fk_nonebot_plugin_knowledge_job_kb_id"),
            ondelete="CASCADE",
        ),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_nonebot_plugin_knowledge_job")),
    )
    op.create_index("idx_kb_job_scope", "nonebot_plugin_knowledge_job", ["kb_id", "status"])

    op.create_table(
        "nonebot_plugin_knowledge_role_grant",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("user_id", sa.String(length=128), nullable=False),
        sa.Column("role", sa.String(length=32), nullable=False),
        sa.Column("granted_by", sa.String(length=128), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id", name=op.f("pk_nonebot_plugin_knowledge_role_grant")),
    )
    op.create_index(
        op.f("ix_nonebot_plugin_knowledge_role_grant_user_id"),
        "nonebot_plugin_knowledge_role_grant",
        ["user_id"],
        unique=True,
    )


def downgrade(name: str = "") -> None:
    if not _is_target_bind(name):
        return
    op.drop_table("nonebot_plugin_knowledge_role_grant")
    op.drop_table("nonebot_plugin_knowledge_job")
    op.drop_table("nonebot_plugin_knowledge_chunk")
    op.drop_table("nonebot_plugin_knowledge_index_version")
    op.drop_table("nonebot_plugin_knowledge_doc")
    op.drop_table("nonebot_plugin_knowledge_kb")
