"""Store source chunks independently from versioned index entries."""

import json

import sqlalchemy as sa
from alembic import op

revision: str = "60c12e4c5d22"
down_revision: str = "9c4e2b1a8f01"
branch_labels = None
depends_on = None

_KB = "nonebot_plugin_knowledge_kb"
_DOCUMENT = "nonebot_plugin_knowledge_doc"
_ENTRY = "nonebot_plugin_knowledge_chunk"
_CHUNK = "nonebot_plugin_knowledge_text_chunk"
_VERSION = "nonebot_plugin_knowledge_index_version"
_JOB = "nonebot_plugin_knowledge_job"
_PG_VECTOR = "nonebot_plugin_knowledge_chunk_vec"


def _is_target_bind(name: str) -> bool:
    from nonebot_plugin_orm import plugin_config

    return name == ("knowledge" if "knowledge" in plugin_config.sqlalchemy_binds else "")


def _restore_unindexed_text(connection: sa.Connection) -> None:
    rows = connection.execute(
        sa.text(f"""
        SELECT d.id, d.raw_text FROM {_DOCUMENT} AS d
        WHERE d.status = 'active' AND NOT EXISTS (
            SELECT 1 FROM {_CHUNK} AS c WHERE c.doc_id = d.id
        )
        ORDER BY d.id
    """)
    )
    for doc_id, raw in rows:
        try:
            decoded = json.loads(raw)
        except json.JSONDecodeError:
            decoded = raw
        blocks = decoded if isinstance(decoded, list) else [{"text": raw}]
        chunks = []
        for block in blocks:
            if not isinstance(block, dict) or not isinstance(block.get("text"), str):
                raise ValueError(f"Malformed stored text for document {doc_id}")
            if block["text"].strip():
                chunks.append(
                    {
                        "doc_id": doc_id,
                        "ordinal": len(chunks),
                        "section": block.get("section_path") or "",
                        "page": block.get("page_no"),
                        "text": block["text"],
                    }
                )
        if not chunks:
            raise ValueError(f"No stored text for active document {doc_id}")
        connection.execute(
            sa.text(f"""
                INSERT INTO {_CHUNK} (doc_id, ordinal, section_path, page_no, content)
                VALUES (:doc_id, :ordinal, :section, :page, :text)
            """),
            chunks,
        )


def upgrade(name: str = "") -> None:
    if not _is_target_bind(name):
        return
    if op.get_context().as_sql:
        raise RuntimeError("Knowledge chunk migration requires a live database connection")

    connection = op.get_bind()
    sqlite = connection.dialect.name == "sqlite"
    if sqlite:
        # SQLite's legacy transaction mode starts a database transaction on DML.
        connection.exec_driver_sql(f"UPDATE {_ENTRY} SET id = id WHERE 0")
    op.create_table(
        _CHUNK,
        sa.Column("id", sa.Integer(), primary_key=True, autoincrement=True),
        sa.Column(
            "doc_id",
            sa.Integer(),
            sa.ForeignKey(f"{_DOCUMENT}.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("ordinal", sa.Integer(), nullable=False),
        sa.Column("section_path", sa.String(length=512), nullable=False),
        sa.Column("page_no", sa.Integer(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.UniqueConstraint("doc_id", "ordinal", name="uq_kb_text_chunk_doc_ord"),
        sqlite_autoincrement=True,
    )
    # The current index is authoritative for parser-selected chunk boundaries.
    connection.execute(
        sa.text(f"""
        INSERT INTO {_CHUNK} (id, doc_id, ordinal, section_path, page_no, content)
        SELECT e.id, e.doc_id, e.ordinal, e.section_path, e.page_no, e.content
        FROM {_ENTRY} AS e
        JOIN {_KB} AS kb ON kb.id = e.kb_id AND kb.active_index_version_id = e.index_version_id
        JOIN {_DOCUMENT} AS d ON d.id = e.doc_id AND d.status = 'active'
    """)
    )
    if not sqlite:
        connection.execute(
            sa.text(f"""
            SELECT setval(pg_get_serial_sequence('{_CHUNK}', 'id'),
                          COALESCE((SELECT MAX(id) FROM {_CHUNK}), 1),
                          EXISTS (SELECT 1 FROM {_CHUNK}))
        """)
        )

    # Keep vector keys from the active index and drop stale physical entries.
    if sqlite:
        tables = set(sa.inspect(connection).get_table_names())
        if any(name.startswith("nonebot_plugin_knowledge_vec_v") for name in tables):
            from knowledge.builtins.extensions.sqlite.hooks import load_sqlite_vec
            load_sqlite_vec(connection)
        for version_id in connection.scalars(sa.text(f"SELECT id FROM {_VERSION}")).all():
            table = f"nonebot_plugin_knowledge_vec_v{int(version_id)}"
            if table in tables:
                connection.execute(
                    sa.text(f"""
                    DELETE FROM {table} WHERE chunk_id NOT IN (SELECT id FROM {_CHUNK})
                """)
                )
        connection.execute(sa.text("DROP TABLE IF EXISTS nonebot_plugin_knowledge_fts"))
        connection.execute(sa.text("DROP TABLE IF EXISTS nonebot_plugin_knowledge_chunks_fts"))
    else:
        if sa.inspect(connection).has_table(_PG_VECTOR):
            connection.execute(
                sa.text(f"""
                DELETE FROM {_PG_VECTOR} WHERE chunk_id NOT IN (SELECT id FROM {_CHUNK})
            """)
            )
        connection.execute(sa.text("DROP TABLE IF EXISTS nonebot_plugin_knowledge_chunk_fts"))

    connection.execute(sa.text(f"DELETE FROM {_ENTRY} WHERE id NOT IN (SELECT id FROM {_CHUNK})"))
    _restore_unindexed_text(connection)
    op.add_column(_ENTRY, sa.Column("text_chunk_id", sa.Integer(), nullable=True))
    connection.execute(sa.text(f"UPDATE {_ENTRY} SET text_chunk_id = id"))
    with op.batch_alter_table(_ENTRY) as batch:
        batch.drop_index("idx_kb_chunk_doc_ord")
        batch.drop_constraint("fk_nonebot_plugin_knowledge_chunk_doc_id", type_="foreignkey")
        batch.alter_column("text_chunk_id", existing_type=sa.Integer(), nullable=False)
        batch.create_foreign_key(
            "fk_knowledge_index_entry_text_chunk",
            _CHUNK,
            ["text_chunk_id"],
            ["id"],
            ondelete="CASCADE",
        )
        batch.create_unique_constraint(
            "uq_kb_index_entry_chunk", ["index_version_id", "text_chunk_id"]
        )
        for column in (
            "doc_id",
            "ordinal",
            "section_path",
            "page_no",
            "token_count",
            "content",
            "segmented_text",
        ):
            batch.drop_column(column)

    op.drop_index("ix_nonebot_plugin_knowledge_doc_content_sha256", table_name=_DOCUMENT)
    for column in ("source_type", "ext", "content_sha256", "raw_text"):
        op.drop_column(_DOCUMENT, column)
    for column in ("chunk_max_tokens", "chunk_overlap_tokens", "chunk_delimiter", "sync_dir"):
        op.drop_column(_KB, column)
    connection.execute(
        sa.text(f"""
        UPDATE {_JOB} SET checkpoint_json = '{{}}'
        WHERE job_type = 'reindex' AND status IN ('queued', 'running', 'failed', 'cancelled')
    """)
    )
    connection.execute(sa.text(f"DELETE FROM {_JOB} WHERE job_type = 'sync'"))


def downgrade(name: str = "") -> None:
    if _is_target_bind(name):
        raise RuntimeError("Restore the pre-upgrade database backup to return to the legacy schema")
