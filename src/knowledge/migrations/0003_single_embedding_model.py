"""Pin every stored index to the single supported BGE model."""

import sqlalchemy as sa
from alembic import op

revision: str = "7f3a91c04d18"
down_revision: str = "60c12e4c5d22"
branch_labels = None
depends_on = None

_KB = "nonebot_plugin_knowledge_kb"
_ENTRY = "nonebot_plugin_knowledge_chunk"
_VERSION = "nonebot_plugin_knowledge_index_version"
_JOB = "nonebot_plugin_knowledge_job"
_PG_VECTOR = "nonebot_plugin_knowledge_chunk_vec"
_META = "nonebot_plugin_knowledge_index_meta"

_MODEL = "BAAI/bge-small-zh-v1.5"
_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
_DIMENSION = 512


def _is_target_bind(name: str) -> bool:
    from nonebot_plugin_orm import plugin_config

    return name == ("knowledge" if "knowledge" in plugin_config.sqlalchemy_binds else "")


def upgrade(name: str = "") -> None:
    if not _is_target_bind(name):
        return
    if op.get_context().as_sql:
        raise RuntimeError("Knowledge model migration requires a live database connection")

    connection = op.get_bind()
    sqlite = connection.dialect.name == "sqlite"
    if sqlite:
        # SQLite's legacy transaction mode starts a database transaction on DML.
        connection.exec_driver_sql(f"UPDATE {_ENTRY} SET id = id WHERE 0")

    # Every stored vector was produced by another model, so all indexes must be rebuilt.
    version_ids = connection.scalars(sa.text(f"SELECT id FROM {_VERSION}")).all()
    if sqlite:
        tables = set(sa.inspect(connection).get_table_names())
        if any(f"nonebot_plugin_knowledge_vec_v{int(v)}" in tables for v in version_ids):
            from knowledge.builtins.extensions.sqlite.hooks import load_sqlite_vec
            load_sqlite_vec(connection)
        for version_id in version_ids:
            table = f"nonebot_plugin_knowledge_vec_v{int(version_id)}"
            if table in tables:
                connection.exec_driver_sql(f"DROP TABLE IF EXISTS {table}")
    elif sa.inspect(connection).has_table(_PG_VECTOR):
        connection.execute(sa.text(f"DELETE FROM {_PG_VECTOR}"))

    connection.execute(sa.text(f"DELETE FROM {_ENTRY}"))
    connection.execute(sa.text(f"DELETE FROM {_JOB}"))
    connection.execute(sa.text(f"UPDATE {_KB} SET active_index_version_id = NULL"))
    connection.execute(sa.text(f"DELETE FROM {_VERSION}"))

    # A batch recreate would cascade through foreign keys and delete stored documents.
    for column in (
        "embedder_profile",
        "provider",
        "model_name",
        "dimension",
        "config_snapshot_json",
    ):
        op.drop_column(_VERSION, column)
    op.drop_column(_KB, "embedder_profile")

    op.rename_table(_ENTRY, "nonebot_plugin_knowledge_index_entry")
    op.rename_table("nonebot_plugin_knowledge_text_chunk", "nonebot_plugin_knowledge_chunk")
    op.rename_table(_VERSION, "nonebot_plugin_knowledge_index")

    if not sqlite and connection.scalar(
        sa.text("SELECT 1 FROM pg_extension WHERE extname='vector'")
    ):
        connection.exec_driver_sql(
            f"""
            CREATE TABLE IF NOT EXISTS {_PG_VECTOR} (
                chunk_id INTEGER PRIMARY KEY
                    REFERENCES nonebot_plugin_knowledge_index_entry(id) ON DELETE CASCADE,
                kb_id INTEGER NOT NULL,
                index_version_id INTEGER NOT NULL,
                embedding vector({_DIMENSION}) NOT NULL
            )
            """
        )
        connection.exec_driver_sql(
            f"CREATE INDEX IF NOT EXISTS idx_kb_chunk_vec_scope "
            f"ON {_PG_VECTOR} (kb_id, index_version_id)"
        )

    op.create_table(
        _META,
        sa.Column("id", sa.Integer(), primary_key=True),
        sa.Column("model_name", sa.String(length=256), nullable=False),
        sa.Column("revision", sa.String(length=64), nullable=False),
        sa.Column("dimension", sa.Integer(), nullable=False),
    )
    connection.execute(
        sa.text(
            f"INSERT INTO {_META} (id, model_name, revision, dimension) "
            "VALUES (1, :model, :revision, :dimension)"
        ),
        {"model": _MODEL, "revision": _REVISION, "dimension": _DIMENSION},
    )


def downgrade(name: str = "") -> None:
    if _is_target_bind(name):
        raise RuntimeError("Restore the pre-upgrade database backup to return to the legacy schema")
