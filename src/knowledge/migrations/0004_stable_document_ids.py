"""Keep deleted SQLite document identifiers from being reassigned."""

from alembic import op

revision = "58ab1c57d624"
down_revision = "7f3a91c04d18"
branch_labels = None
depends_on = None

_DOC = "nonebot_plugin_knowledge_doc"
_CHUNK = "nonebot_plugin_knowledge_chunk"
_ENTRY = "nonebot_plugin_knowledge_index_entry"


def _is_target_bind(name: str) -> bool:
    from nonebot_plugin_orm import plugin_config

    return name == ("knowledge" if "knowledge" in plugin_config.sqlalchemy_binds else "")


def upgrade(name: str = "") -> None:
    if not _is_target_bind(name) or op.get_context().dialect.name != "sqlite":
        return
    if op.get_context().as_sql:
        raise RuntimeError("Document ID migration requires a live SQLite connection")
    connection = op.get_bind()
    execute = connection.exec_driver_sql
    # Begin a transaction even with the sqlite3 legacy transaction mode.
    execute(f"UPDATE {_DOC} SET id = id WHERE 0")
    # Recreating the parent table cascades to both children when foreign keys are on.
    # Preserve their exact IDs: vec0 tables reference entry IDs independently.
    for table in (_ENTRY, _CHUNK):
        execute(f"CREATE TEMP TABLE saved_{table} AS SELECT * FROM {table}")
        execute(f"DELETE FROM {table}")
    with op.batch_alter_table(_DOC, recreate="always", table_kwargs={"sqlite_autoincrement": True}):
        pass
    for table in (_CHUNK, _ENTRY):
        execute(f"INSERT INTO {table} SELECT * FROM temp.saved_{table}")
        execute(f"DROP TABLE temp.saved_{table}")


def downgrade(name: str = "") -> None:
    if _is_target_bind(name) and op.get_context().dialect.name == "sqlite":
        raise RuntimeError("Restore the pre-upgrade database backup to return to the legacy schema")
