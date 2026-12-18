"""Record vector ownership and replace transient rebuild payloads with counters."""

import sqlalchemy as sa
from alembic import op

revision = "19d493ad632b"
down_revision = "58ab1c57d624"
branch_labels = None
depends_on = None
_INDEX = "nonebot_plugin_knowledge_index"
_JOB = "nonebot_plugin_knowledge_job"


def _target(name: str) -> bool:
    from nonebot_plugin_orm import plugin_config

    return name == ("knowledge" if "knowledge" in plugin_config.sqlalchemy_binds else "")


def upgrade(name: str = "") -> None:
    if not _target(name):
        return
    db = op.get_bind()
    sqlite = db.dialect.name == "sqlite"
    if sqlite:
        db.exec_driver_sql(f"UPDATE {_INDEX} SET id=id WHERE 0")
    op.add_column(
        _INDEX,
        sa.Column("extension", sa.String(128), nullable=False, server_default="sqlite" if sqlite else "postgres"),
    )
    op.add_column(_INDEX, sa.Column("encoding", sa.String(64), nullable=False, server_default="float32"))
    for column in ("done_docs", "total_docs"):
        op.add_column(_JOB, sa.Column(column, sa.Integer(), nullable=False, server_default="0"))
        value = f"json_extract(checkpoint_json, '$.{column}')" if sqlite else f"checkpoint_json->>'{column}'"
        db.exec_driver_sql(f"UPDATE {_JOB} SET {column}=COALESCE(CAST({value} AS INTEGER),0)")
    op.drop_column(_JOB, "checkpoint_json")
    op.drop_column(_JOB, "payload_json")


def downgrade(name: str = "") -> None:
    if _target(name):
        raise RuntimeError("Restore the pre-upgrade backup to restore the previous index format")
