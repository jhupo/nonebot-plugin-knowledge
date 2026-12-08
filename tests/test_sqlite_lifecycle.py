import pytest
from alembic.autogenerate import compare_metadata
from alembic.migration import MigrationContext
from nonebot_plugin_orm import plugin_config
from sqlalchemy import Column, Integer, MetaData, Table, create_engine, text
from sqlalchemy.ext.asyncio import create_async_engine

from knowledge.storage.sqlite_hooks import attach_sqlite_vec, configure_sqlite_connections

VIRTUAL_SQL = (
    "CREATE VIRTUAL TABLE nonebot_plugin_knowledge_vec_v42 USING vec0("
    "chunk_id INTEGER PRIMARY KEY, embedding float[2])"
)


async def test_vec_table_reopens_and_alembic_ignores_shadow_tables(tmp_path) -> None:
    pytest.importorskip("sqlite_vec")
    path = (tmp_path / "existing.sqlite3").as_posix()
    engine = create_engine(f"sqlite:///{path}")
    attach_sqlite_vec(engine)
    metadata = MetaData()
    Table("regular_table", metadata, Column("id", Integer, primary_key=True))
    with engine.begin() as connection:
        metadata.create_all(connection)
        connection.exec_driver_sql(VIRTUAL_SQL)
        connection.exec_driver_sql(
            "INSERT INTO nonebot_plugin_knowledge_vec_v42 VALUES (1, '[1,0]')"
        )
    engine.dispose()

    async_engine = create_async_engine(f"sqlite+aiosqlite:///{path}")
    try:
        configure_sqlite_connections(async_engine)
        async with async_engine.connect() as connection:
            assert await connection.scalar(text("SELECT vec_version()"))
            assert await connection.scalar(text("PRAGMA foreign_keys")) == 1
            assert (
                await connection.scalar(
                    text("SELECT chunk_id FROM nonebot_plugin_knowledge_vec_v42")
                )
                == 1
            )

            def changes(sync_connection):
                context = MigrationContext.configure(
                    sync_connection,
                    opts={"include_name": plugin_config.alembic_context["include_name"]},
                )
                return compare_metadata(context, metadata)

            assert await connection.run_sync(changes) == []
    finally:
        await async_engine.dispose()
