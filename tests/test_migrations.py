import json
import os
from datetime import datetime, timezone
from importlib import import_module
from uuid import uuid4

import pytest
from alembic.migration import MigrationContext
from alembic.operations import Operations
from sqlalchemy import MetaData, Table, create_engine, inspect
from sqlalchemy.engine import Connection, make_url

from knowledge.builtins.extensions.sqlite.hooks import attach_sqlite_vec

initial = import_module("knowledge.migrations.0001_initial_schema")
separate_chunks = import_module("knowledge.migrations.0002_separate_chunks_from_indexes")
single_model = import_module("knowledge.migrations.0003_single_embedding_model")

PREFIX = "nonebot_plugin_knowledge_"
KB = PREFIX + "kb"
DOCUMENT = PREFIX + "doc"
VERSION = PREFIX + "index_version"
ENTRY = PREFIX + "chunk"
CHUNK = PREFIX + "text_chunk"
JOB = PREFIX + "job"
META = PREFIX + "index_meta"
NEW_VERSION = PREFIX + "index"
NEW_ENTRY = PREFIX + "index_entry"
NEW_CHUNK = PREFIX + "chunk"
UNICODE_TEXT = "  \u4f60\u597d \U0001f680\n"


def migrate(connection: Connection, revision) -> None:
    with Operations.context(MigrationContext.configure(connection)):
        revision.upgrade("knowledge")


def seed_legacy(connection: Connection) -> None:
    metadata = MetaData()
    tables = {name: Table(name, metadata, autoload_with=connection) for name in (KB, DOCUMENT, VERSION, ENTRY, JOB)}
    now = datetime.now(timezone.utc)
    stamps = {"created_at": now, "updated_at": now}
    connection.execute(
        tables[KB].insert(),
        {
            "id": 1,
            "slug": "support",
            "name": "Support",
            "description": "Description",
            "status": "active",
            "embedder_profile": "emb8",
            "active_index_version_id": 1,
            "metadata_json": {"purpose": "support"},
            "doc_revision": 3,
            **stamps,
        },
    )
    connection.execute(
        tables[DOCUMENT].insert(),
        [
            {
                "id": doc_id,
                "kb_id": 1,
                "source_type": "chunks",
                "source_uri": f"ref/{doc_id}",
                "title": f"Doc {doc_id}",
                "ext": "",
                "content_sha256": "",
                "raw_text": raw_text,
                "metadata_json": {},
                "status": "active",
                "doc_version": 1,
                **stamps,
            }
            for doc_id, raw_text in (
                (1, "Different original input"),
                (2, json.dumps([{"text": UNICODE_TEXT, "section_path": "Notes", "page_no": 2}])),
            )
        ],
    )
    connection.execute(
        tables[VERSION].insert(),
        [
            {
                "id": version,
                "kb_id": 1,
                "version_no": version,
                "embedder_profile": "emb8",
                "provider": "mock",
                "model_name": "test",
                "dimension": 2,
                "config_snapshot_json": {},
                "base_doc_revision": 3,
                "status": status,
                "created_at": now,
            }
            for version, status in ((1, "active"), (2, "building"))
        ],
    )
    connection.execute(
        tables[ENTRY].insert(),
        [
            {
                "id": entry_id,
                "kb_id": 1,
                "index_version_id": version,
                "doc_id": 1,
                "ordinal": ordinal,
                "section_path": section,
                "page_no": page,
                "token_count": 1,
                "content": content,
                "segmented_text": "legacy",
            }
            for entry_id, version, ordinal, section, page, content in (
                (42, 1, 1, "Install", 3, "Second"),
                (41, 1, 0, "Install", 3, UNICODE_TEXT),
                (51, 2, 0, "", None, "Stale"),
            )
        ],
    )
    connection.execute(
        tables[JOB].insert(),
        [
            {
                "id": kind,
                "kb_id": 1,
                "job_type": kind,
                "status": "running",
                "target_index_version_id": 2,
                "payload_json": {},
                "checkpoint_json": {"done_doc_ids": [1]},
                **stamps,
            }
            for kind in ("reindex", "sync")
        ],
    )


def create_legacy_indexes(connection: Connection) -> None:
    if connection.dialect.name == "sqlite":
        for version, ids in ((1, (41, 42, 999)), (2, (51,))):
            table = PREFIX + f"vec_v{version}"
            connection.exec_driver_sql(
                f"CREATE VIRTUAL TABLE {table} USING vec0("
                "chunk_id INTEGER PRIMARY KEY, embedding float[2] distance_metric=cosine)"
            )
            for entry_id in ids:
                vector = "[0,1]" if entry_id == 42 else "[1,0]"
                connection.exec_driver_sql(f"INSERT INTO {table} VALUES ({entry_id}, '{vector}')")
        connection.exec_driver_sql(f"CREATE VIRTUAL TABLE {PREFIX}fts USING fts5(content)")
    else:
        connection.exec_driver_sql(
            f"CREATE TABLE {PREFIX}chunk_vec (chunk_id INTEGER PRIMARY KEY "
            f"REFERENCES {ENTRY}(id) ON DELETE CASCADE, kb_id INTEGER NOT NULL, "
            "index_version_id INTEGER NOT NULL, embedding vector NOT NULL)"
        )
        connection.exec_driver_sql(
            f"INSERT INTO {PREFIX}chunk_vec VALUES (41, 1, 1, '[1,0]'), (42, 1, 1, '[0,1]'), (51, 1, 2, '[1,0]')"
        )
        connection.exec_driver_sql(f"CREATE TABLE {PREFIX}chunk_fts (content tsvector)")


def assert_upgraded(connection: Connection) -> None:
    def rows(sql):
        return connection.exec_driver_sql(sql).all()

    assert rows(f"SELECT name, description, active_index_version_id FROM {KB}") == [("Support", "Description", 1)]
    assert rows(f"SELECT source_uri, title FROM {DOCUMENT} ORDER BY id") == [
        ("ref/1", "Doc 1"),
        ("ref/2", "Doc 2"),
    ]
    assert rows(f"SELECT doc_id, ordinal, section_path, page_no, content FROM {CHUNK} ORDER BY doc_id, ordinal") == [
        (1, 0, "Install", 3, UNICODE_TEXT),
        (1, 1, "Install", 3, "Second"),
        (2, 0, "Notes", 2, UNICODE_TEXT),
    ]
    assert rows(f"SELECT id, text_chunk_id FROM {ENTRY} ORDER BY id") == [(41, 41), (42, 42)]
    assert rows(f"SELECT id, status FROM {JOB}") == [("reindex", "running")]
    job = Table(JOB, MetaData(), autoload_with=connection)
    assert connection.scalar(job.select().with_only_columns(job.c.checkpoint_json)) == {}
    assert "raw_text" not in {col["name"] for col in inspect(connection).get_columns(DOCUMENT)}
    assert "content" not in {col["name"] for col in inspect(connection).get_columns(ENTRY)}
    assert {table for table in inspect(connection).get_table_names() if "fts" in table} == set()

    if connection.dialect.name == "sqlite":
        assert rows(f"SELECT chunk_id FROM {PREFIX}vec_v2") == []
        assert rows(
            f"SELECT chunk_id FROM {PREFIX}vec_v1 WHERE embedding MATCH '[1,0]' AND k = 2 ORDER BY distance"
        ) == [(41,), (42,)]
    else:
        assert rows(f"SELECT chunk_id FROM {PREFIX}chunk_vec ORDER BY embedding <=> '[1,0]'::vector") == [(41,), (42,)]

    # An ORM-generated insert after migration must never reuse copied chunk IDs.
    result = rows(f"INSERT INTO {CHUNK} (doc_id, ordinal, section_path, content) VALUES (2, 1, '', 'New') RETURNING id")
    assert result[0][0] > 42


def assert_single_model(connection: Connection) -> None:
    def rows(sql):
        return connection.exec_driver_sql(sql).all()

    assert rows(f"SELECT id, model_name, revision, dimension FROM {META}") == [
        (1, "BAAI/bge-small-zh-v1.5", "7999e1d3359715c523056ef9478215996d62a620", 512)
    ]
    assert rows(f"SELECT active_index_version_id FROM {KB}") == [(None,)]
    assert rows(f"SELECT id FROM {NEW_VERSION}") == []
    assert rows(f"SELECT id FROM {NEW_ENTRY}") == []
    assert rows(f"SELECT id FROM {JOB}") == []
    assert rows(f"SELECT doc_id, ordinal, content FROM {NEW_CHUNK} ORDER BY doc_id, ordinal") == [
        (1, 0, UNICODE_TEXT),
        (1, 1, "Second"),
        (2, 0, UNICODE_TEXT),
        (2, 1, "New"),
    ]
    assert "embedder_profile" not in {col["name"] for col in inspect(connection).get_columns(KB)}
    assert "model_name" not in {col["name"] for col in inspect(connection).get_columns(NEW_VERSION)}
    tables = set(inspect(connection).get_table_names())
    assert {VERSION, CHUNK}.isdisjoint(tables)
    if connection.dialect.name == "sqlite":
        assert not {name for name in tables if name.startswith(PREFIX + "vec_v")}
    else:
        assert rows(f"SELECT chunk_id FROM {PREFIX}chunk_vec") == []


def test_upgrade_preserves_text_and_live_vectors(tmp_path):
    url = make_url(os.environ.get("KNOWLEDGE_TEST_DATABASE_URL", "sqlite://"))
    if url.get_backend_name() == "sqlite":
        engine = create_engine(f"sqlite:///{(tmp_path / 'migration.db').as_posix()}")
        attach_sqlite_vec(engine)
    else:
        engine = create_engine(url)
    try:
        with engine.begin() as connection:
            if connection.dialect.name == "sqlite":
                connection.exec_driver_sql("PRAGMA foreign_keys = ON")
            else:
                schema = "knowledge_migration_" + uuid4().hex
                connection.exec_driver_sql(f"CREATE SCHEMA {schema}")
                connection.exec_driver_sql(f"SET LOCAL search_path TO {schema}, public")
            migrate(connection, initial)
            seed_legacy(connection)
            create_legacy_indexes(connection)
            migrate(connection, separate_chunks)
            assert_upgraded(connection)
            migrate(connection, single_model)
            assert_single_model(connection)
            migrate(connection, import_module("knowledge.migrations.0004_stable_document_ids"))
            migrate(connection, import_module("knowledge.migrations.0005_vector_extensions"))
            if connection.dialect.name == "postgresql":
                connection.exec_driver_sql(f"DROP SCHEMA {schema} CASCADE")
    finally:
        engine.dispose()


def test_sqlite_upgrade_rolls_back_on_invalid_unindexed_document(tmp_path):
    engine = create_engine(f"sqlite:///{(tmp_path / 'migration.db').as_posix()}")
    attach_sqlite_vec(engine)
    try:
        with engine.begin() as connection:
            migrate(connection, initial)
            seed_legacy(connection)
            create_legacy_indexes(connection)
            connection.exec_driver_sql(f"UPDATE {DOCUMENT} SET raw_text = '[1]' WHERE id = 2")
        with pytest.raises(ValueError, match="Malformed stored text for document 2"):
            with engine.begin() as connection:
                migrate(connection, separate_chunks)
        with engine.connect() as connection:
            tables = inspect(connection).get_table_names()
            assert CHUNK not in tables
            assert PREFIX + "fts" in tables
            assert connection.exec_driver_sql(
                f"SELECT chunk_id FROM {PREFIX}vec_v1 ORDER BY chunk_id"
            ).scalars().all() == [41, 42, 999]
            assert connection.exec_driver_sql(f"SELECT id FROM {ENTRY} ORDER BY id").scalars().all() == [41, 42, 51]
    finally:
        engine.dispose()


@pytest.mark.parametrize("interrupt", [False, True])
def test_sqlite_document_migration_preserves_live_index(tmp_path, interrupt, monkeypatch):
    engine = create_engine(f"sqlite:///{(tmp_path / 'stable.db').as_posix()}")
    attach_sqlite_vec(engine)
    try:
        with engine.begin() as connection:
            sql = connection.exec_driver_sql
            sql("PRAGMA foreign_keys = ON")
            migrate(connection, initial)
            seed_legacy(connection)
            create_legacy_indexes(connection)
            migrate(connection, separate_chunks)
            migrate(connection, single_model)
            sql(
                f"INSERT INTO {NEW_VERSION} "
                "(id, kb_id, version_no, base_doc_revision, status, created_at) "
                "VALUES (3, 1, 3, 3, 'active', CURRENT_TIMESTAMP)"
            )
            sql(f"UPDATE {KB} SET active_index_version_id = 3")
            sql(
                f"INSERT INTO {NEW_ENTRY} (id, kb_id, index_version_id, text_chunk_id) "
                f"SELECT 101, 1, 3, min(id) FROM {NEW_CHUNK}"
            )
            sql(f"CREATE VIRTUAL TABLE {PREFIX}vec_v3 USING vec0(chunk_id INTEGER PRIMARY KEY, embedding float[2])")
            sql(f"INSERT INTO {PREFIX}vec_v3 VALUES (101, '[1,0]')")
            tables = [DOCUMENT, NEW_CHUNK, NEW_ENTRY, PREFIX + "vec_v3"]
            before = [sql(f"SELECT * FROM {table} ORDER BY 1").all() for table in tables]
        revision = import_module("knowledge.migrations.0004_stable_document_ids")
        if interrupt:
            with (
                pytest.raises(RuntimeError, match="interrupted restore"),
                engine.begin() as connection,
            ):
                execute = connection.exec_driver_sql

                def interrupt_restore(statement, *args, **kwargs):
                    if statement.startswith(f"INSERT INTO {NEW_ENTRY} SELECT"):
                        raise RuntimeError("interrupted restore")
                    return execute(statement, *args, **kwargs)

                monkeypatch.setattr(connection, "exec_driver_sql", interrupt_restore)
                migrate(connection, revision)
            with engine.connect() as connection:
                sql = connection.exec_driver_sql
                assert before == [sql(f"SELECT * FROM {table} ORDER BY 1").all() for table in tables]
                assert not sql("PRAGMA foreign_key_check").all()
        with engine.begin() as connection:
            sql = connection.exec_driver_sql
            migrate(connection, revision)
            assert before == [sql(f"SELECT * FROM {table} ORDER BY 1").all() for table in tables]
            assert not sql("PRAGMA foreign_key_check").all()
            sql(
                f"INSERT INTO {JOB} (id,kb_id,job_type,status,target_index_version_id,payload_json,"
                "checkpoint_json,created_at,updated_at) VALUES ('history',1,'reindex','failed',3,'{}',?,"
                "CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)",
                (json.dumps({"done_docs": 2, "total_docs": 4}),),
            )
            migrate(connection, import_module("knowledge.migrations.0005_vector_extensions"))
            assert sql(f"SELECT extension, encoding FROM {NEW_VERSION}").one() == ("sqlite", "float32")
            assert sql(f"SELECT done_docs,total_docs FROM {JOB}").one() == (2, 4)
            assert before == [sql(f"SELECT * FROM {table} ORDER BY 1").all() for table in tables]
            sql(f"DELETE FROM {DOCUMENT} WHERE id = 2")
            sql(
                f"INSERT INTO {DOCUMENT} (kb_id, source_uri, title, metadata_json, "
                "status, doc_version, created_at, updated_at) "
                "SELECT kb_id, 'new', title, metadata_json, status, doc_version, "
                f"created_at, updated_at FROM {DOCUMENT} WHERE id=1"
            )
            assert sql(f"SELECT id FROM {DOCUMENT} WHERE source_uri='new'").scalar_one() > 2
    finally:
        engine.dispose()
