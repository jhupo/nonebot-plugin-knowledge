import sqlite3
import weakref
from typing import Any

from nonebot_plugin_orm import plugin_config as orm_plugin_config
from sqlalchemy import event
from sqlalchemy.engine import AdaptedConnection, Connection, Engine
from sqlalchemy.ext.asyncio import AsyncEngine

from ..errors import StorageCapabilityError

_HOOKED_ENGINES: weakref.WeakSet[Engine] = weakref.WeakSet()
_VEC_ENGINES: weakref.WeakSet[Engine] = weakref.WeakSet()
_VEC_EXT_PATHS: list[str] = []
_ALEMBIC_FILTER_REGISTERED: list[bool] = []
_VIRTUAL_TABLE_PREFIXES = (
    "nonebot_plugin_knowledge_vec_",
    "nonebot_plugin_knowledge_chunk_vec",
)


def register_alembic_virtual_table_filter() -> None:
    """Exclude plugin-managed SQLite virtual/shadow tables from Alembic autogenerate reflection."""
    if _ALEMBIC_FILTER_REGISTERED:
        return
    prev = orm_plugin_config.alembic_context.get("include_name")

    def _include_name(
        name: str | None,
        type_: str,
        parent_names: dict[str, Any],
    ) -> bool:
        if type_ == "table" and isinstance(name, str) and name.startswith(_VIRTUAL_TABLE_PREFIXES):
            return False
        if callable(prev):
            return bool(prev(name, type_, parent_names))
        return True

    orm_plugin_config.alembic_context["include_name"] = _include_name
    _ALEMBIC_FILTER_REGISTERED.append(True)


def _vec_extension_path() -> str:
    if not _VEC_EXT_PATHS:
        import sqlite_vec

        _VEC_EXT_PATHS.append(sqlite_vec.loadable_path())
    return _VEC_EXT_PATHS[0]


def load_sqlite_vec(connection: Any) -> None:
    """Load sqlite-vec into one live connection, SQLAlchemy or DBAPI level."""
    ext_path = _vec_extension_path()
    dbapi_conn = connection.connection if isinstance(connection, Connection) else connection

    import aiosqlite

    if isinstance(dbapi_conn, AdaptedConnection) and isinstance(
        dbapi_conn.driver_connection, aiosqlite.Connection
    ):

        async def load(raw: aiosqlite.Connection) -> None:
            await raw.enable_load_extension(True)
            try:
                await raw.load_extension(ext_path)
            finally:
                await raw.enable_load_extension(False)

        dbapi_conn.run_async(load)
    elif isinstance(dbapi_conn, sqlite3.Connection):
        dbapi_conn.enable_load_extension(True)
        try:
            dbapi_conn.load_extension(ext_path)
        finally:
            dbapi_conn.enable_load_extension(False)


def attach_sqlite_vec(engine: Engine | AsyncEngine) -> None:
    """Load sqlite-vec on every new connection of one engine."""
    sync_engine = engine.sync_engine if isinstance(engine, AsyncEngine) else engine
    if sync_engine in _VEC_ENGINES:
        return

    def _on_connect(dbapi_conn: Any, _record: Any) -> None:
        load_sqlite_vec(dbapi_conn)

    event.listen(sync_engine, "connect", _on_connect)
    _VEC_ENGINES.add(sync_engine)


def configure_sqlite_connections(engine: Engine | AsyncEngine) -> None:
    sync_engine = engine.sync_engine if isinstance(engine, AsyncEngine) else engine
    if sync_engine in _HOOKED_ENGINES:
        return

    try:
        attach_sqlite_vec(engine)
    except ImportError as exc:
        raise StorageCapabilityError(
            "sqlite-vec is not installed; install with [sqlite] extra"
        ) from exc

    @event.listens_for(sync_engine, "checkout")
    def _set_pragmas(dbapi_conn: Any, record: Any, _proxy: Any) -> None:
        if record.info.get("knowledge_pragmas"):
            return
        cursor = dbapi_conn.cursor()
        try:
            cursor.execute("PRAGMA journal_mode=WAL")
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.execute("PRAGMA busy_timeout=5000")
            record.info["knowledge_pragmas"] = True
        finally:
            cursor.close()

    _HOOKED_ENGINES.add(sync_engine)
