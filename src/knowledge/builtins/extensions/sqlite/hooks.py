import sqlite3
from functools import cache
from typing import Any

from sqlalchemy import event
from sqlalchemy.engine import AdaptedConnection, Connection, Engine
from sqlalchemy.ext.asyncio import AsyncEngine

from ....errors import StorageCapabilityError
from ....i18n import Lang


@cache
def _vec_extension_path() -> str:
    try:
        import sqlite_vec
    except ImportError as exc:
        raise StorageCapabilityError(Lang.nbp_knowledge.storage.sqlite_missing()) from exc
    return sqlite_vec.loadable_path()


def load_sqlite_vec(connection: Any) -> None:
    """Load sqlite-vec into one live connection, SQLAlchemy or DBAPI level."""
    ext_path = _vec_extension_path()
    dbapi_conn = connection.connection.dbapi_connection if isinstance(connection, Connection) else connection

    import aiosqlite

    if isinstance(dbapi_conn, AdaptedConnection) and isinstance(dbapi_conn.driver_connection, aiosqlite.Connection):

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
    else:
        raise StorageCapabilityError(Lang.nbp_knowledge.storage.sqlite_load())


def _checkout(dbapi_conn: Any, record: Any, _proxy: Any) -> None:
    if not record.info.get("knowledge_vec"):
        load_sqlite_vec(dbapi_conn)
        record.info["knowledge_vec"] = True


def attach_sqlite_vec(engine: Engine | AsyncEngine) -> None:
    engine = engine.sync_engine if isinstance(engine, AsyncEngine) else engine
    if not event.contains(engine, "checkout", _checkout):
        event.listen(engine, "checkout", _checkout)
