from sqlalchemy import text
from sqlalchemy.exc import SQLAlchemyError

from . import vector
from .bases import get_kb
from .config import plugin_config
from .embedder import MODEL_ID, BgeEmbedder
from .errors import KBNotFoundError, KnowledgeError
from .i18n import Lang
from .storage.database import connection, get_plugin_engine, get_session
from .types import HealthCheckResult, ModelCheckResult


class HealthChecker:
    """Check storage and local BGE availability."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self._embedder = embedder

    async def check_model(self) -> ModelCheckResult | None:
        if vector.store is None:
            return None
        try:
            dimension = await self._embedder.probe_dimension()
        except KnowledgeError as exc:
            dimension = None
            error = str(exc)
        else:
            error = None
        return ModelCheckResult(
            model=MODEL_ID,
            available=error is None,
            dimension=dimension,
            error=error,
        )

    async def check_health(self, kb_slug: str | None = None) -> HealthCheckResult:
        backend = vector.store
        async with get_session() as session:
            dialect = get_plugin_engine(session).dialect.name
            try:
                conn = await connection(session)
                if backend:
                    ok, detail = await backend.check_health(conn)
                else:
                    await conn.execute(text("SELECT 1"))
                    ok, detail = True, Lang.nbp_knowledge.vector.disabled()
            except (SQLAlchemyError, KnowledgeError) as exc:
                ok, detail = False, Lang.nbp_knowledge.storage.check_failed(backend=dialect, reason=exc)
        model = await self.check_model()
        kb_info = await get_kb(kb_slug) if kb_slug and ok else None
        if kb_slug and ok and kb_info is None:
            raise KBNotFoundError(kb_slug)
        return HealthCheckResult(
            dialect=dialect,
            extension=backend.name if backend else None,
            encoding=plugin_config.knowledge_vector_encoding if backend else None,
            storage_ok=ok,
            storage_detail=detail,
            model=model,
            kb_status=kb_info,
        )
