from .bases import get_kb
from .embedder import MODEL_ID, BgeEmbedder
from .errors import KBNotFoundError, KnowledgeError
from .storage.database import get_session, resolve_storage_backend
from .types import HealthCheckResult, ModelCheckResult


class HealthChecker:
    """Check storage and local BGE availability."""

    def __init__(self, embedder: BgeEmbedder) -> None:
        self._embedder = embedder

    async def check_model(self) -> ModelCheckResult:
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
        backend = await resolve_storage_backend()
        async with get_session() as session:
            ok, detail = await backend.check_health(session)
        model = await self.check_model()
        kb_info = await get_kb(kb_slug) if kb_slug else None
        if kb_slug and kb_info is None:
            raise KBNotFoundError(kb_slug)
        return HealthCheckResult(
            dialect=backend.dialect_name,
            storage_ok=ok,
            storage_detail=detail,
            model=model,
            kb_status=kb_info,
        )
