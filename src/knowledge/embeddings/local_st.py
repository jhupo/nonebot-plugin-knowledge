import asyncio
from typing import Any

from ..config import EmbedderConfig
from ..exceptions import EmbedderUnavailableError
from .base import BaseEmbedder


class LocalSentenceTransformerEmbedder(BaseEmbedder):
    """Local Sentence-Transformers embedder running inference in a worker thread."""

    def __init__(self, profile: str, config: EmbedderConfig) -> None:
        super().__init__(profile, config)
        self._model: Any = None
        self._load_lock = asyncio.Lock()

    @property
    def is_remote(self) -> bool:
        return False

    def _load_sync(self) -> Any:
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise EmbedderUnavailableError(
                self.profile,
                "sentence-transformers is not installed; install with [local] extra",
            ) from exc

        kwargs: dict[str, Any] = dict(self.config.options)
        device = kwargs.pop("device", "cpu")
        return SentenceTransformer(self.config.model, device=device, **kwargs)

    async def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        async with self._load_lock:
            if self._model is None:
                self._model = await asyncio.to_thread(self._load_sync)
        return self._model

    def _encode_sync(self, model: Any, texts: list[str]) -> list[list[float]]:
        arr = model.encode(
            texts,
            batch_size=self.config.batch_size,
            normalize_embeddings=self.config.normalize,
            show_progress_bar=False,
        )
        return [row.tolist() for row in arr]

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        model = await self._ensure_model()
        try:
            return await asyncio.to_thread(self._encode_sync, model, texts)
        except Exception as exc:
            raise EmbedderUnavailableError(self.profile, str(exc)) from exc
