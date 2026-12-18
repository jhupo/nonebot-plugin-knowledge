from __future__ import annotations

import asyncio
import math
from threading import Lock
from typing import TYPE_CHECKING

from .config import Config
from .errors import EmbedderUnavailableError, EmbeddingValidationError
from .i18n import Lang

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_ID = "BAAI/bge-small-zh-v1.5"
MODEL_REVISION = "7999e1d3359715c523056ef9478215996d62a620"
DIMENSION = 512


def normalize_embeddings(
    vectors: list[list[float]], *, expected_count: int, dimension: int
) -> list[list[float]]:
    """Validate local inference output and normalize it for cosine search."""
    if len(vectors) != expected_count:
        raise EmbeddingValidationError(
            Lang.nbp_knowledge.embedding.count(
                expected=expected_count, actual=len(vectors)
            )
        )

    normalized: list[list[float]] = []
    for index, vector in enumerate(vectors):
        if len(vector) != dimension:
            raise EmbeddingValidationError(
                Lang.nbp_knowledge.embedding.dimension(
                    dimension=dimension, index=index, actual=len(vector)
                )
            )
        if not all(map(math.isfinite, vector)):
            raise EmbeddingValidationError(
                Lang.nbp_knowledge.embedding.nonfinite(index=index)
            )
        scale = max(map(abs, vector))
        if not scale:
            raise EmbeddingValidationError(
                Lang.nbp_knowledge.embedding.zero(index=index)
            )
        scaled = [value / scale for value in vector]
        norm = math.hypot(*scaled)
        if scale <= 1e-8 / norm:
            raise EmbeddingValidationError(
                Lang.nbp_knowledge.embedding.near_zero(index=index)
            )
        normalized.append([value / norm for value in scaled])
    return normalized


class BgeEmbedder:
    """Run the single supported BGE model in a worker thread."""

    def __init__(self, config: Config) -> None:
        self._device = config.knowledge_embedding_device
        self._batch_size = config.knowledge_embedding_batch_size
        self._model: SentenceTransformer | None = None
        self._inference_lock = Lock()

    def _load_model(self) -> SentenceTransformer:
        from huggingface_hub import snapshot_download
        from sentence_transformers import SentenceTransformer

        snapshot = snapshot_download(
            MODEL_ID,
            revision=MODEL_REVISION,
            local_files_only=True,
            allow_patterns=["*.json", "vocab.txt", "model.safetensors"],
        )
        return SentenceTransformer(
            snapshot,
            device=self._device,
            local_files_only=True,
            model_kwargs={"use_safetensors": True},
        )

    def _encode_texts(self, texts: list[str]) -> list[list[float]]:
        with self._inference_lock:
            if self._model is None:
                self._model = self._load_model()
            return self._model.encode(
                texts, batch_size=self._batch_size, show_progress_bar=False
            ).tolist()

    async def embed_chunks(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = await asyncio.to_thread(self._encode_texts, texts)
        except Exception as exc:
            raise EmbedderUnavailableError(MODEL_ID, str(exc)) from exc
        return normalize_embeddings(
            vectors, expected_count=len(texts), dimension=DIMENSION
        )

    async def embed_query(self, query: str) -> list[float]:
        [vector] = await self.embed_chunks([query])
        return vector

    async def probe_dimension(self) -> int:
        return len(await self.embed_query("probe"))
