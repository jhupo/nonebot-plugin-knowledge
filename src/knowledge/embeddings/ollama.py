from typing import Any

import httpx

from ..config import EmbedderConfig
from ..exceptions import EmbedderUnavailableError, EmbeddingValidationError
from .base import BaseEmbedder


class OllamaEmbedder(BaseEmbedder):
    """Self-hosted Ollama /api/embed batch client."""

    def __init__(self, profile: str, config: EmbedderConfig) -> None:
        super().__init__(profile, config)
        self._base_url = (config.base_url or "http://127.0.0.1:11434").rstrip("/")
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=dict(self.config.headers),
                timeout=self.config.timeout,
            )
        return self._client

    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        payload: dict[str, Any] = {
            "model": self.config.model,
            "input": texts,
        }
        if self.config.dimensions is not None:
            payload["dimensions"] = self.config.dimensions
        if self.config.options:
            payload.update(self.config.options)

        client = self._get_client()
        try:
            response = await client.post("/api/embed", json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPError as exc:
            raise EmbedderUnavailableError(self.profile, str(exc)) from exc
        except ValueError as exc:
            raise EmbeddingValidationError(f"Invalid JSON response: {exc}") from exc

        embeddings = body.get("embeddings")
        if not isinstance(embeddings, list):
            raise EmbeddingValidationError("Ollama response missing 'embeddings' list")
        return [list(vec) for vec in embeddings]

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
