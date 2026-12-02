from typing import Any

import httpx

from ..config import EmbedderConfig
from ..exceptions import EmbedderUnavailableError, EmbeddingValidationError
from .base import BaseEmbedder


class OpenAICompatibleEmbedder(BaseEmbedder):
    """Generic OpenAI-compatible /embeddings client with pass-through headers and options."""

    def __init__(self, profile: str, config: EmbedderConfig) -> None:
        super().__init__(profile, config)
        if not config.base_url:
            raise EmbedderUnavailableError(profile, "base_url is required")
        self._base_url = config.base_url.rstrip("/")
        self._client: httpx.AsyncClient | None = None

    def _get_client(self) -> httpx.AsyncClient:
        if self._client is None:
            headers = dict(self.config.headers)
            if self.config.api_key is not None:
                token = self.config.api_key.get_secret_value().strip()
                if token:
                    headers.setdefault("Authorization", f"Bearer {token}")
            headers.setdefault("Content-Type", "application/json")
            self._client = httpx.AsyncClient(
                base_url=self._base_url,
                headers=headers,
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
            response = await client.post("/embeddings", json=payload)
            response.raise_for_status()
            body = response.json()
        except httpx.HTTPError as exc:
            raise EmbedderUnavailableError(self.profile, str(exc)) from exc
        except ValueError as exc:
            raise EmbeddingValidationError(f"Invalid JSON response: {exc}") from exc

        data = body.get("data")
        if not isinstance(data, list):
            raise EmbeddingValidationError("Response missing 'data' list")

        try:
            ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
            return [list(item["embedding"]) for item in ordered]
        except (KeyError, TypeError, ValueError) as exc:
            raise EmbeddingValidationError(f"Malformed embedding item: {exc}") from exc

    async def aclose(self) -> None:
        if self._client is not None:
            await self._client.aclose()
            self._client = None
