import math
from abc import ABC, abstractmethod
from collections.abc import Callable

from ..config import Config, EmbedderConfig
from ..exceptions import (
    EmbedderConfigError,
    EmbeddingValidationError,
    InvalidOperationError,
)


def validate_and_normalize_vectors(
    vectors: list[list[float]],
    *,
    expected_count: int,
    expected_dim: int | None = None,
    normalize: bool = True,
) -> list[list[float]]:
    """Validate batch count, vector dimension, numerical finiteness, and optional L2 norm."""
    if len(vectors) != expected_count:
        raise EmbeddingValidationError(
            f"Expected {expected_count} vectors, got {len(vectors)}"
        )

    dim = expected_dim
    cleaned: list[list[float]] = []
    for idx, vec in enumerate(vectors):
        if not vec:
            raise EmbeddingValidationError(f"Empty vector at index {idx}")
        if dim is None:
            dim = len(vec)
        elif len(vec) != dim:
            raise EmbeddingValidationError(
                f"Dimension mismatch at index {idx}: expected {dim}, got {len(vec)}"
            )

        floats: list[float] = []
        sq_sum = 0.0
        for val in vec:
            fval = float(val)
            if not math.isfinite(fval):
                raise EmbeddingValidationError(f"Non-finite value at index {idx}")
            floats.append(fval)
            sq_sum += fval * fval

        norm = math.sqrt(sq_sum)
        if norm <= 1e-8:
            raise EmbeddingValidationError(f"Near-zero vector norm at index {idx}")

        if normalize:
            floats = [v / norm for v in floats]
        cleaned.append(floats)

    return cleaned


class BaseEmbedder(ABC):
    """Abstract base class for all embedding providers."""

    def __init__(self, profile: str, config: EmbedderConfig) -> None:
        self.profile = profile
        self.config = config
        self._detected_dim: int | None = config.dimensions

    @property
    def is_remote(self) -> bool:
        return True

    @abstractmethod
    async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Encode a single batch of texts into float vectors."""

    async def embed_documents(
        self,
        texts: list[str],
        *,
        expected_dim: int | None = None,
    ) -> list[list[float]]:
        if not texts:
            return []
        prefix = self.config.doc_prefix
        prepared = [f"{prefix}{t}" if prefix else t for t in texts]
        dim = expected_dim or self._detected_dim
        results: list[list[float]] = []

        batch_size = self.config.batch_size
        for start in range(0, len(prepared), batch_size):
            batch = prepared[start : start + batch_size]
            raw = await self._embed_batch(batch)
            validated = validate_and_normalize_vectors(
                raw,
                expected_count=len(batch),
                expected_dim=dim,
                normalize=self.config.normalize,
            )
            if dim is None and validated:
                dim = len(validated[0])
                self._detected_dim = dim
            results.extend(validated)
        return results

    async def embed_query(
        self,
        query: str,
        *,
        expected_dim: int | None = None,
    ) -> list[float]:
        prefix = self.config.query_prefix
        prepared = f"{prefix}{query}" if prefix else query
        dim = expected_dim or self._detected_dim
        raw = await self._embed_batch([prepared])
        validated = validate_and_normalize_vectors(
            raw,
            expected_count=1,
            expected_dim=dim,
            normalize=self.config.normalize,
        )
        if self._detected_dim is None:
            self._detected_dim = len(validated[0])
        return validated[0]

    async def probe_dimension(self) -> int:
        if self._detected_dim is not None:
            vec = await self.embed_query("probe", expected_dim=self._detected_dim)
            return len(vec)
        vec = await self.embed_query("probe")
        return len(vec)

    async def aclose(self) -> None:
        return None


EmbedderFactory = Callable[[str, EmbedderConfig], BaseEmbedder]

_PROVIDER_REGISTRY: dict[str, EmbedderFactory] = {}


def register_embedder_provider(provider: str, factory: EmbedderFactory) -> None:
    """Register a custom embedding provider factory by name."""
    key = provider.strip().lower()
    if not key:
        raise InvalidOperationError("Provider name cannot be empty")
    _PROVIDER_REGISTRY[key] = factory


def get_registered_providers() -> list[str]:
    return sorted(_PROVIDER_REGISTRY)


class EmbedderManager:
    """Caches embedder instances per configured profile and manages cleanup."""

    def __init__(self, config: Config) -> None:
        self._config = config
        self._instances: dict[str, BaseEmbedder] = {}

    def get(self, profile: str | None = None) -> BaseEmbedder:
        try:
            key, cfg = self._config.get_embedder_config(profile)
        except KeyError as exc:
            raise EmbedderConfigError(profile or "") from exc

        if key not in self._instances:
            provider_key = cfg.provider.strip().lower()
            factory = _PROVIDER_REGISTRY.get(provider_key)
            if factory is None:
                available = ", ".join(get_registered_providers())
                raise InvalidOperationError(
                    f"Unknown embedder provider '{cfg.provider}'. Registered: {available}"
                )
            self._instances[key] = factory(key, cfg)
        return self._instances[key]

    def profiles(self) -> dict[str, EmbedderConfig]:
        return dict(self._config.knowledge_embedders)

    async def aclose(self) -> None:
        for inst in self._instances.values():
            await inst.aclose()
        self._instances.clear()
