from typing import Any

from nonebot import get_plugin_config
from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


class EmbedderConfig(BaseModel):
    """Open embedding provider configuration with pass-through headers and options."""

    model_config = ConfigDict(extra="allow")

    provider: str = "openai_compatible"
    model: str
    base_url: str | None = None
    api_key: SecretStr | None = None
    dimensions: int | None = Field(default=None, gt=0)
    query_prefix: str = ""
    doc_prefix: str = ""
    normalize: bool = True
    batch_size: int = Field(default=32, ge=1, le=1024)
    chunk_max_tokens: int = Field(default=800, ge=64, le=8192)
    chunk_overlap_tokens: int = Field(default=64, ge=0, le=2048)
    timeout: float = Field(default=30.0, gt=0)
    headers: dict[str, str] = Field(default_factory=dict)
    options: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _validate_chunk_params(self) -> "EmbedderConfig":
        if self.chunk_overlap_tokens >= self.chunk_max_tokens:
            raise ValueError("chunk_overlap_tokens must be smaller than chunk_max_tokens")
        return self


class Config(BaseModel):
    """Plugin configuration loaded via nonebot.get_plugin_config."""

    knowledge_embedder: EmbedderConfig | None = None
    knowledge_embedders: dict[str, EmbedderConfig] = Field(default_factory=dict)
    knowledge_default_embedder: str | None = None
    knowledge_rrf_k: int = Field(default=60, ge=1)
    knowledge_reply_max_bytes: int = Field(default=3500, ge=0)
    knowledge_max_file_bytes: int = Field(default=50 * 1024 * 1024, ge=0)

    @model_validator(mode="after")
    def _normalize_profiles(self) -> "Config":
        profiles = dict(self.knowledge_embedders)
        if self.knowledge_embedder is not None and "default" not in profiles:
            profiles["default"] = self.knowledge_embedder

        if not profiles:
            raise ValueError(
                "Either KNOWLEDGE_EMBEDDER or KNOWLEDGE_EMBEDDERS must be configured"
            )

        default_key = self.knowledge_default_embedder
        if default_key is None:
            default_key = "default" if "default" in profiles else next(iter(profiles))
        elif default_key not in profiles:
            raise ValueError(
                f"KNOWLEDGE_DEFAULT_EMBEDDER='{default_key}' is not defined in embedders"
            )

        self.knowledge_embedders = profiles
        self.knowledge_default_embedder = default_key
        return self

    def get_embedder_config(self, profile: str | None = None) -> tuple[str, EmbedderConfig]:
        key = profile or self.knowledge_default_embedder
        assert key is not None
        if key not in self.knowledge_embedders:
            available = ", ".join(sorted(self.knowledge_embedders))
            raise KeyError(f"Unknown embedder profile '{key}'. Available: {available}")
        return key, self.knowledge_embedders[key]


plugin_config = get_plugin_config(Config)
