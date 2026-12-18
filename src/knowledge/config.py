from typing import Literal

from nonebot import get_plugin_config
from pydantic import BaseModel, Field


class Config(BaseModel):
    """Core settings and optional feature selection."""

    knowledge_vector_extension: str | None = None
    knowledge_vector_encoding: str = Field(default="float32", min_length=1, max_length=64)
    knowledge_builtin_plugins: set[Literal["management", "backup", "sync"]] = Field(default_factory=set)
    knowledge_embedding_device: str = "cpu"
    knowledge_embedding_batch_size: int = Field(default=32, ge=1, le=1024)


plugin_config = get_plugin_config(Config)
