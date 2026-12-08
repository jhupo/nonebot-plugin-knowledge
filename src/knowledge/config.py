from nonebot import get_plugin_config
from pydantic import BaseModel, Field


class Config(BaseModel):
    """Settings for local BGE inference."""

    knowledge_embedding_device: str = "cpu"
    knowledge_embedding_batch_size: int = Field(default=32, ge=1, le=1024)


plugin_config = get_plugin_config(Config)
