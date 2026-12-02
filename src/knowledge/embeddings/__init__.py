from .base import (
    BaseEmbedder,
    EmbedderFactory,
    EmbedderManager,
    register_embedder_provider,
    validate_and_normalize_vectors,
)
from .local_st import LocalSentenceTransformerEmbedder
from .ollama import OllamaEmbedder
from .openai_compat import OpenAICompatibleEmbedder

register_embedder_provider("openai_compatible", OpenAICompatibleEmbedder)
register_embedder_provider("ollama", OllamaEmbedder)
register_embedder_provider("local", LocalSentenceTransformerEmbedder)

__all__ = [
    "BaseEmbedder",
    "EmbedderFactory",
    "EmbedderManager",
    "LocalSentenceTransformerEmbedder",
    "OllamaEmbedder",
    "OpenAICompatibleEmbedder",
    "register_embedder_provider",
    "validate_and_normalize_vectors",
]
