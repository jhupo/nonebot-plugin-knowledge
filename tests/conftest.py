import hashlib
import math
import tempfile
from pathlib import Path

import nonebot

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="nb_kb_pytest_"))
_DEFAULT_DB_URL = f"sqlite+aiosqlite:///{(_TMP_ROOT / 'default.sqlite3').as_posix()}"
_KB_DB_URL = f"sqlite+aiosqlite:///{(_TMP_ROOT / 'test_kb.sqlite3').as_posix()}"
_PERM_DB_URL = f"sqlite+aiosqlite:///{(_TMP_ROOT / 'test_uniperm.sqlite3').as_posix()}"


def pytest_configure() -> None:
    nonebot.init(
        driver="~none",
        superusers={"admin1"},
        command_start={"/"},
        alembic_startup_check=False,
        sqlalchemy_database_url=_DEFAULT_DB_URL,
        sqlalchemy_binds={"knowledge": _KB_DB_URL, "uniperm": _PERM_DB_URL},
        knowledge_default_embedder="emb8",
        knowledge_embedders={
            "emb8": {
                "provider": "mock_det",
                "model": "mock-8d",
                "options": {"mock_dim": 8},
            },
            "emb16": {
                "provider": "mock_det",
                "model": "mock-16d",
                "options": {"mock_dim": 16},
            },
            "broken": {
                "provider": "mock_det",
                "model": "mock-broken",
                "dimensions": 8,
                "options": {"mock_dim": 8, "always_fail": True},
            },
        },
    )

    nonebot.load_plugin("knowledge")

    from tarina import lang

    lang.select("en-US")

    from knowledge.config import EmbedderConfig
    from knowledge.embeddings.base import (
        BaseEmbedder,
        register_embedder_provider,
    )
    from knowledge.exceptions import EmbedderUnavailableError

    class DeterministicTestEmbedder(BaseEmbedder):
        def __init__(self, profile: str, config: EmbedderConfig) -> None:
            super().__init__(profile, config)
            self._dim = int(config.options.get("mock_dim", config.dimensions or 8))
            self._fail = bool(config.options.get("always_fail", False))

        async def _embed_batch(self, texts: list[str]) -> list[list[float]]:
            if self._fail:
                raise EmbedderUnavailableError(self.profile, "simulated upstream outage")
            vectors: list[list[float]] = []
            for text in texts:
                vec = [0.0] * self._dim
                tokens = text.lower().split() or [text.lower()]
                for tok in tokens:
                    digest = hashlib.sha256(tok.encode("utf-8")).digest()
                    for i in range(self._dim):
                        vec[i] += (digest[i % len(digest)] / 255.0) - 0.5
                norm = math.sqrt(sum(v * v for v in vec)) or 1.0
                vectors.append([v / norm for v in vec])
            return vectors

    register_embedder_provider("mock_det", DeterministicTestEmbedder)
