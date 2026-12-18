import asyncio
import hashlib
import os
import sys
import tempfile
from pathlib import Path

import nonebot
import pytest
import pytest_asyncio

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="nb_kb_pytest_"))
_DEFAULT_DB_URL = f"sqlite+aiosqlite:///{(_TMP_ROOT / 'default.sqlite3').as_posix()}"
_KB_DB_URL = os.environ.get(
    "KNOWLEDGE_TEST_DATABASE_URL",
    f"sqlite+aiosqlite:///{(_TMP_ROOT / 'test_kb.sqlite3').as_posix()}",
)


def pytest_configure() -> None:
    if sys.platform == "win32" and _KB_DB_URL.startswith("postgresql"):
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    nonebot.init(
        driver="~none",
        knowledge_vector_extension="@postgres" if _KB_DB_URL.startswith("postgresql") else "@sqlite",
        knowledge_vector_encoding=os.getenv("KNOWLEDGE_TEST_ENCODING", "float32"),
        alembic_startup_check=False,
        sqlalchemy_database_url=_DEFAULT_DB_URL,
        sqlalchemy_binds={"knowledge": _KB_DB_URL},
    )
    assert nonebot.load_plugin("knowledge") is not None


@pytest.fixture(scope="session", autouse=True)
def deterministic_model_inference():
    from knowledge.embedder import DIMENSION, BgeEmbedder

    def encode(embedder, texts):
        def encode_text(text):
            vector = [0.0] * DIMENSION
            for token in text.lower().split():
                index = int.from_bytes(hashlib.sha256(token.encode()).digest()[:4], "big")
                vector[index % len(vector)] += 1
            if not any(vector):
                vector[0] = 1
            return vector

        return [encode_text(text) for text in texts]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(BgeEmbedder, "_encode_texts", encode)
        yield


@pytest.fixture
def fail_model(monkeypatch):
    import knowledge

    def fail(*, patch=monkeypatch):
        def unavailable(_texts):
            raise OSError("simulated local model failure")

        patch.setattr(knowledge._embedder, "_encode_texts", unavailable)

    return fail


@pytest_asyncio.fixture(scope="session", autouse=True)
async def knowledge_lifecycle():
    from nonebot_plugin_orm import init_orm

    from knowledge import _start_knowledge, _stop_knowledge

    await init_orm()
    await _start_knowledge()
    try:
        yield
    finally:
        await _stop_knowledge()
