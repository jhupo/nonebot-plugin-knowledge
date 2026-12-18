"""Public, transaction-bound vector extension contract."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from nonebot.utils import resolve_dot_notation
from sqlalchemy.ext.asyncio import AsyncConnection

from .embedder import DIMENSION
from .errors import StorageCapabilityError, VectorExtensionNotEnabledError
from .i18n import Lang
from .storage.tables import IndexVersion


@dataclass(frozen=True, slots=True)
class VectorIndex:
    """Persistent identity and encoding of a single version, not deployment defaults."""

    id: int
    kb_id: int
    dimension: int
    encoding: str


@dataclass(frozen=True, slots=True)
class VectorRow:
    """A normalized embedding keyed by index entry, not by source text chunk."""

    entry_id: int
    doc_id: int
    vector: Sequence[float]


@dataclass(frozen=True, slots=True)
class ScoredEntry:
    """One matching entry and its cosine similarity (higher is better)."""

    entry_id: int
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Use only the supplied connection. Never close, commit or roll it back."""

    name: str
    encodings: frozenset[str]

    async def initialize(self, connection: AsyncConnection) -> None: ...
    async def check_health(self, connection: AsyncConnection) -> tuple[bool, str]: ...
    async def create_index(self, connection: AsyncConnection, index: VectorIndex) -> None: ...
    async def drop_index(self, connection: AsyncConnection, index: VectorIndex) -> None: ...
    async def write(self, connection: AsyncConnection, index: VectorIndex, rows: Sequence[VectorRow]) -> None: ...
    async def delete(self, connection: AsyncConnection, index: VectorIndex, entry_ids: Sequence[int]) -> None: ...
    async def search(
        self,
        connection: AsyncConnection,
        index: VectorIndex,
        vector: Sequence[float],
        *,
        limit: int,
        doc_ids: Sequence[int] | None = None,
    ) -> list[ScoredEntry]: ...


def load_store(path: str | None) -> VectorStore | None:
    if path is None:
        return None
    if path.startswith("@"):
        path = f"knowledge.builtins.extensions.{path[1:]}"
    try:
        factory = resolve_dot_notation(path, "__extension__")
    except (ImportError, AttributeError) as exc:
        raise StorageCapabilityError(Lang.nbp_knowledge.vector.invalid(path=path)) from exc
    if not callable(factory):
        raise StorageCapabilityError(Lang.nbp_knowledge.vector.invalid(path=path))
    store = factory()
    if (
        not isinstance(store, VectorStore)
        or not isinstance(store.name, str)
        or not store.name.strip()
        or len(store.name) > 128
        or not isinstance(store.encodings, frozenset)
        or not store.encodings
        or any(not isinstance(item, str) or not 1 <= len(item) <= 64 for item in store.encodings)
    ):
        raise StorageCapabilityError(Lang.nbp_knowledge.vector.invalid(path=path))
    return store


def require_store() -> VectorStore:
    if store is None:
        raise VectorExtensionNotEnabledError()
    return store


def index_for(version: IndexVersion) -> VectorIndex:
    backend = require_store()
    if version.extension != backend.name or version.encoding not in backend.encodings:
        raise StorageCapabilityError(Lang.nbp_knowledge.vector.owner(name=version.extension, encoding=version.encoding))
    return VectorIndex(version.id, version.kb_id, DIMENSION, version.encoding)


store: VectorStore | None = None
