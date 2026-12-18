import math

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

import knowledge
from knowledge.embedder import DIMENSION, MODEL_ID, MODEL_REVISION, normalize_embeddings
from knowledge.errors import EmbeddingValidationError


@given(
    st.lists(st.floats(-1e300, 1e300, allow_nan=False, allow_infinity=False), max_size=30),
    st.sampled_from([-1.7e308, -1e-6, 1e-6, 1.7e308]),
)
@example([1.7e308], 1.7e308)
def test_normalized_vector_has_unit_norm_without_overflow(values, anchor) -> None:
    vec = [anchor, *values]
    [normalized] = normalize_embeddings([vec], expected_count=1, dimension=len(vec))
    assert len(normalized) == len(vec)
    assert math.hypot(*normalized) == pytest.approx(1.0)
    assert math.copysign(1, normalized[0]) == math.copysign(1, anchor)


@pytest.mark.parametrize(
    "vectors", [[[math.inf, 0]], [[math.nan, 0]], [[1e-12, 0]], [[0, 0]], [[1]], []]
)
def test_invalid_local_model_output_is_rejected(vectors) -> None:
    with pytest.raises(EmbeddingValidationError):
        normalize_embeddings(vectors, expected_count=1, dimension=2)


async def test_only_the_pinned_bge_model_is_supported() -> None:
    result = await knowledge.check_model()
    assert result is not None
    assert (result.model, result.available, result.dimension) == (MODEL_ID, True, DIMENSION)
    assert not hasattr(knowledge, "EmbeddingModel")
    assert "knowledge_embedding_model" not in knowledge.Config.model_fields


async def test_stored_model_mismatch_requires_an_explicit_rebuild() -> None:
    from nonebot_plugin_orm import get_session

    from knowledge.errors import InvalidOperationError
    from knowledge.storage.tables import IndexMeta

    slug = "legacy-embedding-space"
    await knowledge.create_kb(slug)
    doc = await knowledge.add_document(
        slug,
        title="Guide",
        chunks=[
            knowledge.ChunkInput(content="Check DNS"),
        ],
    )
    original = await knowledge.list_chunks(slug, doc.id)
    async with get_session() as session, session.begin():
        meta = await session.get(IndexMeta, 1)
        assert meta is not None
        meta.revision = "old"
    try:
        with pytest.raises(InvalidOperationError, match="rebuild_kb"):
            await knowledge.search("Check DNS", kb_slugs=[slug])
        with pytest.raises(InvalidOperationError, match="rebuild_kb"):
            await knowledge.update_document(
                slug,
                doc.id,
                chunks=[
                    knowledge.ChunkInput(content="Replacement"),
                ],
            )
        with pytest.raises(InvalidOperationError, match="rebuild_kb"):
            await knowledge.rebuild_kb(slug, wait=True)
    finally:
        async with get_session() as session, session.begin():
            meta = await session.get(IndexMeta, 1)
            assert meta is not None
            meta.revision = MODEL_REVISION

    assert await knowledge.list_chunks(slug, doc.id) == original
    result = await knowledge.search("Check DNS", kb_slugs=[slug])
    assert [hit.chunk_id for hit in result.hits] == [original[0].chunk_id]
