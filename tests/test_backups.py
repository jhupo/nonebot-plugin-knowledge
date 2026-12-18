import json

import pytest

import knowledge as kb
from knowledge.errors import (
    EmbedderUnavailableError,
    InvalidOperationError,
    KBAlreadyExistsError,
)
from knowledge.i18n import Lang


def _base(slug: str) -> dict:
    return {
        "slug": slug,
        "name": "Support",
        "description": "Troubleshooting",
        "status": "archived",
        "metadata": {"team": "support"},
        "documents": [
            {
                "source_uri": "guide",
                "title": "Guide",
                "metadata": {"revision": 2},
                "chunks": [
                    {"content": "Connect first", "section_path": "Setup", "page_no": 1},
                    {"content": "Check DNS", "section_path": "Fix", "page_no": 2},
                ],
            }
        ],
    }


def _write(path, *bases: dict, version: int = 2) -> None:
    path.write_text(json.dumps({"version": version, "knowledge_bases": bases}), encoding="utf-8")


async def test_archive_roundtrip_preserves_content_status_and_metadata(tmp_path) -> None:
    path = tmp_path / "backup.json"
    original = _base("backup-roundtrip")
    _write(path, original)
    assert await kb.import_archive(path) == (1, 1)
    with pytest.raises(KBAlreadyExistsError):
        await kb.import_archive(path)

    await kb.export_archive(path)
    exported = json.loads(path.read_text(encoding="utf-8"))
    assert exported["version"] == 2
    assert original in exported["knowledge_bases"]

    await kb.delete_kb(original["slug"], purge=True)
    _write(path, original)
    await kb.import_archive(path)
    restored = await kb.restore_kb(original["slug"])
    assert restored.status == "active"
    assert restored.metadata == original["metadata"]
    result = await kb.search("Check DNS", kb_slugs=[restored.slug], top_k=1)
    assert [(hit.content, hit.section_path, hit.page_no) for hit in result.hits] == [
        ("Check DNS", "Fix", 2)
    ]


async def test_archive_rejects_old_format_and_validates_every_base(tmp_path) -> None:
    path = tmp_path / "invalid.json"
    slug = "backup-validation"
    _write(path, _base(slug), version=1)
    with pytest.raises(InvalidOperationError):
        await kb.import_archive(path)
    _write(path, _base(slug), _base(slug))
    with pytest.raises(InvalidOperationError) as error:
        await kb.import_archive(path)
    assert str(error.value) == Lang.nbp_knowledge.archive.invalid_slug(slug=slug)
    assert await kb.get_kb(slug) is None


async def test_archive_rolls_back_every_base_on_embedding_failure(
    tmp_path, monkeypatch, fail_model
) -> None:
    path = tmp_path / "failed.json"
    good = _base("backup-transaction-a")
    bad = _base("backup-transaction-b")
    _write(path, good, bad)
    with monkeypatch.context() as scoped:
        fail_model(patch=scoped)
        with pytest.raises(EmbedderUnavailableError):
            await kb.import_archive(path)
    assert await kb.get_kb(good["slug"]) is None
    assert await kb.get_kb(bad["slug"]) is None

    _write(path, good)
    assert await kb.import_archive(path) == (1, 1)


async def test_archive_collision_rolls_back_new_bases(tmp_path) -> None:
    path = tmp_path / "collision.json"
    existing = "backup-collision-z"
    await kb.create_kb(existing, description="Original")
    new = _base("backup-collision-a")
    _write(path, new, _base(existing))
    with pytest.raises(KBAlreadyExistsError):
        await kb.import_archive(path)
    assert await kb.get_kb(new["slug"]) is None
    assert (await kb.get_kb(existing)).description == "Original"


async def test_failed_export_preserves_existing_backup(tmp_path, monkeypatch):
    path = tmp_path / "backup.json"
    path.write_bytes(b"original")

    def fail_replace(self, target):
        assert self.parent == target.parent
        raise OSError("replacement failed")

    monkeypatch.setattr(type(path), "replace", fail_replace)
    with pytest.raises(OSError, match="replacement failed"):
        await kb.export_archive(path)
    assert path.read_bytes() == b"original"
    assert list(tmp_path.iterdir()) == [path]
