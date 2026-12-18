import importlib
import json
from pathlib import Path
from string import Formatter

import pytest
from tarina.lang import lang
from tarina.lang.model import generate_model

import knowledge as kb
from knowledge import i18n
from knowledge.errors import InvalidOperationError, JobNotFoundError


@pytest.fixture
def host_locale():
    original = lang.current
    try:
        yield
    finally:
        lang.select(original)


def test_catalog_load_preserves_host_locale(host_locale, monkeypatch):
    lang.select("en-US")
    monkeypatch.setattr(importlib.import_module("tarina.lang"), "get_locale", lambda: "zh_CN")
    importlib.reload(i18n)
    assert lang.current == "en-US"
    assert lang.locales_in("nonebot_plugin_knowledge") == {"en-US", "zh-CN"}


async def test_messages_follow_host_language_without_changing_error_identity(host_locale):
    job_id = "unknown-{id}"
    for locale, expected in (
        ("zh-CN", "\u4efb\u52a1\u300cunknown-{id}\u300d\u4e0d\u5b58\u5728"),
        ("en-US", "Job 'unknown-{id}' not found"),
    ):
        lang.select(locale)
        with pytest.raises(JobNotFoundError) as error:
            await kb.get_job(job_id)
        assert str(error.value) == expected
        assert error.value.code == "job_not_found"
        assert error.value.params == {"job_id": job_id}
        with pytest.raises(InvalidOperationError) as invalid:
            await kb.search("test", top_k=0)
        assert str(invalid.value) == i18n.Lang.nbp_knowledge.validation.top_k(locale)


def test_catalogs_match_template_and_format_fields():
    root = Path(i18n.__file__).parent
    assert (root / "model.py").read_text(encoding="utf-8") == generate_model(root)
    template = json.loads((root / ".template.json").read_text(encoding="utf-8"))
    groups = template["scopes"][0]["types"]
    keys = {(group["subtype"], key) for group in groups for key in group["types"]}
    catalogs = []
    for locale in ("zh-CN", "en-US"):
        data = json.loads((root / f"{locale}.json").read_text(encoding="utf-8"))["nbp-knowledge"]
        assert {(group, key) for group, items in data.items() for key in items} == keys
        fields = {}
        for group, key in keys:
            message = data[group][key]
            assert message.strip()
            assert lang.require("nbp-knowledge", f"{group}.{key}", locale) == message
            fields[group, key] = {name for _, name, _, _ in Formatter().parse(message) if name}
        catalogs.append(fields)
    assert catalogs[0] == catalogs[1]
