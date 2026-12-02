import json
from importlib import resources
from pathlib import Path
from typing import Any

from nonebot import require

require("nonebot_plugin_localstore")

import nonebot_plugin_localstore as store

from .config import plugin_config

BASE_LOCALE = "en"


def _resolve_custom_locale_dir() -> Path | None:
    if plugin_config.knowledge_locale_dir is not None:
        return plugin_config.knowledge_locale_dir
    try:
        return store.get_plugin_config_dir() / "locales"
    except RuntimeError:
        return None


class I18nManager:
    """Standalone JSON locale loader with custom directory overrides and English fallback."""

    def __init__(self, default_locale: str = "zh-CN", custom_dir: Path | None = None) -> None:
        self._default_locale = default_locale
        self._custom_dir = custom_dir
        self._catalogs: dict[str, dict[str, Any]] = {}
        self.reload()

    @property
    def default_locale(self) -> str:
        return self._default_locale

    def set_locale(self, locale: str) -> None:
        self._default_locale = locale

    def reload(self) -> None:
        self._catalogs.clear()
        pkg_root = resources.files("knowledge.locales")
        for item in pkg_root.iterdir():
            if item.name.endswith(".json"):
                lang = item.name[:-5]
                data = json.loads(item.read_text(encoding="utf-8"))
                self._catalogs[lang] = self._flatten(data)

        if self._custom_dir and self._custom_dir.is_dir():
            for path in self._custom_dir.glob("*.json"):
                lang = path.stem
                override = self._flatten(json.loads(path.read_text(encoding="utf-8")))
                self._catalogs.setdefault(lang, {}).update(override)

    def register_locale(self, locale: str, messages: dict[str, Any]) -> None:
        self._catalogs.setdefault(locale, {}).update(self._flatten(messages))

    @staticmethod
    def _flatten(node: dict[str, Any], prefix: str = "") -> dict[str, Any]:
        flat: dict[str, Any] = {}
        for key, value in node.items():
            full_key = f"{prefix}.{key}" if prefix else key
            if isinstance(value, dict):
                flat.update(I18nManager._flatten(value, full_key))
            else:
                flat[full_key] = value
        return flat

    def resolve(self, key: str, *, locale: str | None = None) -> Any:
        lang = locale or self._default_locale
        if lang in self._catalogs and key in self._catalogs[lang]:
            return self._catalogs[lang][key]
        if key in self._catalogs.get(BASE_LOCALE, {}):
            return self._catalogs[BASE_LOCALE][key]
        return key

    def t(self, key: str, *, locale: str | None = None, **kwargs: Any) -> str:
        template = self.resolve(key, locale=locale)
        if not isinstance(template, str):
            return str(template)
        return template.format(**kwargs) if kwargs else template

    def t_list(self, key: str, *, locale: str | None = None) -> list[str]:
        val = self.resolve(key, locale=locale)
        return [str(x) for x in val] if isinstance(val, list) else []


i18n = I18nManager(
    default_locale=plugin_config.knowledge_locale,
    custom_dir=_resolve_custom_locale_dir(),
)
t = i18n.t
t_list = i18n.t_list
