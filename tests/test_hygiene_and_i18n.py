import ast
import json
from pathlib import Path

from knowledge.i18n import I18nManager

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "src" / "knowledge"
TESTS_DIR = ROOT / "tests"


def _flatten_keys(data: dict, prefix: str = "") -> set[str]:
    keys: set[str] = set()
    for k, v in data.items():
        full = f"{prefix}.{k}" if prefix else k
        if isinstance(v, dict):
            keys |= _flatten_keys(v, full)
        else:
            keys.add(full)
    return keys


def test_all_python_sources_are_pure_ascii() -> None:
    for directory in (PKG_DIR, TESTS_DIR):
        for py_file in directory.rglob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            assert content.isascii(), f"Non-ASCII characters found in {py_file}"
            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    assert not node.name.lstrip("_").startswith("build_"), (
                        f"Forbidden build_* function '{node.name}' found in {py_file}"
                    )
                if directory == PKG_DIR and isinstance(node, ast.Global):
                    raise AssertionError(f"Forbidden 'global' statement found in {py_file}")


def test_locale_key_parity() -> None:
    locales_dir = PKG_DIR / "locales"
    en_data = json.loads((locales_dir / "en.json").read_text(encoding="utf-8"))
    zh_data = json.loads((locales_dir / "zh-CN.json").read_text(encoding="utf-8"))

    en_keys = _flatten_keys(en_data)
    zh_keys = _flatten_keys(zh_data)
    assert en_keys == zh_keys, f"Key mismatch: en-zh={en_keys - zh_keys}, zh-en={zh_keys - en_keys}"


def test_i18n_fallback_and_custom_override(tmp_path: Path) -> None:
    override_file = tmp_path / "en.json"
    override_file.write_text(
        json.dumps({"reply": {"kb_list_empty": "Custom empty list"}}),
        encoding="utf-8",
    )
    mgr = I18nManager(default_locale="en", custom_dir=tmp_path)
    assert mgr.t("reply.kb_list_empty") == "Custom empty list"
    assert mgr.t("error.kb_not_found", slug="it") == "Knowledge base 'it' does not exist."
    # Unknown locale falls back cleanly to English.
    assert mgr.t("error.kb_not_found", locale="fr-FR", slug="hr") == (
        "Knowledge base 'hr' does not exist."
    )
