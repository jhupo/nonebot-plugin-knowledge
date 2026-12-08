import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PKG_DIR = ROOT / "src" / "knowledge"
TESTS_DIR = ROOT / "tests"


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


def test_package_exports_documented_symbols() -> None:
    import knowledge
    from knowledge.errors import KnowledgeError

    assert knowledge.KnowledgeError is KnowledgeError
    assert all(hasattr(knowledge, name) for name in knowledge.__all__)
