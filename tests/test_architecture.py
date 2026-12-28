"""Architecture guards for the Biocounter package layout (Phase 1)."""

from __future__ import annotations

import ast
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_ROOT = REPO_ROOT / "src" / "biocounter"

IGNORED_DIRS = {
    ".git",
    ".venv",
    ".venv-build",
    ".scratch",
    ".codegraph",
    ".pytest_cache",
    "__pycache__",
    "build",
    "dist",
}
QT_ALLOWED_MODULES = {
    "gui.py",
    "review_editor.py",
    "review_canvas.py",
    "radial_menu.py",
}
QT_PREFIXES = ("PySide6", "PyQt5", "PyQt6")


def _iter_python_files(root: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(root.rglob("*.py")):
        relative = path.relative_to(root)
        if any(part in IGNORED_DIRS for part in relative.parts):
            continue
        files.append(path)
    return files


def _imported_modules(path: Path) -> list[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    modules: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            modules.append(node.module)
    return modules


def test_no_legacy_cruzi_counter_imports() -> None:
    violations: list[str] = []
    for path in _iter_python_files(REPO_ROOT):
        for module in _imported_modules(path):
            if module == "cruzi_counter" or module.startswith("cruzi_counter."):
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []


def test_qt_imports_stay_in_ui_modules() -> None:
    violations: list[str] = []
    for path in _iter_python_files(SRC_ROOT):
        relative = path.relative_to(SRC_ROOT)
        if len(relative.parts) == 1 and relative.name in QT_ALLOWED_MODULES:
            continue
        for module in _imported_modules(path):
            if module.startswith(QT_PREFIXES):
                violations.append(f"{path.relative_to(REPO_ROOT)} imports {module}")
    assert violations == []
