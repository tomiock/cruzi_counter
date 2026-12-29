"""Generic layout resolution, traversal and hashing helpers for datasets."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
from typing import Iterator

from .models import FileIntegrity


@dataclass(frozen=True)
class DatasetLayout:
    root: Path
    images_root: Path
    solutions_root: Path
    manifest_path: Path
    image_scope: tuple[str, ...] = ()


@dataclass(frozen=True)
class ImageDirRef:
    experiment: str
    group: str
    image_id: str
    rel_parts: tuple[str, ...]
    path: Path


@dataclass(frozen=True)
class SolutionRef:
    experiment: str
    group: str
    image_id: str
    rel_parts: tuple[str, ...]
    path: Path


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_size(path: Path) -> int:
    return int(Path(path).stat().st_size)


def relative_posix(root: Path, path: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()


def file_integrity(root: Path, path: Path) -> FileIntegrity:
    return FileIntegrity(
        path=relative_posix(root, path),
        size=file_size(path),
        sha256=sha256_file(path),
    )


def resolve_layout(path: str | Path) -> DatasetLayout:
    """Resolve a standard dataset root or an ``images/`` / ``solutions/`` subroot."""
    raw = Path(path)
    resolved = raw.resolve()
    root = resolved
    scope: tuple[str, ...] = ()
    if resolved.name == "images" and resolved.is_dir():
        root = resolved.parent
    elif resolved.name == "solutions" and resolved.is_dir():
        root = resolved.parent
    elif resolved.is_dir() and not (
        (resolved / "images").is_dir() or (resolved / "solutions").is_dir()
    ):
        for parent in resolved.parents:
            if parent.name == "images":
                root = parent.parent
                try:
                    scope = resolved.relative_to(parent).parts
                except ValueError:
                    scope = ()
                break
            if parent.name == "solutions":
                root = parent.parent
                break
    elif not resolved.exists():
        for parent in resolved.parents:
            if parent.name == "images":
                root = parent.parent
                try:
                    scope = resolved.relative_to(parent).parts
                except ValueError:
                    scope = ()
                break
            if parent.name == "solutions":
                root = parent.parent
                break
    return DatasetLayout(
        root=root,
        images_root=root / "images",
        solutions_root=root / "solutions",
        manifest_path=root / "manifest.json",
        image_scope=tuple(scope),
    )


def iter_image_dirs(layout: DatasetLayout) -> Iterator[ImageDirRef]:
    if not layout.images_root.is_dir():
        return
    refs: list[ImageDirRef] = []
    for dirpath, dirnames, filenames in os.walk(layout.images_root):
        dirnames.sort()
        if not filenames:
            continue
        path = Path(dirpath)
        rel = path.relative_to(layout.images_root)
        if len(rel.parts) < 3:
            continue
        if layout.image_scope and rel.parts[: len(layout.image_scope)] != layout.image_scope:
            continue
        parts = rel.parts
        refs.append(
            ImageDirRef(
                experiment=parts[0],
                group="/".join(parts[1:-1]),
                image_id=parts[-1],
                rel_parts=tuple(parts),
                path=path,
            )
        )
    refs.sort(key=lambda item: item.rel_parts)
    yield from refs


def iter_solution_files(layout: DatasetLayout) -> Iterator[SolutionRef]:
    if not layout.solutions_root.is_dir():
        return
    refs: list[SolutionRef] = []
    for path in sorted(layout.solutions_root.rglob("*.json")):
        if not path.is_file():
            continue
        rel = path.relative_to(layout.solutions_root)
        if len(rel.parts) < 3:
            continue
        parts = rel.parts
        if layout.image_scope and not (
            parts[: len(layout.image_scope)] == layout.image_scope
            or parts[0] in layout.image_scope
        ):
            continue
        refs.append(
            SolutionRef(
                experiment=parts[0],
                group="/".join(parts[1:-1]),
                image_id=path.stem,
                rel_parts=tuple(parts),
                path=path,
            )
        )
    yield from refs


def iter_data_files(root: Path) -> Iterator[Path]:
    root = Path(root)
    for name in ("images", "solutions"):
        base = root / name
        if not base.is_dir():
            continue
        for path in sorted(base.rglob("*")):
            if path.is_file():
                yield path


def collect_inventory(root: Path) -> tuple[FileIntegrity, ...]:
    root = Path(root)
    return tuple(
        file_integrity(root, path)
        for path in iter_data_files(root)
    )


def data_root_rel(path: Path, root: Path) -> str:
    return Path(path).resolve().relative_to(Path(root).resolve()).as_posix()
