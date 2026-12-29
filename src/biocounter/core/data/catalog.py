"""Dataset catalog: read schema-v2 solutions or translate v1 via an explicit codec."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterator, Mapping

from ..errors import DatasetError
from .layout import (
    DatasetLayout,
    ImageDirRef,
    SolutionRef,
    iter_image_dirs,
    iter_solution_files,
    relative_posix,
    resolve_layout,
)
from .models import (
    GT_QUALITY_VALUES,
    LAYOUT_NAME,
    SCHEMA_VERSION,
    DatasetException,
    DatasetManifest,
    FileIntegrity,
    ImageFileSpec,
    SolutionRecord,
    StandardField,
    StandardImage,
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _require_mapping(value: Any, *, path: Path, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise DatasetError(
            f"{path}: expected JSON object for {label}, got {type(value).__name__}"
        )
    return value


def _require_str(value: Any, *, path: Path, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise DatasetError(f"{path}: expected non-empty string for {label}")
    return value


def _optional_int(value: Any, *, path: Path, label: str) -> int | None:
    if value is None:
        return None
    if not _is_int(value) or value < 0:
        raise DatasetError(f"{path}: expected non-negative integer for {label}")
    return int(value)


def _optional_str(value: Any, *, path: Path, label: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise DatasetError(f"{path}: expected string for {label}")
    return value


def _parse_image_spec(raw: Any, *, path: Path) -> ImageFileSpec:
    data = _require_mapping(raw, path=path, label="images[]")
    file = _require_str(data.get("file"), path=path, label="images[].file")
    role = _require_str(data.get("role"), path=path, label="images[].role")
    channel = _optional_str(data.get("channel"), path=path, label="images[].channel")
    size = data.get("size")
    if not _is_int(size) or size < 0:
        raise DatasetError(f"{path}: images[].size must be a non-negative integer")
    sha256 = _require_str(data.get("sha256"), path=path, label="images[].sha256")
    return ImageFileSpec(
        file=file,
        role=role,
        channel=channel,
        size=int(size),
        sha256=sha256,
        width=_optional_int(data.get("width"), path=path, label="images[].width"),
        height=_optional_int(data.get("height"), path=path, label="images[].height"),
        format=_optional_str(data.get("format"), path=path, label="images[].format"),
        mode=_optional_str(data.get("mode"), path=path, label="images[].mode"),
    )


def parse_solution_v2(raw: Any, *, path: Path) -> SolutionRecord:
    data = _require_mapping(raw, path=path, label="solution")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError(
            f"{path}: expected schema_version {SCHEMA_VERSION}, "
            f"got {data.get('schema_version')!r}"
        )
    layout = data.get("layout")
    if layout is not None and layout != LAYOUT_NAME:
        raise DatasetError(
            f"{path}: expected layout {LAYOUT_NAME!r}, got {layout!r}"
        )
    profile = _require_str(data.get("profile"), path=path, label="profile")
    experiment = _require_str(data.get("experiment"), path=path, label="experiment")
    group = _require_str(data.get("group"), path=path, label="group")
    image_id = _require_str(data.get("image_id"), path=path, label="image_id")
    sample_id = _require_str(data.get("sample_id"), path=path, label="sample_id")
    metadata = _require_mapping(data.get("metadata"), path=path, label="metadata")
    counts_raw = _require_mapping(data.get("counts"), path=path, label="counts")
    counts: dict[str, int | None] = {}
    for key, value in counts_raw.items():
        if not isinstance(key, str):
            raise DatasetError(f"{path}: counts keys must be strings")
        if value is not None and not _is_int(value):
            raise DatasetError(f"{path}: counts[{key!r}] must be int or null")
        counts[key] = None if value is None else int(value)
    gt_quality = data.get("gt_quality")
    if gt_quality not in GT_QUALITY_VALUES:
        raise DatasetError(
            f"{path}: gt_quality must be one of {GT_QUALITY_VALUES}, got {gt_quality!r}"
        )
    quality_reasons_raw = data.get("quality_reasons", [])
    if not isinstance(quality_reasons_raw, list) or not all(
        isinstance(item, str) for item in quality_reasons_raw
    ):
        raise DatasetError(f"{path}: quality_reasons must be a list of strings")
    warnings_raw = data.get("warnings", [])
    if not isinstance(warnings_raw, list) or not all(
        isinstance(item, str) for item in warnings_raw
    ):
        raise DatasetError(f"{path}: warnings must be a list of strings")
    images_raw = data.get("images")
    if not isinstance(images_raw, list) or not images_raw:
        raise DatasetError(f"{path}: images must be a non-empty list")
    images = tuple(_parse_image_spec(item, path=path) for item in images_raw)
    provenance = data.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise DatasetError(f"{path}: provenance must be a JSON object")
    profile_data = data.get("profile_data", {})
    if not isinstance(profile_data, Mapping):
        raise DatasetError(f"{path}: profile_data must be a JSON object")
    return SolutionRecord(
        profile=profile,
        experiment=experiment,
        group=group,
        image_id=image_id,
        sample_id=sample_id,
        metadata=dict(metadata),
        counts=counts,
        gt_quality=gt_quality,
        quality_reasons=tuple(quality_reasons_raw),
        warnings=tuple(warnings_raw),
        images=images,
        provenance=dict(provenance),
        profile_data=dict(profile_data),
    )


def parse_manifest_v2(raw: Any, *, path: Path) -> DatasetManifest:
    data = _require_mapping(raw, path=path, label="manifest")
    if data.get("schema_version") != SCHEMA_VERSION:
        raise DatasetError(
            f"{path}: expected manifest schema_version {SCHEMA_VERSION}, "
            f"got {data.get('schema_version')!r}"
        )
    if data.get("layout") != LAYOUT_NAME:
        raise DatasetError(
            f"{path}: expected manifest layout {LAYOUT_NAME!r}, "
            f"got {data.get('layout')!r}"
        )
    profile = _require_str(data.get("profile"), path=path, label="profile")
    experiments = _require_mapping(
        data.get("experiments"), path=path, label="experiments"
    )
    totals = _require_mapping(data.get("totals", {}), path=path, label="totals")
    inventory_raw = data.get("inventory", [])
    if not isinstance(inventory_raw, list):
        raise DatasetError(f"{path}: inventory must be a list")
    inventory: list[FileIntegrity] = []
    for entry in inventory_raw:
        item = _require_mapping(entry, path=path, label="inventory[]")
        item_path = _require_str(item.get("path"), path=path, label="inventory[].path")
        item_size = item.get("size")
        if not _is_int(item_size) or item_size < 0:
            raise DatasetError(f"{path}: inventory[].size must be a non-negative integer")
        item_sha = _require_str(
            item.get("sha256"), path=path, label="inventory[].sha256"
        )
        inventory.append(
            FileIntegrity(path=item_path, size=int(item_size), sha256=item_sha)
        )
    exceptions_raw = data.get("exceptions", [])
    if not isinstance(exceptions_raw, list):
        raise DatasetError(f"{path}: exceptions must be a list")
    exceptions: list[DatasetException] = []
    for entry in exceptions_raw:
        item = _require_mapping(entry, path=path, label="exceptions[]")
        exceptions.append(
            DatasetException(
                code=_require_str(item.get("code"), path=path, label="exceptions[].code"),
                target=_require_str(
                    item.get("target"), path=path, label="exceptions[].target"
                ),
                reason=_require_str(
                    item.get("reason"), path=path, label="exceptions[].reason"
                ),
                provenance=item.get("provenance"),
            )
        )
    provenance = data.get("provenance", {})
    if not isinstance(provenance, Mapping):
        raise DatasetError(f"{path}: provenance must be a JSON object")
    return DatasetManifest(
        schema_version=SCHEMA_VERSION,
        layout=LAYOUT_NAME,
        profile=profile,
        experiments=dict(experiments),
        totals={str(k): int(v) for k, v in totals.items()} if all(
            _is_int(v) for v in totals.values()
        ) else dict(totals),
        inventory=tuple(inventory),
        exceptions=tuple(exceptions),
        provenance=dict(provenance),
    )


def _load_json(path: Path) -> Any:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise DatasetError(f"Missing dataset file: {path}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Could not read JSON file {path}: {exc}") from exc


class StandardDataset:
    """Read-only catalog over a standardized dataset tree."""

    def __init__(
        self,
        root: Path,
        *,
        layout: DatasetLayout,
        profile: Any,
        manifest: DatasetManifest,
        legacy_codec: Any = None,
    ) -> None:
        self.root = Path(root)
        self.layout = layout
        self.profile = profile
        self.manifest = manifest
        self.legacy_codec = legacy_codec
        self._solution_by_key: dict[tuple[str, str, str], SolutionRecord] | None = None
        self._sample_index: dict[str, tuple[str, str, str]] | None = None

    def _load_solution(self, ref: SolutionRef) -> SolutionRecord:
        raw = _load_json(ref.path)
        if not isinstance(raw, Mapping):
            raise DatasetError(f"{ref.path}: expected a JSON object")
        schema_version = raw.get("schema_version")
        if schema_version == SCHEMA_VERSION:
            record = parse_solution_v2(raw, path=ref.path)
        else:
            if self.legacy_codec is None:
                raise DatasetError(
                    f"Legacy schema solution at {ref.path} requires an explicit legacy "
                    f"codec (pass legacy_codec=... to open_dataset); "
                    f"schema_version={schema_version!r}. Run migrate_v1_to_v2 first."
                )
            if not self.legacy_codec.can_handle(raw, path=ref.path):
                raise DatasetError(
                    f"Legacy codec {getattr(self.legacy_codec, 'codec_id', '?')!r} "
                    f"cannot handle solution at {ref.path}"
                )
            record = self.legacy_codec.upgrade_v1_solution(raw, path=ref.path)
            if not isinstance(record, SolutionRecord):
                raise DatasetError(
                    f"Legacy codec returned {type(record).__name__}, expected SolutionRecord"
                )
        if record.profile != self.profile.profile_id:
            raise DatasetError(
                f"{ref.path}: solution profile {record.profile!r} does not match "
                f"requested profile {self.profile.profile_id!r}"
            )
        return record

    def _ensure_solutions(self) -> None:
        if self._solution_by_key is not None:
            return
        by_key: dict[tuple[str, str, str], SolutionRecord] = {}
        by_sample: dict[str, tuple[str, str, str]] = {}
        for ref in iter_solution_files(self.layout):
            record = self._load_solution(ref)
            key = (ref.experiment, ref.group, ref.image_id)
            if key in by_key:
                raise DatasetError(
                    f"Duplicate solution for {ref.experiment}/{ref.group}/{ref.image_id}"
                )
            by_key[key] = record
            if record.sample_id in by_sample:
                raise DatasetError(
                    f"Duplicate sample_id {record.sample_id!r} in solutions"
                )
            by_sample[record.sample_id] = key
        self._solution_by_key = by_key
        self._sample_index = by_sample

    def _field_images(
        self,
        ref: ImageDirRef,
        record: SolutionRecord | None,
    ) -> tuple[StandardImage, ...]:
        if record is not None:
            images: list[StandardImage] = []
            for spec in record.images:
                path = ref.path / spec.file
                if not path.is_file():
                    raise DatasetError(
                        f"Image listed in solution for {record.sample_id!r} is missing: {path}"
                    )
                images.append(
                    StandardImage(
                        file=spec.file,
                        path=path,
                        role=spec.role,
                        channel=spec.channel,
                        size=spec.size,
                        sha256=spec.sha256,
                    )
                )
            return tuple(images)
        images = []
        for path in sorted(ref.path.iterdir()):
            if path.is_file():
                images.append(
                    StandardImage(
                        file=path.name,
                        path=path,
                        role=None,
                        channel=None,
                        size=int(path.stat().st_size),
                        sha256=None,
                    )
                )
        return tuple(images)

    def iter_fields(self) -> Iterator[StandardField]:
        self._ensure_solutions()
        assert self._solution_by_key is not None
        image_dirs = {ref.rel_parts: ref for ref in iter_image_dirs(self.layout)}
        keys = set(image_dirs)
        for experiment, group, image_id in self._solution_by_key:
            keys.add((experiment, *group.split("/"), image_id))
        for parts in sorted(keys):
            experiment, image_id = parts[0], parts[-1]
            group = "/".join(parts[1:-1])
            ref = image_dirs.get(parts)
            if ref is None:
                ref = ImageDirRef(
                    experiment=experiment,
                    group=group,
                    image_id=image_id,
                    rel_parts=tuple(parts),
                    path=self.layout.images_root / experiment / group / image_id,
                )
            record = self._solution_by_key.get((experiment, group, image_id))
            sample_id = (
                record.sample_id
                if record is not None
                else f"{experiment}/{group}/{image_id}"
            )
            yield StandardField(
                sample_id=sample_id,
                experiment=experiment,
                group=group,
                image_id=image_id,
                image_dir=ref.path,
                images=self._field_images(ref, record),
                metadata=dict(record.metadata) if record is not None else {},
                solution=record,
            )

    def load_solution(self, sample_id: str) -> SolutionRecord:
        self._ensure_solutions()
        assert self._solution_by_key is not None
        assert self._sample_index is not None
        if sample_id in self._sample_index:
            return self._solution_by_key[self._sample_index[sample_id]]
        parts = sample_id.split("/")
        if len(parts) >= 3:
            key = (parts[0], "/".join(parts[1:-1]), parts[-1])
            if key in self._solution_by_key:
                return self._solution_by_key[key]
        raise DatasetError(f"No solution found for sample_id {sample_id!r}")


def _load_manifest(
    layout: DatasetLayout,
    *,
    profile: Any,
    legacy_codec: Any,
) -> DatasetManifest:
    manifest_path = layout.manifest_path
    if not manifest_path.is_file():
        raise DatasetError(
            f"Missing dataset manifest {manifest_path}; not a standardized dataset root"
        )
    raw = _load_json(manifest_path)
    if not isinstance(raw, Mapping):
        raise DatasetError(f"{manifest_path}: expected a JSON object")
    schema_version = raw.get("schema_version")
    if schema_version == SCHEMA_VERSION:
        manifest = parse_manifest_v2(raw, path=manifest_path)
    else:
        if legacy_codec is None:
            raise DatasetError(
                f"Legacy schema manifest at {manifest_path} requires an explicit legacy "
                f"codec (pass legacy_codec=... to open_dataset); "
                f"schema_version={schema_version!r}. Run migrate_v1_to_v2 first."
            )
        if not legacy_codec.can_handle(raw, path=manifest_path):
            raise DatasetError(
                f"Legacy codec {getattr(legacy_codec, 'codec_id', '?')!r} "
                f"cannot handle manifest at {manifest_path}"
            )
        manifest = legacy_codec.upgrade_v1_manifest(raw, root=layout.root)
        if not isinstance(manifest, DatasetManifest):
            raise DatasetError(
                f"Legacy codec returned {type(manifest).__name__}, expected DatasetManifest"
            )
    if manifest.profile != profile.profile_id:
        raise DatasetError(
            f"{manifest_path}: manifest profile {manifest.profile!r} does not match "
            f"requested profile {profile.profile_id!r}"
        )
    return manifest


def open_dataset(
    root: str | Path,
    *,
    profile: Any,
    legacy_codec: Any = None,
) -> StandardDataset:
    """Open a standardized dataset catalog without importing any profile module."""
    layout = resolve_layout(root)
    if not layout.root.is_dir():
        raise DatasetError(f"Dataset root does not exist: {layout.root}")
    manifest = _load_manifest(
        layout, profile=profile, legacy_codec=legacy_codec
    )
    return StandardDataset(
        layout.root,
        layout=layout,
        profile=profile,
        manifest=manifest,
        legacy_codec=legacy_codec,
    )
