"""T. cruzi data adapters (Keyence/Ana) and legacy v1 codec."""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re
from typing import Any, Mapping

from ...core.data import (
    LAYOUT_NAME,
    SCHEMA_VERSION,
    DatasetDraft,
    DatasetException,
    DatasetManifest,
    FieldDraft,
    FileIntegrity,
    GTQuality,
    ImageFileSpec,
    SolutionDraft,
    SolutionRecord,
    SourceImage,
    collect_inventory,
    iter_solution_files,
    resolve_layout,
    sha256_file,
)
from ...core.errors import DatasetError
from .evaluation import LEGACY_GT_KEYS

_CHANNEL_RE = re.compile(r"^(?P<prefix>.+?)_(?P<channel>CH[12])\.tif{1,2}$", re.IGNORECASE)
_NESTED_CHANNEL_RE = re.compile(r"^(?P<channel>CH[12])\.tif{1,2}$", re.IGNORECASE)
_FIELD_RE = re.compile(r"^(?P<timepoint>\d+\s*h[pìi]*|\d+)[_\-\s]+(?P<field>\d+)$", re.IGNORECASE)
_TIMEPOINT_RE = re.compile(r"^\d+hpi$", re.IGNORECASE)

_ANNOTATED_EXCEPTION_REASON = (
    "EXP3 manual workbooks contain only annotated embedded photos with no raw original."
)
_SHARED_IMAGE_REASON = (
    "Annotated EXP3 photo is shared across experimental conditions in the reference package."
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _normalize_timepoint(raw: str) -> str:
    digits = re.match(r"^(\d+)", raw.strip())
    if digits:
        return f"{digits.group(1)}hpi"
    return raw.strip()


def _parse_prefix(prefix: str) -> tuple[str, int]:
    match = _FIELD_RE.match(prefix.strip())
    if match:
        return _normalize_timepoint(match.group("timepoint")), int(match.group("field"))
    num_match = re.search(r"(\d+)$", prefix)
    return "unknown", int(num_match.group(1)) if num_match else 0


def _extract_field_number(label: str) -> int:
    match = re.search(r"(\d+)", label or "")
    return int(match.group(1)) if match else 0


def _is_blocking_reason(reason: str) -> bool:
    lowered = reason.casefold()
    return (
        lowered in ("tripos_not_measured", "missing_tripos", "annotated_only")
        or "mismatch" in lowered
        or "missing" in lowered
    )


def _derive_gt_quality(
    *,
    exact_for_benchmark: bool,
    exclusion_reasons: list[str],
    annotated_only: bool,
) -> tuple[GTQuality, tuple[str, ...]]:
    reasons = [str(r) for r in exclusion_reasons]
    if annotated_only and "annotated_only" not in reasons:
        reasons.append("annotated_only")
    if annotated_only or any(_is_blocking_reason(r) for r in reasons):
        return "excluded", tuple(reasons)
    if exact_for_benchmark:
        return "exact", tuple(reasons)
    if not reasons:
        reasons.append("not_exact_for_benchmark")
    return "approximate", tuple(reasons)


def _map_legacy_counts(
    raw_counts: Mapping[str, Any],
    *,
    legacy_keys: Mapping[str, str],
    context: str,
    fill_missing: bool = False,
) -> dict[str, int | None]:
    mapped: dict[str, int | None] = {}
    for key in raw_counts:
        if key not in legacy_keys:
            raise DatasetError(f"{context}: unknown legacy count key {key!r}")
    for legacy_key, count_id in legacy_keys.items():
        if legacy_key not in raw_counts:
            if fill_missing:
                mapped[count_id] = None
            continue
        value = raw_counts[legacy_key]
        if value is not None and not _is_int(value):
            raise DatasetError(
                f"{context}: legacy count {legacy_key!r} must be int or null, got {type(value).__name__}"
            )
        mapped[count_id] = None if value is None else int(value)
    return mapped


def _legacy_keys_for_profile(profile: Any) -> Mapping[str, str]:
    evaluation = getattr(profile, "evaluation", None)
    keys = getattr(evaluation, "legacy_gt_keys", None)
    if isinstance(keys, Mapping) and keys:
        return keys
    return LEGACY_GT_KEYS


def _has_keyence_tiffs(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    for path in directory.rglob("*"):
        if path.is_file() and (_CHANNEL_RE.match(path.name) or _NESTED_CHANNEL_RE.match(path.name)):
            return True
    return False


def _source_entry(source_id: str, path: Path, adapter_id: str) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "id": source_id,
        "path": str(path),
        "adapter": adapter_id,
    }
    if path.is_file():
        entry["size"] = int(path.stat().st_size)
        entry["sha256"] = sha256_file(path)
    return entry


def _channel_id_from_filename(name: str) -> str | None:
    match = _NESTED_CHANNEL_RE.match(name) or _CHANNEL_RE.match(name)
    if not match:
        return None
    return match.group("channel").lower()


def _keyence_metadata_from_group(group: str, image_id: str) -> dict[str, Any]:
    timepoint, field_num = _parse_prefix(image_id)
    parts = [p for p in group.split("/") if p]
    if timepoint != "unknown" and parts and parts[-1].casefold() == timepoint.casefold():
        parts = parts[:-1]
    if timepoint != "unknown":
        condition = "-".join([*parts, timepoint]) if parts else timepoint
    else:
        condition = "-".join(parts) if parts else "unknown"
    field_label = f"N{field_num}" if field_num > 0 else image_id
    return {
        "condition": condition,
        "field_label": field_label,
        "field_number": field_num,
        "timepoint": timepoint,
    }


def _ana_group_and_id(key: str, field: Mapping[str, Any]) -> tuple[str, str]:
    parts = key.split("/")
    experiment = field.get("experiment")
    if experiment == "EXP1" and len(parts) == 5:
        return "/".join(parts[1:4]), parts[4]
    if experiment == "EXP3" and len(parts) == 4:
        return "/".join(parts[1:3]), parts[3]
    raise DatasetError(f"Unsupported Ana field key: {key!r}")


def _ana_metadata(field: Mapping[str, Any], image_id: str) -> dict[str, Any]:
    field_label = str(field.get("field_title") or field.get("field") or image_id)
    return {
        "condition": str(field.get("condition") or "unknown"),
        "field_label": field_label,
        "field_number": _extract_field_number(field_label),
        "timepoint": str(field.get("timepoint") or "unknown"),
    }


class TcruziKeyenceAdapter:
    """Adapt Keyence processed CH1/CH2 TIFFs and legacy gt_counts.json."""

    adapter_id = "keyence_processed"

    def __init__(
        self,
        processed_root: Path | str | None = None,
        gt_path: Path | str | None = None,
    ) -> None:
        self._processed_root = Path(processed_root) if processed_root is not None else None
        self._gt_path = Path(gt_path) if gt_path is not None else None

    def _resolve_sources(self, source: Path | None) -> tuple[Path, Path]:
        if source is None:
            processed = self._processed_root or Path("data/processed")
            gt = self._gt_path or Path("tests/gt_counts.json")
            return processed, gt
        src = Path(source)
        if src.is_file():
            return self._processed_root or Path("data/processed"), src
        if src.is_dir():
            if (src / "data" / "processed").is_dir() or (src / "tests" / "gt_counts.json").is_file():
                return src / "data" / "processed", src / "tests" / "gt_counts.json"
            if (src / "processed").is_dir() or (src / "gt_counts.json").is_file():
                processed = src / "processed" if (src / "processed").is_dir() else (self._processed_root or Path("data/processed"))
                gt = src / "gt_counts.json" if (src / "gt_counts.json").is_file() else (self._gt_path or Path("tests/gt_counts.json"))
                return processed, gt
            if _has_keyence_tiffs(src):
                return src, self._gt_path or Path("tests/gt_counts.json")
        return src, self._gt_path or Path("tests/gt_counts.json")

    def can_handle(self, source: Path | None) -> bool:
        processed, _gt = self._resolve_sources(source)
        return _has_keyence_tiffs(processed)

    def build_draft(self, source: Path | None, *, profile: Any) -> DatasetDraft:
        processed, gt_path = self._resolve_sources(source)
        if not processed.is_dir():
            raise DatasetError(f"Keyence processed directory does not exist: {processed}")
        legacy_keys = _legacy_keys_for_profile(profile)

        grouped: dict[tuple[str, str, str], dict[str, Path]] = defaultdict(dict)
        for path in sorted(processed.rglob("*")):
            if not path.is_file():
                continue
            match = _CHANNEL_RE.match(path.name)
            if match:
                prefix = match.group("prefix")
                channel = match.group("channel").upper()
                rel_parent = path.parent.relative_to(processed)
            else:
                nested = _NESTED_CHANNEL_RE.match(path.name)
                if not nested or path.parent == processed:
                    continue
                prefix = path.parent.name
                channel = nested.group("channel").upper()
                rel_parent = path.parent.parent.relative_to(processed)
            timepoint, _field_num = _parse_prefix(prefix)
            parent_parts = [p for p in rel_parent.parts if p and p != "."]
            if timepoint != "unknown" and parent_parts and parent_parts[-1].casefold() == timepoint.casefold():
                group_parts = parent_parts
                sample_parent = parent_parts[:-1]
            else:
                group_parts = [*parent_parts, timepoint] if timepoint != "unknown" else parent_parts
                sample_parent = parent_parts
            group = "/".join(group_parts) if group_parts else "unknown"
            sample_id = "/".join([*sample_parent, prefix]) if sample_parent else prefix
            grouped[(group, prefix, sample_id)][channel] = path

        if not grouped:
            raise DatasetError(f"No Keyence TIFF fields found under {processed}")

        gt_counts: dict[str, Any] = {}
        if gt_path.is_file():
            try:
                loaded = json.loads(gt_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise DatasetError(f"Could not read Keyence GT file {gt_path}: {exc}") from exc
            if not isinstance(loaded, Mapping):
                raise DatasetError(f"Keyence GT file {gt_path} must be a JSON object")
            gt_counts = dict(loaded)

        fields: list[FieldDraft] = []
        groups_seen: set[str] = set()
        for (group, image_id, sample_id), channels in sorted(grouped.items()):
            groups_seen.add(group)
            images = tuple(
                SourceImage(
                    source=path,
                    destination=f"{channel}{path.suffix.lower()}",
                    role="raw_channel",
                    channel=channel.lower(),
                )
                for channel, path in sorted(channels.items())
            )
            solution: SolutionDraft | None = None
            raw_gt = gt_counts.get(sample_id)
            if raw_gt is not None:
                if not isinstance(raw_gt, Mapping):
                    raise DatasetError(f"GT entry for {sample_id!r} in {gt_path} must be an object")
                counts = _map_legacy_counts(
                    raw_gt,
                    legacy_keys=legacy_keys,
                    context=f"{gt_path}:{sample_id}",
                    fill_missing=True,
                )
                solution = SolutionDraft(
                    counts=counts,
                    gt_quality="exact",
                    quality_reasons=(),
                    warnings=(),
                    profile_data={
                        "amas_quality": "unknown",
                        "source_key": sample_id,
                    },
                    provenance={
                        "adapter": self.adapter_id,
                        "source": str(gt_path),
                    },
                )
            fields.append(
                FieldDraft(
                    experiment="keyence_moi",
                    group=group,
                    image_id=image_id,
                    sample_id=sample_id,
                    metadata=_keyence_metadata_from_group(group, image_id),
                    images=images,
                    solution=solution,
                )
            )

        sources: list[dict[str, Any]] = []
        if gt_path.is_file():
            sources.append(_source_entry("keyence_gt", gt_path, self.adapter_id))
        return DatasetDraft(
            experiment="keyence_moi",
            groups=tuple(sorted(groups_seen)),
            fields=tuple(fields),
            exceptions=(),
            sources=tuple(sources),
            provenance={"adapter": self.adapter_id, "source": str(processed)},
        )


class TcruziAnaAdapter:
    """Adapt Ana manual-count reference package (EXP1 and EXP3)."""

    adapter_id = "ana_reference"

    def __init__(self, reference_root: Path | str | None = None) -> None:
        self._reference_root = Path(reference_root) if reference_root is not None else None

    def _resolve_root(self, source: Path | None) -> Path:
        if source is None:
            return self._reference_root or Path("data/reference/conteos_ana")
        src = Path(source)
        if (src / "fields.json").is_file():
            return src
        nested = src / "data" / "reference" / "conteos_ana"
        if (nested / "fields.json").is_file():
            return nested
        return src

    def can_handle(self, source: Path | None) -> bool:
        root = self._resolve_root(source)
        return (root / "fields.json").is_file()

    def build_draft(self, source: Path | None, *, profile: Any) -> DatasetDraft:
        root = self._resolve_root(source)
        fields_path = root / "fields.json"
        if not fields_path.is_file():
            raise DatasetError(f"Missing Ana reference fields.json: {fields_path}")
        try:
            fields_payload = json.loads(fields_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"Could not read {fields_path}: {exc}") from exc
        raw_fields = fields_payload.get("fields")
        if not isinstance(raw_fields, Mapping):
            raise DatasetError(f"{fields_path}: expected object under 'fields'")

        counts_path = root / "counts.json"
        counts_by_key: Mapping[str, Any] = {}
        if counts_path.is_file():
            try:
                loaded_counts = json.loads(counts_path.read_text(encoding="utf-8"))
                if isinstance(loaded_counts, Mapping):
                    counts_by_key = loaded_counts
            except (OSError, json.JSONDecodeError):
                counts_by_key = {}

        legacy_keys = _legacy_keys_for_profile(profile)
        field_drafts: list[FieldDraft] = []
        exceptions: list[DatasetException] = []
        groups_seen: set[str] = set()
        sha_to_dests: dict[str, list[str]] = defaultdict(list)

        for key, raw_field in sorted(raw_fields.items()):
            if not isinstance(raw_field, Mapping):
                continue
            raw_exp = raw_field.get("experiment")
            if raw_exp == "EXP1":
                experiment = "ana_exp1"
            elif raw_exp == "EXP3":
                experiment = "ana_exp3"
            else:
                continue
            group, image_id = _ana_group_and_id(key, raw_field)
            groups_seen.add(group)
            sample_id = f"{experiment}/{group}/{image_id}"

            raw_images = raw_field.get("images", [])
            selected: Mapping[str, Any] | None = None
            annotated_only = False
            role = "raw_composite"
            if raw_exp == "EXP1":
                originals = [img for img in raw_images if isinstance(img, Mapping) and img.get("role") == "original"]
                if originals:
                    selected = originals[0]
            else:
                annotated = [img for img in raw_images if isinstance(img, Mapping) and img.get("role") == "annotated"]
                if annotated:
                    selected = annotated[0]
                    annotated_only = True
                    role = "annotated_only"

            if selected is None:
                raise DatasetError(f"Ana field {key!r} has no selectable image in {fields_path}")
            source_path = root / str(selected["path"])
            if not source_path.is_file():
                raise DatasetError(f"Ana image missing for {key!r}: {source_path}")
            dest_name = f"source{source_path.suffix.lower()}"
            rel_dest = f"images/{experiment}/{group}/{image_id}/{dest_name}"
            digest = sha256_file(source_path)
            sha_to_dests[digest].append(rel_dest)

            source_image = SourceImage(
                source=source_path,
                destination=dest_name,
                role=role,
                channel=None,
                width=int(selected["width"]) if _is_int(selected.get("width")) else None,
                height=int(selected["height"]) if _is_int(selected.get("height")) else None,
                format=str(selected["format"]) if isinstance(selected.get("format"), str) else None,
            )

            count_source = counts_by_key.get(key, raw_field)
            if not isinstance(count_source, Mapping):
                count_source = raw_field
            raw_counts = {legacy_key: count_source.get(legacy_key) for legacy_key in legacy_keys}
            counts = _map_legacy_counts(
                raw_counts,
                legacy_keys=legacy_keys,
                context=f"{fields_path}:{key}",
                fill_missing=True,
            )
            gt_quality, quality_reasons = _derive_gt_quality(
                exact_for_benchmark=bool(raw_field.get("exact_for_benchmark", False)),
                exclusion_reasons=list(raw_field.get("benchmark_exclusion_reasons", [])),
                annotated_only=annotated_only,
            )

            profile_data: dict[str, Any] = {
                "amas_quality": str(raw_field.get("amas_quality", "unknown")),
                "source_key": key,
            }
            notes = {
                name: value
                for name, value in (
                    ("field", raw_field.get("notes")),
                    ("sheet", raw_field.get("sheet_notes")),
                    ("block", raw_field.get("block_notes")),
                )
                if value
            }
            if notes:
                profile_data["notes"] = notes
            if raw_field.get("per_cell_amastigotes"):
                profile_data["per_cell_amastigotes"] = raw_field["per_cell_amastigotes"]
            if annotated_only:
                profile_data["exception"] = "annotated_images_allowed_when_no_raw_source"
                exceptions.append(
                    DatasetException(
                        code="annotated_only",
                        target=sample_id,
                        reason=_ANNOTATED_EXCEPTION_REASON,
                        provenance=f"{fields_path.as_posix()}#{key}",
                    )
                )

            field_drafts.append(
                FieldDraft(
                    experiment=experiment,
                    group=group,
                    image_id=image_id,
                    sample_id=sample_id,
                    metadata=_ana_metadata(raw_field, image_id),
                    images=(source_image,),
                    solution=SolutionDraft(
                        counts=counts,
                        gt_quality=gt_quality,
                        quality_reasons=quality_reasons,
                        warnings=tuple(str(w) for w in raw_field.get("warnings", [])),
                        profile_data=profile_data,
                        provenance={
                            "adapter": self.adapter_id,
                            "source": str(fields_path),
                            "key": key,
                        },
                    ),
                )
            )

        manifest_path = root / "manifest.json"
        for sha, paths in sorted(sha_to_dests.items()):
            if len(paths) < 2:
                continue
            for rel_dest in sorted(paths):
                exceptions.append(
                    DatasetException(
                        code="shared_image",
                        target=rel_dest,
                        reason=_SHARED_IMAGE_REASON,
                        provenance=f"{manifest_path.as_posix()}#duplicate_image_groups:{sha}",
                    )
                )

        sources = [_source_entry("ana_fields", fields_path, self.adapter_id)]
        if counts_path.is_file():
            sources.append(_source_entry("ana_counts", counts_path, self.adapter_id))
        if manifest_path.is_file():
            sources.append(_source_entry("ana_manifest", manifest_path, self.adapter_id))

        return DatasetDraft(
            experiment="ana_exp1",
            groups=tuple(sorted(groups_seen)),
            fields=tuple(field_drafts),
            exceptions=tuple(exceptions),
            sources=tuple(sources),
            provenance={"adapter": self.adapter_id, "source": str(root)},
        )


class TcruziLegacyCodec:
    """Upgrade standardized-v1 Keyence and Ana payloads into schema v2."""

    codec_id = "tcruzi_legacy_v1"

    def can_handle(self, raw: Mapping[str, Any], *, path: Path) -> bool:
        if not isinstance(raw, Mapping):
            return False
        schema_version = raw.get("schema_version")
        if schema_version not in (None, 1):
            return False
        if "experiments" in raw and ("layout" in raw or schema_version == 1):
            return raw.get("layout") in (None, "standardized-v1")
        if "counts" in raw and "experiment" in raw and "image_id" in raw:
            return True
        return False

    def upgrade_v1_solution(
        self, raw: Mapping[str, Any], *, path: Path
    ) -> SolutionRecord:
        if not isinstance(raw, Mapping):
            raise DatasetError(f"{path}: expected JSON object for v1 solution")
        experiment = str(raw.get("experiment") or "")
        group = str(raw.get("group") or "")
        image_id = str(raw.get("image_id") or "")
        sample_id = str(raw.get("sample_id") or "")
        if not (experiment and group and image_id and sample_id):
            raise DatasetError(f"{path}: v1 solution missing experiment/group/image_id/sample_id")

        raw_counts = raw.get("counts")
        if not isinstance(raw_counts, Mapping):
            raise DatasetError(f"{path}: v1 solution 'counts' must be an object")
        counts = _map_legacy_counts(
            raw_counts,
            legacy_keys=LEGACY_GT_KEYS,
            context=str(path),
            fill_missing=False,
        )

        # Locate dataset root from the solution path (ancestor named 'solutions').
        dataset_root: Path | None = None
        for parent in path.parents:
            if parent.name == "solutions":
                dataset_root = parent.parent
                break
        if dataset_root is None:
            raise DatasetError(f"{path}: cannot resolve dataset root from v1 solution path")
        image_dir = dataset_root / "images" / experiment / group / image_id

        image_info = raw.get("image", {})
        if not isinstance(image_info, Mapping):
            raise DatasetError(f"{path}: v1 solution 'image' must be an object")

        image_specs: list[ImageFileSpec] = []
        annotated_only = False
        linked_files = image_info.get("files")
        if isinstance(linked_files, list) and linked_files:
            for item in linked_files:
                file_name = str(item)
                img_path = image_dir / file_name
                if not img_path.is_file():
                    raise DatasetError(f"{path}: missing image referenced by v1 solution: {img_path}")
                image_specs.append(
                    ImageFileSpec(
                        file=file_name,
                        role="raw_channel",
                        channel=_channel_id_from_filename(file_name),
                        size=int(img_path.stat().st_size),
                        sha256=sha256_file(img_path),
                        width=int(image_info["width"]) if _is_int(image_info.get("width")) else None,
                        height=int(image_info["height"]) if _is_int(image_info.get("height")) else None,
                        format=str(image_info["format"]) if isinstance(image_info.get("format"), str) else None,
                        mode=str(image_info["mode"]) if isinstance(image_info.get("mode"), str) else None,
                    )
                )
        else:
            file_name = image_info.get("file")
            if not isinstance(file_name, str) or not file_name:
                raise DatasetError(f"{path}: v1 solution missing image.file/image.files")
            img_path = image_dir / file_name
            if not img_path.is_file():
                raise DatasetError(f"{path}: missing image referenced by v1 solution: {img_path}")
            source_role = str(image_info.get("source_role") or image_info.get("role") or "raw_original")
            if source_role == "annotated_only":
                annotated_only = True
                role = "annotated_only"
            else:
                role = "raw_composite"
            image_specs.append(
                ImageFileSpec(
                    file=file_name,
                    role=role,
                    channel=None,
                    size=int(img_path.stat().st_size),
                    sha256=sha256_file(img_path),
                    width=int(image_info["width"]) if _is_int(image_info.get("width")) else None,
                    height=int(image_info["height"]) if _is_int(image_info.get("height")) else None,
                    format=str(image_info["format"]) if isinstance(image_info.get("format"), str) else None,
                    mode=str(image_info["mode"]) if isinstance(image_info.get("mode"), str) else None,
                )
            )

        gt_quality, quality_reasons = _derive_gt_quality(
            exact_for_benchmark=bool(raw.get("exact_for_benchmark", False)),
            exclusion_reasons=list(raw.get("benchmark_exclusion_reasons", [])),
            annotated_only=annotated_only,
        )

        if isinstance(raw.get("metadata"), Mapping):
            metadata = dict(raw["metadata"])
        elif experiment == "keyence_moi":
            metadata = _keyence_metadata_from_group(group, image_id)
        else:
            group_parts = [p for p in group.split("/") if p]
            timepoint = group_parts[-1] if group_parts and _TIMEPOINT_RE.match(group_parts[-1]) else "unknown"
            condition = group_parts[0] if group_parts else "unknown"
            metadata = {
                "condition": condition,
                "field_label": image_id,
                "field_number": _extract_field_number(image_id),
                "timepoint": timepoint,
            }

        source_raw = raw.get("source")
        source_key = raw.get("source_key")
        if source_key is None and isinstance(source_raw, Mapping):
            source_key = source_raw.get("key")
        profile_data: dict[str, Any] = {
            "amas_quality": str(raw.get("amas_quality", "unknown")),
            "source_key": str(source_key or sample_id),
        }
        if raw.get("notes"):
            profile_data["notes"] = raw["notes"]
        if raw.get("per_cell_amastigotes"):
            profile_data["per_cell_amastigotes"] = raw["per_cell_amastigotes"]
        if image_info.get("exception"):
            profile_data["exception"] = image_info["exception"]

        return SolutionRecord(
            profile="tcruzi",
            experiment=experiment,
            group=group,
            image_id=image_id,
            sample_id=sample_id,
            metadata=metadata,
            counts=counts,
            gt_quality=gt_quality,
            quality_reasons=quality_reasons,
            warnings=tuple(str(w) for w in raw.get("warnings", [])),
            images=tuple(image_specs),
            provenance={
                "codec": self.codec_id,
                "legacy_source": dict(source_raw) if isinstance(source_raw, Mapping) else {},
            },
            profile_data=profile_data,
            schema_version=SCHEMA_VERSION,
            layout=LAYOUT_NAME,
        )

    def upgrade_v1_manifest(
        self, raw: Mapping[str, Any], *, root: Path
    ) -> DatasetManifest:
        if not isinstance(raw, Mapping):
            raise DatasetError(f"{root}: expected JSON object for v1 manifest")
        dataset_root = Path(root).resolve()
        layout = resolve_layout(dataset_root)

        inventory = collect_inventory(dataset_root)
        exceptions: list[DatasetException] = []
        raw_exceptions = raw.get("exceptions", [])
        if isinstance(raw_exceptions, list):
            for item in raw_exceptions:
                if not isinstance(item, Mapping):
                    continue
                code = item.get("code")
                target = item.get("target")
                reason = item.get("reason")
                if isinstance(code, str) and isinstance(target, str) and isinstance(reason, str):
                    exceptions.append(
                        DatasetException(
                            code=code,
                            target=target,
                            reason=reason,
                            provenance=item.get("provenance"),
                        )
                    )

        # Collect annotated_only exceptions from v1 solutions.
        for ref in iter_solution_files(layout):
            try:
                sol_raw = json.loads(ref.path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if not isinstance(sol_raw, Mapping):
                continue
            image_info = sol_raw.get("image", {})
            if isinstance(image_info, Mapping) and (
                image_info.get("source_role") == "annotated_only" or image_info.get("exception")
            ):
                sample_id = str(sol_raw.get("sample_id") or f"{ref.experiment}/{ref.group}/{ref.image_id}")
                reason = str(image_info.get("exception") or _ANNOTATED_EXCEPTION_REASON)
                exceptions.append(
                    DatasetException(
                        code="annotated_only",
                        target=sample_id,
                        reason=reason,
                        provenance=f"legacy_v1:{ref.path.relative_to(dataset_root).as_posix()}",
                    )
                )

        # Collect shared_image exceptions for duplicate image SHA-256 hashes.
        sha_to_paths: dict[str, list[str]] = defaultdict(list)
        for item in inventory:
            if item.path.startswith("images/"):
                sha_to_paths[item.sha256].append(item.path)
        for sha, paths in sorted(sha_to_paths.items()):
            if len(paths) < 2:
                continue
            for rel in sorted(paths):
                exceptions.append(
                    DatasetException(
                        code="shared_image",
                        target=rel,
                        reason=_SHARED_IMAGE_REASON,
                        provenance=f"legacy_v1:duplicate_sha256:{sha}",
                    )
                )

        experiments: dict[str, Any] = {}
        raw_experiments = raw.get("experiments", {})
        if isinstance(raw_experiments, Mapping):
            for exp_name, exp_info in raw_experiments.items():
                if not isinstance(exp_info, Mapping):
                    continue
                entry = dict(exp_info)
                raw_groups = entry.get("groups", [])
                if isinstance(raw_groups, Mapping):
                    entry["groups"] = sorted(str(g) for g in raw_groups)
                experiments[str(exp_name)] = entry

        provenance = dict(raw.get("provenance", {})) if isinstance(raw.get("provenance"), Mapping) else {}
        provenance["legacy_codec"] = self.codec_id
        provenance["legacy_schema_version"] = 1

        totals = {
            "experiments": len(experiments),
            "groups": sum(len(e.get("groups", [])) for e in experiments.values() if isinstance(e, Mapping)),
            "images": sum(1 for _ in {("/".join(item.path.split("/")[:-1])) for item in inventory if item.path.startswith("images/")}),
            "image_files": sum(1 for item in inventory if item.path.startswith("images/")),
            "solutions": sum(1 for item in inventory if item.path.startswith("solutions/")),
        }
        return DatasetManifest(
            schema_version=SCHEMA_VERSION,
            layout=LAYOUT_NAME,
            profile="tcruzi",
            experiments=experiments,
            totals=totals,
            inventory=inventory,
            exceptions=tuple(sorted(exceptions, key=lambda e: (e.code, e.target, e.reason))),
            provenance=provenance,
        )


TCRUZI_DATA_ADAPTERS = (TcruziKeyenceAdapter(), TcruziAnaAdapter())
TCRUZI_LEGACY_CODEC = TcruziLegacyCodec()
