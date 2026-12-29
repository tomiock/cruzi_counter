"""Strict schema-v2 validation for standardized datasets."""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

from ..errors import DatasetError
from .layout import iter_data_files, iter_image_dirs, iter_solution_files, resolve_layout
from .models import (
    EXCEPTION_CODES,
    GT_QUALITY_VALUES,
    LAYOUT_NAME,
    SCHEMA_VERSION,
    DatasetException,
    FileIntegrity,
    ValidationIssue,
    ValidationReport,
)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _nonempty(value: Any) -> bool:
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (Mapping, list, tuple)):
        return bool(value)
    return True


def _sample_id_allowed(experiment: str, group: str, image_id: str, sample_id: str) -> bool:
    canonical = f"{experiment}/{group}/{image_id}"
    if sample_id == canonical:
        return True
    if sample_id == f"{group}/{image_id}":
        return True
    parts = group.split("/")
    if len(parts) > 1:
        legacy = "/".join([*parts[:-1], image_id])
        if sample_id == legacy:
            return True
    return False


def validate_dataset(
    dataset_root: str | Path,
    *,
    profile: Any,
    verify_hashes: bool = True,
) -> ValidationReport:
    """Validate a standardized v2 dataset tree against a profile contract."""
    layout = resolve_layout(dataset_root)
    root = layout.root
    errors: list[ValidationIssue] = []
    warnings: list[ValidationIssue] = []

    def add_error(
        code: str,
        path: str | Path,
        message: str,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        errors.append(
            ValidationIssue(
                severity="error",
                code=code,
                path=Path(path).as_posix() if not str(path).startswith(str(root)) else str(path),
                message=message,
                details=dict(details or {}),
            )
        )

    manifest_path = layout.manifest_path
    if not manifest_path.is_file():
        add_error("manifest_missing", manifest_path, "Dataset manifest.json is missing")
        return ValidationReport(ok=False, errors=tuple(errors), warnings=tuple(warnings), inventory_summary={})
    try:
        raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        add_error("manifest_schema", manifest_path, f"Cannot parse manifest JSON: {exc}")
        return ValidationReport(ok=False, errors=tuple(errors), warnings=tuple(warnings), inventory_summary={})
    if not isinstance(raw_manifest, Mapping):
        add_error("manifest_schema", manifest_path, "Manifest must be a JSON object")
        return ValidationReport(ok=False, errors=tuple(errors), warnings=tuple(warnings), inventory_summary={})

    schema_version = raw_manifest.get("schema_version")
    raw_layout = raw_manifest.get("layout")
    if schema_version == 1 or raw_layout == "standardized-v1":
        add_error("legacy_schema_v1", manifest_path, "Dataset is schema v1; run migrate_v1_to_v2")
        return ValidationReport(ok=False, errors=tuple(errors), warnings=tuple(warnings), inventory_summary={})
    if schema_version != SCHEMA_VERSION:
        add_error(
            "manifest_schema",
            manifest_path,
            f"Unsupported manifest schema_version {schema_version!r}; expected {SCHEMA_VERSION}",
        )
    if raw_layout != LAYOUT_NAME:
        add_error(
            "manifest_schema",
            manifest_path,
            f"Manifest layout must be {LAYOUT_NAME!r}, got {raw_layout!r}",
        )
    profile_id = raw_manifest.get("profile")
    if profile_id != profile.profile_id:
        add_error(
            "profile_mismatch",
            manifest_path,
            f"Manifest profile {profile_id!r} does not match profile {profile.profile_id!r}",
        )
    experiments_raw = raw_manifest.get("experiments")
    if not isinstance(experiments_raw, Mapping):
        add_error("manifest_schema", manifest_path, "Manifest experiments must be an object")
        experiments_raw = {}

    # Collect actual data files and integrity.
    actual_info: dict[str, FileIntegrity] = {}
    if root.is_dir():
        for path in iter_data_files(root):
            rel = path.relative_to(root).as_posix()
            try:
                size = int(path.stat().st_size)
                digest = ""
                if verify_hashes:
                    h = hashlib.sha256()
                    with path.open("rb") as handle:
                        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                            h.update(chunk)
                    digest = h.hexdigest()
                actual_info[rel] = FileIntegrity(path=rel, size=size, sha256=digest)
            except OSError as exc:
                add_error("extra_file", rel, f"Cannot read data file: {exc}")
    actual_paths = set(actual_info)
    actual_images = {p for p in actual_paths if p.startswith("images/")}
    actual_solutions = {p for p in actual_paths if p.startswith("solutions/")}

    # Manifest inventory parsing and exactness.
    inventory_raw = raw_manifest.get("inventory", [])
    manifest_inventory: dict[str, FileIntegrity] = {}
    if not isinstance(inventory_raw, list):
        add_error("manifest_schema", manifest_path, "Manifest inventory must be a list")
        inventory_raw = []
    for index, entry in enumerate(inventory_raw):
        if not isinstance(entry, Mapping):
            add_error("manifest_schema", manifest_path, f"inventory[{index}] must be an object")
            continue
        item_path = entry.get("path")
        item_size = entry.get("size")
        item_sha = entry.get("sha256")
        if not isinstance(item_path, str) or not item_path:
            add_error("manifest_schema", manifest_path, f"inventory[{index}].path must be a string")
            continue
        if not _is_int(item_size) or item_size < 0:
            add_error("manifest_schema", manifest_path, f"inventory[{index}].size is invalid")
            continue
        if not isinstance(item_sha, str) or not item_sha:
            add_error("manifest_schema", manifest_path, f"inventory[{index}].sha256 must be a string")
            continue
        if item_path in manifest_inventory:
            add_error("manifest_schema", manifest_path, f"Duplicate inventory path {item_path!r}")
            continue
        manifest_inventory[item_path] = FileIntegrity(item_path, int(item_size), item_sha)

    for rel in sorted(actual_paths - set(manifest_inventory)):
        add_error("extra_file", rel, f"File not listed in manifest inventory: {rel}")
    for rel in sorted(set(manifest_inventory) - actual_paths):
        code = "missing_solution" if rel.startswith("solutions/") else "missing_image"
        add_error(code, rel, f"Manifest inventory file is missing on disk: {rel}")
    for rel in sorted(actual_paths & set(manifest_inventory)):
        actual = actual_info[rel]
        expected = manifest_inventory[rel]
        if actual.size != expected.size:
            add_error(
                "size_mismatch",
                rel,
                f"Size mismatch for {rel}: expected {expected.size}, got {actual.size}",
            )
        if verify_hashes and actual.sha256 != expected.sha256:
            add_error(
                "hash_mismatch",
                rel,
                f"SHA-256 mismatch for {rel}: expected {expected.sha256}, got {actual.sha256}",
            )

    # Experiments/groups from the tree.
    actual_groups: dict[str, set[str]] = defaultdict(set)
    for ref in iter_image_dirs(layout):
        actual_groups[ref.experiment].add(ref.group)
    for ref in iter_solution_files(layout):
        actual_groups[ref.experiment].add(ref.group)
    actual_experiments = {p.split("/")[1] for p in actual_paths if p.startswith("images/") or p.startswith("solutions/")}
    actual_experiments.update(actual_groups)
    declared_experiments = set(experiments_raw)
    if declared_experiments != actual_experiments:
        for missing in sorted(actual_experiments - declared_experiments):
            add_error("path_mismatch", f"images/{missing}", f"Experiment {missing!r} is not declared in manifest")
        for extra in sorted(declared_experiments - actual_experiments):
            add_error("path_mismatch", f"images/{extra}", f"Manifest experiment {extra!r} does not exist in tree")
    for experiment in sorted(actual_experiments & declared_experiments):
        exp_data = experiments_raw.get(experiment)
        if not isinstance(exp_data, Mapping):
            add_error("manifest_schema", manifest_path, f"experiments[{experiment!r}] must be an object")
            continue
        groups_raw = exp_data.get("groups", [])
        if isinstance(groups_raw, Mapping):
            declared_groups = set(groups_raw)
        elif isinstance(groups_raw, list) and all(isinstance(g, str) for g in groups_raw):
            declared_groups = set(groups_raw)
        else:
            add_error("manifest_schema", manifest_path, f"experiments[{experiment!r}].groups must be a list")
            declared_groups = set()
        for missing in sorted(actual_groups[experiment] - declared_groups):
            add_error("path_mismatch", f"images/{experiment}", f"Group {missing!r} not declared in manifest")
        for extra in sorted(declared_groups - actual_groups[experiment]):
            add_error("path_mismatch", f"images/{experiment}", f"Declared group {extra!r} does not exist")

    # Parse declared exceptions (target existence checked after solutions).
    exceptions_raw = raw_manifest.get("exceptions", [])
    declared_exceptions: list[DatasetException] = []
    if not isinstance(exceptions_raw, list):
        add_error("manifest_schema", manifest_path, "Manifest exceptions must be a list")
        exceptions_raw = []
    for index, entry in enumerate(exceptions_raw):
        if not isinstance(entry, Mapping):
            add_error("exception_invalid", manifest_path, f"exceptions[{index}] must be an object")
            continue
        code = entry.get("code")
        target = entry.get("target")
        reason = entry.get("reason")
        provenance = entry.get("provenance")
        if (
            code not in EXCEPTION_CODES
            or not isinstance(target, str)
            or not target
            or not isinstance(reason, str)
            or not reason.strip()
            or not _nonempty(provenance)
        ):
            add_error(
                "exception_invalid",
                manifest_path,
                f"exceptions[{index}] is invalid (code/target/reason/provenance)",
                {"index": index},
            )
            continue
        declared_exceptions.append(DatasetException(code=code, target=target, reason=reason, provenance=provenance))

    # Metadata specs.
    metadata_specs = {spec.key: spec for spec in getattr(profile, "metadata_fields", ())}
    count_ids = {spec.id for spec in getattr(profile, "counts", ())}
    channel_ids = {spec.id for spec in getattr(profile, "channels", ())}
    evaluation_count_ids = [spec.count_id for spec in getattr(getattr(profile, "evaluation", None), "counts", ())]

    def check_metadata(meta: Any, path: str) -> None:
        if not isinstance(meta, Mapping):
            add_error("metadata_invalid", path, "metadata must be an object")
            return
        for key, value in meta.items():
            spec = metadata_specs.get(key)
            if spec is None:
                add_error("metadata_invalid", path, f"Unknown metadata key {key!r}")
                continue
            if spec.kind == "int":
                if not _is_int(value):
                    add_error("metadata_invalid", path, f"metadata[{key!r}] must be an int")
            elif spec.kind == "str":
                if not isinstance(value, str):
                    add_error("metadata_invalid", path, f"metadata[{key!r}] must be a string")
            else:
                if not isinstance(value, (str, int)) or isinstance(value, bool):
                    add_error("metadata_invalid", path, f"metadata[{key!r}] has unsupported type")

    sample_ids: set[str] = set()
    solution_rel_paths: set[str] = set()
    annotated_solution_targets: set[str] = set()
    image_refs: list[tuple[str, str, str, str, Mapping[str, Any]]] = []

    def parse_solution_file(ref: Any) -> None:
        rel = ref.path.relative_to(root).as_posix()
        solution_rel_paths.add(rel)
        try:
            raw = json.loads(ref.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            add_error("schema_invalid", rel, f"Cannot parse solution JSON: {exc}")
            return
        if not isinstance(raw, Mapping):
            add_error("schema_invalid", rel, "Solution must be a JSON object")
            return
        if raw.get("schema_version") == 1:
            add_error("legacy_schema_v1", rel, "Solution is schema v1; run migrate_v1_to_v2")
            return
        if raw.get("schema_version") != SCHEMA_VERSION:
            add_error("schema_invalid", rel, f"Unsupported solution schema_version {raw.get('schema_version')!r}")
            return
        if raw.get("layout") not in (None, LAYOUT_NAME):
            add_error("schema_invalid", rel, f"Unsupported solution layout {raw.get('layout')!r}")
        if raw.get("profile") != profile_id:
            add_error("profile_mismatch", rel, f"Solution profile {raw.get('profile')!r} does not match {profile_id!r}")
        if raw.get("experiment") != ref.experiment:
            add_error("path_mismatch", rel, f"experiment {raw.get('experiment')!r} does not match path")
        if raw.get("group") != ref.group:
            add_error("path_mismatch", rel, f"group {raw.get('group')!r} does not match path")
        if raw.get("image_id") != ref.image_id:
            add_error("path_mismatch", rel, f"image_id {raw.get('image_id')!r} does not match path")

        sample_id = raw.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            add_error("path_mismatch", rel, "sample_id must be a non-empty string")
        else:
            if not _sample_id_allowed(ref.experiment, ref.group, ref.image_id, sample_id):
                add_error("path_mismatch", rel, f"sample_id {sample_id!r} does not match path")
            if sample_id in sample_ids:
                add_error("path_mismatch", rel, f"Duplicate sample_id {sample_id!r}")
            sample_ids.add(sample_id)

        check_metadata(raw.get("metadata"), rel)

        counts = raw.get("counts")
        if not isinstance(counts, Mapping):
            add_error("count_type", rel, "counts must be an object")
            counts = {}
        for key, value in counts.items():
            if key not in count_ids:
                add_error("count_unknown", rel, f"Unknown count key {key!r}")
                continue
            if value is not None and not _is_int(value):
                add_error("count_type", rel, f"counts[{key!r}] must be int or null")

        gt_quality = raw.get("gt_quality")
        if gt_quality not in GT_QUALITY_VALUES:
            add_error("quality_invalid", rel, f"Invalid gt_quality {gt_quality!r}")
        reasons_raw = raw.get("quality_reasons", [])
        if not isinstance(reasons_raw, list) or not all(isinstance(r, str) for r in reasons_raw):
            add_error("quality_invalid", rel, "quality_reasons must be a list of strings")
            reasons_list: list[str] = []
        else:
            reasons_list = list(reasons_raw)
        warnings_raw = raw.get("warnings", [])
        if not isinstance(warnings_raw, list) or not all(isinstance(w, str) for w in warnings_raw):
            add_error("quality_invalid", rel, "warnings must be a list of strings")
        if gt_quality == "exact":
            for count_id in evaluation_count_ids:
                value = counts.get(count_id) if isinstance(counts, Mapping) else None
                if not _is_int(value):
                    add_error(
                        "exact_count_missing",
                        rel,
                        f"gt_quality exact requires non-null integer count {count_id!r}",
                    )
        elif gt_quality == "approximate":
            if not reasons_list:
                add_error("quality_invalid", rel, "gt_quality approximate requires at least one quality_reason")

        images_raw = raw.get("images")
        if not isinstance(images_raw, list) or not images_raw:
            add_error("missing_image", rel, "images must be a non-empty list")
            images_raw = []
        image_dir = layout.images_root / ref.experiment / ref.group / ref.image_id
        for image in images_raw:
            if not isinstance(image, Mapping):
                add_error("schema_invalid", rel, "images[] entries must be objects")
                continue
            file_name = image.get("file")
            if not isinstance(file_name, str) or not file_name:
                add_error("path_mismatch", rel, "images[].file must be a non-empty string")
                continue
            image_path = image_dir / file_name
            try:
                image_resolved = image_path.resolve()
                image_resolved.relative_to(image_dir.resolve())
            except (OSError, ValueError):
                add_error("path_mismatch", rel, f"images[].file escapes image directory: {file_name!r}")
                continue
            image_rel = image_resolved.relative_to(root.resolve()).as_posix()
            role = image.get("role")
            if role not in ("raw_channel", "raw_composite", "annotated_only"):
                add_error("quality_invalid", rel, f"Invalid image role {role!r}")
            channel = image.get("channel")
            if channel is not None and channel not in channel_ids:
                add_error("path_mismatch", rel, f"Invalid image channel {channel!r}")
            if role == "annotated_only":
                if gt_quality != "excluded":
                    add_error("quality_invalid", rel, "annotated_only image requires gt_quality excluded")
                if isinstance(sample_id, str):
                    annotated_solution_targets.add(sample_id)
            if not image_path.is_file():
                add_error("missing_image", image_rel, f"Image listed in solution is missing: {image_rel}")
                continue
            actual_size = image_path.stat().st_size
            if image.get("size") != actual_size:
                add_error(
                    "size_mismatch",
                    image_rel,
                    f"Size mismatch: declared {image.get('size')!r}, actual {actual_size}",
                )
            if verify_hashes and isinstance(image.get("sha256"), str):
                actual_sha = actual_info.get(image_rel, FileIntegrity(image_rel, 0, "")).sha256
                if actual_sha != image.get("sha256"):
                    add_error("hash_mismatch", image_rel, "Image SHA-256 does not match solution declaration")
            image_refs.append((rel, image_rel, role or "", str(image.get("file")), image))

    for ref in iter_solution_files(layout):
        parse_solution_file(ref)

    # Files under solutions/ that are not recognized solutions are extra.
    for rel in sorted(actual_solutions):
        if not rel.endswith(".json") or rel not in solution_rel_paths:
            if rel not in solution_rel_paths:
                add_error("extra_file", rel, f"Unexpected file under solutions/: {rel}")

    # Validate declared exception targets exist.
    valid_shared_targets: set[str] = set()
    valid_annotated_targets: set[str] = set()
    all_known_targets = actual_paths | sample_ids | solution_rel_paths
    # Also allow image directories as targets for shared_image exceptions.
    image_dirs_rel = {
        ref.path.relative_to(root).as_posix() for ref in iter_image_dirs(layout)
    }
    all_known_targets |= image_dirs_rel
    for exc in declared_exceptions:
        if exc.target not in all_known_targets:
            add_error(
                "exception_invalid",
                exc.target,
                f"Exception {exc.code!r} target does not exist: {exc.target!r}",
            )
            continue
        if exc.code == "shared_image":
            valid_shared_targets.add(exc.target)
        elif exc.code == "annotated_only":
            valid_annotated_targets.add(exc.target)

    # Solution-level declaration: check each solution with annotated images.
    _ = (annotated_solution_targets, image_refs)
    for ref in iter_solution_files(layout):
        rel = ref.path.relative_to(root).as_posix()
        try:
            raw = json.loads(ref.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if not isinstance(raw, Mapping) or raw.get("schema_version") != SCHEMA_VERSION:
            continue
        sample_id = raw.get("sample_id")
        has_annotated = any(
            isinstance(img, Mapping) and img.get("role") == "annotated_only"
            for img in (raw.get("images") or [])
            if isinstance(raw.get("images"), list)
        )
        if has_annotated:
            targets = {t for t in (sample_id, rel) if isinstance(t, str)}
            if not (targets & valid_annotated_targets):
                add_error(
                    "annotated_only_undeclared",
                    rel,
                    "annotated_only image requires a declared annotated_only exception",
                )

    # Duplicate image SHA-256 groups.
    sha_to_images: dict[str, list[str]] = defaultdict(list)
    for rel in sorted(actual_images):
        info = actual_info.get(rel)
        if info is None:
            continue
        sha = info.sha256
        if not sha:
            # verify_hashes=False: use manifest hash for duplicate detection.
            expected = manifest_inventory.get(rel)
            sha = expected.sha256 if expected is not None else ""
        if sha:
            sha_to_images[sha].append(rel)
    for sha, paths in sha_to_images.items():
        if len(paths) < 2:
            continue
        for rel in paths:
            covered = rel in valid_shared_targets
            if not covered:
                # A directory target also covers its descendants.
                covered = any(
                    isinstance(t, str) and (rel == t or rel.startswith(t.rstrip("/") + "/"))
                    for t in valid_shared_targets
                )
            if not covered:
                add_error(
                    "undeclared_duplicate",
                    rel,
                    f"Duplicate image SHA-256 {sha} is not covered by a shared_image exception",
                    {"sha256": sha, "paths": paths},
                )

    images_count = len(actual_images)
    solutions_count = len(actual_solutions)
    summary = {
        "files": len(actual_paths),
        "images": images_count,
        "solutions": solutions_count,
        "total_bytes": sum(info.size for info in actual_info.values()),
        "manifest_inventory": len(manifest_inventory),
        "experiments": len(actual_experiments),
        "groups": sum(len(groups) for groups in actual_groups.values()),
    }
    return ValidationReport(
        ok=not errors,
        errors=tuple(errors),
        warnings=tuple(warnings),
        inventory_summary=summary,
    )
