"""Dataset building and legacy migration with atomic staging."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from typing import Any, Mapping

from ..errors import DatasetError
from .layout import (
    collect_inventory,
    iter_data_files,
    iter_solution_files,
    resolve_layout,
    sha256_file,
)
from .models import (
    LAYOUT_NAME,
    SCHEMA_VERSION,
    ConversionSummary,
    DatasetDraft,
    DatasetException,
    DatasetManifest,
    FieldDraft,
    FileIntegrity,
    ImageFileSpec,
    SolutionRecord,
)
from .validation import validate_dataset


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _json_bytes(payload: Mapping[str, Any]) -> bytes:
    return (json.dumps(payload, indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)


def _link_or_copy(source: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)


def _safe_remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path, ignore_errors=True)


def _existing_file(root: Path, rel: str) -> Path | None:
    path = root / Path(rel)
    return path if path.is_file() else None


def _read_manifest_raw(root: Path) -> Mapping[str, Any] | None:
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        return None
    try:
        raw = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Cannot read existing manifest {manifest_path}: {exc}") from exc
    if not isinstance(raw, Mapping):
        raise DatasetError(f"Existing manifest {manifest_path} is not a JSON object")
    return raw


def _check_existing_root_for_build(root: Path) -> Mapping[str, Any] | None:
    if not root.exists():
        return None
    if not root.is_dir():
        raise DatasetError(f"Dataset root is not a directory: {root}")
    entries = list(root.iterdir())
    if not entries:
        return None
    raw = _read_manifest_raw(root)
    if raw is None:
        raise DatasetError(
            f"Dataset root {root} is non-empty and has no manifest.json; "
            "refusing to overwrite it"
        )
    if raw.get("schema_version") == 1 or raw.get("layout") == "standardized-v1":
        raise DatasetError(
            f"Dataset root {root} is schema v1; run migrate_v1_to_v2 before building"
        )
    if raw.get("schema_version") != SCHEMA_VERSION or raw.get("layout") != LAYOUT_NAME:
        raise DatasetError(f"Dataset root {root} has an unsupported manifest schema")
    return raw


def _carried_files(root: Path, carried_experiments: set[str]) -> list[tuple[str, Path]]:
    result: list[tuple[str, Path]] = []
    if not root.is_dir():
        return result
    for exp in sorted(carried_experiments):
        for sub in ("images", "solutions"):
            base = root / sub / exp
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if path.is_file():
                    result.append((path.relative_to(root).as_posix(), path))
    return result


def _carried_experiments_from_root(root: Path, draft_experiments: set[str]) -> set[str]:
    experiments: set[str] = set()
    for sub in ("images", "solutions"):
        base = root / sub
        if base.is_dir():
            for child in base.iterdir():
                if child.is_dir() and child.name not in draft_experiments:
                    experiments.add(child.name)
    return experiments


def _collect_carried_exceptions(
    existing_raw: Mapping[str, Any] | None,
    root: Path,
    carried_experiments: set[str],
) -> list[DatasetException]:
    if not existing_raw:
        return []
    raw = existing_raw.get("exceptions", [])
    if not isinstance(raw, list):
        return []
    carried_sample_ids: set[str] = set()
    for exp in carried_experiments:
        sol_root = root / "solutions" / exp
        if not sol_root.is_dir():
            continue
        for path in sol_root.rglob("*.json"):
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if isinstance(data, Mapping) and isinstance(data.get("sample_id"), str):
                carried_sample_ids.add(str(data["sample_id"]))
    carried: list[DatasetException] = []
    for item in raw:
        if not isinstance(item, Mapping):
            continue
        code = item.get("code")
        target = item.get("target")
        reason = item.get("reason")
        provenance = item.get("provenance")
        if not isinstance(code, str) or not isinstance(target, str) or not isinstance(reason, str):
            continue
        rel_target = target
        if rel_target.startswith("images/") or rel_target.startswith("solutions/"):
            parts = rel_target.split("/")
            if len(parts) >= 2 and parts[1] in carried_experiments:
                carried.append(
                    DatasetException(code=code, target=target, reason=reason, provenance=provenance)
                )
        elif target in carried_sample_ids:
            carried.append(
                DatasetException(code=code, target=target, reason=reason, provenance=provenance)
            )
    return carried


def _experiment_entry(
    experiment: str,
    groups: set[str],
    image_files: list[str],
    solution_files: list[str],
    profile: Any,
    base: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    entry: dict[str, Any] = dict(base or {})
    channel_ids = [spec.id for spec in getattr(profile, "channels", ())]
    channels: dict[str, int] = {}
    for rel in image_files:
        stem = Path(rel).stem
        for channel_id in channel_ids:
            if stem.casefold() == channel_id.casefold():
                channels[channel_id] = channels.get(channel_id, 0) + 1
    image_count = len({"/".join(rel.split("/")[:-1]) for rel in image_files if rel.count("/") >= 3})
    entry.update(
        {
            "groups": sorted(groups),
            "image_root": f"images/{experiment}",
            "solution_root": f"solutions/{experiment}",
            "image_count": image_count,
            "image_file_count": len(image_files),
            "solution_count": len(solution_files),
            "group_count": len(groups),
        }
    )
    if channels:
        entry["channels"] = channels
    if provenance:
        entry["provenance"] = dict(provenance)
    return entry


def _manifest_payload(
    *,
    profile: Any,
    experiments: Mapping[str, Any],
    inventory: list[FileIntegrity],
    exceptions: list[DatasetException],
    provenance: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, int]]:
    totals = {
        "experiments": len(experiments),
        "groups": sum(len(exp.get("groups", [])) for exp in experiments.values()),
        "images": sum(int(exp.get("image_count", 0)) for exp in experiments.values()),
        "image_files": sum(int(exp.get("image_file_count", 0)) for exp in experiments.values()),
        "solutions": sum(int(exp.get("solution_count", 0)) for exp in experiments.values()),
    }
    manifest = DatasetManifest(
        schema_version=SCHEMA_VERSION,
        layout=LAYOUT_NAME,
        profile=profile.profile_id,
        experiments=dict(experiments),
        totals=totals,
        inventory=tuple(sorted(inventory, key=lambda item: item.path)),
        exceptions=tuple(sorted(exceptions, key=lambda item: (item.code, item.target, item.reason))),
        provenance=dict(provenance),
    )
    return manifest.to_dict(), totals


def _merge_sources(
    existing: Mapping[str, Any] | None,
    draft: DatasetDraft,
) -> list[dict[str, Any]]:
    merged: list[dict[str, Any]] = []
    seen: set[tuple[Any, Any, Any]] = set()
    if isinstance(existing, Mapping):
        raw_sources = existing.get("sources", [])
        if isinstance(raw_sources, list):
            for item in raw_sources:
                if not isinstance(item, Mapping):
                    continue
                key = (item.get("id"), item.get("path") or item.get("origin"), item.get("sha256"))
                if key not in seen:
                    seen.add(key)
                    merged.append(dict(item))
    for item in draft.sources:
        if not isinstance(item, Mapping):
            continue
        key = (item.get("id"), item.get("path") or item.get("origin"), item.get("sha256"))
        if key not in seen:
            seen.add(key)
            merged.append(dict(item))
    return merged


def _validate_draft_paths(field: FieldDraft) -> None:
    for label, value in (
        ("experiment", field.experiment),
        ("group", field.group),
        ("image_id", field.image_id),
        ("sample_id", field.sample_id),
    ):
        if not isinstance(value, str) or not value.strip():
            raise DatasetError(f"FieldDraft.{label} must be a non-empty string")
    parts = field.group.split("/")
    if any(not part or part in (".", "..") for part in parts):
        raise DatasetError(f"Invalid FieldDraft.group {field.group!r}")
    if "/" in field.image_id or field.image_id in (".", ".."):
        raise DatasetError(f"Invalid FieldDraft.image_id {field.image_id!r}")
    if not field.images:
        raise DatasetError(
            f"FieldDraft {field.sample_id!r} has no SourceImage entries"
        )
    destinations: set[str] = set()
    for image in field.images:
        dest = image.destination
        if not isinstance(dest, str) or not dest or "/" in dest or "\\" in dest or dest in (".", ".."):
            raise DatasetError(
                f"Invalid destination {dest!r} for source {image.source} in field {field.sample_id!r}"
            )
        if dest in destinations:
            raise DatasetError(
                f"Duplicate destination {dest!r} in field {field.sample_id!r}"
            )
        destinations.add(dest)
        source = Path(image.source)
        if not source.is_file():
            raise DatasetError(
                f"Source image does not exist for {field.sample_id!r}: {source}"
            )


def _solution_from_draft(
    field: FieldDraft,
    *,
    profile: Any,
    image_specs: tuple[ImageFileSpec, ...],
) -> SolutionRecord | None:
    if field.solution is None:
        return None
    solution = field.solution
    return SolutionRecord(
        profile=profile.profile_id,
        experiment=field.experiment,
        group=field.group,
        image_id=field.image_id,
        sample_id=field.sample_id,
        metadata=dict(field.metadata),
        counts=dict(solution.counts),
        gt_quality=solution.gt_quality,
        quality_reasons=tuple(solution.quality_reasons),
        warnings=tuple(solution.warnings),
        images=image_specs,
        provenance=dict(solution.provenance),
        profile_data=dict(solution.profile_data),
    )


def _promote(staging: Path, root: Path) -> None:
    root.parent.mkdir(parents=True, exist_ok=True)
    if not root.exists():
        os.replace(staging, root)
        return
    backup = root.with_name(f".{root.name}.backup-{os.getpid()}-{next(tempfile._get_candidate_names())}")
    os.replace(root, backup)
    try:
        os.replace(staging, root)
    except Exception:
        os.replace(backup, root)
        raise
    shutil.rmtree(backup, ignore_errors=True)


def _copy_root_files(root: Path, staging: Path) -> None:
    if not root.is_dir():
        return
    for child in sorted(root.iterdir()):
        if child.is_file() and child.name != "manifest.json":
            _link_or_copy(child, staging / child.name)


def _make_staging(root: Path) -> Path:
    root.parent.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=f".{root.name}.staging-", dir=str(root.parent)))


def _validation_error(root: Path, report: Any) -> DatasetError:
    first = report.errors[0] if report.errors else None
    if first is None:
        return DatasetError(f"Staging validation failed for {root}")
    return DatasetError(
        f"Staging validation failed for {root}: [{first.code}] {first.path}: {first.message}"
    )


def build_dataset(
    dataset_root: str | Path,
    *,
    profile: Any,
    adapters: Any,
    source: Path | None = None,
    dry_run: bool = False,
) -> ConversionSummary:
    root = Path(dataset_root).resolve()
    adapter_list = list(adapters or ())
    selected = None
    for adapter in adapter_list:
        try:
            if adapter.can_handle(source):
                selected = adapter
                break
        except Exception:
            continue
    if selected is None:
        raise DatasetError(
            f"No DataAdapter can handle source {source!r} for profile {profile.profile_id!r}"
        )
    draft = selected.build_draft(source, profile=profile)
    if not isinstance(draft, DatasetDraft):
        raise DatasetError(
            f"Adapter {getattr(selected, 'adapter_id', '?')!r} returned "
            f"{type(draft).__name__}, expected DatasetDraft"
        )
    if not draft.fields:
        raise DatasetError(
            f"Adapter {getattr(selected, 'adapter_id', '?')!r} produced an empty dataset draft"
        )
    existing_raw = _check_existing_root_for_build(root)
    draft_experiments = {field.experiment for field in draft.fields}

    planned_sources: dict[str, tuple[Path, int, str]] = {}
    planned_bytes: dict[str, bytes] = {}
    field_groups: dict[str, set[str]] = {}
    field_entries_by_experiment: dict[str, list[FieldDraft]] = {}
    for field in draft.fields:
        _validate_draft_paths(field)
        field_groups.setdefault(field.experiment, set()).add(field.group)
        field_entries_by_experiment.setdefault(field.experiment, []).append(field)
        specs: list[ImageFileSpec] = []
        for image in field.images:
            source_path = Path(image.source)
            size = int(source_path.stat().st_size)
            digest = sha256_file(source_path)
            specs.append(
                ImageFileSpec(
                    file=image.destination,
                    role=image.role,
                    channel=image.channel,
                    size=size,
                    sha256=digest,
                    width=image.width,
                    height=image.height,
                    format=image.format,
                    mode=image.mode,
                )
            )
            rel = f"images/{field.experiment}/{field.group}/{field.image_id}/{image.destination}"
            if rel in planned_sources:
                raise DatasetError(f"Duplicate planned image path {rel}")
            planned_sources[rel] = (source_path, size, digest)
        record = _solution_from_draft(field, profile=profile, image_specs=tuple(specs))
        if record is not None:
            rel = f"solutions/{field.experiment}/{field.group}/{field.image_id}.json"
            try:
                data = _json_bytes(record.to_dict())
            except (TypeError, ValueError) as exc:
                raise DatasetError(
                    f"Solution for {field.sample_id!r} is not JSON serializable: {exc}"
                ) from exc
            planned_bytes[rel] = data

    carried_experiments = _carried_experiments_from_root(root, draft_experiments) if root.is_dir() else set()
    carried_files = _carried_files(root, carried_experiments)
    carried_exception_list = _collect_carried_exceptions(existing_raw, root, carried_experiments)
    existing_inventory: dict[str, FileIntegrity] = {}
    if existing_raw is not None:
        raw_inv = existing_raw.get("inventory", [])
        if isinstance(raw_inv, list):
            for item in raw_inv:
                if not isinstance(item, Mapping):
                    continue
                p = item.get("path")
                s = item.get("size")
                h = item.get("sha256")
                if isinstance(p, str) and _is_int(s) and isinstance(h, str):
                    existing_inventory[p] = FileIntegrity(p, int(s), h)

    written: list[str] = []
    unchanged: list[str] = []

    # Desired files and their classification against existing dataset_root.
    desired_kind: dict[str, tuple[str, Any, str]] = {}
    for rel, (source_path, size, digest) in planned_sources.items():
        current = _existing_file(root, rel)
        if current is not None and sha256_file(current) == digest:
            desired_kind[rel] = ("existing", current, digest)
            unchanged.append(rel)
        else:
            desired_kind[rel] = ("source", source_path, digest)
            written.append(rel)
    for rel, data in planned_bytes.items():
        digest = hashlib.sha256(data).hexdigest()
        current = _existing_file(root, rel)
        if current is not None and sha256_file(current) == digest:
            desired_kind[rel] = ("existing", current, digest)
            unchanged.append(rel)
        else:
            desired_kind[rel] = ("bytes", data, digest)
            written.append(rel)

    for rel, path in carried_files:
        unchanged.append(rel)

    # Inventory for the manifest (planned without touching disk on dry_run).
    inventory_map: dict[str, FileIntegrity] = {}
    for rel, (_kind, _payload, digest) in desired_kind.items():
        if rel.startswith("images/"):
            if rel in planned_sources:
                _src, size, _d = planned_sources[rel]
            else:
                current = _existing_file(root, rel)
                size = int(current.stat().st_size)
            inventory_map[rel] = FileIntegrity(rel, size, digest)
        elif rel.startswith("solutions/"):
            data = planned_bytes[rel]
            inventory_map[rel] = FileIntegrity(rel, len(data), digest)
    for rel, path in carried_files:
        info = existing_inventory.get(rel)
        if info is None:
            info = FileIntegrity(rel, int(path.stat().st_size), sha256_file(path))
        inventory_map[rel] = info

    # Experiments metadata for the target dataset.
    experiments_meta: dict[str, Any] = {}
    if existing_raw is not None:
        raw_exps = existing_raw.get("experiments", {})
        if isinstance(raw_exps, Mapping):
            for exp, entry in raw_exps.items():
                if exp in carried_experiments and isinstance(entry, Mapping):
                    experiments_meta[str(exp)] = dict(entry)
    all_experiment_names = set(field_entries_by_experiment) | carried_experiments
    for exp in sorted(all_experiment_names):
        image_files = [
            rel for rel in inventory_map if rel.startswith(f"images/{exp}/")
        ]
        solution_files = [
            rel for rel in inventory_map if rel.startswith(f"solutions/{exp}/")
        ]
        groups = set(field_groups.get(exp, set()))
        if exp in carried_experiments:
            base = experiments_meta.get(exp)
            if isinstance(base, Mapping):
                raw_groups = base.get("groups", [])
                if isinstance(raw_groups, (list, tuple)):
                    groups |= {str(g) for g in raw_groups}
            base = base if isinstance(base, Mapping) else None
            experiments_meta[exp] = _experiment_entry(
                exp, groups, image_files, solution_files, profile, base=base
            )
            continue
        experiments_meta[exp] = _experiment_entry(
            exp,
            groups,
            image_files,
            solution_files,
            profile,
            provenance=draft.provenance if draft.provenance else None,
        )

    existing_provenance = existing_raw.get("provenance") if existing_raw else None
    provenance = dict(existing_provenance) if isinstance(existing_provenance, Mapping) else {}
    provenance.update(dict(draft.provenance))
    sources_merged = _merge_sources(
        existing_provenance if isinstance(existing_provenance, Mapping) else None,
        draft,
    )
    if sources_merged:
        provenance["sources"] = sources_merged
    exceptions_combined = list(carried_exception_list) + list(draft.exceptions)
    manifest_dict, _totals = _manifest_payload(
        profile=profile,
        experiments=experiments_meta,
        inventory=list(inventory_map.values()),
        exceptions=exceptions_combined,
        provenance=provenance,
    )
    manifest_bytes = _json_bytes(manifest_dict)
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    manifest_rel = "manifest.json"
    current_manifest = _existing_file(root, manifest_rel)
    manifest_unchanged = (
        current_manifest is not None and sha256_file(current_manifest) == manifest_digest
    )
    if manifest_unchanged:
        unchanged.append(manifest_rel)
    else:
        written.append(manifest_rel)

    written_sorted = sorted(set(written))
    unchanged_sorted = sorted(set(unchanged))
    if dry_run:
        return ConversionSummary(
            command="build",
            dataset_root=str(root),
            written=tuple(written_sorted),
            unchanged=tuple(unchanged_sorted),
            dry_run=True,
            ok=True,
            details={
                "adapter": getattr(selected, "adapter_id", ""),
                "experiments": sorted(all_experiment_names),
                "dry_run": True,
            },
        )

    staging = _make_staging(root)
    try:
        _copy_root_files(root, staging)
        for rel, (kind, payload, _digest) in desired_kind.items():
            target = staging / Path(rel)
            if kind in ("existing", "source"):
                _link_or_copy(Path(payload), target)
            else:
                _write_bytes(target, bytes(payload))
        for rel, path in carried_files:
            _link_or_copy(path, staging / Path(rel))
        _write_bytes(staging / "manifest.json", manifest_bytes)

        report = validate_dataset(staging, profile=profile)
        if not report.ok:
            raise _validation_error(staging, report)
        if written_sorted:
            _promote(staging, root)
            staging = None  # type: ignore[assignment]
        return ConversionSummary(
            command="build",
            dataset_root=str(root),
            written=tuple(written_sorted),
            unchanged=tuple(unchanged_sorted),
            dry_run=False,
            ok=True,
            details={
                "adapter": getattr(selected, "adapter_id", ""),
                "experiments": sorted(all_experiment_names),
                "validation": report.to_dict(),
            },
        )
    finally:
        if staging is not None and staging.exists():
            _safe_remove(staging)


def migrate_v1_to_v2(
    dataset_root: str | Path,
    *,
    profile: Any,
    legacy_codec: Any,
    dry_run: bool = False,
) -> ConversionSummary:
    root = Path(dataset_root).resolve()
    layout = resolve_layout(root)
    root = layout.root
    if not root.is_dir():
        raise DatasetError(f"Dataset root does not exist: {root}")
    manifest_path = layout.manifest_path
    if manifest_path.is_file():
        try:
            raw_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"Cannot parse manifest {manifest_path}: {exc}") from exc
        if not isinstance(raw_manifest, Mapping):
            raise DatasetError(f"Manifest {manifest_path} is not a JSON object")
        if raw_manifest.get("schema_version") == SCHEMA_VERSION:
            report = validate_dataset(root, profile=profile)
            if not report.ok:
                raise _validation_error(root, report)
            baseline = sorted(info.path for info in collect_inventory(root))
            baseline.append("manifest.json")
            return ConversionSummary(
                command="migrate_v1_to_v2",
                dataset_root=str(root),
                written=(),
                unchanged=tuple(sorted(set(baseline))),
                dry_run=dry_run,
                ok=True,
                details={"already_v2": True, "validation": report.to_dict()},
            )
    else:
        raw_manifest = None
    if raw_manifest is None:
        raise DatasetError(f"Missing manifest.json in dataset root {root}")
    if legacy_codec is None or not legacy_codec.can_handle(raw_manifest, path=manifest_path):
        raise DatasetError(
            f"Legacy codec {getattr(legacy_codec, 'codec_id', '?')!r} cannot handle "
            f"v1 manifest {manifest_path}"
        )
    upgraded_manifest = legacy_codec.upgrade_v1_manifest(raw_manifest, root=root)
    if not isinstance(upgraded_manifest, DatasetManifest):
        raise DatasetError(
            f"Legacy codec returned {type(upgraded_manifest).__name__}, expected DatasetManifest"
        )

    # Collect all v1 data files and upgrade solutions.
    image_files = sorted(
        path for path in iter_data_files(root) if path.relative_to(root).as_posix().startswith("images/")
    )
    solution_refs = list(iter_solution_files(layout))
    planned_solutions: dict[str, bytes] = {}
    for ref in solution_refs:
        rel = ref.path.relative_to(root).as_posix()
        try:
            raw_solution = json.loads(ref.path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise DatasetError(f"Cannot parse v1 solution {ref.path}: {exc}") from exc
        if not isinstance(raw_solution, Mapping):
            raise DatasetError(f"v1 solution {ref.path} is not a JSON object")
        if not legacy_codec.can_handle(raw_solution, path=ref.path):
            raise DatasetError(
                f"Legacy codec {getattr(legacy_codec, 'codec_id', '?')!r} cannot handle "
                f"solution {ref.path}"
            )
        record = legacy_codec.upgrade_v1_solution(raw_solution, path=ref.path)
        if not isinstance(record, SolutionRecord):
            raise DatasetError(
                f"Legacy codec returned {type(record).__name__}, expected SolutionRecord"
            )
        try:
            planned_solutions[rel] = _json_bytes(record.to_dict())
        except (TypeError, ValueError) as exc:
            raise DatasetError(
                f"Upgraded solution for {ref.path} is not JSON serializable: {exc}"
            ) from exc

    existing_inventory_entries: dict[str, FileIntegrity] = {}
    raw_inv = raw_manifest.get("inventory", [])
    if isinstance(raw_inv, list):
        for item in raw_inv:
            if isinstance(item, Mapping) and isinstance(item.get("path"), str):
                if _is_int(item.get("size")) and isinstance(item.get("sha256"), str):
                    existing_inventory_entries[item["path"]] = FileIntegrity(
                        item["path"], int(item["size"]), item["sha256"]
                    )

    written: list[str] = []
    unchanged: list[str] = []
    inventory_map: dict[str, FileIntegrity] = {}
    image_rel_list: list[str] = []
    for path in image_files:
        rel = path.relative_to(root).as_posix()
        image_rel_list.append(rel)
        size = int(path.stat().st_size)
        digest = sha256_file(path)
        inventory_map[rel] = FileIntegrity(rel, size, digest)
        # Images are already in their final v2 location and bytes; unchanged.
        unchanged.append(rel)
    for rel, data in planned_solutions.items():
        digest = hashlib.sha256(data).hexdigest()
        inventory_map[rel] = FileIntegrity(rel, len(data), digest)
        current = _existing_file(root, rel)
        if current is not None and sha256_file(current) == digest:
            unchanged.append(rel)
        else:
            written.append(rel)

    group_by_experiment: dict[str, set[str]] = {}
    for ref in solution_refs:
        group_by_experiment.setdefault(ref.experiment, set()).add(ref.group)
    exp_names = {rel.split("/")[1] for rel in image_rel_list}
    exp_names.update(rel.split("/")[1] for rel in planned_solutions)
    experiments_meta: dict[str, Any] = {}
    upgraded_exps = upgraded_manifest.experiments if isinstance(upgraded_manifest.experiments, Mapping) else {}
    for exp in sorted(exp_names):
        image_files_exp = [rel for rel in image_rel_list if rel.startswith(f"images/{exp}/")]
        solution_files_exp = [rel for rel in planned_solutions if rel.startswith(f"solutions/{exp}/")]
        groups = set(group_by_experiment.get(exp, set()))
        base_entry = upgraded_exps.get(exp)
        base = dict(base_entry) if isinstance(base_entry, Mapping) else None
        if base is not None:
            raw_groups = base.get("groups", [])
            if isinstance(raw_groups, (list, tuple)):
                groups |= {str(g) for g in raw_groups}
        experiments_meta[exp] = _experiment_entry(
            exp, groups, image_files_exp, solution_files_exp, profile, base=base
        )

    provenance = dict(upgraded_manifest.provenance)
    exceptions = list(upgraded_manifest.exceptions)
    manifest_dict, _totals = _manifest_payload(
        profile=profile,
        experiments=experiments_meta,
        inventory=list(inventory_map.values()),
        exceptions=exceptions,
        provenance=provenance,
    )
    manifest_bytes = _json_bytes(manifest_dict)
    manifest_digest = hashlib.sha256(manifest_bytes).hexdigest()
    current_manifest = _existing_file(root, "manifest.json")
    manifest_unchanged = (
        current_manifest is not None and sha256_file(current_manifest) == manifest_digest
    )
    if manifest_unchanged:
        unchanged.append("manifest.json")
    else:
        written.append("manifest.json")

    written_sorted = sorted(set(written))
    unchanged_sorted = sorted(set(unchanged))
    if dry_run:
        return ConversionSummary(
            command="migrate_v1_to_v2",
            dataset_root=str(root),
            written=tuple(written_sorted),
            unchanged=tuple(unchanged_sorted),
            dry_run=True,
            ok=True,
            details={"codec": getattr(legacy_codec, "codec_id", "")},
        )

    staging = _make_staging(root)
    try:
        _copy_root_files(root, staging)
        for path in image_files:
            rel = path.relative_to(root).as_posix()
            _link_or_copy(path, staging / Path(rel))
        for rel, data in planned_solutions.items():
            _write_bytes(staging / Path(rel), data)
        _write_bytes(staging / "manifest.json", manifest_bytes)

        report = validate_dataset(staging, profile=profile)
        if not report.ok:
            raise _validation_error(staging, report)
        if written_sorted:
            _promote(staging, root)
            staging = None  # type: ignore[assignment]
        return ConversionSummary(
            command="migrate_v1_to_v2",
            dataset_root=str(root),
            written=tuple(written_sorted),
            unchanged=tuple(unchanged_sorted),
            dry_run=False,
            ok=True,
            details={
                "codec": getattr(legacy_codec, "codec_id", ""),
                "validation": report.to_dict(),
            },
        )
    finally:
        if staging is not None and staging.exists():
            _safe_remove(staging)
