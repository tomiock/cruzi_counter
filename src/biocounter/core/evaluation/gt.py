"""Generic ground-truth loader supporting v2 datasets, v1 via explicit codec, and flat legacy JSON."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ..contracts import Profile
from ..data import LegacyDataCodec, open_dataset, validate_gt_quality
from ..errors import DatasetError
from .models import GroundTruthRecord


def _validate_int_or_none(value: Any, *, allow_none: bool, ctx: str) -> int | None:
    if value is None and allow_none:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise DatasetError(f"{ctx}: must be an integer for benchmark GT")
    return int(value)


def _required_count_ids(profile: Profile) -> tuple[str, ...]:
    return tuple(spec.count_id for spec in profile.evaluation.counts)


def _valid_count_ids(profile: Profile) -> set[str]:
    ids = {spec.id for spec in profile.counts}
    ids.update(spec.count_id for spec in profile.evaluation.counts)
    return ids


def _load_v2_solution_payload(
    payload: Mapping[str, Any],
    path: Path,
    profile: Profile,
) -> GroundTruthRecord:
    sample_id = payload.get("sample_id")
    if not isinstance(sample_id, str) or not sample_id:
        raise DatasetError(f"{path}: expected non-empty string 'sample_id'")
    counts = payload.get("counts")
    if not isinstance(counts, dict):
        raise DatasetError(f"{path}: expected JSON object 'counts'")
    gt_quality = str(payload.get("gt_quality", "exact"))
    try:
        validate_gt_quality(gt_quality)
    except Exception as exc:
        raise DatasetError(f"{path}: invalid gt_quality {gt_quality!r}") from exc

    valid_ids = _valid_count_ids(profile)
    normalized: dict[str, int | None] = {}
    for key, value in counts.items():
        if valid_ids and key not in valid_ids:
            raise DatasetError(f"{path}: unknown count key {key!r} for profile {profile.profile_id!r}")
        normalized[key] = _validate_int_or_none(
            value,
            allow_none=(gt_quality != "exact"),
            ctx=f"{path}: counts[{key!r}]",
        )

    if gt_quality == "exact":
        for count_id in _required_count_ids(profile):
            if count_id not in normalized or normalized[count_id] is None:
                raise DatasetError(
                    f"{path}: exact GT solution is missing required count {count_id!r}"
                )

    raw_reasons = payload.get("quality_reasons") or ()
    reasons = tuple(str(r) for r in raw_reasons) if isinstance(raw_reasons, (list, tuple)) else (str(raw_reasons),)
    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    return GroundTruthRecord(
        sample_id=sample_id,
        counts=normalized,
        gt_quality=gt_quality,  # type: ignore[arg-type]
        quality_reasons=reasons,
        metadata=dict(metadata),
    )


def _load_v1_solution_payload(
    payload: Mapping[str, Any],
    path: Path,
    profile: Profile,
    legacy_codec: LegacyDataCodec | None,
) -> GroundTruthRecord:
    if legacy_codec is None:
        raise DatasetError(
            f"{path}: v1 solution JSON requires an explicit legacy_codec for profile {profile.profile_id!r}"
        )
    has_v1_layout = bool(
        payload.get("experiment") and payload.get("group") and payload.get("image_id")
    )
    if not has_v1_layout:
        sample_id = payload.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id:
            raise DatasetError(f"{path}: expected non-empty string 'sample_id'")
        raw_counts = payload.get("counts")
        if not isinstance(raw_counts, dict):
            raise DatasetError(f"{path}: expected JSON object 'counts'")
        legacy_keys = profile.evaluation.legacy_gt_keys
        valid_ids = _valid_count_ids(profile)
        normalized_min: dict[str, int | None] = {}
        for key, value in raw_counts.items():
            if key in legacy_keys:
                count_id = legacy_keys[key]
            elif key in valid_ids:
                count_id = key
            else:
                raise DatasetError(
                    f"{path}: unknown count key {key!r} for profile {profile.profile_id!r}"
                )
            normalized_min[count_id] = _validate_int_or_none(
                value,
                allow_none=False,
                ctx=f"{path}: counts[{key!r}]",
            )
        for spec in profile.evaluation.counts:
            if spec.count_id not in normalized_min or normalized_min[spec.count_id] is None:
                raise DatasetError(
                    f"{path}: counts[{spec.report_key!r}] must be an integer for benchmark GT"
                )
        return GroundTruthRecord(
            sample_id=sample_id,
            counts=normalized_min,
            gt_quality="exact",
        )
    decoded = legacy_codec.upgrade_v1_solution(payload, path=path)
    valid_ids = _valid_count_ids(profile)
    normalized: dict[str, int | None] = {}
    for key, value in decoded.counts.items():
        if valid_ids and key not in valid_ids:
            raise DatasetError(f"{path}: unknown count key {key!r} for profile {profile.profile_id!r}")
        normalized[key] = _validate_int_or_none(
            value,
            allow_none=(decoded.gt_quality != "exact"),
            ctx=f"{path}: counts[{key!r}]",
        )
    if decoded.gt_quality == "exact":
        for count_id in _required_count_ids(profile):
            if count_id not in normalized or normalized[count_id] is None:
                raise DatasetError(
                    f"{path}: exact GT solution is missing required count {count_id!r}"
                )
    return GroundTruthRecord(
        sample_id=decoded.sample_id,
        counts=normalized,
        gt_quality=decoded.gt_quality,  # type: ignore[arg-type]
        quality_reasons=tuple(decoded.quality_reasons),
        metadata=dict(decoded.metadata),
    )


def _load_solution_file(
    path: Path,
    profile: Profile,
    legacy_codec: LegacyDataCodec | None,
) -> GroundTruthRecord:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"{path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"{path}: expected a JSON object")

    schema_version = payload.get("schema_version")
    if schema_version == 2:
        return _load_v2_solution_payload(payload, path, profile)
    if schema_version in (None, 1):
        return _load_v1_solution_payload(payload, path, profile, legacy_codec)
    raise DatasetError(f"{path}: unsupported solution schema_version {schema_version!r}")


def _load_solution_dir(
    gt_dir: Path,
    profile: Profile,
    legacy_codec: LegacyDataCodec | None,
) -> tuple[GroundTruthRecord, ...]:
    # Full standardized dataset root with manifest.json
    if (gt_dir / "manifest.json").is_file():
        dataset = open_dataset(gt_dir, profile=profile, legacy_codec=legacy_codec)
        records: list[GroundTruthRecord] = []
        seen: set[str] = set()
        for sol in dataset.solutions:
            if sol.sample_id in seen:
                raise DatasetError(f"{gt_dir}: duplicate sample_id {sol.sample_id!r}")
            seen.add(sol.sample_id)
            if sol.gt_quality == "exact":
                for count_id in _required_count_ids(profile):
                    val = sol.counts.get(count_id)
                    if val is None or isinstance(val, bool) or not isinstance(val, int):
                        raise DatasetError(
                            f"{sol.solution_path}: exact GT solution is missing required integer count {count_id!r}"
                        )
            records.append(
                GroundTruthRecord(
                    sample_id=sol.sample_id,
                    counts=dict(sol.counts),
                    gt_quality=sol.gt_quality,  # type: ignore[arg-type]
                    quality_reasons=tuple(sol.quality_reasons),
                    metadata=dict(sol.metadata),
                )
            )
        if not records:
            raise DatasetError(f"{gt_dir}: no solution *.json files found")
        return tuple(records)

    json_paths = sorted(gt_dir.rglob("*.json"))
    if not json_paths:
        raise DatasetError("no solution *.json files found")

    records = []
    seen = set()
    for path in json_paths:
        record = _load_solution_file(path, profile, legacy_codec)
        if record.sample_id in seen:
            raise DatasetError(f"{path}: duplicate sample_id {record.sample_id!r}")
        seen.add(record.sample_id)
        records.append(record)
    return tuple(records)


def _load_flat_legacy_gt(
    gt_path: Path,
    payload: Mapping[str, Any],
    profile: Profile,
) -> tuple[GroundTruthRecord, ...]:
    legacy_keys = profile.evaluation.legacy_gt_keys
    if not legacy_keys:
        raise DatasetError(
            f"{gt_path}: profile {profile.profile_id!r} does not declare legacy_gt_keys"
        )
    valid_ids = _valid_count_ids(profile)
    records: list[GroundTruthRecord] = []
    seen: set[str] = set()
    for sample_id, raw_counts in payload.items():
        if not isinstance(sample_id, str) or not sample_id:
            raise DatasetError(f"{gt_path}: expected non-empty string sample_id")
        if sample_id in seen:
            raise DatasetError(f"{gt_path}: duplicate sample_id {sample_id!r}")
        seen.add(sample_id)
        if not isinstance(raw_counts, dict):
            raise DatasetError(f"{gt_path}: expected JSON object counts for {sample_id!r}")
        normalized: dict[str, int | None] = {}
        for key, value in raw_counts.items():
            if key in legacy_keys:
                count_id = legacy_keys[key]
            elif key in valid_ids:
                count_id = key
            else:
                raise DatasetError(
                    f"{gt_path}: unknown legacy GT count key {key!r} for {sample_id!r}"
                )
            normalized[count_id] = _validate_int_or_none(
                value,
                allow_none=False,
                ctx=f"{gt_path}: {sample_id!r}.counts[{key!r}]",
            )
        records.append(
            GroundTruthRecord(
                sample_id=sample_id,
                counts=normalized,
                gt_quality="exact",
            )
        )
    return tuple(records)


def load_ground_truth(
    path: str | Path,
    *,
    profile: Profile,
    legacy_codec: LegacyDataCodec | None = None,
) -> tuple[GroundTruthRecord, ...]:
    """Load ground truth from a standardized v2 dataset/dir, v1 dir/file with codec, or flat legacy JSON."""
    gt_path = Path(path)
    if gt_path.is_dir():
        return _load_solution_dir(gt_path, profile, legacy_codec)

    try:
        payload = json.loads(gt_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetError(f"Could not read GT file {gt_path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetError(f"Could not read GT file {gt_path}: expected a JSON object")

    # Single solution JSON file (v2 or v1)
    if "sample_id" in payload and "counts" in payload:
        return (_load_solution_file(gt_path, profile, legacy_codec),)

    # Flat legacy JSON mapping: sample_id -> counts dict
    return _load_flat_legacy_gt(gt_path, payload, profile)
