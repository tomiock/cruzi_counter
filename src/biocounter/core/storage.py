"""Lossless serialization helpers for generic result data."""

from __future__ import annotations

import base64
import math
from pathlib import Path
from typing import Any, Mapping, Optional
import zlib

import numpy as np

from .config import ConfigSchema, ConfigValues
from .errors import InputError
from .models import (
    FieldStats,
    Geometry,
    HostObject,
    ImageSet,
    Provenance,
    StageDiagnostics,
    TargetObject,
)
from .pipeline import ImageAnalysisResult


def _put_varint(value: int, out: bytearray) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _read_varint(raw: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(raw):
            raise InputError("Truncated label_map RLE payload")
        byte = raw[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7


def _zigzag_encode(value: int) -> int:
    return (value << 1) if value >= 0 else ((-value << 1) - 1)


def _zigzag_decode(value: int) -> int:
    return (value >> 1) if not (value & 1) else -((value + 1) >> 1)


def pack_label_map(labels: np.ndarray) -> dict[str, Any]:
    """Encode a 2D integer label map as deterministic RLE + zlib + base64."""
    arr = np.asarray(labels, dtype=np.int32)
    if arr.ndim != 2:
        raise InputError(f"labels must be 2D, got shape {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    flat = arr.ravel()
    if flat.size == 0:
        values = np.zeros(0, dtype=np.int32)
        lengths = np.zeros(0, dtype=np.int64)
    else:
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [flat.size]))
        values = flat[starts]
        lengths = ends - starts
    out = bytearray()
    _put_varint(len(values), out)
    for value in values.tolist():
        _put_varint(_zigzag_encode(int(value)), out)
    for length in lengths.tolist():
        _put_varint(int(length), out)
    data = base64.b64encode(zlib.compress(bytes(out), 9)).decode("ascii")
    return {"shape": [h, w], "encoding": "rle-zlib-b64", "data": data}


def unpack_label_map(payload: dict[str, Any]) -> np.ndarray:
    """Decode a label_map produced by :func:`pack_label_map`."""
    if not isinstance(payload, dict):
        raise InputError("label_map must be a JSON object")
    shape = payload.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise InputError("label_map.shape must be [height, width]")
    try:
        h, w = int(shape[0]), int(shape[1])
    except (TypeError, ValueError) as exc:
        raise InputError("label_map.shape must be [height, width]") from exc
    if h < 0 or w < 0:
        raise InputError("label_map.shape cannot be negative")
    try:
        raw = zlib.decompress(base64.b64decode(str(payload.get("data", ""))))
        pos = 0
        n_runs, pos = _read_varint(raw, pos)
        values = np.empty(n_runs, dtype=np.int32)
        lengths = np.empty(n_runs, dtype=np.int64)
        for idx in range(n_runs):
            encoded, pos = _read_varint(raw, pos)
            values[idx] = _zigzag_decode(encoded)
        for idx in range(n_runs):
            length, pos = _read_varint(raw, pos)
            lengths[idx] = length
        if pos != len(raw):
            raise InputError("Trailing bytes in label_map RLE payload")
        total = int(lengths.sum()) if n_runs else 0
        if total != h * w:
            raise InputError(
                f"label_map RLE total {total} does not match shape ({h}, {w})"
            )
        flat = np.repeat(values, lengths) if n_runs else np.zeros(0, dtype=np.int32)
        return flat.reshape((h, w)).astype(np.int32, copy=False)
    except InputError:
        raise
    except Exception as exc:
        raise InputError(f"Invalid label_map payload: {exc}") from exc


# ---------------------------------------------------------------------------
# Generic JSON serialization for result-domain objects
# ---------------------------------------------------------------------------


def _json_value(value: Any, label: str) -> Any:
    """Return a JSON-safe copy of a diagnostics/metrics value."""
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, str)):
        return value
    if isinstance(value, (int, float)):
        if not math.isfinite(float(value)):
            raise ValueError(f"{label} contains a non-finite number")
        return value
    if isinstance(value, Mapping):
        return {
            str(key): _json_value(item, f"{label}.{key}")
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _json_value(item, f"{label}[{index}]")
            for index, item in enumerate(value)
        ]
    raise ValueError(f"{label} contains unsupported value {type(value).__name__}")


def _int_value(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return int(value)


def _number_value(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{label} must be a number, got {value!r}")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite, got {value!r}")
    return number


def _mapping_value(value: Any, label: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a JSON object, got {type(value).__name__}")
    return dict(value)


def config_to_dict(config: ConfigValues) -> dict[str, Any]:
    if not isinstance(config, ConfigValues):
        raise ValueError(
            f"config must be a ConfigValues instance, got {type(config).__name__}"
        )
    return dict(config.to_dict())


def config_from_dict(
    schema: ConfigSchema, raw: Any, *, allow_partial: bool = False
) -> ConfigValues:
    data = _mapping_value(raw, "config")
    if allow_partial:
        return ConfigValues.from_partial(schema, data)
    return ConfigValues.from_dict(schema, data)


def _geometry_to_dict(geometry: Geometry) -> dict[str, Any]:
    return {
        "x": float(geometry.x),
        "y": float(geometry.y),
        "area": int(geometry.area),
        "solidity": float(geometry.solidity),
        "equiv_radius": (
            None if geometry.equiv_radius is None else float(geometry.equiv_radius)
        ),
        "contour_xy": (
            None
            if geometry.contour_xy is None
            else [[float(x), float(y)] for x, y in geometry.contour_xy]
        ),
        "mean_intensity": (
            None
            if geometry.mean_intensity is None
            else float(geometry.mean_intensity)
        ),
        "peak_intensity": (
            None
            if geometry.peak_intensity is None
            else float(geometry.peak_intensity)
        ),
    }


def _missing(label: str, key: str) -> Any:
    raise ValueError(f"{label} is missing required field '{key}'")


def _geometry_from_dict(raw: Any, label: str) -> Geometry:
    data = _mapping_value(raw, label)
    contour_raw = data.get("contour_xy")
    contour = None
    if contour_raw is not None:
        if not isinstance(contour_raw, list):
            raise ValueError(f"{label}.contour_xy must be a list or null")
        contour = []
        for index, point in enumerate(contour_raw):
            if not isinstance(point, (list, tuple)) or len(point) != 2:
                raise ValueError(f"{label}.contour_xy[{index}] must be [x, y]")
            contour.append(
                (
                    _number_value(point[0], f"{label}.contour_xy[{index}][0]"),
                    _number_value(point[1], f"{label}.contour_xy[{index}][1]"),
                )
            )
    equiv = data.get("equiv_radius")
    mean = data.get("mean_intensity")
    peak = data.get("peak_intensity")
    if "x" not in data:
        _missing(label, "x")
    if "y" not in data:
        _missing(label, "y")
    return Geometry(
        x=_number_value(data["x"], f"{label}.x"),
        y=_number_value(data["y"], f"{label}.y"),
        area=_int_value(data.get("area", 0), f"{label}.area"),
        solidity=_number_value(data.get("solidity", 1.0), f"{label}.solidity"),
        equiv_radius=(
            None if equiv is None else _number_value(equiv, f"{label}.equiv_radius")
        ),
        contour_xy=contour,
        mean_intensity=(
            None if mean is None else _number_value(mean, f"{label}.mean_intensity")
        ),
        peak_intensity=(
            None if peak is None else _number_value(peak, f"{label}.peak_intensity")
        ),
    )


def _measurements_to_dict(measurements: Mapping[str, Any]) -> dict[str, float]:
    return {
        str(key): _number_value(value, f"measurements[{key}]")
        for key, value in measurements.items()
    }


def _measurements_from_dict(raw: Any, label: str) -> dict[str, float]:
    if raw is None:
        return {}
    data = _mapping_value(raw, label)
    return {
        str(key): _number_value(value, f"{label}[{key}]")
        for key, value in data.items()
    }


def _optional_int(value: Any, label: str) -> Optional[int]:
    if value is None:
        return None
    return _int_value(value, label)


def _optional_number(value: Any, label: str) -> Optional[float]:
    if value is None:
        return None
    return _number_value(value, label)


def _optional_string(value: Any, label: str) -> Optional[str]:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string or null")
    return value


def host_to_dict(host: HostObject) -> dict[str, Any]:
    return {
        "id": int(host.id),
        "geometry": _geometry_to_dict(host.geometry),
        "class_id": host.class_id,
        "touches_border": bool(host.touches_border),
        "border_state": host.border_state,
        "manual": bool(host.manual),
        "uncertain": bool(host.uncertain),
        "uncertainty_reason": host.uncertainty_reason,
        "confidence": (
            None if host.confidence is None else float(host.confidence)
        ),
        "measurements": _measurements_to_dict(host.measurements),
    }


def host_from_dict(raw: Any, *, label: str = "host") -> HostObject:
    data = _mapping_value(raw, label)
    if "id" not in data:
        raise ValueError(f"{label} is missing required field 'id'")
    if "geometry" not in data:
        raise ValueError(f"{label} is missing required field 'geometry'")
    confidence = data.get("confidence")
    return HostObject(
        id=_int_value(data["id"], f"{label}.id"),
        geometry=_geometry_from_dict(data["geometry"], f"{label}.geometry"),
        class_id=_optional_string(data.get("class_id"), f"{label}.class_id"),
        touches_border=bool(data.get("touches_border", False)),
        border_state=_optional_string(
            data.get("border_state"), f"{label}.border_state"
        ),
        manual=bool(data.get("manual", False)),
        uncertain=bool(data.get("uncertain", False)),
        uncertainty_reason=_optional_string(
            data.get("uncertainty_reason"), f"{label}.uncertainty_reason"
        ),
        confidence=(
            None
            if confidence is None
            else _number_value(confidence, f"{label}.confidence")
        ),
        measurements=_measurements_from_dict(
            data.get("measurements"), f"{label}.measurements"
        ),
    )


def target_to_dict(target: TargetObject) -> dict[str, Any]:
    return {
        "id": int(target.id),
        "geometry": _geometry_to_dict(target.geometry),
        "class_id": target.class_id,
        "flagellated": bool(target.flagellated),
        "host_id": None if target.host_id is None else int(target.host_id),
        "distance_to_host": (
            None
            if target.distance_to_host is None
            else float(target.distance_to_host)
        ),
        "group_id": None if target.group_id is None else int(target.group_id),
        "manual": bool(target.manual),
        "uncertain": bool(target.uncertain),
        "uncertainty_reason": target.uncertainty_reason,
        "confidence": (
            None if target.confidence is None else float(target.confidence)
        ),
        "measurements": _measurements_to_dict(target.measurements),
        "count_state": target.count_state,
    }


def target_from_dict(raw: Any, *, label: str = "target") -> TargetObject:
    data = _mapping_value(raw, label)
    if "id" not in data:
        raise ValueError(f"{label} is missing required field 'id'")
    if "geometry" not in data:
        raise ValueError(f"{label} is missing required field 'geometry'")
    confidence = data.get("confidence")
    flagellated = data.get("flagellated", False)
    if not isinstance(flagellated, bool):
        raise ValueError(f"{label}.flagellated must be a boolean")
    return TargetObject(
        id=_int_value(data["id"], f"{label}.id"),
        geometry=_geometry_from_dict(data["geometry"], f"{label}.geometry"),
        class_id=_optional_string(data.get("class_id"), f"{label}.class_id"),
        flagellated=flagellated,
        host_id=_optional_int(data.get("host_id"), f"{label}.host_id"),
        distance_to_host=_optional_number(
            data.get("distance_to_host"), f"{label}.distance_to_host"
        ),
        group_id=_optional_int(data.get("group_id"), f"{label}.group_id"),
        manual=bool(data.get("manual", False)),
        uncertain=bool(data.get("uncertain", False)),
        uncertainty_reason=_optional_string(
            data.get("uncertainty_reason"), f"{label}.uncertainty_reason"
        ),
        confidence=(
            None
            if confidence is None
            else _number_value(confidence, f"{label}.confidence")
        ),
        measurements=_measurements_from_dict(
            data.get("measurements"), f"{label}.measurements"
        ),
        count_state=_optional_string(
            data.get("count_state"), f"{label}.count_state"
        ),
    )


def stats_to_dict(stats: FieldStats) -> dict[str, Any]:
    if not isinstance(stats, FieldStats):
        raise ValueError(
            f"stats must be a FieldStats instance, got {type(stats).__name__}"
        )
    return stats.to_dict()


def stats_from_dict(raw: Any) -> FieldStats:
    data = _mapping_value(raw, "stats")
    values_raw = _mapping_value(data.get("values"), "stats.values")
    values: dict[str, int | float] = {}
    for key, value in values_raw.items():
        if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
            raise ValueError(f"stats.values[{key!r}] must be numeric")
        if isinstance(value, (int, np.integer)):
            values[str(key)] = int(value)
        else:
            values[str(key)] = _number_value(value, f"stats.values[{key!r}]")
    per_raw = _mapping_value(
        data.get("per_host_counts"), "stats.per_host_counts"
    )
    per_host: dict[int, int] = {}
    for key, value in per_raw.items():
        try:
            host_id = int(key)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"stats.per_host_counts key {key!r} is not an integer ID"
            ) from exc
        if str(host_id) != str(key):
            raise ValueError(
                f"stats.per_host_counts key {key!r} is not an integer ID"
            )
        count = _int_value(value, f"stats.per_host_counts[{key!r}]")
        if count < 0:
            raise ValueError(
                f"stats.per_host_counts[{key!r}] must be non-negative"
            )
        per_host[host_id] = count
    return FieldStats(values=values, per_host_counts=per_host)


def diagnostics_to_dict(
    diagnostics: Mapping[str, StageDiagnostics],
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in diagnostics.items():
        if not isinstance(value, StageDiagnostics):
            raise ValueError(
                f"diagnostics[{key!r}] must be a StageDiagnostics instance"
            )
        result[str(key)] = _json_value(
            value.to_dict(), f"diagnostics[{key!r}]"
        )
    return result


def diagnostics_from_dict(raw: Any) -> dict[str, StageDiagnostics]:
    data = _mapping_value(raw, "diagnostics")
    result: dict[str, StageDiagnostics] = {}
    for key, item in data.items():
        label = f"diagnostics[{key!r}]"
        entry = _mapping_value(item, label)
        stage_id = entry.get("stage_id", key)
        if not isinstance(stage_id, str) or not stage_id:
            raise ValueError(f"{label}.stage_id must be a non-empty string")
        duration = _number_value(
            entry.get("duration_ms", 0.0), f"{label}.duration_ms"
        )
        if duration < 0:
            raise ValueError(f"{label}.duration_ms must be non-negative")
        counts_raw = _mapping_value(entry.get("counts", {}), f"{label}.counts")
        counts: dict[str, int] = {}
        for count_key, count_value in counts_raw.items():
            counts[str(count_key)] = _int_value(
                count_value, f"{label}.counts[{count_key!r}]"
            )
        metrics = _json_value(
            _mapping_value(entry.get("metrics", {}), f"{label}.metrics"),
            f"{label}.metrics",
        )
        warnings_raw = entry.get("warnings", [])
        if not isinstance(warnings_raw, list) or not all(
            isinstance(item, str) for item in warnings_raw
        ):
            raise ValueError(f"{label}.warnings must be a list of strings")
        result[str(key)] = StageDiagnostics(
            stage_id=stage_id,
            duration_ms=float(duration),
            counts=counts,
            metrics=metrics,
            warnings=list(warnings_raw),
        )
    return result


def image_set_to_dict(image_set: ImageSet) -> dict[str, Any]:
    if not isinstance(image_set, ImageSet):
        raise ValueError(
            f"image_set must be an ImageSet instance, got {type(image_set).__name__}"
        )
    payload: dict[str, Any] = {
        "sample_id": str(image_set.sample_id),
        "metadata": _json_value(dict(image_set.metadata), "image_set.metadata"),
        "channels": {
            str(key): (None if value is None else str(value))
            for key, value in image_set.channels.items()
        },
    }
    if image_set.reference_paths:
        payload["reference_paths"] = {
            str(key): (None if value is None else str(value))
            for key, value in image_set.reference_paths.items()
        }
    return payload


def image_set_from_dict(raw: Any) -> ImageSet:
    data = _mapping_value(raw, "image_set")
    sample_id = data.get("sample_id")
    if not isinstance(sample_id, str):
        raise ValueError("image_set.sample_id must be a string")
    metadata = _mapping_value(data.get("metadata", {}), "image_set.metadata")
    channels_raw = _mapping_value(data.get("channels"), "image_set.channels")
    channels: dict[str, Any] = {}
    reference_paths: dict[str, Any] = {}
    for key, value in channels_raw.items():
        k = str(key)
        if value is None:
            path_val: Any = None
        elif isinstance(value, str):
            path_val = Path(value)
        else:
            raise ValueError(f"image_set.channels[{key!r}] must be a path string")
        lower = k.casefold()
        if lower == "ch4":
            continue
        if lower == "contar":
            if path_val is not None:
                reference_paths["contar"] = path_val
            continue
        channels[k] = path_val
    ref_raw = data.get("reference_paths")
    if ref_raw is not None:
        ref_map = _mapping_value(ref_raw, "image_set.reference_paths")
        for key, value in ref_map.items():
            if value is None:
                reference_paths[str(key)] = None
            elif isinstance(value, str):
                reference_paths[str(key)] = Path(value)
            else:
                raise ValueError(
                    f"image_set.reference_paths[{key!r}] must be a path string"
                )
    return ImageSet(
        sample_id=sample_id,
        metadata=metadata,
        channels=channels,
        reference_paths=reference_paths,
    )


def provenance_to_dict(provenance: Optional[Provenance]) -> Optional[dict[str, Any]]:
    if provenance is None:
        return None
    if not isinstance(provenance, Provenance):
        raise ValueError(
            f"provenance must be a Provenance instance, got {type(provenance).__name__}"
        )
    return {
        "profile_id": str(provenance.profile_id),
        "profile_version": int(provenance.profile_version),
        "stage_strategy_ids": {
            str(key): str(value)
            for key, value in provenance.stage_strategy_ids.items()
        },
    }


def provenance_from_dict(raw: Any) -> Optional[Provenance]:
    if raw is None:
        return None
    data = _mapping_value(raw, "provenance")
    profile_id = data.get("profile_id")
    if not isinstance(profile_id, str) or not profile_id:
        raise ValueError("provenance.profile_id must be a non-empty string")
    profile_version = _int_value(
        data.get("profile_version"), "provenance.profile_version"
    )
    stage_raw = _mapping_value(
        data.get("stage_strategy_ids", {}), "provenance.stage_strategy_ids"
    )
    stage_ids: dict[str, str] = {}
    for key, value in stage_raw.items():
        if not isinstance(value, str):
            raise ValueError(
                f"provenance.stage_strategy_ids[{key!r}] must be a string"
            )
        stage_ids[str(key)] = value
    return Provenance(
        profile_id=profile_id,
        profile_version=profile_version,
        stage_strategy_ids=stage_ids,
    )


def result_to_dict(result: ImageAnalysisResult) -> dict[str, Any]:
    if not isinstance(result, ImageAnalysisResult):
        raise ValueError(
            f"result must be an ImageAnalysisResult, got {type(result).__name__}"
        )
    return {
        "image_set": image_set_to_dict(result.image_set),
        "hosts": [host_to_dict(host) for host in result.hosts],
        "border_hosts": [host_to_dict(host) for host in result.border_hosts],
        "targets": [target_to_dict(target) for target in result.targets],
        "stats": stats_to_dict(result.stats),
        "host_labels": (
            None
            if result.host_labels is None
            else pack_label_map(result.host_labels)
        ),
        "image_shape": (
            None
            if result.image_shape is None
            else [int(result.image_shape[0]), int(result.image_shape[1])]
        ),
        "diagnostics": diagnostics_to_dict(result.diagnostics),
        "applied_config": (
            None
            if result.applied_config is None
            else config_to_dict(result.applied_config)
        ),
        "provenance": provenance_to_dict(result.provenance),
    }


def result_from_dict(
    raw: Any,
    profile: Any,
    *,
    fallback_config: Optional[ConfigValues] = None,
) -> ImageAnalysisResult:
    data = _mapping_value(raw, "result")
    schema = getattr(profile, "config_schema", None)
    if schema is None:
        raise ValueError("profile is missing config_schema")
    image_set = image_set_from_dict(data.get("image_set"))
    hosts_raw = data.get("hosts", [])
    border_raw = data.get("border_hosts", [])
    targets_raw = data.get("targets", [])
    for label, value in (
        ("result.hosts", hosts_raw),
        ("result.border_hosts", border_raw),
        ("result.targets", targets_raw),
    ):
        if not isinstance(value, list):
            raise ValueError(f"{label} must be a list")
    hosts = [
        host_from_dict(item, label=f"result.hosts[{index}]")
        for index, item in enumerate(hosts_raw)
    ]
    border_hosts = [
        host_from_dict(item, label=f"result.border_hosts[{index}]")
        for index, item in enumerate(border_raw)
    ]
    targets = [
        target_from_dict(item, label=f"result.targets[{index}]")
        for index, item in enumerate(targets_raw)
    ]
    stats = stats_from_dict(data.get("stats"))
    labels_raw = data.get("host_labels")
    host_labels = (
        None
        if labels_raw is None
        else unpack_label_map(_mapping_value(labels_raw, "result.host_labels"))
    )
    shape_raw = data.get("image_shape")
    image_shape: Optional[tuple[int, int]] = None
    if shape_raw is not None:
        if not isinstance(shape_raw, (list, tuple)) or len(shape_raw) != 2:
            raise ValueError("result.image_shape must be [height, width] or null")
        height = _int_value(shape_raw[0], "result.image_shape[0]")
        width = _int_value(shape_raw[1], "result.image_shape[1]")
        if height <= 0 or width <= 0:
            raise ValueError("result.image_shape must be positive")
        image_shape = (height, width)
    if image_shape is None and host_labels is not None:
        image_shape = (int(host_labels.shape[0]), int(host_labels.shape[1]))
    diagnostics = diagnostics_from_dict(data.get("diagnostics", {}))
    if "applied_config" in data and data["applied_config"] is not None:
        applied_config = config_from_dict(
            schema, data["applied_config"], allow_partial=True
        )
    elif fallback_config is not None:
        applied_config = ConfigValues.from_dict(schema, fallback_config.to_dict())
    else:
        applied_config = None
    return ImageAnalysisResult(
        image_set=image_set,
        hosts=hosts,
        border_hosts=border_hosts,
        targets=targets,
        stats=stats,
        host_labels=host_labels,
        image_shape=image_shape,
        diagnostics=diagnostics,
        applied_config=applied_config,
        provenance=provenance_from_dict(data.get("provenance")),
    )
