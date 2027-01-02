"""Generic headless analysis pipeline, stage runner, and batch API."""

from __future__ import annotations

import math
import numbers
import time
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence

import numpy as np
from PIL import Image

from .config import ConfigValues
from .contracts import Profile
from .errors import BiocounterError, ConfigError, InputError, ProfileContractError, StageError
from .io import load_rgb_image
from .models import (
    AssociationResult,
    FieldStats,
    HostDetectionResult,
    HostObject,
    ImageSet,
    LoadedField,
    Provenance,
    StageDiagnostics,
    TargetClassificationResult,
    TargetDetectionResult,
    TargetObject,
)

_STAGE_STRATEGY_ATTRS = {
    "host_detector": "host_detector",
    "target_detector": "target_detector",
    "target_classifier": "target_classifier",
    "associator": "associator",
}


@dataclass
class StageDetections:
    """Raw outputs and diagnostics produced by requested pipeline stages."""

    hosts: list[HostObject] = field(default_factory=list)
    border_hosts: list[HostObject] = field(default_factory=list)
    targets: list[TargetObject] = field(default_factory=list)
    host_labels: Optional[np.ndarray] = None
    image_shape: Optional[tuple[int, int]] = None
    diagnostics: dict[str, StageDiagnostics] = field(default_factory=dict)
    applied_config: Optional[ConfigValues] = None
    provenance: Optional[Provenance] = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass
class ImageAnalysisResult:
    """Pure core result for one field of view (no review or profile fields)."""

    image_set: ImageSet
    hosts: list[HostObject] = field(default_factory=list)
    border_hosts: list[HostObject] = field(default_factory=list)
    targets: list[TargetObject] = field(default_factory=list)
    stats: FieldStats = field(default_factory=FieldStats)
    host_labels: Optional[np.ndarray] = None
    image_shape: Optional[tuple[int, int]] = None
    diagnostics: dict[str, StageDiagnostics] = field(default_factory=dict)
    applied_config: Optional[ConfigValues] = None
    provenance: Optional[Provenance] = None
    timings_ms: dict[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class BatchProgress:
    done: int
    total: int
    sample_id: str


@dataclass(frozen=True)
class FieldFailure:
    sample_id: str
    stage_id: str
    error_type: str
    message: str


@dataclass
class BatchResult:
    results: list[ImageAnalysisResult] = field(default_factory=list)
    errors: list[FieldFailure] = field(default_factory=list)
    cancelled: bool = False


def _validate_config(profile: Profile, config: Optional[ConfigValues]) -> ConfigValues:
    if not hasattr(profile, "profile_id") or not hasattr(profile, "config_schema"):
        raise ProfileContractError("Profile is missing required attributes")
    if config is None:
        return ConfigValues.defaults(profile.config_schema)
    if not isinstance(config, ConfigValues):
        raise ConfigError("config must be a ConfigValues instance or None")
    if config.schema is not profile.config_schema:
        raise ConfigError(
            f"Config schema does not match profile {getattr(profile, 'profile_id', '?')!r}"
        )
    return config


def _stage_map(profile: Profile) -> dict[str, Any]:
    stages = getattr(profile, "stages", None)
    if not stages:
        raise ProfileContractError("Profile declares no stages")
    mapping: dict[str, Any] = {}
    for spec in stages:
        if not hasattr(spec, "id") or spec.id in mapping:
            raise ProfileContractError(f"Invalid or duplicate stage id: {getattr(spec, 'id', spec)!r}")
        mapping[spec.id] = spec
    for spec in stages:
        for dependency in getattr(spec, "depends_on", ()):  # type: ignore[union-attr]
            if dependency not in mapping:
                raise ProfileContractError(
                    f"Stage {spec.id!r} depends on unknown stage {dependency!r}"
                )
    return mapping


def _resolve_stages(
    profile: Profile, stages: Optional[Sequence[str]]
) -> list[Any]:
    mapping = _stage_map(profile)
    if stages is None:
        requested = list(mapping)
    else:
        requested = list(stages)
        for stage_id in requested:
            if stage_id not in mapping:
                raise ProfileContractError(f"Unknown stage id: {stage_id!r}")
    included: set[str] = set()

    def _add(stage_id: str) -> None:
        if stage_id in included:
            return
        spec = mapping[stage_id]
        for dependency in getattr(spec, "depends_on", ()):  # type: ignore[union-attr]
            _add(dependency)
        included.add(stage_id)

    for stage_id in requested:
        _add(stage_id)
    return [mapping[spec.id] for spec in profile.stages if spec.id in included]


def _strategy_for(profile: Profile, stage_spec: Any) -> Any:
    attr = _STAGE_STRATEGY_ATTRS.get(stage_spec.strategy_kind)
    if attr is None:
        raise ProfileContractError(
            f"Stage {stage_spec.id!r} has unknown strategy kind {stage_spec.strategy_kind!r}"
        )
    strategies = getattr(profile, "strategies", None)
    strategy = getattr(strategies, attr, None) if strategies is not None else None
    if strategy is None:
        raise ProfileContractError(
            f"Profile {profile.profile_id!r} lacks strategy for {stage_spec.strategy_kind!r}"
        )
    strategy_id = getattr(strategy, "strategy_id", None)
    if not isinstance(strategy_id, str) or not strategy_id:
        raise ProfileContractError(
            f"Strategy for stage {stage_spec.id!r} must declare a non-empty strategy_id"
        )
    return strategy


def _check_stage_diagnostics(stage_id: str, diagnostics: Any) -> StageDiagnostics:
    if not isinstance(diagnostics, StageDiagnostics):
        raise ProfileContractError(
            f"Stage {stage_id!r} must return StageDiagnostics, got {type(diagnostics).__name__}"
        )
    return diagnostics


def _validate_target_classes(profile: Profile, targets: Iterable[TargetObject]) -> None:
    declared = {getattr(spec, "id", None) for spec in getattr(profile, "classes", ())}
    for target in targets:
        class_id = getattr(target, "class_id", None)
        if not isinstance(class_id, str) or class_id not in declared:
            raise ProfileContractError(
                f"Target {getattr(target, 'id', '?')} has unregistered class_id {class_id!r}"
            )


def _load_channels(
    image_set: ImageSet,
    channel_ids: Sequence[str],
    expected_shape: Optional[tuple[int, int]],
) -> tuple[dict[str, np.ndarray], Optional[tuple[int, int]]]:
    loaded: dict[str, np.ndarray] = {}
    image_shape: Optional[tuple[int, int]] = None
    first_channel: Optional[tuple[str, object, tuple[int, int, int]]] = None
    for channel_id in channel_ids:
        if channel_id in loaded:
            continue
        if channel_id not in image_set.channels:
            raise InputError(
                f"ImageSet {image_set.sample_id!r} is missing required channel {channel_id!r}"
            )
        path = image_set.channels[channel_id]
        try:
            array = load_rgb_image(path)
        except Exception as exc:
            raise InputError(
                f"Failed to load channel {channel_id!r} from {path!r}: {exc}"
            ) from exc
        shape = (int(array.shape[0]), int(array.shape[1]))
        shaped = (shape[0], shape[1], 3)
        if image_shape is None:
            image_shape = shape
            first_channel = (channel_id, path, shaped)
        elif shape != image_shape:
            assert first_channel is not None
            first_id, first_path, first_shaped = first_channel
            raise InputError(
                f"Image shape mismatch for {first_id.upper()} {first_path} {first_shaped} "
                f"vs {channel_id.upper()} {path} {shaped}: "
                "expected all channels to share (height, width, 3)"
            )
        if expected_shape is not None and shape != expected_shape:
            raise InputError(
                f"Image shape mismatch for {channel_id.upper()} {path} {shaped} "
                f"vs existing field {expected_shape}"
            )
        loaded[channel_id] = array
    return loaded, image_shape


def _validate_extra_channel_shapes(
    image_set: ImageSet,
    profile: Profile,
    image_shape: Optional[tuple[int, int]],
) -> None:
    """Validate present profile-declared optional channels (e.g. overlays)."""
    if image_shape is None:
        return
    for spec in getattr(profile, "channels", ()):
        if getattr(spec, "required", True):
            continue
        channel_id = getattr(spec, "id", None)
        if not isinstance(channel_id, str):
            continue
        path = image_set.channels.get(channel_id)
        if path is None:
            continue
        try:
            with Image.open(path) as image:
                shape = (int(image.height), int(image.width))
        except Exception as exc:
            raise InputError(
                f"Failed to load channel {channel_id!r} from {path!r}: {exc}"
            ) from exc
        if shape != image_shape:
            shaped = (shape[0], shape[1], 3)
            raise InputError(
                f"Image shape mismatch for {channel_id.upper()} {path} {shaped} "
                f"vs field shape {image_shape}"
            )


def detect_image_stages(
    image_set: ImageSet,
    profile: Profile,
    config: Optional[ConfigValues] = None,
    *,
    stages: Optional[Sequence[str]] = None,
    expected_shape: Optional[tuple[int, int]] = None,
) -> StageDetections:
    """Run selected (and dependency-closed) profile stages without counting."""
    cfg = _validate_config(profile, config)
    stage_specs = _resolve_stages(profile, stages)
    if expected_shape is not None:
        expected_shape = (int(expected_shape[0]), int(expected_shape[1]))

    channel_ids: list[str] = []
    for spec in stage_specs:
        present = [c for c in spec.context_channels if c in image_set.channels]
        for channel_id in (*spec.input_channels, *present):
            if channel_id not in channel_ids:
                channel_ids.append(channel_id)
    load_started = time.perf_counter()
    loaded, image_shape = _load_channels(image_set, channel_ids, expected_shape)
    _validate_extra_channel_shapes(image_set, profile, image_shape)
    timings_ms: dict[str, float] = {
        "load": (time.perf_counter() - load_started) * 1000.0
    }
    if image_shape is None and expected_shape is not None:
        image_shape = expected_shape
    field = LoadedField(image_set=image_set, channels=loaded)

    hosts: list[HostObject] = []
    border_hosts: list[HostObject] = []
    targets: list[TargetObject] = []
    host_labels: Optional[np.ndarray] = None
    diagnostics: dict[str, StageDiagnostics] = {}
    stage_strategy_ids: dict[str, str] = {}
    host_result: Optional[HostDetectionResult] = None
    target_detection_result: Optional[TargetDetectionResult] = None
    classification_result: Optional[TargetClassificationResult] = None

    for spec in stage_specs:
        strategy = _strategy_for(profile, spec)
        stage_id = spec.id
        stage_field = (
            LoadedField(
                image_set=image_set,
                channels={
                    cid: loaded[cid]
                    for cid in (*spec.input_channels, *spec.context_channels)
                    if cid in loaded
                },
            )
            if spec.input_channels
            else field
        )
        stage_started = time.perf_counter()
        try:
            if spec.strategy_kind == "host_detector":
                result = strategy.detect(stage_field, cfg)
                if not isinstance(result, HostDetectionResult):
                    raise ProfileContractError(
                        f"Host detector for {stage_id!r} must return HostDetectionResult"
                    )
                host_result = result
                hosts = list(result.hosts)
                border_hosts = list(result.border_hosts)
                host_labels = result.labels
                diagnostics[stage_id] = _check_stage_diagnostics(
                    stage_id, result.diagnostics
                )
            elif spec.strategy_kind == "target_detector":
                result = strategy.detect(stage_field, host_result, cfg)
                if not isinstance(result, TargetDetectionResult):
                    raise ProfileContractError(
                        f"Target detector for {stage_id!r} must return TargetDetectionResult"
                    )
                target_detection_result = result
                targets = list(result.targets)
                diagnostics[stage_id] = _check_stage_diagnostics(
                    stage_id, result.diagnostics
                )
            elif spec.strategy_kind == "target_classifier":
                if target_detection_result is None:
                    raise ProfileContractError(
                        f"Target classifier for {stage_id!r} received no TargetDetectionResult"
                    )
                result = strategy.classify(
                    stage_field, host_result, target_detection_result, cfg
                )
                if not isinstance(result, TargetClassificationResult):
                    raise ProfileContractError(
                        f"Target classifier for {stage_id!r} must return TargetClassificationResult"
                    )
                classification_result = result
                targets = list(result.targets)
                _validate_target_classes(profile, targets)
                diagnostics[stage_id] = _check_stage_diagnostics(
                    stage_id, result.diagnostics
                )
            elif spec.strategy_kind == "associator":
                if host_result is None or classification_result is None:
                    raise ProfileContractError(
                        f"Associator for {stage_id!r} requires host and classification results"
                    )
                result = strategy.associate(
                    stage_field, host_result, classification_result, cfg
                )
                if not isinstance(result, AssociationResult):
                    raise ProfileContractError(
                        f"Associator for {stage_id!r} must return AssociationResult"
                    )
                hosts = list(result.hosts)
                border_hosts = list(result.border_hosts)
                targets = list(result.targets)
                _validate_target_classes(profile, targets)
                diagnostics[stage_id] = _check_stage_diagnostics(
                    stage_id, result.diagnostics
                )
            else:  # pragma: no cover - guarded by _strategy_for
                raise ProfileContractError(
                    f"Unknown strategy kind {spec.strategy_kind!r}"
                )
        except BiocounterError:
            raise
        except Exception as exc:
            raise StageError(stage_id, str(exc)) from exc
        stage_strategy_ids[stage_id] = str(strategy.strategy_id)
        timings_ms[stage_id] = (time.perf_counter() - stage_started) * 1000.0

    nuclei_ms = timings_ms.get("host_detection", 0.0)
    parasites_ms = timings_ms.get("target_detection", 0.0) + timings_ms.get(
        "target_classification", 0.0
    )
    association_ms = timings_ms.get("association", 0.0)
    timings_ms["nuclei"] = nuclei_ms
    timings_ms["parasites"] = parasites_ms
    timings_ms["association"] = association_ms
    timings_ms["total"] = timings_ms["load"] + nuclei_ms + parasites_ms + association_ms

    provenance = Provenance(
        profile_id=str(profile.profile_id),
        profile_version=int(profile.profile_version),
        stage_strategy_ids=stage_strategy_ids,
    )
    return StageDetections(
        hosts=hosts,
        border_hosts=border_hosts,
        targets=targets,
        host_labels=host_labels,
        image_shape=image_shape,
        diagnostics=diagnostics,
        applied_config=cfg,
        provenance=provenance,
        timings_ms=timings_ms,
    )


def _validate_result_contract(
    profile: Profile, detections: StageDetections, stats: Any
) -> FieldStats:
    if not isinstance(stats, FieldStats):
        raise ProfileContractError(
            f"CountPolicy must return FieldStats, got {type(stats).__name__}"
        )
    count_specs = {
        spec.id: spec for spec in getattr(profile, "counts", ())
    }
    if set(stats.values) != set(count_specs):
        raise ProfileContractError(
            "FieldStats keys do not match profile CountSpec ids"
        )
    for key, spec in count_specs.items():
        value = stats.values[key]
        if isinstance(value, bool) or not isinstance(value, numbers.Real):
            raise ProfileContractError(
                f"FieldStats value for {key!r} must be numeric, got {type(value).__name__}"
            )
        kind = getattr(spec, "kind", "count")
        if kind == "count":
            if not isinstance(value, numbers.Integral):
                raise ProfileContractError(
                    f"FieldStats value for count {key!r} must be an integer"
                )
            if int(value) < 0:
                raise ProfileContractError(
                    f"FieldStats value for count {key!r} must be non-negative"
                )
        elif kind in ("ratio", "average"):
            if not math.isfinite(float(value)):
                raise ProfileContractError(
                    f"FieldStats value for {key!r} must be finite"
                )
        else:
            raise ProfileContractError(
                f"Unknown CountSpec kind {kind!r} for {key!r}"
            )
    if not isinstance(stats.per_host_counts, dict):
        raise ProfileContractError("FieldStats per_host_counts must be a mapping")
    for host_id, count in stats.per_host_counts.items():
        if isinstance(host_id, bool) or not isinstance(host_id, numbers.Integral):
            raise ProfileContractError(
                f"FieldStats per_host_counts key must be an integer, got {host_id!r}"
            )
        if (
            isinstance(count, bool)
            or not isinstance(count, numbers.Integral)
            or int(count) < 0
        ):
            raise ProfileContractError(
                f"FieldStats per_host_counts value for {host_id!r} must be a non-negative integer"
            )
    _validate_target_classes(profile, detections.targets)
    return stats


def analyze_image_set(
    image_set: ImageSet,
    profile: Profile,
    config: Optional[ConfigValues] = None,
) -> ImageAnalysisResult:
    """Run all profile stages, apply CountPolicy, and return a pure core result."""
    cfg = _validate_config(profile, config)
    detections = detect_image_stages(image_set, profile, cfg, stages=None)
    strategies = getattr(profile, "strategies", None)
    count_policy = getattr(strategies, "count_policy", None) if strategies else None
    if count_policy is None:
        raise ProfileContractError(
            f"Profile {profile.profile_id!r} lacks a count_policy strategy"
        )
    association_diagnostics = detections.diagnostics.get("association")
    if association_diagnostics is None:
        association_diagnostics = StageDiagnostics(stage_id="association")
    association_result = AssociationResult(
        hosts=detections.hosts,
        border_hosts=detections.border_hosts,
        targets=detections.targets,
        diagnostics=association_diagnostics,
    )
    try:
        stats = count_policy.compute(association_result, cfg)
    except BiocounterError:
        raise
    except Exception as exc:
        raise StageError("counts", str(exc)) from exc
    stats = _validate_result_contract(profile, detections, stats)
    return ImageAnalysisResult(
        image_set=image_set,
        hosts=detections.hosts,
        border_hosts=detections.border_hosts,
        targets=detections.targets,
        stats=stats,
        host_labels=detections.host_labels,
        image_shape=detections.image_shape,
        diagnostics=detections.diagnostics,
        applied_config=detections.applied_config,
        provenance=detections.provenance,
        timings_ms=dict(detections.timings_ms),
    )


def _field_failure(sample_id: str, exc: Exception) -> FieldFailure:
    stage_id = getattr(exc, "stage_id", "input")
    return FieldFailure(
        sample_id=sample_id,
        stage_id=str(stage_id) if stage_id else "input",
        error_type=type(exc).__name__,
        message=str(exc),
    )


def _analyze_outcome(
    image_set: ImageSet, profile: Profile, cfg: ConfigValues
) -> tuple[str, Any]:
    sample_id = str(getattr(image_set, "sample_id", "<unknown>"))
    try:
        return "ok", analyze_image_set(image_set, profile, cfg)
    except Exception as exc:
        return "error", _field_failure(sample_id, exc)


def run_batch(
    image_sets: Iterable[ImageSet],
    profile: Profile,
    config: Optional[ConfigValues] = None,
    *,
    progress_cb: Optional[Callable[[BatchProgress], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    max_workers: int = 1,
) -> BatchResult:
    """Analyze image sets in input order with per-field failure isolation."""
    sets = list(image_sets)
    cfg = _validate_config(profile, config)
    if not isinstance(max_workers, int) or isinstance(max_workers, bool) or max_workers < 1:
        raise ConfigError(f"max_workers must be an integer >= 1, got {max_workers!r}")
    _stage_map(profile)
    total = len(sets)
    if total == 0:
        return BatchResult()

    results_by_index: dict[int, ImageAnalysisResult] = {}
    errors_by_index: dict[int, FieldFailure] = {}
    cancelled = False
    done = 0

    if max_workers == 1:
        for index, image_set in enumerate(sets):
            if cancel_check is not None and cancel_check():
                cancelled = True
                break
            status, payload = _analyze_outcome(image_set, profile, cfg)
            if status == "ok":
                results_by_index[index] = payload
            else:
                errors_by_index[index] = payload
            done += 1
            if progress_cb is not None:
                progress_cb(
                    BatchProgress(
                        done=done,
                        total=total,
                        sample_id=str(getattr(image_set, "sample_id", "<unknown>")),
                    )
                )
    else:
        futures: dict[Future[tuple[str, Any]], tuple[int, str]] = {}
        next_index = 0

        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            def _submit_next() -> bool:
                nonlocal next_index, cancelled
                if next_index >= total:
                    return False
                if cancel_check is not None and cancel_check():
                    cancelled = True
                    return False
                image_set = sets[next_index]
                sample_id = str(getattr(image_set, "sample_id", "<unknown>"))
                future = executor.submit(_analyze_outcome, image_set, profile, cfg)
                futures[future] = (next_index, sample_id)
                next_index += 1
                return True

            while len(futures) < max_workers and _submit_next():
                pass
            while futures:
                done_futures, _ = wait(futures, return_when=FIRST_COMPLETED)
                for future in done_futures:
                    index, sample_id = futures.pop(future)
                    if future.cancelled():
                        continue
                    status, payload = future.result()
                    if status == "ok":
                        results_by_index[index] = payload
                    else:
                        errors_by_index[index] = payload
                    done += 1
                    if progress_cb is not None:
                        progress_cb(
                            BatchProgress(done=done, total=total, sample_id=sample_id)
                        )
                while not cancelled and len(futures) < max_workers:
                    if not _submit_next():
                        break

    return BatchResult(
        results=[results_by_index[i] for i in sorted(results_by_index)],
        errors=[errors_by_index[i] for i in sorted(errors_by_index)],
        cancelled=cancelled,
    )
