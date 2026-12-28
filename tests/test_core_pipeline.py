"""Contract and batch behavior tests for core.pipeline."""

from __future__ import annotations

from types import SimpleNamespace
import threading
import time

import pytest

from biocounter.core.contracts import CountSpec, StageSpec
from biocounter.core.errors import ProfileContractError
from biocounter.core.models import (
    FieldStats,
    Geometry,
    HostDetectionResult,
    ImageSet,
    StageDiagnostics,
    TargetClassificationResult,
    TargetDetectionResult,
    TargetObject,
)
from biocounter.core.pipeline import analyze_image_set, detect_image_stages, run_batch
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA


class _EmptyTargetDetector:
    strategy_id = "empty-targets"

    def detect(self, field, hosts, config):
        return TargetDetectionResult([], StageDiagnostics("target_detection"))


class _UnclassifiedTargetClassifier:
    strategy_id = "unclassified-targets"

    def classify(self, field, hosts, targets, config):
        target = TargetObject(
            id=7,
            geometry=Geometry(x=1.0, y=1.0, area=1.0, solidity=1.0),
            class_id=None,
        )
        return TargetClassificationResult(
            [target],
            StageDiagnostics("target_classification"),
        )


class _EmptyHostDetector:
    strategy_id = "empty-hosts"

    def detect(self, field, config):
        return HostDetectionResult([], [], None, StageDiagnostics("host_detection"))


class _ConstantCountPolicy:
    def __init__(self, stats: FieldStats) -> None:
        self._stats = stats

    def compute(self, result, config):
        return self._stats


class _SlowHostDetector:
    strategy_id = "slow-hosts"

    def __init__(self, delay: float) -> None:
        self.delay = delay
        self.active = 0
        self.max_active = 0
        self.starts: list[str] = []
        self._lock = threading.Lock()

    def detect(self, field, config):
        with self._lock:
            self.active += 1
            self.max_active = max(self.max_active, self.active)
            self.starts.append(field.image_set.sample_id)
        time.sleep(self.delay)
        with self._lock:
            self.active -= 1
        return HostDetectionResult([], [], None, StageDiagnostics("host_detection"))


def _profile(
    *,
    stages,
    classes=(),
    counts=(CountSpec(id="total", label="Total", kind="count"),),
    strategies,
):
    return SimpleNamespace(
        profile_id="test-profile",
        profile_version=1,
        config_schema=CONFIG_SCHEMA,
        classes=classes,
        counts=counts,
        stages=stages,
        strategies=SimpleNamespace(**strategies),
    )


def _classifier_profile() -> SimpleNamespace:
    return _profile(
        stages=(
            StageSpec("target_detection", "Targets", "target_detector"),
            StageSpec(
                "target_classification",
                "Classify",
                "target_classifier",
                depends_on=("target_detection",),
            ),
        ),
        strategies={
            "target_detector": _EmptyTargetDetector(),
            "target_classifier": _UnclassifiedTargetClassifier(),
        },
    )


def _host_profile(detector: _SlowHostDetector, stats: FieldStats) -> SimpleNamespace:
    return _profile(
        stages=(StageSpec("host_detection", "Hosts", "host_detector"),),
        strategies={
            "host_detector": detector,
            "count_policy": _ConstantCountPolicy(stats),
        },
    )


def test_detect_image_stages_rejects_unclassified_targets_even_without_classes():
    image_set = ImageSet(sample_id="field", metadata={}, channels={})
    with pytest.raises(ProfileContractError, match="unregistered class_id"):
        detect_image_stages(
            image_set,
            _classifier_profile(),
        )


def test_analyze_image_set_rejects_invalid_count_value_types():
    detector = _SlowHostDetector(delay=0.0)
    profile = _host_profile(
        detector,
        FieldStats(values={"total": 1.5}, per_host_counts={}),
    )
    with pytest.raises(ProfileContractError, match="must be an integer"):
        analyze_image_set(
            ImageSet(sample_id="field", metadata={}, channels={}),
            profile,
        )


def test_run_batch_bounds_concurrent_workers_and_preserves_order():
    detector = _SlowHostDetector(delay=0.03)
    profile = _host_profile(
        detector,
        FieldStats(values={"total": 0}, per_host_counts={}),
    )
    image_sets = [
        ImageSet(sample_id=f"field-{index}", metadata={}, channels={})
        for index in range(5)
    ]

    result = run_batch(image_sets, profile, max_workers=2)

    assert [item.image_set.sample_id for item in result.results] == [
        item.sample_id for item in image_sets
    ]
    assert result.errors == []
    assert result.cancelled is False
    assert detector.max_active <= 2


def test_run_batch_cancel_stops_new_submissions_and_marks_cancelled():
    detector = _SlowHostDetector(delay=0.04)
    profile = _host_profile(
        detector,
        FieldStats(values={"total": 0}, per_host_counts={}),
    )
    image_sets = [
        ImageSet(sample_id=f"field-{index}", metadata={}, channels={})
        for index in range(8)
    ]
    cancel_state = {"cancelled": False}
    progress: list[int] = []

    def _progress(event) -> None:
        progress.append(event.done)
        cancel_state["cancelled"] = True

    result = run_batch(
        image_sets,
        profile,
        progress_cb=_progress,
        cancel_check=lambda: cancel_state["cancelled"],
        max_workers=2,
    )

    assert result.cancelled is True
    assert len(detector.starts) == 2
    assert len(result.results) + len(result.errors) == len(detector.starts)
    assert len(result.results) < len(image_sets)
    assert progress == list(range(1, len(result.results) + 1))
