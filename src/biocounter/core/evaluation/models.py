"""JSON-serializable models for generic evaluation and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

GTQuality = Literal["exact", "approximate", "excluded"]

SCHEMA_VERSION = 1
VALID_GT_QUALITIES: tuple[str, ...] = ("exact", "approximate", "excluded")
SELECTABLE_GT_QUALITIES: tuple[str, ...] = ("exact", "approximate")
DEFAULT_METRICS: tuple[str, ...] = ("abs_error", "pct_abs_error")
STAGE_KEYS: tuple[str, ...] = ("load", "nuclei", "parasites", "association", "total")


@dataclass(frozen=True)
class PredictionRecord:
    """Single field prediction decoupled from any detection engine."""

    sample_id: str
    counts: Mapping[str, int | float | None]
    metadata: Mapping[str, Any] = field(default_factory=dict)
    timings_ms: Mapping[str, float] = field(default_factory=dict)


@dataclass(frozen=True)
class GroundTruthRecord:
    """Single ground-truth record normalized to profile count ids."""

    sample_id: str
    counts: Mapping[str, int | None]
    gt_quality: GTQuality = "exact"
    quality_reasons: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class EvaluationOptions:
    """Options controlling ground-truth tier selection and metric emission."""

    tiers: tuple[str, ...] = ("exact",)
    metrics: tuple[str, ...] = DEFAULT_METRICS
    include_no_gt: bool = True


@dataclass(frozen=True)
class BenchmarkOptions(EvaluationOptions):
    """Options extending EvaluationOptions for full pipeline benchmarks."""

    jobs: int = 1
    collect_timings: bool = True
    groups: tuple[str, ...] | None = None


@dataclass(frozen=True)
class FailOverCheck:
    """Outcome of a single fail-over threshold gate."""

    metric: str
    threshold: float
    value: float | int | None = None
    passed: bool = False
    reason: str | None = None


@dataclass(frozen=True)
class FailOverResult:
    """Aggregated outcome of all fail-over threshold gates."""

    checks: tuple[FailOverCheck, ...] = ()
    passed: bool = True
    violations: tuple[FailOverCheck, ...] = ()


FailOverReport = FailOverResult


@dataclass(frozen=True)
class FieldEvaluation:
    """Per-field evaluation outcome."""

    sample_id: str
    has_gt: bool
    gt_quality: str | None
    groups: Mapping[str, str]
    gt: Mapping[str, int | None] | None
    predicted: Mapping[str, int | float]
    errors: Mapping[str, int] | None
    signed_errors: Mapping[str, int] | None
    metrics: Mapping[str, float | int | None]
    timings_ms: Mapping[str, float]
    warnings: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=dict)
    skip_reason: str | None = None

    @property
    def evaluated(self) -> bool:
        return bool(self.has_gt)


@dataclass(frozen=True)
class AggregateEvaluation:
    """Aggregated evaluation metrics for global or subgroup scope."""

    n_fields: int
    n_gt_fields: int
    n_fields_sin_gt: int
    predicted: Mapping[str, int]
    gt_totals: Mapping[str, int]
    abs_errors: Mapping[str, int]
    signed_errors: Mapping[str, int]
    metrics: Mapping[str, float | int | None]
    timings_ms: Mapping[str, float]


AggregateMetrics = AggregateEvaluation


@dataclass(frozen=True)
class TierSummary:
    """Counts of GT records per quality tier."""

    tier: str
    n_gt_records: int
    n_matched: int
    n_evaluated: int
    included: bool


@dataclass(frozen=True)
class EvaluationReport:
    """Structured report produced by evaluate_predictions."""

    schema_version: int
    profile_id: str
    profile_version: int
    fields: tuple[FieldEvaluation, ...]
    global_agg: AggregateEvaluation
    subgroups: Mapping[str, Mapping[str, AggregateEvaluation]]
    tiers: Mapping[str, TierSummary]
    unmatched_gt: tuple[str, ...] = ()
    fail_over: FailOverResult = field(default_factory=FailOverResult)
    data_dir: str | None = None
    gt_path: str | None = None
    options: EvaluationOptions | None = None


@dataclass(frozen=True)
class BenchmarkReport(EvaluationReport):
    """Evaluation report extended with benchmark execution metadata."""

    warnings: tuple[str, ...] = ()
    failures: tuple[Mapping[str, str], ...] = ()
    extra: Mapping[str, Any] = field(default_factory=dict)
