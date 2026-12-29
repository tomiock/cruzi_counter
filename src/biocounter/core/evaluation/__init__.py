"""Generic evaluation and benchmark engine for Biocounter."""

from .benchmark import run_benchmark
from .failover import (
    evaluate_fail_over,
    format_gate_results,
    lookup_metric,
    parse_fail_over_spec,
    parse_fail_over_specs,
)
from .gt import load_ground_truth
from .metrics import evaluate_predictions, metric_aliases
from .models import (
    DEFAULT_METRICS,
    SCHEMA_VERSION,
    SELECTABLE_GT_QUALITIES,
    STAGE_KEYS,
    VALID_GT_QUALITIES,
    AggregateEvaluation,
    AggregateMetrics,
    BenchmarkOptions,
    BenchmarkReport,
    EvaluationOptions,
    EvaluationReport,
    FailOverCheck,
    FailOverReport,
    FailOverResult,
    FieldEvaluation,
    GTQuality,
    GroundTruthRecord,
    PredictionRecord,
    TierSummary,
)
from .report import format_console_report, report_to_dict, report_to_json

__all__ = [
    "AggregateEvaluation",
    "AggregateMetrics",
    "BenchmarkOptions",
    "BenchmarkReport",
    "DEFAULT_METRICS",
    "EvaluationOptions",
    "EvaluationReport",
    "FailOverCheck",
    "FailOverReport",
    "FailOverResult",
    "FieldEvaluation",
    "GTQuality",
    "GroundTruthRecord",
    "PredictionRecord",
    "SCHEMA_VERSION",
    "SELECTABLE_GT_QUALITIES",
    "STAGE_KEYS",
    "TierSummary",
    "VALID_GT_QUALITIES",
    "evaluate_fail_over",
    "evaluate_predictions",
    "format_console_report",
    "format_gate_results",
    "load_ground_truth",
    "lookup_metric",
    "metric_aliases",
    "parse_fail_over_spec",
    "parse_fail_over_specs",
    "report_to_dict",
    "report_to_json",
    "run_benchmark",
]
