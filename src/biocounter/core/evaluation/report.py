"""Deterministic JSON serialization and console rendering for evaluation reports."""

from __future__ import annotations

import json
from typing import Any

from ..contracts import Profile
from .failover import format_gate_results
from .models import AggregateEvaluation, EvaluationReport, FieldEvaluation


def _aggregate_to_dict(agg: AggregateEvaluation) -> dict[str, Any]:
    return {
        "n_fields": agg.n_fields,
        "n_gt_fields": agg.n_gt_fields,
        "n_fields_sin_gt": agg.n_fields_sin_gt,
        "predicted": dict(agg.predicted),
        "gt_totals": dict(agg.gt_totals),
        "abs_errors": dict(agg.abs_errors),
        "metrics": dict(agg.metrics),
        "timings_ms": dict(agg.timings_ms),
    }


def _field_to_dict(item: FieldEvaluation) -> dict[str, Any]:
    record: dict[str, Any] = {
        "sample_id": item.sample_id,
        **item.groups,
        "has_gt": item.has_gt,
        "gt_status": "with GT" if item.has_gt else "no GT",
        "gt": dict(item.gt) if item.gt is not None else None,
        "predicted": dict(item.predicted),
        "errors": dict(item.errors) if item.errors is not None else None,
        "timings_ms": dict(item.timings_ms),
        "metrics": dict(item.metrics),
    }
    if item.gt_quality is not None:
        record["gt_quality"] = item.gt_quality
    if item.warnings:
        record["warnings"] = list(item.warnings)
    return record


def report_to_dict(report: EvaluationReport) -> dict[str, Any]:
    """Serialize an EvaluationReport to the legacy-compatible dictionary format plus additive v2 keys."""
    fail_over_dict = {
        "checks": [
            {
                "metric": check.metric,
                "threshold": check.threshold,
                "value": check.value,
                "passed": check.passed,
                **({"reason": check.reason} if check.reason is not None else {}),
            }
            for check in report.fail_over.checks
        ],
        "passed": report.fail_over.passed,
        "violations": [
            {
                "metric": check.metric,
                "threshold": check.threshold,
                "value": check.value,
                "passed": check.passed,
                **({"reason": check.reason} if check.reason is not None else {}),
            }
            for check in report.fail_over.violations
        ],
    }

    payload: dict[str, Any] = {
        "schema_version": report.schema_version,
        "profile_id": report.profile_id,
        "profile_version": report.profile_version,
        "data_dir": report.data_dir,
        "gt_path": report.gt_path,
        "n_fields": report.global_agg.n_fields,
        "n_gt_fields": report.global_agg.n_gt_fields,
        "n_fields_sin_gt": report.global_agg.n_fields_sin_gt,
        "metrics": dict(report.global_agg.metrics),
        "global": _aggregate_to_dict(report.global_agg),
        "subgroups": {
            dim: {value: _aggregate_to_dict(agg) for value, agg in values.items()}
            for dim, values in report.subgroups.items()
        },
        "fields": [_field_to_dict(item) for item in report.fields],
        "tiers": {
            tier: {
                "n_gt_records": summary.n_gt_records,
                "n_matched": summary.n_matched,
                "n_evaluated": summary.n_evaluated,
                "included": summary.included,
            }
            for tier, summary in report.tiers.items()
        },
        "unmatched_gt": list(report.unmatched_gt),
        "fail_over": fail_over_dict,
    }
    return payload


def report_to_json(report: EvaluationReport, *, indent: int = 2) -> str:
    """Serialize an EvaluationReport to deterministic JSON."""
    return json.dumps(report_to_dict(report), indent=indent)


def _fmt_pct(value: float | int | None) -> str:
    return "N/A" if value is None else f"{float(value):.1f}%"


def format_console_report(report: EvaluationReport, *, profile: Profile | None = None) -> str:
    """Render a concise generic console summary of an EvaluationReport."""
    lines: list[str] = []
    agg = report.global_agg
    lines.append(f"Evaluated {agg.n_gt_fields} matched GT samples")
    lines.append(
        f"Evaluated {agg.n_fields} total fields "
        f"({agg.n_gt_fields} with GT, {agg.n_fields_sin_gt} no GT)"
    )

    if profile is not None:
        parts = []
        for spec in profile.evaluation.counts:
            alias = spec.aliases[0] if spec.aliases else spec.report_key
            pct = agg.metrics.get(f"{spec.report_key}_mae_pct")
            parts.append(f"{spec.label}={_fmt_pct(pct)}")
            _ = alias
        lines.append("MAE%: " + " | ".join(parts))

    if report.subgroups:
        lines.append("")
        lines.append("--- Subgroup breakdown ---")
        for dim, values in report.subgroups.items():
            for value, sub_agg in values.items():
                metric_parts = []
                if profile is not None:
                    for spec in profile.evaluation.counts:
                        pct = sub_agg.metrics.get(f"{spec.report_key}_mae_pct")
                        metric_parts.append(f"{spec.label} MAE%={_fmt_pct(pct)}")
                mean_total = sub_agg.metrics.get("mean_total_ms", 0.0) or 0.0
                suffix = " | ".join(metric_parts)
                if suffix:
                    lines.append(
                        f"{dim}={value}: fields={sub_agg.n_fields} "
                        f"(gt={sub_agg.n_gt_fields}, no GT={sub_agg.n_fields_sin_gt}) | "
                        f"{suffix} | mean_total_ms={float(mean_total):.1f}"
                    )
                else:
                    lines.append(
                        f"{dim}={value}: fields={sub_agg.n_fields} "
                        f"(gt={sub_agg.n_gt_fields}, no GT={sub_agg.n_fields_sin_gt}) | "
                        f"mean_total_ms={float(mean_total):.1f}"
                    )

    if report.fail_over.checks:
        lines.append("")
        lines.append("--- Fail-over gates ---")
        lines.extend(format_gate_results(report.fail_over.checks))

    return "\n".join(lines)
