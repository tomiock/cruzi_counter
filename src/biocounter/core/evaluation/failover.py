"""Fail-over threshold parsing, hierarchical metric lookup, and gate evaluation."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from .models import FailOverCheck, FailOverResult


def _parse_one_fail_over_spec(spec: str) -> tuple[str, float]:
    if "=" not in spec:
        raise ValueError(f"expected <metric>=<threshold>, got {spec!r}")
    metric, raw_threshold = spec.split("=", 1)
    metric = metric.strip()
    if not metric:
        raise ValueError(f"empty metric in {spec!r}")
    try:
        threshold = float(raw_threshold)
    except ValueError as exc:
        raise ValueError(f"invalid threshold in {spec!r}") from exc
    return metric, threshold


def parse_fail_over_spec(spec: str) -> FailOverCheck:
    """Parse one ``metric=threshold`` specification into a fail-over check."""
    metric, threshold = _parse_one_fail_over_spec(spec)
    return FailOverCheck(metric=metric, threshold=threshold)


def parse_fail_over_specs(
    fail_over: str | Sequence[str] | None,
) -> list[tuple[str, float]]:
    """Parse ``metric=threshold`` specifications into validated tuples."""
    if fail_over is None:
        return []
    specs = [fail_over] if isinstance(fail_over, str) else list(fail_over)
    return [_parse_one_fail_over_spec(spec) for spec in specs]


def lookup_metric(
    report: Mapping[str, Any],
    name: str,
    *,
    group_dimensions: Sequence[str] = (),
) -> float | int | None:
    """Resolve a hierarchical metric path against a serialized report dict."""
    parts = [part for part in name.strip().split(".") if part]
    if not parts:
        raise KeyError(name)
    if len(parts) == 1:
        return report["metrics"].get(parts[0])
    if parts[0] == "global":
        container = report["global"]["metrics"]
        key = ".".join(parts[1:])
        if key.startswith("metrics."):
            key = key[len("metrics.") :]
        return container.get(key)
    dims = set(group_dimensions) or set(report.get("subgroups", {}).keys())
    if parts[0] in dims:
        if len(parts) < 3:
            raise KeyError(name)
        dimension = parts[0]
        metric = parts[-1]
        group_key = ".".join(parts[1:-1])
        group = report["subgroups"].get(dimension, {}).get(group_key)
        if group is None:
            raise KeyError(name)
        return group["metrics"].get(metric)
    if parts[0] in ("field", "fields"):
        if len(parts) < 3:
            raise KeyError(name)
        metric = parts[-1]
        sample_id = ".".join(parts[1:-1])
        record = next(
            (item for item in report["fields"] if item["sample_id"] == sample_id),
            None,
        )
        if record is None:
            raise KeyError(name)
        return record["metrics"].get(metric)
    raise KeyError(name)


def evaluate_fail_over(
    report: Mapping[str, Any],
    specs: Sequence[tuple[str, float]],
    *,
    group_dimensions: Sequence[str] = (),
) -> FailOverResult:
    """Evaluate fail-over gates against a serialized report dictionary."""
    checks: list[FailOverCheck] = []
    violations: list[FailOverCheck] = []
    for metric, threshold in specs:
        try:
            value = lookup_metric(report, metric, group_dimensions=group_dimensions)
        except KeyError:
            value = None
        passed = value is not None and float(value) <= threshold
        reason = None if value is not None else "metric missing or no GT denominator"
        entry = FailOverCheck(
            metric=metric,
            threshold=threshold,
            value=value,
            passed=passed,
            reason=reason,
        )
        checks.append(entry)
        if not passed:
            violations.append(entry)
    return FailOverResult(
        checks=tuple(checks),
        passed=not violations,
        violations=tuple(violations),
    )


def format_gate_results(checks: Sequence[FailOverCheck | Mapping[str, Any]]) -> list[str]:
    """Render fail-over gate results as console lines."""
    lines: list[str] = []
    for check in checks:
        if isinstance(check, FailOverCheck):
            value = check.value
            metric = check.metric
            threshold = check.threshold
            passed = check.passed
            reason = check.reason
        else:
            value = check["value"]
            metric = check["metric"]
            threshold = check["threshold"]
            passed = check["passed"]
            reason = check.get("reason")
        value_text = "N/A" if value is None else f"{float(value):.2f}"
        status = "PASS" if passed else "FAIL"
        lines.append(f"GATE {status}: {metric}={value_text} (threshold <= {threshold})")
        if not passed and reason:
            lines.append(f"  reason: {reason}")
    return lines
