"""Pure evaluation scoring engine independent of detection pipelines and profiles."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from ..contracts import EvaluationCountSpec, EvaluationGroupSpec, Profile
from ..errors import EvaluationError
from .models import (
    SCHEMA_VERSION,
    SELECTABLE_GT_QUALITIES,
    STAGE_KEYS,
    VALID_GT_QUALITIES,
    AggregateEvaluation,
    EvaluationOptions,
    EvaluationReport,
    FieldEvaluation,
    GroundTruthRecord,
    PredictionRecord,
    TierSummary,
)


def metric_aliases(spec: EvaluationCountSpec) -> tuple[str, ...]:
    """Return deduplicated metric key aliases for an evaluation count spec."""
    ordered: list[str] = []
    for candidate in (spec.report_key, *spec.aliases):
        if candidate and candidate not in ordered:
            ordered.append(candidate)
    return tuple(ordered)


def _validate_options(options: EvaluationOptions) -> None:
    if not options.tiers:
        raise EvaluationError("options.tiers must contain at least one selectable GT tier")
    for tier in options.tiers:
        if tier == "excluded":
            raise EvaluationError(
                "GT tier 'excluded' cannot be selected for evaluation scoring"
            )
        if tier not in SELECTABLE_GT_QUALITIES:
            raise EvaluationError(
                f"Unknown GT tier {tier!r}; allowed values: {SELECTABLE_GT_QUALITIES}"
            )


def _validate_unique_ids(
    records: Sequence[PredictionRecord] | Sequence[GroundTruthRecord],
    kind: str,
) -> dict[str, Any]:
    indexed: dict[str, Any] = {}
    for record in records:
        sample_id = record.sample_id
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise EvaluationError(f"{kind} contains empty or invalid sample_id: {sample_id!r}")
        if sample_id in indexed:
            raise EvaluationError(f"duplicate sample_id {sample_id!r} in {kind}")
        indexed[sample_id] = record
    return indexed


def _derive_groups(
    sample_id: str,
    metadata: Mapping[str, Any],
    group_specs: Sequence[EvaluationGroupSpec],
    selected_dimensions: Sequence[str] | None = None,
) -> dict[str, str]:
    merged_meta: dict[str, Any] = {"sample_id": sample_id, **metadata}
    allowed = set(selected_dimensions) if selected_dimensions is not None else None
    groups: dict[str, str] = {}
    for spec in group_specs:
        if allowed is not None and spec.key not in allowed:
            continue
        if spec.resolver is not None:
            value = spec.resolver(merged_meta)
        else:
            value = merged_meta.get(spec.key)
        groups[spec.key] = str(value) if value not in (None, "") else "unknown"
    return groups


def _report_key_for_count(
    count_id: str,
    profile: Profile,
    *,
    report_map: Mapping[str, str],
    legacy_reverse: Mapping[str, str],
) -> str:
    mapped = report_map.get(count_id) or legacy_reverse.get(count_id)
    if mapped:
        return mapped
    if count_id.startswith("n_") and count_id not in profile.evaluation.legacy_gt_keys:
        return count_id[2:]
    return count_id


def _predicted_report_counts(
    pred: PredictionRecord,
    profile: Profile,
) -> dict[str, int | float]:
    """Map prediction counts to report keys (including profile counts)."""
    report_map = {spec.count_id: spec.report_key for spec in profile.evaluation.counts}
    legacy_reverse = {
        count_id: legacy_key
        for legacy_key, count_id in profile.evaluation.legacy_gt_keys.items()
    }
    count_specs = {spec.id: spec for spec in profile.counts}
    out: dict[str, int | float] = {}
    for key, value in pred.counts.items():
        if value is None:
            continue
        report_key = _report_key_for_count(
            key,
            profile,
            report_map=report_map,
            legacy_reverse=legacy_reverse,
        )
        spec = count_specs.get(key)
        if spec is not None and spec.kind in ("ratio", "average"):
            value = round(float(value), int(spec.decimals))
        out[report_key] = value
    return out


def _gt_report_counts(
    gt: GroundTruthRecord,
    eval_counts: Sequence[EvaluationCountSpec],
) -> tuple[dict[str, int | None], list[str]]:
    gt_norm: dict[str, int | None] = {}
    warnings: list[str] = list(gt.warnings)
    for spec in eval_counts:
        if spec.count_id in gt.counts:
            value = gt.counts[spec.count_id]
        elif spec.report_key in gt.counts:
            value = gt.counts[spec.report_key]
        else:
            value = None
        if value is None:
            warnings.append(f"GT count missing for {spec.count_id!r}; skipping")
        gt_norm[spec.report_key] = value
    return gt_norm, warnings


def _normalize_timings(timings: Mapping[str, float]) -> dict[str, float]:
    return {key: float(timings.get(key, 0.0)) for key in STAGE_KEYS}


def _aggregate_fields(
    fields: Sequence[FieldEvaluation],
    eval_counts: Sequence[EvaluationCountSpec],
    predicted_keys: Sequence[str],
    *,
    include_signed: bool = False,
    include_bias: bool = False,
) -> AggregateEvaluation:
    n_fields = len(fields)
    n_gt_fields = sum(1 for item in fields if item.has_gt)

    predicted_sums: dict[str, int] = {}
    for key in predicted_keys:
        predicted_sums[key] = int(sum(int(item.predicted.get(key, 0)) for item in fields))

    gt_totals: dict[str, int] = {spec.report_key: 0 for spec in eval_counts}
    abs_errors: dict[str, int] = {spec.report_key: 0 for spec in eval_counts}
    signed_errors: dict[str, int] = {spec.report_key: 0 for spec in eval_counts}
    signed_counts: dict[str, int] = {spec.report_key: 0 for spec in eval_counts}

    for item in fields:
        if not item.has_gt or item.gt is None or item.errors is None:
            continue
        for spec in eval_counts:
            rkey = spec.report_key
            gt_val = item.gt.get(rkey)
            err_val = item.errors.get(rkey)
            if gt_val is None or err_val is None:
                continue
            gt_totals[rkey] += int(gt_val)
            abs_errors[rkey] += int(err_val)
            if item.signed_errors is not None and rkey in item.signed_errors:
                signed_errors[rkey] += int(item.signed_errors[rkey])
                signed_counts[rkey] += 1

    metrics: dict[str, float | int | None] = {}
    for spec in eval_counts:
        rkey = spec.report_key
        err = abs_errors[rkey]
        gt_total = gt_totals[rkey]
        pct = None if gt_total == 0 else 100.0 * err / gt_total
        for alias in metric_aliases(spec):
            metrics[f"{alias}_mae"] = err if n_gt_fields > 0 else None
            metrics[f"{alias}_mae_pct"] = pct
            if include_signed:
                s_err = signed_errors[rkey]
                metrics[f"{alias}_signed_error"] = s_err if n_gt_fields > 0 else None
                metrics[f"{alias}_signed_pct"] = (
                    None if gt_total == 0 else 100.0 * s_err / gt_total
                )
            if include_bias:
                cnt = signed_counts[rkey]
                metrics[f"{alias}_bias"] = (signed_errors[rkey] / cnt) if cnt > 0 else None

    timing_values: dict[str, list[float]] = {key: [] for key in STAGE_KEYS}
    for item in fields:
        for key in STAGE_KEYS:
            timing_values[key].append(float(item.timings_ms.get(key, 0.0)))
    timings_ms = {
        f"mean_{key}_ms": (sum(values) / len(values) if values else 0.0)
        for key, values in timing_values.items()
    }
    timings_ms["max_total_ms"] = max(timing_values["total"]) if timing_values["total"] else 0.0
    metrics.update(timings_ms)

    return AggregateEvaluation(
        n_fields=n_fields,
        n_gt_fields=n_gt_fields,
        n_fields_sin_gt=n_fields - n_gt_fields,
        predicted=predicted_sums,
        gt_totals=gt_totals,
        abs_errors=abs_errors,
        signed_errors=signed_errors,
        metrics=metrics,
        timings_ms=timings_ms,
    )


def _ordered_group_values(values: set[str], spec: EvaluationGroupSpec) -> list[str]:
    if spec.order:
        ordered = [val for val in spec.order if val in values]
        remaining = sorted(values - set(ordered))
        return ordered + remaining
    return sorted(values)


def evaluate_predictions(
    predictions: Sequence[PredictionRecord],
    ground_truth: Sequence[GroundTruthRecord],
    *,
    profile: Profile,
    options: EvaluationOptions | None = None,
    data_dir: str | None = None,
    gt_path: str | None = None,
) -> EvaluationReport:
    """Score predictions against ground truth using the profile's EvaluationSpec."""
    opts = options or EvaluationOptions()
    _validate_options(opts)

    pred_by_id = _validate_unique_ids(predictions, "predictions")
    gt_by_id = _validate_unique_ids(ground_truth, "ground_truth")

    eval_spec = profile.evaluation
    eval_counts = eval_spec.counts
    group_specs = eval_spec.groups
    selected_tiers = set(opts.tiers)
    include_signed = "signed_error" in opts.metrics or "pct_signed_error" in opts.metrics
    include_bias = "bias" in opts.metrics

    # Collect ordered predicted count keys for aggregate sums (int counts only)
    report_map = {spec.count_id: spec.report_key for spec in eval_spec.counts}
    legacy_reverse = {
        count_id: legacy_key for legacy_key, count_id in eval_spec.legacy_gt_keys.items()
    }
    predicted_keys: list[str] = []
    for cspec in profile.counts:
        if getattr(cspec, "kind", "count") != "count":
            continue
        rkey = _report_key_for_count(
            cspec.id,
            profile,
            report_map=report_map,
            legacy_reverse=legacy_reverse,
        )
        if rkey not in predicted_keys:
            predicted_keys.append(rkey)
    for pred in predictions:
        for key, value in _predicted_report_counts(pred, profile).items():
            if (
                key not in predicted_keys
                and isinstance(value, int)
                and not isinstance(value, bool)
            ):
                predicted_keys.append(key)

    tier_gt_counts = {tier: 0 for tier in VALID_GT_QUALITIES}
    tier_matched_counts = {tier: 0 for tier in VALID_GT_QUALITIES}
    tier_eval_counts = {tier: 0 for tier in VALID_GT_QUALITIES}
    for gt in ground_truth:
        if gt.gt_quality in tier_gt_counts:
            tier_gt_counts[gt.gt_quality] += 1

    selected_group_dims = getattr(opts, "groups", None)
    field_evals: list[FieldEvaluation] = []
    matched_gt_ids: set[str] = set()

    for pred in predictions:
        gt = gt_by_id.get(pred.sample_id)
        gt_quality: str | None = None
        use_gt = False
        if gt is not None:
            matched_gt_ids.add(gt.sample_id)
            gt_quality = gt.gt_quality
            if gt_quality in tier_matched_counts:
                tier_matched_counts[gt_quality] += 1
            if gt_quality != "excluded" and gt_quality in selected_tiers:
                use_gt = True
                tier_eval_counts[gt_quality] += 1

        if not use_gt and not opts.include_no_gt:
            continue

        predicted_map = _predicted_report_counts(pred, profile)
        timings = _normalize_timings(pred.timings_ms)
        groups = _derive_groups(
            pred.sample_id,
            pred.metadata,
            group_specs,
            selected_dimensions=selected_group_dims,
        )

        metrics: dict[str, float | int | None] = {
            "load_ms": timings["load"],
            "nuclei_ms": timings["nuclei"],
            "parasites_ms": timings["parasites"],
            "association_ms": timings["association"],
            "total_ms": timings["total"],
        }

        gt_norm: dict[str, int | None] | None = None
        errors: dict[str, int] | None = None
        signed_errors: dict[str, int] | None = None
        warnings: list[str] = []

        if use_gt and gt is not None:
            gt_norm, warnings = _gt_report_counts(gt, eval_counts)
            errors = {}
            signed_errors = {}
            for spec in eval_counts:
                rkey = spec.report_key
                gt_val = gt_norm.get(rkey)
                if gt_val is None:
                    continue
                pred_val = int(predicted_map.get(rkey, 0))
                abs_err = abs(pred_val - int(gt_val))
                s_err = pred_val - int(gt_val)
                errors[rkey] = abs_err
                signed_errors[rkey] = s_err
                pct = None if int(gt_val) == 0 else 100.0 * abs_err / int(gt_val)
                pct_signed = None if int(gt_val) == 0 else 100.0 * s_err / int(gt_val)
                for alias in metric_aliases(spec):
                    metrics[f"{alias}_mae"] = abs_err
                    metrics[f"{alias}_mae_pct"] = pct
                    if include_signed:
                        metrics[f"{alias}_signed_error"] = s_err
                        metrics[f"{alias}_signed_pct"] = pct_signed

        if use_gt:
            skip_reason = None
        elif gt is None:
            skip_reason = "no GT for sample"
        elif gt_quality == "excluded":
            skip_reason = "GT tier excluded"
        else:
            skip_reason = f"GT tier {gt_quality!r} not selected"
        field_evals.append(
            FieldEvaluation(
                sample_id=pred.sample_id,
                has_gt=use_gt,
                gt_quality=gt_quality,
                groups=groups,
                gt=gt_norm,
                predicted=predicted_map,
                errors=errors,
                signed_errors=signed_errors,
                metrics=metrics,
                timings_ms=timings,
                warnings=tuple(warnings),
                metadata=dict(pred.metadata),
                skip_reason=skip_reason,
            )
        )

    global_agg = _aggregate_fields(
        field_evals,
        eval_counts,
        predicted_keys,
        include_signed=include_signed,
        include_bias=include_bias,
    )

    active_group_specs = [
        spec
        for spec in group_specs
        if selected_group_dims is None or spec.key in selected_group_dims
    ]
    subgroups: dict[str, dict[str, AggregateEvaluation]] = {
        spec.key: {} for spec in active_group_specs
    }
    for spec in active_group_specs:
        values = {item.groups.get(spec.key, "unknown") for item in field_evals}
        for value in _ordered_group_values(values, spec):
            group_items = [
                item for item in field_evals if item.groups.get(spec.key, "unknown") == value
            ]
            subgroups[spec.key][value] = _aggregate_fields(
                group_items,
                eval_counts,
                predicted_keys,
                include_signed=include_signed,
                include_bias=include_bias,
            )

    tiers: dict[str, TierSummary] = {
        tier: TierSummary(
            tier=tier,
            n_gt_records=tier_gt_counts[tier],
            n_matched=tier_matched_counts[tier],
            n_evaluated=tier_eval_counts[tier],
            included=tier in selected_tiers,
        )
        for tier in VALID_GT_QUALITIES
    }

    unmatched_gt = tuple(sorted(set(gt_by_id) - matched_gt_ids))

    return EvaluationReport(
        schema_version=SCHEMA_VERSION,
        profile_id=profile.profile_id,
        profile_version=profile.profile_version,
        fields=tuple(field_evals),
        global_agg=global_agg,
        subgroups=subgroups,
        tiers=tiers,
        unmatched_gt=unmatched_gt,
        data_dir=data_dir,
        gt_path=gt_path,
        options=opts,
    )
