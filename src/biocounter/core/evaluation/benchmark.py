"""Benchmark runner composing core.api analysis with pure evaluation scoring."""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Mapping, Sequence

from ..config import ConfigValues
from ..contracts import Profile
from ..models import ImageSet
from ..pipeline import FieldFailure, ImageAnalysisResult, run_batch
from .failover import evaluate_fail_over
from .metrics import evaluate_predictions
from .models import (
    BenchmarkOptions,
    BenchmarkReport,
    GroundTruthRecord,
    PredictionRecord,
)
from .report import report_to_dict

def _extract_metadata(img_set: ImageSet) -> dict[str, Any]:
    meta: dict[str, Any] = dict(getattr(img_set, "metadata", {}) or {})
    meta.setdefault("sample_id", img_set.sample_id)
    if hasattr(img_set, "condition"):
        meta.setdefault("condition", getattr(img_set, "condition"))
    if hasattr(img_set, "timepoint"):
        meta.setdefault("timepoint", getattr(img_set, "timepoint"))
    return meta


def _extract_counts(result: ImageAnalysisResult, profile: Profile) -> dict[str, int | float | None]:
    counts: dict[str, int | float | None] = dict(result.stats.values)
    for spec in profile.counts:
        if spec.id not in counts and hasattr(result.stats, spec.id):
            counts[spec.id] = getattr(result.stats, spec.id)
    return counts


def _extract_timings(result: ImageAnalysisResult, collect: bool) -> dict[str, float]:
    if not collect:
        return {}
    raw = dict(result.timings_ms) if getattr(result, "timings_ms", None) else {}
    load = float(raw.get("load", 0.0))
    nuclei = float(raw.get("nuclei", raw.get("host_detection", 0.0)))
    parasites = float(raw.get("parasites", raw.get("target_detection", 0.0)))
    association = float(raw.get("association", 0.0))
    total = float(raw.get("total", load + nuclei + parasites + association))
    return {
        "load": load,
        "nuclei": nuclei,
        "parasites": parasites,
        "association": association,
        "total": total,
    }


def run_benchmark(
    fields: Sequence[ImageSet],
    ground_truth: Sequence[GroundTruthRecord],
    *,
    profile: Profile,
    config: ConfigValues | None = None,
    options: BenchmarkOptions | None = None,
    fail_over_specs: Sequence[tuple[str, float]] = (),
    data_dir: str | None = None,
    gt_path: str | None = None,
    on_result: Any | None = None,
) -> BenchmarkReport:
    """Run batch analysis over ``fields`` and score predictions against ``ground_truth``."""
    opts = options or BenchmarkOptions()
    cfg = config

    if not fields:
        eval_report = evaluate_predictions(
            (),
            ground_truth,
            profile=profile,
            options=opts,
            data_dir=data_dir,
            gt_path=gt_path,
        )
        return BenchmarkReport(
            schema_version=eval_report.schema_version,
            profile_id=eval_report.profile_id,
            profile_version=eval_report.profile_version,
            fields=eval_report.fields,
            global_agg=eval_report.global_agg,
            subgroups=eval_report.subgroups,
            tiers=eval_report.tiers,
            unmatched_gt=eval_report.unmatched_gt,
            fail_over=eval_report.fail_over,
            data_dir=data_dir,
            gt_path=gt_path,
            options=opts,
            warnings=("no fields discovered",),
        )

    effective_jobs = min(max(1, int(opts.jobs)), len(fields))
    batch = run_batch(
        list(fields),
        profile=profile,
        config=cfg,
        max_workers=effective_jobs,
    )

    predictions: list[PredictionRecord] = []
    failures: list[Mapping[str, str]] = []
    warnings: list[str] = []

    for failure in batch.errors:
        if isinstance(failure, FieldFailure):
            failures.append({"sample_id": failure.sample_id, "error": failure.message})
            warnings.append(f"field {failure.sample_id!r} failed: {failure.message}")

    for result in batch.results:
        pred = PredictionRecord(
            sample_id=result.image_set.sample_id,
            counts=_extract_counts(result, profile),
            metadata=_extract_metadata(result.image_set),
            timings_ms=_extract_timings(result, opts.collect_timings),
        )
        predictions.append(pred)
        if on_result is not None:
            on_result(result)

    eval_report = evaluate_predictions(
        predictions,
        ground_truth,
        profile=profile,
        options=opts,
        data_dir=data_dir,
        gt_path=gt_path,
    )

    if fail_over_specs:
        dims = tuple(spec.key for spec in profile.evaluation.groups)
        fail_over_res = evaluate_fail_over(
            report_to_dict(eval_report),
            fail_over_specs,
            group_dimensions=dims,
        )
        eval_report = replace(eval_report, fail_over=fail_over_res)

    return BenchmarkReport(
        schema_version=eval_report.schema_version,
        profile_id=eval_report.profile_id,
        profile_version=eval_report.profile_version,
        fields=eval_report.fields,
        global_agg=eval_report.global_agg,
        subgroups=eval_report.subgroups,
        tiers=eval_report.tiers,
        unmatched_gt=eval_report.unmatched_gt,
        fail_over=eval_report.fail_over,
        data_dir=data_dir,
        gt_path=gt_path,
        options=opts,
        warnings=tuple(warnings),
        failures=tuple(failures),
    )
