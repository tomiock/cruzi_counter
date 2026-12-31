"""Thin CLI wrapper for benchmarking Biocounter pipelines against ground truth.

Preserves legacy flags, defaults, JSON schema (with additive v2 fields), and exit codes:
  0: success (including unmatched GT warning)
  1: GT load/validation error or zero image sets discovered
  2: CLI usage error or fail-over gate failure
"""

from __future__ import annotations

import argparse
from dataclasses import replace
import os
from pathlib import Path
from typing import Any

from biocounter.composition.registry import (
    discover_image_sets,
    get_legacy_codec,
    get_profile,
    render_benchmark_visuals,
)
from biocounter.core.api import (
    AssociationResult,
    BenchmarkOptions,
    DatasetError,
    EvaluationError,
    HostDetectionResult,
    InputError,
    StageDiagnostics,
    TargetClassificationResult,
    TargetDetectionResult,
    format_gate_results,
    load_ground_truth,
    parse_fail_over_specs,
    report_to_dict,
    report_to_json,
    run_benchmark,
)


def _default_data_dir(root: Path) -> Path:
    standardized = root / "data" / "standardized" / "images" / "keyence_moi"
    if standardized.exists():
        return standardized
    processed = root / "data" / "processed"
    if processed.exists():
        return processed
    return root / "data"


def _default_gt_path(root: Path) -> Path:
    standardized = root / "data" / "standardized" / "solutions" / "keyence_moi"
    if standardized.exists():
        return standardized
    return root / "tests" / "gt_counts.json"


def _fmt_pct(value: float | int | None) -> str:
    return "N/A" if value is None else f"{float(value):.1f}%"


def _channel_id_for_role(profile: Any, role: str) -> str | None:
    for spec in getattr(profile, "channels", ()) or ():
        if getattr(spec, "role", None) == role:
            return str(spec.id)
    return None


def _build_override_profile(profile: Any, *, segment_fn=None, detect_fn=None, associate_fn=None) -> Any:
    """Wrap injected legacy callables into profile strategies for test compatibility."""
    if segment_fn is None and detect_fn is None and associate_fn is None:
        return profile

    base_strategies = profile.strategies
    host_detector = base_strategies.host_detector
    target_detector = base_strategies.target_detector
    associator = base_strategies.associator
    host_channel_id = _channel_id_for_role(profile, "host")
    target_channel_id = _channel_id_for_role(profile, "target")

    classifier = base_strategies.target_classifier
    if segment_fn is not None:
        class _HostOverride:
            strategy_id = getattr(host_detector, "strategy_id", "override_host")

            def detect(self, field, config):
                ch1 = (
                    field.channels.get(host_channel_id)
                    if host_channel_id is not None
                    else None
                )
                if ch1 is None and len(field.channels) == 1:
                    ch1 = next(iter(field.channels.values()))
                if ch1 is None:
                    return host_detector.detect(field, config)
                result = segment_fn(ch1, config)
                if isinstance(result, tuple) and len(result) == 2:
                    hosts, labels = result
                else:
                    hosts, labels = result, None
                return HostDetectionResult(
                    hosts=list(hosts),
                    border_hosts=[],
                    labels=labels,
                    diagnostics=StageDiagnostics(stage_id="host_detection"),
                )

        host_detector = _HostOverride()

    if detect_fn is not None:
        class _TargetOverride:
            strategy_id = getattr(target_detector, "strategy_id", "override_target")

            def detect(self, field, hosts, config):
                ch2 = (
                    field.channels.get(target_channel_id)
                    if target_channel_id is not None
                    else None
                )
                if ch2 is None and len(field.channels) == 1:
                    ch2 = next(iter(field.channels.values()))
                if ch2 is None:
                    return target_detector.detect(field, hosts, config)
                targets = detect_fn(ch2, config)
                return TargetDetectionResult(
                    targets=list(targets),
                    diagnostics=StageDiagnostics(stage_id="target_detection"),
                )

        class _ClassifierPassthrough:
            strategy_id = getattr(classifier, "strategy_id", "override_classifier")

            def classify(self, field, hosts, target_detection, config):
                return TargetClassificationResult(
                    targets=list(target_detection.targets),
                    diagnostics=StageDiagnostics(stage_id="target_classification"),
                )

        target_detector = _TargetOverride()
        classifier = _ClassifierPassthrough()

    if associate_fn is not None:
        class _AssocOverride:
            strategy_id = getattr(associator, "strategy_id", "override_assoc")

            def associate(self, field, hosts, targets, config):
                associate_fn(
                    hosts.hosts,
                    targets.targets,
                    config,
                    nuclei_labels=hosts.labels,
                    border_nuclei=hosts.border_hosts,
                )
                return AssociationResult(
                    hosts=list(hosts.hosts),
                    border_hosts=list(hosts.border_hosts),
                    targets=list(targets.targets),
                    diagnostics=StageDiagnostics(stage_id="association"),
                )

        associator = _AssocOverride()

    new_strategies = replace(
        base_strategies,
        host_detector=host_detector,
        target_detector=target_detector,
        target_classifier=classifier,
        associator=associator,
    )
    return replace(profile, strategies=new_strategies)


def main(
    data_dir: str | Path | None = None,
    gt_path: str | Path | None = None,
    vis_root: str | Path | None = None,
    json_out: str | Path | None = None,
    fail_over: str | list[str] | None = None,
    segment_fn=None,
    detect_fn=None,
    associate_fn=None,
    save_visuals: bool = True,
    jobs: int | None = None,
    include_approximate: bool = False,
    profile_id: str | None = None,
) -> int:
    root = Path(__file__).resolve().parent.parent
    data_dir_path = Path(data_dir) if data_dir is not None else _default_data_dir(root)
    gt_path_obj = Path(gt_path) if gt_path is not None else _default_gt_path(root)
    vis_root_path = Path(vis_root) if vis_root is not None else root / "visualizations"

    profile = get_profile(profile_id)
    legacy_codec = get_legacy_codec(profile_id)

    try:
        gt_records = load_ground_truth(
            gt_path_obj,
            profile=profile,
            legacy_codec=legacy_codec,
        )
    except (DatasetError, EvaluationError, OSError, ValueError) as exc:
        msg = str(exc)
        if msg.startswith("Could not read GT file"):
            print(msg)
        else:
            print(f"Could not read GT file {gt_path_obj}: {msg}")
        return 1

    try:
        sets = discover_image_sets(data_dir_path, profile_id=profile_id)
    except InputError as exc:
        print(f"No image sets discovered under {data_dir_path}: {exc}")
        return 1
    print(f"Discovered {len(sets)} total image sets under {data_dir_path}")
    if not sets:
        print(
            f"No image sets discovered under {data_dir_path}: discovered 0 image sets, "
            f"GT keys in {gt_path_obj}: {len(gt_records)}."
        )
        return 1

    gt_ids = {rec.sample_id for rec in gt_records}
    matched_count = sum(1 for img_set in sets if img_set.sample_id in gt_ids)
    if matched_count == 0:
        print(
            f"No GT images matched under {data_dir_path}: discovered {len(sets)} image sets; "
            "reporting all fields as no GT."
        )

    try:
        fail_over_specs = parse_fail_over_specs(fail_over)
    except ValueError as exc:
        print(f"Invalid --fail-over: {exc}")
        return 2

    injected = segment_fn is not None or detect_fn is not None or associate_fn is not None
    if injected:
        effective_jobs = 1
    elif jobs is None:
        effective_jobs = min(4, os.cpu_count() or 1)
    else:
        effective_jobs = max(1, int(jobs))
    effective_jobs = min(effective_jobs, len(sets))

    tiers = ("exact", "approximate") if include_approximate else ("exact",)
    options = BenchmarkOptions(
        tiers=tiers,
        jobs=effective_jobs,
        collect_timings=True,
    )
    run_profile = _build_override_profile(
        profile,
        segment_fn=segment_fn,
        detect_fn=detect_fn,
        associate_fn=associate_fn,
    )

    analysis_results: list[Any] = []
    report = run_benchmark(
        sets,
        gt_records,
        profile=run_profile,
        config=None,
        options=options,
        fail_over_specs=fail_over_specs,
        data_dir=str(data_dir_path),
        gt_path=str(gt_path_obj),
        on_result=analysis_results.append,
    )

    header = (
        f"{'Sample':<20} | {'Cells (P/GT)':<12} | {'Amas (P/GT)':<11} | "
        f"{'Tripo (P/GT)':<12} | {'InfC (P/GT)':<11} | {'Extra':>5} | {'ms':>5}"
    )
    print(header)
    print("-" * len(header))

    for field_eval in report.fields:
        pred = field_eval.predicted
        gt = field_eval.gt
        total_ms = field_eval.timings_ms.get("total", 0.0)
        p_cells = int(pred.get("cells", 0))
        p_amas = int(pred.get("amas", 0))
        p_tripos = int(pred.get("tripos", 0))
        p_inf = int(pred.get("infected_cells", 0))
        p_extra = int(pred.get("extracellular", 0))

        if gt is not None:
            print(
                f"{field_eval.sample_id:<20} | "
                f"{p_cells:>4}/{gt.get('cells', 0):<7} | "
                f"{p_amas:>4}/{gt.get('amas', 0):<6} | "
                f"{p_tripos:>4}/{gt.get('tripos', 0):<7} | "
                f"{p_inf:>4}/{gt.get('infected_cells', 0):<6} | "
                f"{p_extra:>5} | {total_ms:>5.0f}"
            )
        else:
            print(
                f"{field_eval.sample_id:<20} | "
                f"{p_cells:>4}/no GT    | "
                f"{p_amas:>4}/no GT   | "
                f"{p_tripos:>4}/no GT    | "
                f"{p_inf:>4}/no GT    | "
                f"{p_extra:>5} | {total_ms:>5.0f}"
            )

    extra_summaries: list[dict[str, Any]] = []
    if save_visuals:
        extra_summaries = render_benchmark_visuals(
            analysis_results,
            gt_records,
            vis_root=vis_root_path,
            profile_id=profile_id,
        )

    payload = report_to_dict(report)
    if json_out is not None:
        json_path = Path(json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(report_to_json(report, indent=2), encoding="utf-8")

    global_agg = report.global_agg
    print("-" * len(header))
    print(f"Evaluated {global_agg.n_gt_fields} matched GT samples")
    print(
        f"Evaluated {global_agg.n_fields} total fields "
        f"({global_agg.n_gt_fields} with GT, {global_agg.n_fields_sin_gt} no GT)"
    )
    gm = global_agg.metrics
    print(
        f"MAE%: Cells={_fmt_pct(gm.get('cells_mae_pct'))} | "
        f"Amas={_fmt_pct(gm.get('amas_mae_pct'))} | "
        f"Tripos={_fmt_pct(gm.get('tripos_mae_pct'))} | "
        f"InfCells={_fmt_pct(gm.get('infected_mae_pct'))}"
    )

    print("\n--- Subgroup breakdown ---")
    for dimension, values in report.subgroups.items():
        for value, agg in values.items():
            group_metrics = agg.metrics
            print(
                f"{dimension}={value}: fields={agg.n_fields} "
                f"(gt={agg.n_gt_fields}, no GT={agg.n_fields_sin_gt}) | "
                f"Cells MAE%={_fmt_pct(group_metrics.get('cells_mae_pct'))} | "
                f"Amas MAE%={_fmt_pct(group_metrics.get('amas_mae_pct'))} | "
                f"Tripos MAE%={_fmt_pct(group_metrics.get('tripos_mae_pct'))} | "
                f"InfCells MAE%={_fmt_pct(group_metrics.get('infected_mae_pct'))} | "
                f"mean_total_ms={float(group_metrics.get('mean_total_ms', 0.0)):.1f}"
            )

    if extra_summaries:
        print("\n--- Additional Condition Visualizations ---")
        for item in extra_summaries:
            summary = item["summary"]
            timings_ms = item["timings_ms"]
            print(
                f"{item['target']:<20} | Cells={summary['cells']} | Inf={summary['infected']} "
                f"({summary['pct_infected']:.1f}%, 1ama={summary['cells_1_ama']}, "
                f"2+={summary['cells_2plus_ama']}) | "
                f"Amas={summary['amas']} | Tripos={summary['tripos']} | "
                f"Extra={summary['extracellular']} | {float(timings_ms.get('total', 0.0)):.0f}ms"
            )

    if payload["fail_over"]["checks"]:
        print("\n--- Fail-over gates ---")
        for line in format_gate_results(payload["fail_over"]["checks"]):
            print(line)

    if save_visuals:
        print(f"\nSaved full overlays to:      {vis_root_path / 'overlays'}")
        print(f"Saved side-by-side PNGs to:  {vis_root_path / 'comparisons'}")
    if json_out is not None:
        print(f"Saved JSON report to:        {Path(json_out)}")

    return 0 if report.fail_over.passed else 2


def _parse_cli_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with image sets")
    parser.add_argument(
        "--gt",
        type=Path,
        default=None,
        help=(
            "GT JSON file or directory of solution JSONs "
            "(default data/standardized/solutions/keyence_moi if present, else tests/gt_counts.json)"
        ),
    )
    parser.add_argument("--vis-root", type=Path, default=None, help="Root directory for visualizations")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON report to this path")
    parser.add_argument(
        "--fail-over",
        action="append",
        default=None,
        metavar="METRIC=THRESHOLD",
        help=(
            "Fail with non-zero exit if metric exceeds threshold; may be repeated. "
            "Examples: amas_mae_pct=10, timepoint.24hpi.cells_mae_pct=20"
        ),
    )
    parser.add_argument("--no-visuals", action="store_true", help="Skip overlay/comparison PNG rendering")
    parser.add_argument(
        "--include-approximate",
        action="store_true",
        help="Include GT records marked as 'approximate' in evaluation scoring",
    )
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=(
            "Number of worker threads for field analysis (default: min(4, CPU count); "
            "use 1 for sequential). Injected detector callables always force sequential mode."
        ),
    )
    return parser.parse_args(argv)


def cli(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    return main(
        data_dir=args.data_dir,
        gt_path=args.gt,
        vis_root=args.vis_root,
        json_out=args.json_out,
        fail_over=args.fail_over,
        save_visuals=not args.no_visuals,
        jobs=args.jobs,
        include_approximate=args.include_approximate,
    )


if __name__ == "__main__":
    raise SystemExit(cli())
