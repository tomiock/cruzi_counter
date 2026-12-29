"""Tests for biocounter.core.evaluation (no Qt, synthetic fixtures only)."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from biocounter.composition.registry import get_legacy_codec, get_profile
from biocounter.core.api import (
    AggregateMetrics,
    BenchmarkReport,
    DatasetError,
    EvaluationError,
    EvaluationOptions,
    FailOverReport,
    GroundTruthRecord,
    PredictionRecord,
    evaluate_fail_over,
    evaluate_predictions,
    load_ground_truth,
    lookup_metric,
    parse_fail_over_spec,
    parse_fail_over_specs,
    report_to_dict,
    report_to_json,
    run_benchmark,
)


def _profile():
    return get_profile("tcruzi")


def test_evaluate_predictions_legacy_formulas_and_aliases():
    profile = _profile()
    preds = [
        PredictionRecord(
            sample_id="MOI10/New/4hpi_1",
            counts={
                "n_cells_total": 12,
                "n_amas": 4,
                "n_tripos": 0,
                "n_cells_infected": 3,
                "n_extracellular": 1,
            },
            metadata={"condition": "MOI10/New", "timepoint": "4hpi"},
            timings_ms={"load": 1.0, "nuclei": 2.0, "parasites": 3.0, "association": 4.0, "total": 10.0},
        ),
        PredictionRecord(
            sample_id="MOI20/Old/24hpi_1",
            counts={
                "n_cells_total": 10,
                "n_amas": 0,
                "n_tripos": 0,
                "n_cells_infected": 0,
            },
            metadata={"condition": "MOI20/Old", "timepoint": "24hpi"},
            timings_ms={"load": 2.0, "nuclei": 4.0, "parasites": 6.0, "association": 8.0, "total": 20.0},
        ),
    ]
    gts = [
        GroundTruthRecord(
            sample_id="MOI10/New/4hpi_1",
            counts={
                "n_cells_total": 10,
                "n_amas": 8,
                "n_tripos": 0,
                "n_cells_infected": 2,
            },
            gt_quality="exact",
        ),
        GroundTruthRecord(
            sample_id="unmatched_sample",
            counts={
                "n_cells_total": 5,
                "n_amas": 5,
                "n_tripos": 0,
                "n_cells_infected": 1,
            },
            gt_quality="exact",
        ),
    ]

    report = evaluate_predictions(preds, gts, profile=profile)
    assert report.global_agg.n_fields == 2
    assert report.global_agg.n_gt_fields == 1
    assert report.global_agg.n_fields_sin_gt == 1
    assert report.unmatched_gt == ("unmatched_sample",)

    gm = report.global_agg.metrics
    assert gm["cells_mae"] == 2
    assert gm["cells_mae_pct"] == pytest.approx(20.0)
    assert gm["amas_mae"] == 4
    assert gm["amas_mae_pct"] == pytest.approx(50.0)
    assert gm["tripos_mae"] == 0
    assert gm["tripos_mae_pct"] is None
    assert gm["infected_cells_mae"] == 1
    assert gm["infected_mae"] == 1
    assert gm["infcells_mae"] == 1
    assert gm["infected_mae_pct"] == pytest.approx(50.0)
    assert gm["mean_total_ms"] == pytest.approx(15.0)
    assert gm["max_total_ms"] == pytest.approx(20.0)

    assert "4hpi" in report.subgroups["timepoint"]
    assert "24hpi" in report.subgroups["timepoint"]
    assert "MOI10" in report.subgroups["moi"]
    assert "MOI20" in report.subgroups["moi"]


def test_evaluate_predictions_tiers_and_excluded_rejected():
    profile = _profile()
    preds = [
        PredictionRecord("s_exact", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}),
        PredictionRecord("s_approx", {"n_cells_total": 10, "n_amas": 5, "n_tripos": 0, "n_cells_infected": 1}),
        PredictionRecord("s_excl", {"n_cells_total": 10, "n_amas": 9, "n_tripos": 0, "n_cells_infected": 1}),
    ]
    gts = [
        GroundTruthRecord("s_exact", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}, "exact"),
        GroundTruthRecord("s_approx", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}, "approximate"),
        GroundTruthRecord("s_excl", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}, "excluded"),
    ]

    r_exact = evaluate_predictions(preds, gts, profile=profile)
    assert r_exact.global_agg.n_gt_fields == 1
    assert r_exact.tiers["exact"].n_evaluated == 1
    assert r_exact.tiers["approximate"].n_evaluated == 0
    assert r_exact.tiers["excluded"].n_evaluated == 0

    r_approx = evaluate_predictions(
        preds, gts, profile=profile, options=EvaluationOptions(tiers=("exact", "approximate"))
    )
    assert r_approx.global_agg.n_gt_fields == 2
    assert r_approx.tiers["approximate"].n_evaluated == 1
    assert r_approx.tiers["excluded"].n_evaluated == 0

    with pytest.raises(EvaluationError):
        evaluate_predictions(preds, gts, profile=profile, options=EvaluationOptions(tiers=("excluded",)))


def test_evaluate_predictions_signed_and_bias_opt_in():
    profile = _profile()
    preds = [
        PredictionRecord("s1", {"n_cells_total": 12, "n_amas": 1, "n_tripos": 0, "n_cells_infected": 1}),
        PredictionRecord("s2", {"n_cells_total": 8, "n_amas": 3, "n_tripos": 0, "n_cells_infected": 1}),
    ]
    gts = [
        GroundTruthRecord("s1", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}, "exact"),
        GroundTruthRecord("s2", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}, "exact"),
    ]
    report = evaluate_predictions(
        preds,
        gts,
        profile=profile,
        options=EvaluationOptions(metrics=("abs_error", "pct_abs_error", "signed_error", "bias")),
    )
    assert report.global_agg.metrics["cells_signed_error"] == 0
    assert report.global_agg.metrics["cells_bias"] == pytest.approx(0.0)


def test_load_ground_truth_v2_v1_flat_and_errors(tmp_path: Path):
    profile = _profile()
    codec = get_legacy_codec("tcruzi")

    # Flat legacy JSON
    flat_path = tmp_path / "flat.json"
    flat_path.write_text(
        json.dumps({"s1": {"cells": 10, "amas": 2, "tripos": 0, "infected_cells": 1}}),
        encoding="utf-8",
    )
    recs = load_ground_truth(flat_path, profile=profile)
    assert len(recs) == 1
    assert recs[0].counts["n_cells_total"] == 10
    assert recs[0].gt_quality == "exact"

    # v2 solution directory
    v2_dir = tmp_path / "v2_sols"
    v2_dir.mkdir()
    (v2_dir / "s1.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "sample_id": "s1",
                "gt_quality": "exact",
                "counts": {
                    "n_cells_total": 10,
                    "n_amas": 2,
                    "n_tripos": 0,
                    "n_cells_infected": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    v2_recs = load_ground_truth(v2_dir, profile=profile)
    assert len(v2_recs) == 1
    assert v2_recs[0].sample_id == "s1"

    # v1 solution directory requires explicit legacy_codec
    v1_dir = tmp_path / "v1_sols"
    v1_dir.mkdir()
    (v1_dir / "s1.json").write_text(
        json.dumps(
            {
                "sample_id": "s1",
                "counts": {"cells": 10, "amas": 2, "tripos": 0, "infected_cells": 1},
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError):
        load_ground_truth(v1_dir, profile=profile)
    v1_recs = load_ground_truth(v1_dir, profile=profile, legacy_codec=codec)
    assert len(v1_recs) == 1
    assert v1_recs[0].counts["n_cells_total"] == 10

    # Duplicate sample_id rejected
    (v2_dir / "s1_dup.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "sample_id": "s1",
                "gt_quality": "exact",
                "counts": {
                    "n_cells_total": 10,
                    "n_amas": 2,
                    "n_tripos": 0,
                    "n_cells_infected": 1,
                },
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError, match="duplicate sample_id"):
        load_ground_truth(v2_dir, profile=profile)

    # Boolean count rejected
    bad_bool = tmp_path / "bad_bool.json"
    bad_bool.write_text(
        json.dumps({"s1": {"cells": True, "amas": 0, "tripos": 0, "infected_cells": 0}}),
        encoding="utf-8",
    )
    with pytest.raises(DatasetError):
        load_ground_truth(bad_bool, profile=profile)

    # Non-object JSON rejected
    bad_list = tmp_path / "bad_list.json"
    bad_list.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(DatasetError, match="expected a JSON object"):
        load_ground_truth(bad_list, profile=profile)


def test_failover_parse_lookup_and_report_json_deterministic():
    specs = parse_fail_over_specs(["amas_mae_pct=10", "timepoint.24hpi.cells_mae_pct=20"])
    assert specs == [("amas_mae_pct", 10.0), ("timepoint.24hpi.cells_mae_pct", 20.0)]

    with pytest.raises(ValueError):
        parse_fail_over_specs(["invalid_spec"])

    profile = _profile()
    preds = [
        PredictionRecord("MOI10/New/24hpi_1", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1})
    ]
    gts = [
        GroundTruthRecord("MOI10/New/24hpi_1", {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1}, "exact")
    ]
    report = evaluate_predictions(preds, gts, profile=profile)
    d = report_to_dict(report)
    assert d["schema_version"] == 1
    assert "tiers" in d
    assert lookup_metric(d, "amas_mae_pct") == 0.0
    assert lookup_metric(d, "global.metrics.amas_mae_pct") == 0.0
    assert lookup_metric(d, "timepoint.24hpi.cells_mae_pct") == 0.0
    assert lookup_metric(d, "fields.MOI10/New/24hpi_1.amas_mae_pct") == 0.0

    fo = evaluate_fail_over(d, [("amas_mae_pct", 5.0), ("missing_metric", 1.0)])
    assert fo.passed is False
    assert len(fo.violations) == 1
    assert fo.violations[0].metric == "missing_metric"

    assert report_to_json(report) == report_to_json(report)


def test_predicted_legacy_keys_ratio_rounding_and_report_aliases():
    profile = _profile()
    preds = [
        PredictionRecord(
            "s1",
            {
                "n_cells_total": 10,
                "n_amas": 2,
                "n_tripos": 0,
                "n_cells_infected": 1,
                "n_extracellular": 3,
                "pct_infected": 10.1234,
                "amas_per_infected_cell": 2.3456,
            },
        )
    ]
    gts = [
        GroundTruthRecord(
            "s1",
            {"n_cells_total": 10, "n_amas": 2, "n_tripos": 0, "n_cells_infected": 1},
            "exact",
        )
    ]
    report = evaluate_predictions(preds, gts, profile=profile)
    field = report.fields[0]
    assert field.predicted["cells"] == 10
    assert field.predicted["extracellular"] == 3
    assert field.predicted["pct_infected"] == pytest.approx(10.12)
    assert field.predicted["amas_per_infected_cell"] == pytest.approx(2.35)
    assert field.evaluated is True
    assert field.skip_reason is None
    assert report.global_agg.predicted["extracellular"] == 3
    assert "pct_infected" not in report.global_agg.predicted
    assert isinstance(report.fail_over, FailOverReport)
    assert isinstance(report.global_agg, AggregateMetrics)
    assert report_to_dict(report)["fields"][0]["predicted"]["extracellular"] == 3


def test_parse_fail_over_spec_singular_and_empty_benchmark_report():
    spec = parse_fail_over_spec("amas_mae_pct=10")
    assert spec.metric == "amas_mae_pct"
    assert spec.threshold == 10.0
    profile = _profile()
    report = run_benchmark([], [], profile=profile)
    assert isinstance(report, BenchmarkReport)
    assert report.warnings == ("no fields discovered",)
