"""Diagnostics seam and subgroup benchmark tests for ticket 03."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from biocounter.profiles.tcruzi.association import associate_parasites_to_cells
from biocounter.core.models import FieldStats, StageDiagnostics
from biocounter.review.session import SessionData
from _config_helpers import make_config
from _model_helpers import make_host, make_target
from biocounter.profiles.tcruzi.detection.nuclei import (
    extract_border_nuclei,
    segment_nuclei,
)
from biocounter.core.models import TargetObject
from biocounter.profiles.tcruzi.detection.parasites import detect_parasites
from tests._field_helpers import make_field
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.storage import load_session, save_session, session_to_dict

_BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_gt.py"
_spec = importlib.util.spec_from_file_location("benchmark_gt", _BENCHMARK_PATH)
assert _spec is not None and _spec.loader is not None
benchmark_gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_gt)


def _blank(height: int = 300, width: int = 400) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _disk(image: np.ndarray, cx: float, cy: float, radius: float, channel: int, value: int) -> None:
    h, w = image.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    image[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius, channel] = value


# ---------------------------------------------------------------------------
# Stage diagnostics seam
# ---------------------------------------------------------------------------


def test_stage_diagnostics_are_optional_and_populated():
    cfg = make_config()
    ch1 = _blank()
    _disk(ch1, 120, 150, 25, 2, 180)
    _disk(ch1, 280, 150, 25, 2, 180)
    _disk(ch1, 5, 150, 25, 2, 180)  # clipped at left border

    default_nuclei = segment_nuclei(ch1, cfg)
    assert isinstance(default_nuclei, tuple) and len(default_nuclei) == 2
    nuclei, labels = default_nuclei

    nuclei_diag_result = segment_nuclei(ch1, cfg, return_diagnostics=True)
    assert isinstance(nuclei_diag_result, tuple) and len(nuclei_diag_result) == 3
    nuclei2, labels2, n_diag = nuclei_diag_result
    assert [n.id for n in nuclei2] == [n.id for n in nuclei]
    assert np.array_equal(labels2, labels)
    assert n_diag.sigma_noise > 0.0
    assert n_diag.threshold > 0.0
    assert n_diag.n_binary_cc >= 2
    assert n_diag.n_peaks >= 2
    assert n_diag.n_candidates >= 3
    assert n_diag.n_border_owned == 1
    assert n_diag.ms >= 0.0

    ch2 = _blank()
    for idx in range(3):
        _disk(ch2, 120 + idx * 11, 150, 5, 1, 220)
    _disk(ch2, 300, 220, 5, 1, 220)
    default_parasites = detect_parasites(ch2, cfg)
    assert isinstance(default_parasites, list)
    parasite_diag_result = detect_parasites(ch2, cfg, return_diagnostics=True)
    assert isinstance(parasite_diag_result, tuple) and len(parasite_diag_result) == 2
    parasites, p_diag = parasite_diag_result
    assert len(parasites) == len(default_parasites)
    assert p_diag.sigma_noise > 0.0
    assert p_diag.core_threshold > 0.0
    assert p_diag.tail_threshold > 0.0
    assert p_diag.n_core_cc >= 1
    assert p_diag.n_peaks >= 4
    assert p_diag.n_candidates >= 4
    assert p_diag.n_multicore_components >= 1
    assert p_diag.ms >= 0.0

    assert "n_collapse" in p_diag.counts


def test_association_diagnostics_report_border_and_range_reasons():
    cfg = make_config()
    nucleus = make_host(
        id=1,
        x=200.0,
        y=200.0,
        area=2000,
        equiv_radius=25.23,
        solidity=0.95,
        mean_intensity=50.0,
    )
    border = make_host(
        id=-1,
        x=5.0,
        y=200.0,
        area=1000,
        equiv_radius=17.84,
        solidity=0.9,
        mean_intensity=0.0,
        touches_border=True,
    )
    parasites = [
        make_target(
            id=1, x=40.0, y=200.0, kind="amastigote", core_area=40,
            peak_intensity=100.0, tail_length=5.0, aspect_ratio=1.1, solidity=0.9,
        ),
        make_target(
            id=2, x=380.0, y=200.0, kind="amastigote", core_area=40,
            peak_intensity=100.0, tail_length=5.0, aspect_ratio=1.1, solidity=0.9,
        ),
        make_target(
            id=3, x=220.0, y=200.0, kind="amastigote", core_area=40,
            peak_intensity=100.0, tail_length=5.0, aspect_ratio=1.1, solidity=0.9,
        ),
    ]

    default_stats = associate_parasites_to_cells(
        [nucleus], parasites, cfg, border_nuclei=[border]
    )
    assert isinstance(default_stats, FieldStats)

    stats, diag = associate_parasites_to_cells(
        [nucleus], parasites, cfg, border_nuclei=[border], return_diagnostics=True
    )
    assert stats.n_amas == 1
    assert diag.n_candidates == 3
    assert diag.n_assigned == 1
    assert diag.n_border_owned == 1
    assert diag.n_out_of_range == 1
    assert diag.max_cytoplasm_distance_px == cfg.max_cytoplasm_distance_px
    assert diag.ms >= 0.0
    assert "n_candidates" in diag.to_dict()["counts"]


def test_diagnostics_are_persisted_generically_and_survive_roundtrip(tmp_path: Path):
    diagnostics = {
        "nuclei": StageDiagnostics(
            stage_id="nuclei", duration_ms=1.5, counts={"n_hosts": 2}
        ),
        "parasites": StageDiagnostics(
            stage_id="parasites", duration_ms=2.5, metrics={"threshold": 42}
        ),
    }
    field = make_field(
        sample_id="MOI10/New/4hpi_1",
        condition="MOI10-New-4hpi",
        field_label="N1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=Path("ch1.tif"),
        ch2_path=Path("ch2.tif"),
        diagnostics=diagnostics,
    )
    payload = session_to_dict(
        SessionData(root_dir=str(tmp_path), config=make_config(), results=[field]),
        TCRUZI_PROFILE,
    )
    result_payload = payload["results"][0]["result"]
    assert "diagnostics" in result_payload
    assert "nuclei_diagnostics" not in result_payload
    assert "parasites_diagnostics" not in result_payload
    path = tmp_path / "session.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=make_config(), results=[field]),
        path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(path, TCRUZI_PROFILE).results[0]
    assert loaded.diagnostics["nuclei"].counts == {"n_hosts": 2}
    assert loaded.diagnostics["parasites"].metrics == {"threshold": 42}


# ---------------------------------------------------------------------------
# Benchmark JSON, subgroups, timings and gate
# ---------------------------------------------------------------------------


def _write_scene(folder: Path, prefix: str) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    ch1 = _blank()
    _disk(ch1, 120, 150, 25, 2, 180)
    _disk(ch1, 280, 150, 25, 2, 180)
    ch2 = _blank()
    for offset in (0, 18, 36):
        _disk(ch2, 120 + offset, 150, 5, 1, 220)
    Image.fromarray(ch1).save(folder / f"{prefix}_CH1.tif")
    Image.fromarray(ch2).save(folder / f"{prefix}_CH2.tif")


def _make_benchmark_dataset(tmp_path: Path) -> tuple[Path, Path]:
    data_dir = tmp_path / "data"
    _write_scene(data_dir / "MOI10" / "New", "4hpi_1")
    _write_scene(data_dir / "MOI20" / "Old", "24hpi_1")
    _write_scene(data_dir / "MOI10" / "Old", "24hpi_2")
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(
        json.dumps(
            {
                "MOI10/New/4hpi_1": {
                    "cells": 2,
                    "amas": 2,
                    "tripos": 1,
                    "infected_cells": 1,
                },
                "MOI20/Old/24hpi_1": {
                    "cells": 2,
                    "amas": 3,
                    "tripos": 1,
                    "infected_cells": 2,
                },
            }
        ),
        encoding="utf-8",
    )
    return data_dir, gt_path


def test_benchmark_json_exports_groups_timings_and_missing_gt(tmp_path: Path, capsys):
    data_dir, gt_path = _make_benchmark_dataset(tmp_path)
    json_path = tmp_path / "bench.json"
    vis_root = tmp_path / "vis"

    code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=gt_path,
        vis_root=vis_root,
        json_out=json_path,
        fail_over=["timepoint.24hpi.tripos_mae_pct=100000"],
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "no GT" in out
    assert json_path.exists()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["n_fields"] == 3
    assert report["n_gt_fields"] == 2
    assert report["n_fields_sin_gt"] == 1
    assert report["fail_over"]["passed"] is True

    fields = {field["sample_id"]: field for field in report["fields"]}
    assert set(fields) == {
        "MOI10/New/4hpi_1",
        "MOI20/Old/24hpi_1",
        "MOI10/Old/24hpi_2",
    }
    missing = fields["MOI10/Old/24hpi_2"]
    assert missing["has_gt"] is False
    assert missing["gt"] is None
    assert missing["gt_status"] == "no GT"
    for key in ("load", "nuclei", "parasites", "association", "total"):
        assert key in missing["timings_ms"]
        assert missing["timings_ms"][key] >= 0.0
    assert fields["MOI10/New/4hpi_1"]["has_gt"] is True
    assert fields["MOI10/New/4hpi_1"]["gt_status"] == "with GT"

    groups = report["subgroups"]
    for dimension in ("condition", "timepoint", "moi", "population"):
        assert dimension in groups
    assert groups["timepoint"]["4hpi"]["n_fields"] == 1
    assert groups["timepoint"]["24hpi"]["n_fields"] == 2
    assert groups["timepoint"]["24hpi"]["n_gt_fields"] == 1
    assert groups["moi"]["MOI10"]["n_fields"] == 2
    assert groups["moi"]["MOI20"]["n_fields"] == 1
    assert groups["population"]["New"]["n_fields"] == 1
    assert groups["population"]["Old"]["n_fields"] == 2
    assert groups["condition"]["MOI10-Old-24hpi"]["n_fields"] == 1
    assert groups["condition"]["MOI10-Old-24hpi"]["n_gt_fields"] == 0

    global_metrics = report["global"]["metrics"]
    for key in (
        "cells_mae_pct",
        "amas_mae_pct",
        "tripos_mae_pct",
        "infected_mae_pct",
        "mean_total_ms",
        "max_total_ms",
        "mean_nuclei_ms",
        "mean_parasites_ms",
        "mean_association_ms",
    ):
        assert key in global_metrics


def test_benchmark_fail_over_exits_nonzero_for_sabotaged_detector(tmp_path: Path, capsys):
    data_dir, gt_path = _make_benchmark_dataset(tmp_path)
    json_path = tmp_path / "sabotaged.json"
    from biocounter.profiles.tcruzi.detection.parasites import detect_parasites as real_detect

    def sabotaged_detect(ch2, cfg):
        detections = real_detect(ch2, cfg)
        fake = [
            make_target(
                id=0,
                x=1.0,
                y=1.0,
                kind="trypomastigote",
                core_area=20,
                peak_intensity=80.0,
                tail_length=10.0,
                aspect_ratio=2.0,
                solidity=0.8,
            )
            for _ in range(200)
        ]
        return detections + fake

    code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=gt_path,
        vis_root=tmp_path / "vis_sabotaged",
        json_out=json_path,
        fail_over=["timepoint.24hpi.tripos_mae_pct=1000"],
        detect_fn=sabotaged_detect,
    )
    out = capsys.readouterr().out
    assert code != 0
    assert "FAIL" in out or "fail" in out.lower()

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["fail_over"]["passed"] is False
    assert report["subgroups"]["timepoint"]["24hpi"]["metrics"]["tripos_mae_pct"] > 1000
    violations = report["fail_over"]["violations"]
    assert any(v["metric"] == "timepoint.24hpi.tripos_mae_pct" for v in violations)


@pytest.mark.parametrize(
    "gt_payload",
    [
        {},
        {"other_sample": {"cells": 1, "amas": 1, "tripos": 0, "infected_cells": 1}},
    ],
)
def test_benchmark_without_matching_gt_analyzes_all_fields_and_gate_fails_missing_metric(
    tmp_path: Path, capsys, gt_payload
):
    data_dir, _ = _make_benchmark_dataset(tmp_path)
    gt_path = tmp_path / "no_matching_gt.json"
    gt_path.write_text(json.dumps(gt_payload), encoding="utf-8")
    json_path = tmp_path / "no_gt_report.json"

    code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=gt_path,
        vis_root=tmp_path / "vis_no_gt",
        json_out=json_path,
        save_visuals=False,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "no GT" in out
    assert "Evaluated 0 matched GT samples" in out
    assert "Evaluated 3 total fields (0 with GT, 3 no GT)" in out
    assert "MAE%: Cells=N/A | Amas=N/A | Tripos=N/A | InfCells=N/A" in out
    assert "--- Subgroup breakdown ---" in out
    assert "mean_total_ms=" in out

    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["n_fields"] == 3
    assert report["n_gt_fields"] == 0
    assert report["n_fields_sin_gt"] == 3
    assert report["global"]["n_gt_fields"] == 0
    for key in ("cells", "amas", "tripos", "infected"):
        assert report["global"]["metrics"][f"{key}_mae"] is None
        assert report["global"]["metrics"][f"{key}_mae_pct"] is None
    assert report["global"]["metrics"]["mean_total_ms"] >= 0.0
    fields = {field["sample_id"]: field for field in report["fields"]}
    assert set(fields) == {
        "MOI10/New/4hpi_1",
        "MOI20/Old/24hpi_1",
        "MOI10/Old/24hpi_2",
    }
    for field in fields.values():
        assert field["has_gt"] is False
        assert field["gt"] is None
        assert field["gt_status"] == "no GT"
        assert not any(
            key.endswith("_mae") or key.endswith("_mae_pct") for key in field["metrics"]
        )
        for key in ("load_ms", "nuclei_ms", "parasites_ms", "association_ms", "total_ms"):
            assert field["metrics"][key] >= 0.0
        for key in ("load", "nuclei", "parasites", "association", "total"):
            assert field["timings_ms"][key] >= 0.0
    for dimension in ("condition", "timepoint", "moi", "population"):
        assert report["subgroups"][dimension]
        for group in report["subgroups"][dimension].values():
            assert group["n_gt_fields"] == 0
            assert group["n_fields_sin_gt"] == group["n_fields"]
            assert group["metrics"]["cells_mae"] is None
            assert group["metrics"]["amas_mae_pct"] is None

    gate_json = tmp_path / "no_gt_gate_report.json"
    gate_code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=gt_path,
        vis_root=tmp_path / "vis_no_gt_gate",
        json_out=gate_json,
        fail_over=["amas_mae_pct=10"],
        save_visuals=False,
    )
    gate_out = capsys.readouterr().out
    assert gate_code == 2
    assert "GATE FAIL: amas_mae_pct=N/A" in gate_out
    gate_report = json.loads(gate_json.read_text(encoding="utf-8"))
    assert gate_report["fail_over"]["passed"] is False
    check = gate_report["fail_over"]["checks"][0]
    assert check["metric"] == "amas_mae_pct"
    assert check["value"] is None
    assert check["passed"] is False


def test_benchmark_absent_or_invalid_gt_file_errors(tmp_path: Path, capsys):
    data_dir, gt_path = _make_benchmark_dataset(tmp_path)
    missing = tmp_path / "missing_gt.json"
    invalid = tmp_path / "invalid_gt.json"
    invalid.write_text("{not json", encoding="utf-8")

    for bad_path in (missing, invalid):
        code = benchmark_gt.main(
            data_dir=data_dir,
            gt_path=bad_path,
            vis_root=tmp_path / "vis_bad_gt",
            save_visuals=False,
        )
        out = capsys.readouterr().out
        assert code != 0
        assert "Could not read GT file" in out
    assert not (tmp_path / "vis_bad_gt").exists()
    assert gt_path.exists()


def _report_without_timings(report: dict) -> dict:
    def strip_agg(agg: dict) -> dict:
        out = dict(agg)
        out.pop("timings_ms", None)
        out["metrics"] = {k: v for k, v in agg["metrics"].items() if not k.endswith("_ms")}
        return out

    fields = []
    for field in report["fields"]:
        stripped = dict(field)
        stripped.pop("timings_ms", None)
        stripped["metrics"] = {
            k: v for k, v in field["metrics"].items() if not k.endswith("_ms")
        }
        fields.append(stripped)
    return {
        "n_fields": report["n_fields"],
        "n_gt_fields": report["n_gt_fields"],
        "n_fields_sin_gt": report["n_fields_sin_gt"],
        "metrics": {k: v for k, v in report["metrics"].items() if not k.endswith("_ms")},
        "global": strip_agg(report["global"]),
        "subgroups": {
            dim: {value: strip_agg(agg) for value, agg in groups.items()}
            for dim, groups in report["subgroups"].items()
        },
        "fields": fields,
        "fail_over": report["fail_over"],
    }


def test_benchmark_parallel_matches_sequential_without_timing_noise(tmp_path: Path):
    data_dir, gt_path = _make_benchmark_dataset(tmp_path)
    seq_json = tmp_path / "seq.json"
    par_json = tmp_path / "par.json"

    seq_code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=gt_path,
        vis_root=tmp_path / "vis_seq",
        json_out=seq_json,
        save_visuals=False,
        jobs=1,
    )
    par_code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=gt_path,
        vis_root=tmp_path / "vis_par",
        json_out=par_json,
        save_visuals=False,
        jobs=2,
    )
    assert seq_code == 0
    assert par_code == 0

    seq_report = json.loads(seq_json.read_text(encoding="utf-8"))
    par_report = json.loads(par_json.read_text(encoding="utf-8"))
    assert [field["sample_id"] for field in seq_report["fields"]] == [
        field["sample_id"] for field in par_report["fields"]
    ]
    assert _report_without_timings(seq_report) == _report_without_timings(par_report)


def _write_solution(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_benchmark_directory_gt_loads_nested_solution_jsons_and_ignores_non_json(
    tmp_path: Path, capsys
):
    data_dir, _ = _make_benchmark_dataset(tmp_path)
    solution_dir = tmp_path / "solutions"
    _write_solution(
        solution_dir / "MOI10" / "New" / "4hpi_1.json",
        {
            "sample_id": "MOI10/New/4hpi_1",
            "counts": {"cells": 2, "amas": 3, "tripos": 1, "infected_cells": 1},
        },
    )
    _write_solution(
        solution_dir / "MOI20" / "Old" / "24hpi_1.json",
        {
            "sample_id": "MOI20/Old/24hpi_1",
            "counts": {"cells": 2, "amas": 3, "tripos": 1, "infected_cells": 2},
        },
    )
    (solution_dir / "notes.txt").write_text("ignore me", encoding="utf-8")
    json_path = tmp_path / "solution_report.json"

    code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=solution_dir,
        vis_root=tmp_path / "vis_solutions",
        json_out=json_path,
        save_visuals=False,
    )
    out = capsys.readouterr().out
    assert code == 0
    assert "no GT" in out
    report = json.loads(json_path.read_text(encoding="utf-8"))
    assert report["n_gt_fields"] == 2
    fields = {field["sample_id"]: field for field in report["fields"]}
    assert fields["MOI10/New/4hpi_1"]["has_gt"] is True
    assert fields["MOI20/Old/24hpi_1"]["has_gt"] is True
    assert fields["MOI10/Old/24hpi_2"]["has_gt"] is False


@pytest.mark.parametrize(
    ("files", "expected_fragment"),
    [
        (
            {
                "a.json": {
                    "sample_id": "dup",
                    "counts": {
                        "cells": 1,
                        "amas": 0,
                        "tripos": 0,
                        "infected_cells": 0,
                    },
                },
                "nested/b.json": {
                    "sample_id": "dup",
                    "counts": {
                        "cells": 2,
                        "amas": 0,
                        "tripos": 0,
                        "infected_cells": 0,
                    },
                },
            },
            "duplicate sample_id",
        ),
        ({"bad.json": "{not json"}, "bad.json"),
        ({"missing.json": {"counts": {"cells": 1}}}, "sample_id"),
        ({"counts.json": {"sample_id": "s1", "counts": [1, 2]}}, "counts"),
        (
            {
                "null.json": {
                    "sample_id": "s1",
                    "counts": {
                        "cells": 1,
                        "amas": 2,
                        "tripos": None,
                        "infected_cells": 1,
                    },
                }
            },
            "tripos",
        ),
        (
            {
                "missing-field.json": {
                    "sample_id": "s1",
                    "counts": {"cells": 1, "amas": 2, "tripos": 0},
                }
            },
            "infected_cells",
        ),
        ({"list.json": [1, 2]}, "expected a JSON object"),
        ({}, "no solution"),
    ],
)
def test_benchmark_directory_gt_rejects_invalid_solutions(
    tmp_path: Path, capsys, files: dict, expected_fragment: str
):
    data_dir, _ = _make_benchmark_dataset(tmp_path)
    solution_dir = tmp_path / "solutions"
    solution_dir.mkdir()
    for rel, payload in files.items():
        path = solution_dir / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        text = payload if isinstance(payload, str) else json.dumps(payload)
        path.write_text(text, encoding="utf-8")

    code = benchmark_gt.main(
        data_dir=data_dir,
        gt_path=solution_dir,
        vis_root=tmp_path / "vis_bad_solutions",
        save_visuals=False,
    )
    out = capsys.readouterr().out
    assert code != 0
    assert "Could not read GT file" in out
    assert expected_fragment in out
    assert not (tmp_path / "vis_bad_solutions").exists()


def test_benchmark_default_paths_prefer_standardized_then_fall_back(tmp_path: Path):
    root = tmp_path
    assert benchmark_gt._default_data_dir(root) == root / "data"
    assert benchmark_gt._default_gt_path(root) == root / "tests" / "gt_counts.json"

    (root / "data" / "processed").mkdir(parents=True)
    assert benchmark_gt._default_data_dir(root) == root / "data" / "processed"

    standardized_images = root / "data" / "standardized" / "images" / "keyence_moi"
    standardized_images.mkdir(parents=True)
    assert benchmark_gt._default_data_dir(root) == standardized_images

    standardized_solutions = root / "data" / "standardized" / "solutions" / "keyence_moi"
    standardized_solutions.mkdir(parents=True)
    assert benchmark_gt._default_gt_path(root) == standardized_solutions
