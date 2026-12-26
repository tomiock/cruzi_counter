"""Diagnostics seam and subgroup benchmark tests for ticket 03."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cruzi_counter.associate import ImageStats, associate_parasites_to_cells
from cruzi_counter.config import DetectionConfig
from cruzi_counter.nuclei import (
    NucleusDetection,
    extract_border_nuclei,
    segment_nuclei,
)
from cruzi_counter.parasites import ParasiteDetection, detect_parasites
from cruzi_counter.pipeline import ImageAnalysisResult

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
    cfg = DetectionConfig()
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
    assert p_diag.n_clusters >= 1
    assert p_diag.ms >= 0.0

    assert "n_collapse" in p_diag.to_dict()


def test_association_diagnostics_report_border_and_range_reasons():
    cfg = DetectionConfig()
    nucleus = NucleusDetection(
        id=1,
        x=200.0,
        y=200.0,
        area=2000,
        equiv_radius=25.23,
        solidity=0.95,
        mean_intensity=50.0,
    )
    border = NucleusDetection(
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
        ParasiteDetection(
            id=1, x=40.0, y=200.0, kind="amastigote", core_area=40,
            peak_intensity=100.0, tail_length=5.0, aspect_ratio=1.1, solidity=0.9,
        ),
        ParasiteDetection(
            id=2, x=380.0, y=200.0, kind="amastigote", core_area=40,
            peak_intensity=100.0, tail_length=5.0, aspect_ratio=1.1, solidity=0.9,
        ),
        ParasiteDetection(
            id=3, x=220.0, y=200.0, kind="amastigote", core_area=40,
            peak_intensity=100.0, tail_length=5.0, aspect_ratio=1.1, solidity=0.9,
        ),
    ]

    default_stats = associate_parasites_to_cells(
        [nucleus], parasites, cfg, border_nuclei=[border]
    )
    assert isinstance(default_stats, ImageStats)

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
    assert "n_candidates" in diag.to_dict()


def test_diagnostics_are_not_written_into_session_payload(tmp_path: Path):
    result = ImageAnalysisResult(
        sample_id="MOI10/New/4hpi_1",
        condition="MOI10-New-4hpi",
        field_label="N1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=Path("ch1.tif"),
        ch2_path=Path("ch2.tif"),
        ch4_path=None,
    )
    payload = result.to_dict()
    assert "diagnostics" not in payload
    assert "nuclei_diagnostics" not in payload
    assert "parasites_diagnostics" not in payload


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
    assert "sin GT" in out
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
    assert missing["gt_status"] == "sin GT"
    for key in ("load", "nuclei", "parasites", "association", "total"):
        assert key in missing["timings_ms"]
        assert missing["timings_ms"][key] >= 0.0
    assert fields["MOI10/New/4hpi_1"]["has_gt"] is True
    assert fields["MOI10/New/4hpi_1"]["gt_status"] == "con GT"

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
    real_detect = benchmark_gt.detect_parasites

    def sabotaged_detect(ch2, cfg):
        detections = real_detect(ch2, cfg)
        fake = [
            ParasiteDetection(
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
