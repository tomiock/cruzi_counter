"""Tests for the thin scripts/benchmark_gt.py CLI wrapper."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path

import numpy as np
from PIL import Image

_WRAPPER_PATH = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_gt.py"
_spec = importlib.util.spec_from_file_location("benchmark_gt_wrapper", _WRAPPER_PATH)
assert _spec is not None and _spec.loader is not None
benchmark_gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_gt)


def _write_rgb(path: Path, shape: tuple[int, int] = (64, 64), color=(10, 20, 200)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((shape[0], shape[1], 3), dtype=np.uint8)
    arr[..., :] = color
    Image.fromarray(arr).save(path)


def test_wrapper_does_not_import_core_internal_submodules():
    source = _WRAPPER_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    allowed = {
        "biocounter.core.api",
        "biocounter.core.data",
        "biocounter.core.evaluation",
        "biocounter.review.api",
        "biocounter.composition.registry",
    }
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            mod = node.module
            if mod.startswith("biocounter"):
                assert mod in allowed, f"Disallowed internal import: {mod}"


def test_wrapper_exit_codes_and_json_and_no_visuals(tmp_path: Path):
    data_dir = tmp_path / "data"
    _write_rgb(data_dir / "4hpi_1_CH1.tif")
    _write_rgb(data_dir / "4hpi_1_CH2.tif", color=(10, 200, 20))

    # Exit 1 on invalid GT
    bad_gt = tmp_path / "bad.json"
    bad_gt.write_text("{not valid json", encoding="utf-8")
    assert benchmark_gt.cli(["--data-dir", str(data_dir), "--gt", str(bad_gt), "--no-visuals"]) == 1

    # Exit 2 on invalid --fail-over syntax
    gt_path = tmp_path / "gt.json"
    gt_path.write_text(
        json.dumps({"4hpi_1": {"cells": 1, "amas": 0, "tripos": 0, "infected_cells": 0}}),
        encoding="utf-8",
    )
    assert (
        benchmark_gt.cli(
            ["--data-dir", str(data_dir), "--gt", str(gt_path), "--fail-over", "bad_spec", "--no-visuals"]
        )
        == 2
    )

    # Exit 0 with --json and --no-visuals
    vis_root = tmp_path / "vis"
    json_out = tmp_path / "report.json"
    code = benchmark_gt.cli(
        [
            "--data-dir",
            str(data_dir),
            "--gt",
            str(gt_path),
            "--vis-root",
            str(vis_root),
            "--json",
            str(json_out),
            "--no-visuals",
        ]
    )
    assert code == 0
    assert json_out.is_file()
    assert not vis_root.exists()
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert "tiers" in payload
    assert payload["n_fields"] == 1
    assert payload["n_gt_fields"] == 1

    # Exit 2 on failed fail-over gate
    code_fail = benchmark_gt.cli(
        [
            "--data-dir",
            str(data_dir),
            "--gt",
            str(gt_path),
            "--fail-over",
            "missing_metric=0.1",
            "--no-visuals",
        ]
    )
    assert code_fail == 2


def test_wrapper_include_approximate_and_visuals(tmp_path: Path):
    data_dir = tmp_path / "data"
    _write_rgb(data_dir / "4hpi_1_CH1.tif")
    _write_rgb(data_dir / "4hpi_1_CH2.tif", color=(10, 200, 20))

    sol_dir = tmp_path / "sols"
    sol_dir.mkdir()
    (sol_dir / "4hpi_1.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "sample_id": "4hpi_1",
                "gt_quality": "approximate",
                "counts": {
                    "n_cells_total": 1,
                    "n_amas": 0,
                    "n_tripos": 0,
                    "n_cells_infected": 0,
                },
            }
        ),
        encoding="utf-8",
    )

    json_default = tmp_path / "default.json"
    assert (
        benchmark_gt.cli(
            [
                "--data-dir",
                str(data_dir),
                "--gt",
                str(sol_dir),
                "--json",
                str(json_default),
                "--no-visuals",
            ]
        )
        == 0
    )
    assert json.loads(json_default.read_text(encoding="utf-8"))["n_gt_fields"] == 0

    vis_root = tmp_path / "vis_approx"
    json_approx = tmp_path / "approx.json"
    assert (
        benchmark_gt.cli(
            [
                "--data-dir",
                str(data_dir),
                "--gt",
                str(sol_dir),
                "--vis-root",
                str(vis_root),
                "--json",
                str(json_approx),
                "--include-approximate",
            ]
        )
        == 0
    )
    assert json.loads(json_approx.read_text(encoding="utf-8"))["n_gt_fields"] == 1
    assert (vis_root / "overlays").is_dir()
    assert (vis_root / "comparisons").is_dir()
