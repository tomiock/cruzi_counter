"""Tests for the thin ``data/tools/standardize_data.py`` CLI wrapper."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
WRAPPER_PATH = REPO_ROOT / "data" / "tools" / "standardize_data.py"


def _run_wrapper(*args: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(REPO_ROOT / "src")
    return subprocess.run(
        [sys.executable, str(WRAPPER_PATH), *args],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_wrapper_build_validate_dry_run_and_exit_codes(tmp_path: Path) -> None:
    if not WRAPPER_PATH.is_file():
        pytest.skip("data/tools/standardize_data.py is an ignored wrapper only present in the main checkout")
    src = tmp_path / "repo"
    proc = src / "data" / "processed" / "MOI10" / "New"
    proc.mkdir(parents=True)
    (proc / "4hpi_1_CH1.tif").write_bytes(b"ch1")
    (proc / "4hpi_1_CH2.tif").write_bytes(b"ch2")
    gt_dir = src / "tests"
    gt_dir.mkdir(parents=True)
    (gt_dir / "gt_counts.json").write_text(
        json.dumps(
            {
                "MOI10/New/4hpi_1": {
                    "cells": 10,
                    "amas": 2,
                    "tripos": 1,
                    "infected_cells": 2,
                }
            }
        ),
        encoding="utf-8",
    )
    out = tmp_path / "standardized"

    # Dry run does not create output root.
    dry = _run_wrapper("--source", str(src), "--dataset-root", str(out), "--dry-run", "--json")
    assert dry.returncode == 0
    dry_json = json.loads(dry.stdout)
    assert dry_json["ok"] is True
    assert dry_json["command"] == "build"
    assert not out.exists()

    # Build succeeds.
    built = _run_wrapper("--source", str(src), "--dataset-root", str(out), "--json")
    assert built.returncode == 0
    assert json.loads(built.stdout)["ok"] is True

    # Validate-only succeeds.
    val = _run_wrapper("--validate-only", "--dataset-root", str(out), "--json")
    assert val.returncode == 0
    assert json.loads(val.stdout)["ok"] is True

    # Corrupt file causes exit code 1.
    (out / "images" / "keyence_moi" / "MOI10" / "New" / "4hpi" / "4hpi_1" / "CH1.tif").write_bytes(b"bad")
    bad = _run_wrapper("--validate-only", "--dataset-root", str(out), "--json")
    assert bad.returncode == 1
    assert json.loads(bad.stdout)["ok"] is False

    # Unknown profile causes exit code 2.
    bad_profile = _run_wrapper("--validate-only", "--profile", "missing", "--dataset-root", str(out), "--json")
    assert bad_profile.returncode == 2
    assert json.loads(bad_profile.stdout)["ok"] is False
