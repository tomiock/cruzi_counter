"""Tests for the deterministic parity harness and its versioned goldens."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT = REPO_ROOT / "scripts" / "check_parity.py"
GOLDENS_DIR = REPO_ROOT / "tests" / "parity" / "goldens"
CONTROLLED_GOLDEN = GOLDENS_DIR / "controlled.json"
REAL_GOLDEN = GOLDENS_DIR / "real_keyence_moi.json"


def _run(*args: str, cwd: Path = REPO_ROOT) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(SCRIPT), *args],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        timeout=180,
    )


def _load_controlled() -> dict:
    return json.loads(CONTROLLED_GOLDEN.read_text(encoding="utf-8"))


def _write_controlled(goldens_dir: Path, payload: dict) -> None:
    goldens_dir.mkdir(parents=True, exist_ok=True)
    (goldens_dir / "controlled.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def _real_data_candidate() -> Path | None:
    env_path = os.environ.get("BIOCOUNTER_PARITY_REAL_DATA")
    candidates: list[Path] = []
    if env_path:
        candidates.append(Path(env_path))
    sibling = REPO_ROOT.parent / "cruzi_counter"
    candidates.extend(
        [
            sibling / "data" / "standardized" / "images" / "keyence_moi",
            sibling / "data" / "standardized",
        ]
    )
    probe = Path("MOI10/Old/4hpi/4hpi_1/CH1.tif")
    for candidate in candidates:
        if (candidate / probe).is_file() or (
            candidate / "images" / "keyence_moi" / probe
        ).is_file():
            return candidate
    return None


def test_baseline_harness_passes_without_modifying_goldens():
    before = CONTROLLED_GOLDEN.read_bytes()
    result = _run()
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Parity OK" in result.stdout
    assert CONTROLLED_GOLDEN.read_bytes() == before
    assert not (GOLDENS_DIR / "controlled.json.tmp").exists()


def test_corrupt_numeric_count_fails_with_mismatch_path(tmp_path: Path):
    payload = _load_controlled()
    stats = payload["cases"][0]["output"]["stats"]
    stats["n_amas"] = int(stats["n_amas"]) + 1
    _write_controlled(tmp_path, payload)

    result = _run("--goldens-dir", str(tmp_path))
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert "cases[0].output.stats.n_amas" in output
    assert "expected" in output and "actual" in output


@pytest.mark.parametrize(
    "corruption, expected_path",
    [
        ("value", "excel.workbook.sheets[0].cells.A1.value"),
        ("style", "excel.workbook.sheets[0].cells.A1.font.b"),
    ],
)
def test_corrupt_excel_snapshot_fails_with_mismatch_path(
    tmp_path: Path, corruption: str, expected_path: str
):
    payload = _load_controlled()
    summary = payload["excel"]["workbook"]["sheets"][0]
    assert summary["name"] == "Summary"
    cell = summary["cells"]["A1"]
    if corruption == "value":
        cell["value"] = "CORRUPTED"
    else:
        cell["font"]["b"] = not bool(cell["font"]["b"])
    _write_controlled(tmp_path, payload)

    result = _run("--goldens-dir", str(tmp_path))
    output = result.stdout + result.stderr
    assert result.returncode == 1, output
    assert expected_path in output
    assert "expected" in output and "actual" in output


def test_update_baseline_writes_atomically_and_then_passes(tmp_path: Path):
    goldens = tmp_path / "goldens"
    goldens.mkdir()
    (goldens / "controlled.json").write_text("{}\n", encoding="utf-8")

    update = _run("--goldens-dir", str(goldens), "--update-baseline")
    assert update.returncode == 0, update.stdout + update.stderr
    written = goldens / "controlled.json"
    assert written.is_file()
    assert not (goldens / "controlled.json.tmp").exists()
    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 1
    assert payload["suite"] == "controlled"

    check = _run("--goldens-dir", str(goldens))
    assert check.returncode == 0, check.stdout + check.stderr


def test_controlled_golden_covers_expected_semantics():
    payload = _load_controlled()
    cases = payload["cases"]
    assert 6 <= len(cases) <= 8
    ids = {case["id"] for case in cases}
    assert {
        "sparse_default",
        "sparse_ch1_config",
        "sparse_ch2_config",
        "dense_border_default",
        "dense_border_policy",
        "empty_ch4_edge",
        "review_state",
    }.issubset(ids)

    non_empty = [case for case in cases if len(case["output"]["nuclei"]) > 0]
    assert len(non_empty) >= 6
    assert sum(len(case["output"]["parasites"]) for case in cases) >= 12
    assert any(case["output"]["stats"]["n_cells_2plus_ama"] >= 1 for case in cases)
    assert any(case["output"]["border_nuclei"] for case in cases)
    assert any(case["descriptor"]["config_overrides"] for case in cases)
    review_case = next(case for case in cases if case["id"] == "review_state")
    assert review_case["descriptor"]["edits"]
    assert "review_state" in review_case["output"]
    assert any(case["output"].get("nuclei_labels") for case in cases)

    sheets = payload["excel"]["workbook"]["sheets"]
    names = [sheet["name"] for sheet in sheets]
    assert names[0] == "Summary"
    assert len(sheets) >= 3
    assert any(
        cell["value"].startswith("=")
        for sheet in sheets
        for cell in sheet["cells"].values()
        if isinstance(cell["value"], str)
    )
    assert all(sheet["images"]["count"] >= 2 for sheet in sheets[1:])
    assert any(
        field.get("reviewed")
        for field in payload["excel"]["descriptor"]["fields"]
    )


def test_real_suite_when_dataset_available():
    real_root = _real_data_candidate()
    if real_root is None:
        pytest.skip("real keyence_moi dataset not present")
    if not REAL_GOLDEN.is_file():
        pytest.skip("real_keyence_moi baseline not present")
    result = _run("--real-data", str(real_root))
    assert result.returncode == 0, result.stdout + result.stderr
    assert "Parity OK" in result.stdout


def test_real_data_missing_fails_clearly(tmp_path: Path):
    result = _run("--real-data", str(tmp_path / "missing"))
    output = result.stdout + result.stderr
    assert result.returncode == 2, output
    assert "Real dataset root not found" in output
