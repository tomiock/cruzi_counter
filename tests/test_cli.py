"""Tests for the headless `biocounter-engine` CLI (`biocounter.composition.engine`)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image

from biocounter.composition.engine import main as engine_main


def _write_blank_pair(folder: Path, prefix: str = "4hpi_1", *, corrupt: bool = False) -> tuple[Path, Path]:
    folder.mkdir(parents=True, exist_ok=True)
    ch1 = folder / f"{prefix}_CH1.tif"
    ch2 = folder / f"{prefix}_CH2.tif"
    if corrupt:
        ch1.write_bytes(b"not a tiff")
        ch2.write_bytes(b"not a tiff")
    else:
        blank = np.zeros((40, 60, 3), dtype=np.uint8)
        Image.fromarray(blank).save(ch1)
        Image.fromarray(blank).save(ch2)
    return ch1, ch2


def test_version_and_help(capsys):
    rc = engine_main(["--version"])
    out = capsys.readouterr().out
    assert rc == 0
    assert out.startswith("biocounter ")

    rc_help = engine_main(["--help"])
    help_out = capsys.readouterr().out
    assert rc_help == 0
    assert "profiles" in help_out
    assert "config" in help_out
    assert "analyze" in help_out


def test_profiles_table_and_json(capsys):
    rc = engine_main(["profiles"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "tcruzi" in out

    rc_json = engine_main(["profiles", "--json"])
    raw = capsys.readouterr().out
    assert rc_json == 0
    data = json.loads(raw)
    assert isinstance(data["profiles"], list)
    assert data["profiles"][0]["id"] == "tcruzi"
    assert data["profiles"][0]["version"] == 1
    assert data["profiles"][0]["stages"]


def test_config_table_and_json(capsys):
    rc = engine_main(["config", "--profile", "tcruzi"])
    out = capsys.readouterr().out
    assert rc == 0
    assert "nuclei_min_area" in out

    rc_json = engine_main(["config", "--profile", "tcruzi", "--json"])
    raw = capsys.readouterr().out
    assert rc_json == 0
    doc = json.loads(raw)
    assert doc["profile"]["id"] == "tcruzi"
    assert "groups" in doc
    assert "schema" in doc
    assert "values" in doc
    assert "nuclei_min_area" in doc["values"]


def test_config_unknown_profile_exits_2(capsys):
    rc = engine_main(["config", "--profile", "nonexistent"])
    err = capsys.readouterr().err
    assert rc == 2
    assert "Unknown profile" in err


def test_analyze_single_field_and_flags(tmp_path: Path, capsys):
    ch1, ch2 = _write_blank_pair(tmp_path / "single")
    rc = engine_main(
        [
            "analyze",
            "--ch1",
            str(ch1),
            "--ch2",
            str(ch2),
            "--sample-id",
            "MOI10/New/4hpi_1",
            "--condition",
            "MOI10-New-4hpi",
            "--timepoint",
            "4hpi",
            "--field-number",
            "1",
            "--diagnostics",
            "--include-objects",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out.endswith("\n")
    assert len(captured.out.splitlines()) == 1

    doc = json.loads(captured.out)
    assert doc["schema_version"] == 1
    assert doc["profile"]["id"] == "tcruzi"
    assert doc["profile"]["stage_strategy_ids"]
    assert doc["summary"] == {"total_fields": 1, "succeeded": 1, "failed": 0}
    assert doc["errors"] == []

    res = doc["results"][0]
    assert res["sample_id"] == "MOI10/New/4hpi_1"
    assert res["metadata"]["condition"] == "MOI10-New-4hpi"
    assert res["metadata"]["timepoint"] == "4hpi"
    assert res["metadata"]["field_number"] == 1
    assert res["status"] == "ok"
    assert "values" in res["stats"]
    assert "per_host_counts" in res["stats"]
    assert "diagnostics" in res
    assert "hosts" in res
    assert "border_hosts" in res
    assert "targets" in res


def test_analyze_folder_output_artifacts_and_jobs(tmp_path: Path, capsys):
    data_dir = tmp_path / "data"
    _write_blank_pair(data_dir / "MOI10" / "New", "4hpi_1")
    _write_blank_pair(data_dir / "MOI10" / "New", "4hpi_2")

    out_json = tmp_path / "out.json"
    session_path = tmp_path / "session.json"
    excel_path = tmp_path / "report.xlsx"
    overlays_dir = tmp_path / "overlays"

    rc = engine_main(
        [
            "analyze",
            str(data_dir),
            "--output",
            str(out_json),
            "--session",
            str(session_path),
            "--excel",
            str(excel_path),
            "--overlays-dir",
            str(overlays_dir),
            "--jobs",
            "2",
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0
    assert captured.out == ""
    assert out_json.is_file()
    assert session_path.is_file()
    assert excel_path.is_file()
    assert len(list(overlays_dir.glob("*.png"))) == 2

    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["summary"] == {"total_fields": 2, "succeeded": 2, "failed": 0}
    session_doc = json.loads(session_path.read_text(encoding="utf-8"))
    assert session_doc["version"] == 6


def test_analyze_config_partial_full_and_mismatch(tmp_path: Path, capsys):
    ch1, ch2 = _write_blank_pair(tmp_path / "cfg_data")

    partial_cfg = tmp_path / "partial.json"
    partial_cfg.write_text(json.dumps({"nuclei_min_area": 500}), encoding="utf-8")
    rc_p = engine_main(
        ["analyze", "--ch1", str(ch1), "--ch2", str(ch2), "--config", str(partial_cfg)]
    )
    doc_p = json.loads(capsys.readouterr().out)
    assert rc_p == 0
    assert doc_p["config"]["nuclei_min_area"] == 500

    mismatch_cfg = tmp_path / "mismatch.json"
    mismatch_cfg.write_text(
        json.dumps({"profile": {"id": "other"}, "values": {"nuclei_min_area": 500}}),
        encoding="utf-8",
    )
    rc_m = engine_main(
        ["analyze", "--ch1", str(ch1), "--ch2", str(ch2), "--config", str(mismatch_cfg)]
    )
    assert rc_m == 2
    assert "does not match" in capsys.readouterr().err


def test_analyze_partial_failure_exits_1(tmp_path: Path, capsys):
    data_dir = tmp_path / "mixed"
    _write_blank_pair(data_dir / "cond", "4hpi_1", corrupt=False)
    _write_blank_pair(data_dir / "cond", "4hpi_2", corrupt=True)

    rc = engine_main(["analyze", str(data_dir)])
    captured = capsys.readouterr()
    assert rc == 1
    doc = json.loads(captured.out)
    assert doc["summary"] == {"total_fields": 2, "succeeded": 1, "failed": 1}
    assert len(doc["results"]) == 1
    assert len(doc["errors"]) == 1


def test_analyze_invalid_usage_exits_2(tmp_path: Path, capsys):
    ch1, ch2 = _write_blank_pair(tmp_path / "u")
    assert engine_main(["analyze"]) == 2
    assert engine_main(["analyze", str(tmp_path / "u"), "--ch1", str(ch1), "--ch2", str(ch2)]) == 2
    assert engine_main(["analyze", "--ch1", str(ch1), "--ch2", str(ch2), "--jobs", "0"]) == 2
    empty = tmp_path / "empty"
    empty.mkdir()
    assert engine_main(["analyze", str(empty)]) == 2
    capsys.readouterr()
