"""Unit & smoke tests for the Trypanosoma cruzi counting pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QSettings
from PySide6.QtWidgets import QApplication

from cruzi_counter.associate import associate_parasites_to_cells
from cruzi_counter.config import DetectionConfig
from cruzi_counter.export_excel import export_to_excel
from cruzi_counter.gui import CruziMainWindow
from cruzi_counter.io_utils import discover_image_sets
from cruzi_counter.nuclei import segment_nuclei
from cruzi_counter.parasites import detect_parasites
from cruzi_counter.pipeline import SessionData, analyze_image_set


def _lab_data_dir() -> Path:
    """Return data/processed when available, otherwise the legacy data directory."""
    root = Path(__file__).resolve().parent.parent
    processed = root / "data" / "processed"
    return processed if processed.exists() else root / "data"


def test_discover_image_sets_handles_messy_names():
    data_dir = _lab_data_dir()
    if not data_dir.exists():
        pytest.skip("requires real lab data/ folder")
    sets = discover_image_sets(data_dir)
    # 2 MOIs x 2 (New/Old) x 2 (4hpi/24hpi) x 15 fields = 120
    assert len(sets) == 120
    sample_ids = {s.sample_id for s in sets}
    assert "MOI10/New/24hpi_11" in sample_ids  # normalized from 24_11
    assert "MOI20/New/24hpi_3" in sample_ids   # normalized from 24hì_3
    assert "MOI20/Old/24hpi_1" in sample_ids   # discovered inside timestamp subfolder


def test_discover_image_sets_synthetic_messy_names_and_timestamp_dedup(tmp_path: Path):
    pairs = [
        ("MOI10/New", "24_11"),
        ("MOI20/New", "24hì_3"),
        ("MOI20/Old/20030417015427", "24hpi_1"),
        ("MOI20/Old/20030417015428", "24hpi_1"),
    ]
    for rel_dir, prefix in pairs:
        folder = tmp_path / rel_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{prefix}_CH1.tif").write_bytes(b"")
        (folder / f"{prefix}_CH2.tif").write_bytes(b"")

    sets = discover_image_sets(tmp_path)
    by_id = {s.sample_id: s for s in sets}
    assert set(by_id) == {
        "MOI10/New/24hpi_11",
        "MOI20/New/24hpi_3",
        "MOI20/Old/24hpi_1",
        "MOI20/Old/24hpi_1_2",
    }
    assert by_id["MOI10/New/24hpi_11"].condition == "MOI10-New-24hpi"
    assert by_id["MOI10/New/24hpi_11"].field_number == 11
    assert by_id["MOI20/New/24hpi_3"].timepoint == "24hpi"
    assert by_id["MOI20/New/24hpi_3"].field_number == 3
    assert by_id["MOI20/Old/24hpi_1"].condition == "MOI20-Old-24hpi"
    assert len({s.sample_id for s in sets}) == len(sets) == 4


def test_synthetic_nuclei_and_parasite_classification():
    # Create a clean synthetic CH1 (blue nuclei) + CH2 (green round amastigote + flagellated tripo)
    ch1 = np.zeros((300, 400, 3), dtype=np.uint8)
    ch2 = np.zeros((300, 400, 3), dtype=np.uint8)

    yy, xx = np.ogrid[:300, :400]
    # Nucleus 1 at (120, 150), radius 25 (interior)
    ch1[(xx - 120) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    # Nucleus 2 at (280, 150), radius 25 (interior)
    ch1[(xx - 280) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    # Border nucleus touching x=0 -> must be excluded
    ch1[(xx - 5) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180

    # Round amastigote next to nucleus 1 at (155, 150), radius 5
    ch2[(xx - 155) ** 2 + (yy - 150) ** 2 <= 5**2, 1] = 200

    # Flagellated trypomastigote near nucleus 2: body at (280, 210) + 40px thin tail to (320, 210)
    ch2[(xx - 280) ** 2 + (yy - 210) ** 2 <= 5**2, 1] = 200
    ch2[209:212, 280:322, 1] = 90

    cfg = DetectionConfig()
    nuclei, labels = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 2  # border nucleus excluded

    parasites = detect_parasites(ch2, cfg)
    assert len(parasites) == 2
    kinds = sorted(p.kind for p in parasites)
    assert kinds == ["amastigote", "trypomastigote"]

    stats = associate_parasites_to_cells(nuclei, parasites, cfg, nuclei_labels=labels)
    assert stats.n_cells_total == 2
    assert stats.n_cells_1_ama == 1
    assert stats.n_cells_2plus_ama == 0
    assert stats.n_cells_uninfected == 1
    assert stats.n_amas == 1
    assert stats.n_tripos == 1


def _make_synthetic_image_set(tmp_path: Path):
    """Create a synthetic CH1/CH2 TIFF pair on disk so tests run with or without lab data/."""
    ch1 = np.zeros((300, 400, 3), dtype=np.uint8)
    ch2 = np.zeros((300, 400, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:300, :400]
    ch1[(xx - 120) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    ch1[(xx - 280) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    ch2[(xx - 155) ** 2 + (yy - 150) ** 2 <= 5**2, 1] = 200
    ch2[(xx - 280) ** 2 + (yy - 210) ** 2 <= 5**2, 1] = 200
    ch2[209:212, 280:322, 1] = 90

    folder = tmp_path / "MOI10" / "New"
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ch1).save(folder / "4hpi_1_CH1.tif")
    Image.fromarray(ch2).save(folder / "4hpi_1_CH2.tif")
    return discover_image_sets(tmp_path)[0]


def test_session_roundtrip_and_excel_export(tmp_path: Path):
    data_dir = _lab_data_dir()
    if data_dir.exists():
        sets = discover_image_sets(data_dir)
        sample = next(s for s in sets if s.sample_id == "MOI10/New/4hpi_2")
        root_str = str(data_dir)
    else:
        sample = _make_synthetic_image_set(tmp_path / "synth")
        root_str = str(tmp_path / "synth")

    cfg = DetectionConfig()
    res = analyze_image_set(sample, cfg)
    session = SessionData(root_dir=root_str, config=cfg, results=[res])

    sess_path = tmp_path / "session.json"
    session.save(sess_path)
    loaded = SessionData.load(sess_path)
    assert len(loaded.results) == 1
    assert loaded.results[0].stats.n_cells_total == res.stats.n_cells_total
    assert loaded.results[0].stats.n_amas == res.stats.n_amas

    xlsx_path = tmp_path / "out.xlsx"
    export_to_excel(loaded.results, xlsx_path, embed_images=True)
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 5_000


def test_gui_offscreen_smoke(tmp_path: Path):
    real_settings = QSettings("CruziCounter", "CruziCounter")
    real_theme_before = real_settings.value("theme")
    app = QApplication.instance() or QApplication([])
    data_dir = _lab_data_dir()
    if data_dir.exists():
        sets = discover_image_sets(data_dir)
        sample = next(s for s in sets if s.sample_id == "MOI10/New/4hpi_2")
        root_str = str(data_dir)
    else:
        sample = _make_synthetic_image_set(tmp_path / "synth_gui")
        root_str = str(tmp_path / "synth_gui")

    res = analyze_image_set(sample, DetectionConfig())
    sess = SessionData(root_dir=root_str, config=DetectionConfig(), results=[res])

    temp_settings = QSettings(str(tmp_path / "gui_settings.ini"), QSettings.IniFormat)
    win = CruziMainWindow(settings=temp_settings, autosave_dir=tmp_path / "autosave")
    try:
        win._load_session_object(sess)
        assert win.list_images.count() == 1
        assert int(win.lbl_cel_tot.text()) == res.stats.n_cells_total

        # Simulate quick click on first parasite to cycle kind, then undo
        if res.parasites:
            p0 = res.parasites[0]
            old_kind = p0.kind
            win._on_canvas_left_press(p0.x, p0.y)
            win._on_canvas_left_release(p0.x, p0.y)
            assert p0.kind != old_kind
            win._on_undo()
            assert win._current_result().parasites[0].kind == old_kind

            # Simulate left-click drag to move a parasite, then undo
            p0 = win._current_result().parasites[0]
            ox, oy = p0.x, p0.y
            win._on_canvas_left_press(ox, oy)
            win._on_canvas_left_drag(ox + 20.0, oy + 15.0)
            win._on_canvas_left_release(ox + 20.0, oy + 15.0)
            assert abs(p0.x - (ox + 20.0)) < 0.1 and abs(p0.y - (oy + 15.0)) < 0.1
            win._on_undo()
            assert abs(win._current_result().parasites[0].x - ox) < 0.1

        # Simulate left-click drag to move a nucleus, then undo
        n0 = win._current_result().nuclei[0]
        nx, ny = n0.x, n0.y
        win._on_canvas_left_press(nx, ny)
        win._on_canvas_left_drag(nx + 25.0, ny - 10.0)
        win._on_canvas_left_release(nx + 25.0, ny - 10.0)
        assert abs(n0.x - (nx + 25.0)) < 0.1 and abs(n0.y - (ny - 10.0)) < 0.1
        win._on_undo()
        assert abs(win._current_result().nuclei[0].x - nx) < 0.1

        # Test resizing a nucleus via Ctrl+Scroll and undoing
        cur = win._current_result()
        assert len(cur.nuclei) >= 2
        n0 = cur.nuclei[0]
        old_r = n0.equiv_radius
        win._on_ctrl_wheel(n0.x, n0.y, 2)  # +6 px
        assert abs(n0.equiv_radius - (old_r + 6.0)) < 0.1
        assert n0.manual is True
        win._on_undo()
        assert abs(win._current_result().nuclei[0].equiv_radius - old_r) < 0.1

        # Test click-and-drag adding a nucleus with custom radius
        cur = win._current_result()
        n_before = len(cur.nuclei)
        win.tool_buttons["add_nuc"].setChecked(True)
        win._on_canvas_left_press(100.0, 100.0)
        win._on_canvas_left_drag(140.0, 100.0)
        win._on_canvas_left_release(140.0, 100.0)
        assert len(cur.nuclei) == n_before + 1
        assert abs(cur.nuclei[-1].equiv_radius - 40.0) < 0.1

        # Test direct parasite -> nucleus re-linking (click-then-click)
        win.tool_buttons["relink"].setChecked(True)
        ama = next(p for p in cur.parasites if p.kind == "amastigote")
        target_nuc = next(n for n in cur.nuclei if n.id != ama.assigned_cell_id)
        old_owner = ama.assigned_cell_id
        win._on_canvas_left_press(ama.x, ama.y)
        win._on_canvas_left_release(ama.x, ama.y)
        assert win._relink_parasite_id == ama.id
        win._on_canvas_left_press(target_nuc.x, target_nuc.y)
        win._on_canvas_left_release(target_nuc.x, target_nuc.y)
        assert ama.assigned_cell_id == target_nuc.id
        assert ama.manual is True
        assert cur.stats.per_cell_ama_counts[target_nuc.id] >= 1
        win._on_undo()
        restored_ama = next(p for p in win._current_result().parasites if p.id == ama.id)
        assert restored_ama.assigned_cell_id == old_owner

        # Test 10-minute auto-save timer & sidecar atomic save behavior
        assert win._autosave_timer.interval() == 10 * 60 * 1000
        autosave_target = tmp_path / "autosave_test.json"
        autosave_sidecar = tmp_path / "autosave_test.autosave.json"
        win._session_path = autosave_target
        win._dirty = True
        saved = win._on_autosave()
        assert saved == autosave_sidecar
        assert autosave_sidecar.exists()
        assert not autosave_target.exists()
        assert win._dirty is False

        # Test light/dark theme toggle through isolated settings only
        initial_theme = win._theme
        win._on_toggle_theme()
        assert win._theme != initial_theme
        win._on_toggle_theme()
        assert win._theme == initial_theme
        temp_settings.sync()
        assert (tmp_path / "gui_settings.ini").exists()
    finally:
        win._dirty = False
        win.close()
        app.processEvents()

    assert real_settings.value("theme") == real_theme_before
