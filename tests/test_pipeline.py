"""Unit & smoke tests for the Trypanosoma cruzi counting pipeline."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QRectF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGraphicsPixmapItem, QPushButton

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
    autosave_target = tmp_path / "autosave_test.json"
    autosave_sidecar = autosave_target.with_name("autosave_test.autosave.json")

    def click_visible(name: str) -> None:
        button = next(
            (b for b in win.findChildren(QPushButton, name) if b.isVisible()), None
        )
        assert button is not None, f"visible radial control {name!r} not found"
        QTest.mouseClick(button, Qt.LeftButton)
        app.processEvents()

    def scene_click(x: float, y: float, *, button=Qt.LeftButton, modifier=Qt.NoModifier) -> None:
        canvas = win.editor.canvas
        pos = canvas.mapFromScene(QPointF(float(x), float(y)))
        QTest.mouseClick(canvas.viewport(), button, modifier, pos)
        app.processEvents()

    try:
        win.resize(1400, 900)
        win.show()
        app.processEvents()
        win._load_session_object(sess, session_path=autosave_target, dirty=True)
        app.processEvents()

        editor = win.editor
        canvas = editor.canvas
        assert win.list_images.count() == 1
        assert editor.current_result() is res
        assert res.sample_id in editor.lbl_field.text()
        assert res.condition in editor.lbl_field.text()
        assert res.field_label in editor.lbl_field.text()
        assert int(win.lbl_cel_tot.text()) == res.stats.n_cells_total
        assert win.lbl_queue.text() == "Images (0 / 1 reviewed)"

        auto_btn = win.findChild(QPushButton, "review_auto")
        assert auto_btn is not None
        if auto_btn.isChecked():
            QTest.mouseClick(auto_btn, Qt.LeftButton)
            app.processEvents()

        # Displayed channels are real pixmaps and switching channels updates them.
        px_items = [
            item
            for item in canvas.scene().items()
            if isinstance(item, QGraphicsPixmapItem) and item.isVisible()
        ]
        assert px_items and not px_items[0].pixmap().isNull()
        combined_key = px_items[0].pixmap().cacheKey()
        assert editor.cmb_channel.currentText() == "CH4" and canvas.scope == "CH4"

        editor.cmb_channel.setCurrentText("CH1")
        app.processEvents()
        assert canvas.scope == "CH1"
        assert px_items[0].pixmap().cacheKey() != combined_key

        editor.cmb_channel.setCurrentText("CH2")
        app.processEvents()
        assert canvas.scope == "CH2"
        ch2_key = px_items[0].pixmap().cacheKey()

        editor.cmb_channel.setCurrentText("CH4")
        app.processEvents()
        assert canvas.scope == "CH4"
        assert px_items[0].pixmap().cacheKey() != ch2_key

        # Fit keeps the image inside the viewport; 1:1 resets to unit scale.
        editor.fit_view()
        app.processEvents()
        viewport_rect = QRectF(canvas.viewport().rect())
        mapped = QRectF(
            canvas.mapFromScene(px_items[0].sceneBoundingRect()).boundingRect()
        )
        # Qt QRect/QGraphicsView rounding can overshoot by a pixel; tolerate a
        # small outward margin on the viewport, never an expanded mapped rect.
        assert viewport_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(mapped)
        editor.one_to_one()
        app.processEvents()
        assert canvas.transform().m11() == pytest.approx(1.0)

        # Real click selection updates the shared editor selection state and label.
        nucleus = res.nuclei[0]
        scene_click(nucleus.x, nucleus.y, modifier=Qt.ShiftModifier)
        if next(
            (b for b in win.findChildren(QPushButton, "review_radial_choose_nucleus") if b.isVisible()),
            None,
        ):
            click_visible("review_radial_choose_nucleus")
        assert canvas.selection == ("nucleus", nucleus.id)
        assert f"Nucleus #{nucleus.id}" in editor.lbl_selection.text()

        # Mark reviewed, then perform a real radial edit and verify the review-aware
        # queue/count panels and undo restore both the stats and reviewed state.
        win.chk_reviewed.setChecked(True)
        app.processEvents()
        assert res.reviewed is True
        assert win.lbl_queue.text() == "Images (1 / 1 reviewed)"
        assert win.list_images.item(0).text().startswith("✓")

        parasites = [p for p in res.parasites if not p.count_state]
        assert parasites, "expected at least one counted parasite in the sample field"
        parasite = next(
            (p for p in parasites if p.kind != "extracellular"), parasites[0]
        )
        old_state = parasite.count_state
        old_stats = res.stats.to_dict()

        scene_click(parasite.x, parasite.y, button=Qt.RightButton)
        if next(
            (b for b in win.findChildren(QPushButton, "review_radial_choose_parasite") if b.isVisible()),
            None,
        ):
            click_visible("review_radial_choose_parasite")
        assert canvas.selection == ("parasite", parasite.id)
        click_visible("review_radial_discard")
        assert res.reviewed is False
        assert res.review_state is not None and res.review_state.pending_edits >= 1
        assert next(p for p in res.parasites if p.id == parasite.id).count_state != old_state
        assert res.stats.to_dict() != old_stats
        assert win.lbl_queue.text() == "Images (0 / 1 reviewed)"
        assert win.list_images.item(0).text().startswith("○")
        assert int(win.lbl_par_tot.text()) == res.stats.n_total_parasites
        assert int(win.lbl_extra.text()) == res.stats.n_extracellular

        QTest.mouseClick(editor.btn_undo, Qt.LeftButton)
        app.processEvents()
        assert next(p for p in res.parasites if p.id == parasite.id).count_state == old_state
        assert res.stats.to_dict() == old_stats
        assert res.reviewed is True
        assert win.lbl_queue.text() == "Images (1 / 1 reviewed)"
        assert win.list_images.item(0).text().startswith("✓")

        # Named-session autosave writes the sidecar (not the named file) and the
        # saved labels/reviewed state roundtrip through SessionData.
        assert win._autosave_timer.interval() == 10 * 60 * 1000
        saved = win._on_autosave()
        assert saved == autosave_sidecar
        assert autosave_sidecar.exists()
        assert not autosave_target.exists()
        loaded = SessionData.load(autosave_sidecar)
        loaded_res = loaded.results[0]
        assert loaded_res.sample_id == res.sample_id
        assert loaded_res.condition == res.condition
        assert loaded_res.field_label == res.field_label
        assert loaded_res.reviewed is True
        assert loaded_res.stats.n_cells_total == res.stats.n_cells_total
        assert int(win.lbl_cel_tot.text()) == loaded_res.stats.n_cells_total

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
