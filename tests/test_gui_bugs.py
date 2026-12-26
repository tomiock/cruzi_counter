"""Behavioral regression tests for the Phase 2 GUI/worker/autosave audit bugs."""

from __future__ import annotations

import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import QSettings, Qt, QThread
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from cruzi_counter.associate import associate_parasites_to_cells
from cruzi_counter.config import DetectionConfig
from cruzi_counter.gui import (
    BatchWorker,
    CruziMainWindow,
    ExcelExportWorker,
)
from cruzi_counter.io_utils import ImageSet, discover_image_sets
from cruzi_counter.nuclei import NucleusDetection, rasterize_nuclei_labels
from cruzi_counter.parasites import ParasiteDetection
from cruzi_counter.pipeline import (
    ImageAnalysisResult,
    SessionData,
    analyze_image_set,
)
from cruzi_counter import gui as gui_module
from cruzi_counter import palette
import cruzi_counter.pipeline as pipeline_module


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


def _make_window(tmp_path: Path, qapp) -> CruziMainWindow:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = CruziMainWindow(settings=settings, autosave_dir=tmp_path / "autosave")
    qapp.processEvents()
    return win


@pytest.fixture
def window(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    yield win
    win._dirty = False
    win.close()
    qapp.processEvents()


def _nuc(nid: int, x: float, y: float, radius: float = 20.0) -> NucleusDetection:
    return NucleusDetection(
        id=nid,
        x=x,
        y=y,
        area=int(round(np.pi * radius * radius)),
        equiv_radius=radius,
        solidity=0.95,
        mean_intensity=180.0,
        manual=False,
    )


def _ama(
    pid: int,
    x: float,
    y: float,
    assigned: int | None = None,
    manual: bool = False,
) -> ParasiteDetection:
    return ParasiteDetection(
        id=pid,
        x=x,
        y=y,
        kind="amastigote",
        core_area=30,
        peak_intensity=180.0,
        tail_length=6.0,
        aspect_ratio=1.1,
        solidity=0.95,
        assigned_cell_id=assigned,
        distance_to_nucleus=None,
        uncertain=False,
        manual=manual,
    )


def _make_result(
    tmp_path: Path,
    name: str = "sample",
    nuclei: list[NucleusDetection] | None = None,
    parasites: list[ParasiteDetection] | None = None,
    border_nuclei: list[NucleusDetection] | None = None,
    reviewed: bool = False,
    image_shape: tuple[int, int] | None = None,
) -> ImageAnalysisResult:
    candidate = tmp_path / f"{name}_CH1.tif"
    if not candidate.exists():
        Image.fromarray(np.zeros((80, 80, 3), dtype=np.uint8)).save(candidate)
    res = ImageAnalysisResult(
        sample_id=name,
        condition="cond",
        field_label="4hpi_1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=candidate,
        ch2_path=candidate,
        ch4_path=None,
        nuclei=list(nuclei or []),
        parasites=list(parasites or []),
        border_nuclei=list(border_nuclei or []),
        reviewed=reviewed,
        image_height=image_shape[0] if image_shape is not None else 0,
        image_width=image_shape[1] if image_shape is not None else 0,
    )
    res.recompute_stats_only()
    return res


def _make_pair_folder(
    tmp_path: Path,
    name: str = "4hpi",
    ch1: np.ndarray | None = None,
    ch2: np.ndarray | None = None,
    corrupt_ch2: bool = False,
) -> tuple[Path, ImageSet]:
    folder = tmp_path / f"images_{name}"
    folder.mkdir(parents=True, exist_ok=True)
    if ch1 is None:
        ch1 = np.zeros((80, 80, 3), dtype=np.uint8)
    if ch2 is None:
        ch2 = np.zeros((80, 80, 3), dtype=np.uint8)
    Image.fromarray(ch1).save(folder / f"{name}_1_CH1.tif")
    ch2_path = folder / f"{name}_1_CH2.tif"
    if corrupt_ch2:
        ch2_path.write_bytes(b"not a valid tiff")
    else:
        Image.fromarray(ch2).save(ch2_path)
    return folder, discover_image_sets(folder)[0]


# ---------------------------------------------------------------------------
# Ticket 21: test isolation from real QSettings / AppData
# ---------------------------------------------------------------------------


def test_constructor_isolates_settings_and_autosave_dir(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        assert Path(win._settings.fileName()) == tmp_path / "settings.ini"
        win._on_toggle_theme()
        contents = (tmp_path / "settings.ini").read_bytes().decode("utf-8", errors="ignore")
        assert "theme" in contents

        target = win._get_autosave_path()
        assert target == tmp_path / "autosave" / "cruzi_autosave.json"
        assert target != Path.cwd() / "cruzi_autosave.json"
    finally:
        win._dirty = False
        win.close()


# ---------------------------------------------------------------------------
# Ticket 06: autosave must never overwrite named sessions; save errors visible
# ---------------------------------------------------------------------------


def test_autosave_named_session_writes_sidecar_not_named_file(window, tmp_path: Path):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path / "data"), config=DetectionConfig(), results=[res])
    named = tmp_path / "named_session.json"
    named.write_text("SENTINEL-ORIGINAL", encoding="utf-8")
    window._load_session_object(sess, session_path=named, dirty=True)

    target = window._get_autosave_path()
    assert target == named.with_name("named_session.autosave.json")
    assert target != named

    saved = window._on_autosave()
    assert saved == target
    assert named.read_text(encoding="utf-8") == "SENTINEL-ORIGINAL"
    payload = json.loads(target.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert len(payload["results"]) == 1


def test_autosave_default_path_uses_injected_dir_not_root_or_cwd(window, tmp_path: Path):
    res = _make_result(tmp_path)
    root = tmp_path / "data_root"
    root.mkdir()
    sess = SessionData(root_dir=str(root), config=DetectionConfig(), results=[res])
    window._load_session_object(sess)
    target = window._get_autosave_path()
    assert target.parent == tmp_path / "autosave"
    assert target != Path.cwd() / "cruzi_autosave.json"
    assert root not in target.parents
    saved = window._on_autosave()
    assert saved == target and target.exists()
    assert not (root / "cruzi_autosave.json").exists()


def test_autosave_failure_keeps_dirty_and_reports_status(window, tmp_path: Path):
    res = _make_result(tmp_path)
    blocker = tmp_path / "autosave"
    blocker.write_text("file blocks directory creation", encoding="utf-8")
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=True)
    window._dirty = True

    assert window._on_autosave() is None
    assert window._dirty is True
    assert "fail" in window.status_bar.currentMessage().lower()


def test_save_session_failure_shows_dialog_and_preserves_path_and_dirty(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    original_path = tmp_path / "original.json"
    window._load_session_object(sess, session_path=original_path, dirty=True)

    # Saving over an existing directory raises an OSError.
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(tmp_path), "JSON Files (*.json)"),
    )
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_args, **_kwargs: errors.append(_args[2])
    )

    window._on_save_session()
    assert errors, "manual save failure must show QMessageBox.critical"
    assert window._dirty is True
    assert window._session_path == original_path


def test_save_config_failure_shows_dialog(window, tmp_path: Path, monkeypatch):
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(tmp_path), "JSON Files (*.json)"),
    )
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_args, **_kwargs: errors.append(_args[2])
    )
    window._on_save_config()
    assert errors


# ---------------------------------------------------------------------------
# Ticket 02: undo must mark dirty and restore border_nuclei + reviewed
# ---------------------------------------------------------------------------


def test_undo_marks_dirty_and_restores_border_and_reviewed(window, tmp_path: Path):
    border = _nuc(-1, 5, 40)
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(1, 45, 40, assigned=1, manual=True)],
        border_nuclei=[border],
        reviewed=True,
    )
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0
    window._push_undo()
    res.nuclei = []
    res.border_nuclei = []
    res.reviewed = False
    window._dirty = False

    window._on_undo()

    assert window._dirty is True
    assert res.reviewed is True
    assert [b.id for b in res.border_nuclei] == [-1]
    assert [n.id for n in res.nuclei] == [1]


# ---------------------------------------------------------------------------
# Ticket 03: unsaved-session guard and full state reset on session switch
# ---------------------------------------------------------------------------


def test_confirm_discard_or_save_dirty_respects_cancel_and_discard(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=True)

    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: QMessageBox.Cancel)
    assert window._confirm_discard_or_save_dirty() is False
    assert window.session is sess

    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: QMessageBox.Discard)
    assert window._confirm_discard_or_save_dirty() is True


def test_confirm_discard_or_save_dirty_save_failure_blocks_switch(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=True)
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: QMessageBox.Save)
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a, **_k: (str(tmp_path), "JSON Files (*.json)"),
    )
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_a, **_k: errors.append(_a[2])
    )
    assert window._confirm_discard_or_save_dirty() is False
    assert errors and window._dirty is True


def test_load_session_dirty_cancel_aborts_and_keeps_current(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path, name="first")
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=True)
    other_path = tmp_path / "other.json"
    SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[]).save(other_path)

    monkeypatch.setattr(
        QFileDialog, "getOpenFileName", lambda *_a, **_k: (str(other_path), "JSON Files (*.json)")
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: QMessageBox.Cancel)
    window._on_load_session()
    assert window.session is sess
    assert window._dirty is True


def test_open_folder_dirty_cancel_does_not_start_batch(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path, name="first")
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    target = tmp_path / "folder_to_open"
    target.mkdir()
    window._load_session_object(sess, dirty=True)
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *_a, **_k: str(target)
    )
    monkeypatch.setattr(QMessageBox, "warning", lambda *_a, **_k: QMessageBox.Cancel)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_k: None)
    window._on_open_folder()
    assert window.session is sess
    assert window._worker is None


def test_load_empty_session_resets_current_index_caches_undo_and_stats(
    window, tmp_path: Path
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(1, 45, 40, assigned=1, manual=True)],
    )
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=True)
    window.list_images.setCurrentRow(0)
    window._undo_stack.append(([], []))
    window._ch1_cache = np.full((5, 5, 3), 7, dtype=np.uint8)

    empty = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[])
    window._load_session_object(empty, dirty=False)

    assert window.current_index == -1
    assert window._undo_stack == []
    assert window._ch1_cache is None
    assert window._ch2_cache is None
    assert window._ch4_cache is None
    assert window.list_images.count() == 0
    assert window.lbl_amas.text() == "0"
    assert window.lbl_cel_tot.text() == "0"
    assert window.lbl_pct.text() == "0.0%"
    assert window.lbl_load.text() == "0.00"


def test_load_second_session_clears_undo_and_stale_caches(window, tmp_path: Path):
    first = _make_result(tmp_path, name="first")
    sess1 = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[first])
    window._load_session_object(sess1, dirty=False)
    window.list_images.setCurrentRow(0)
    sentinel_cache = np.full((5, 5, 3), 9, dtype=np.uint8)
    window._ch1_cache = sentinel_cache
    window._undo_stack.append(([], []))

    second = _make_result(tmp_path, name="second")
    sess2 = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[second])
    window._load_session_object(sess2, dirty=False)

    assert window.current_index == 0
    assert window._undo_stack == []
    assert window.list_images.count() == 1
    assert window._ch1_cache is not sentinel_cache
    assert window._ch1_cache is not None
    assert window._ch1_cache.shape == (80, 80, 3)


# ---------------------------------------------------------------------------
# Ticket 07: relink preserves manual links and avoids no-op undo spam
# ---------------------------------------------------------------------------


def test_relink_preserves_manual_links_and_avoids_noop_undo(window, tmp_path: Path):
    n1 = _nuc(1, 100, 100)
    n2 = _nuc(2, 200, 100)
    manual = _ama(1, 105, 100, assigned=2, manual=True)
    auto = _ama(2, 215, 100, assigned=1, manual=False)
    res = _make_result(tmp_path, nuclei=[n1, n2], parasites=[manual, auto])
    cfg = DetectionConfig()
    assert manual.assigned_cell_id == 2 and manual.manual is True
    assert auto.assigned_cell_id == 1 and auto.manual is False
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0
    window._undo_stack.clear()

    window._on_relink_current()
    assert manual.assigned_cell_id == 2
    assert manual.manual is True
    assert auto.assigned_cell_id == 2
    assert auto.manual is False
    assert len(window._undo_stack) == 1

    window._on_relink_current()
    assert len(window._undo_stack) == 1


# ---------------------------------------------------------------------------
# Ticket 09: resize recomputes association and coalesces undo
# ---------------------------------------------------------------------------


def test_resize_nucleus_recomputes_association_and_coalesces_undo(
    window, tmp_path: Path
):
    cfg = DetectionConfig(max_cytoplasm_distance_px=20.0)
    n = _nuc(1, 100, 100, radius=40.0)
    p = _ama(1, 100, 155, assigned=1, manual=False)
    res = _make_result(tmp_path, nuclei=[n], parasites=[p])
    res.recompute_association(cfg)
    assert p.kind == "amastigote" and p.assigned_cell_id == 1
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0
    window._undo_stack.clear()
    window._dirty = False

    assert window.resize_nucleus(1, -5.0) is True
    # Shrinking the nucleus scales the cytoplasmic reach (35 px radius -> 17.5 px);
    # the parasite sits 20 px beyond the border, so it is now outside.
    assert p.kind == "extracellular" and p.assigned_cell_id is None
    assert window.resize_nucleus(1, -5.0) is True
    assert p.kind == "extracellular" and p.assigned_cell_id is None
    assert res.stats.n_amas == 0 and res.stats.n_extracellular == 1
    assert window.lbl_amas.text() == "0"
    assert window.lbl_extra.text() == "1"
    assert len(window._undo_stack) == 1

    window._on_undo()
    assert res.nuclei[0].equiv_radius == 40.0
    assert res.parasites[0].kind == "amastigote" and res.parasites[0].assigned_cell_id == 1
    assert window._dirty is True
    assert window._undo_stack == []


# ---------------------------------------------------------------------------
# Ticket 10: partial image load must not corrupt current UI state
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("corrupt_channel", ["CH2", "CH4"])
def test_select_image_partial_load_failure_preserves_previous_state(
    window, tmp_path: Path, monkeypatch, corrupt_channel
):
    folder = tmp_path / "files"
    folder.mkdir()
    for name in ("4hpi_1", "4hpi_2"):
        for ch in ("CH1", "CH2", "CH4"):
            value = 10 if name == "4hpi_1" else 30
            Image.fromarray(np.full((60, 60, 3), value, dtype=np.uint8)).save(
                folder / f"{name}_{ch}.tif"
            )
    (folder / f"4hpi_2_{corrupt_channel}.tif").write_bytes(b"corrupt image bytes")
    results = []
    for name in ("4hpi_1", "4hpi_2"):
        results.append(
            ImageAnalysisResult(
                sample_id=name,
                condition="cond",
                field_label=name,
                field_number=int(name[-1]),
                timepoint="4hpi",
                ch1_path=folder / f"{name}_CH1.tif",
                ch2_path=folder / f"{name}_CH2.tif",
                ch4_path=folder / f"{name}_CH4.tif",
            )
        )
    sess = SessionData(root_dir=str(folder), config=DetectionConfig(), results=results)
    window._load_session_object(sess, dirty=False)
    window.list_images.setCurrentRow(0)
    original_ch1 = window._ch1_cache
    original_ch2 = window._ch2_cache
    original_ch4 = window._ch4_cache
    original_undo = [(copy_nuclei := [], copy_parasites := [])]
    window._undo_stack.clear()
    window._undo_stack.append((copy_nuclei, copy_parasites))
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *_a, **_k: warnings.append(_a[2])
    )

    window.list_images.setCurrentRow(1)

    assert warnings, "load failure must show QMessageBox.warning"
    assert window.current_index == 0
    assert window.list_images.currentRow() == 0
    assert window._ch1_cache is original_ch1
    assert window._ch2_cache is original_ch2
    assert window._ch4_cache is original_ch4
    assert window._undo_stack == original_undo


# ---------------------------------------------------------------------------
# Ticket 12: redetect error handling, reviewed reset, border update, undo order
# ---------------------------------------------------------------------------


def test_redetect_error_shows_dialog_and_changes_nothing(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(1, 45, 40, assigned=1, manual=True)],
        reviewed=True,
    )
    res.ch1_path = tmp_path / "missing_CH1.tif"
    res.ch2_path = tmp_path / "missing_CH2.tif"
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window.session = sess
    window.config = sess.config
    window.current_index = 0
    window._populate_image_list()
    window._undo_stack.clear()
    window._dirty = False
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_a, **_k: errors.append(_a[2])
    )

    window._on_redetect_current()

    assert errors
    assert window._undo_stack == []
    assert window._dirty is False
    assert res.reviewed is True
    assert [n.id for n in res.nuclei] == [1]


def test_redetect_success_updates_border_resets_reviewed_and_marks_dirty(
    window, tmp_path: Path
):
    yy, xx = np.ogrid[:360, :360]
    ch1 = np.zeros((360, 360, 3), dtype=np.uint8)
    ch1[(xx - 180) ** 2 + (yy - 180) ** 2 <= 28**2, 2] = 180
    ch2 = np.zeros((360, 360, 3), dtype=np.uint8)
    folder, img_set = _make_pair_folder(tmp_path, name="4hpi", ch1=ch1, ch2=ch2)
    old_nuc = _nuc(99, 20, 20, radius=10)
    res = ImageAnalysisResult(
        sample_id=img_set.sample_id,
        condition=img_set.condition,
        field_label=img_set.field_label,
        field_number=img_set.field_number,
        timepoint=img_set.timepoint,
        ch1_path=img_set.ch1_path,
        ch2_path=img_set.ch2_path,
        ch4_path=img_set.ch4_path,
        nuclei=[old_nuc],
        parasites=[],
        border_nuclei=[],
        reviewed=True,
    )
    res.recompute_stats_only()
    sess = SessionData(
        root_dir=str(folder), config=DetectionConfig(), results=[res]
    )
    window.session = sess
    window.config = sess.config
    window.current_index = 0
    window._populate_image_list()
    window._undo_stack.clear()
    window._dirty = False
    window.sp_nuc_min_area.setValue(500)

    window._on_redetect_current()

    fresh = analyze_image_set(img_set, window._active_config())
    assert window._dirty is True
    assert len(window._undo_stack) == 1
    assert res.reviewed is False
    assert [n.id for n in res.nuclei] == [n.id for n in fresh.nuclei]
    assert len(res.border_nuclei) == len(fresh.border_nuclei)
    assert res.stats.n_cells_total == fresh.stats.n_cells_total
    assert sess.config.nuclei_min_area == 500
    assert window.list_images.item(0).text().startswith("○")


# ---------------------------------------------------------------------------
# Ticket 13: widget config is pure until explicitly applied
# ---------------------------------------------------------------------------


def test_widget_config_is_pure_until_explicitly_applied(window, tmp_path: Path):
    cfg = DetectionConfig(nuclei_min_area=100, max_cytoplasm_distance_px=95.0)
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 100, 100)],
        parasites=[_ama(1, 100, 100, assigned=1, manual=False)],
    )
    res.recompute_association(cfg)
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=True)
    window.current_index = 0

    window.sp_nuc_min_area.setValue(275)
    window.sp_cyto_dist.setValue(12.0)
    assert window._widgets_to_config().nuclei_min_area == 275
    assert window.config.nuclei_min_area == 100
    assert window.session.config.nuclei_min_area == 100

    window._on_relink_current()
    window._on_canvas_left_click(10.0, 10.0)
    window._on_autosave()
    assert cfg.nuclei_min_area == 100
    assert cfg.max_cytoplasm_distance_px == 95.0
    assert window.config.nuclei_min_area == 100

    window._apply_widget_config()
    assert window.session.config.nuclei_min_area == 275
    assert window.session.config.max_cytoplasm_distance_px == 12.0
    assert window.config.nuclei_min_area == 275


# ---------------------------------------------------------------------------
# Ticket 14 GUI: canvas uses palette constants/helpers and manual uncertain rings
# ---------------------------------------------------------------------------


def test_canvas_draw_detections_uses_palette_and_dashed_uncertain_ring(
    window, tmp_path: Path, monkeypatch
):
    n = _nuc(7, 50, 50)
    ama = _ama(1, 60, 50, assigned=7, manual=False)
    uncertain = _ama(2, 70, 50, assigned=7, manual=False)
    uncertain.uncertain = True
    manual_uncertain = _ama(3, 75, 50, assigned=7, manual=True)
    manual_uncertain.uncertain = True
    res = _make_result(tmp_path, nuclei=[n], parasites=[ama, uncertain, manual_uncertain])
    res.recompute_association(DetectionConfig())
    monkeypatch.setattr(palette, "UNCERTAIN_RING_COLOR", (1, 2, 3))
    monkeypatch.setattr(palette, "LABEL_INFECTED_COLOR", (4, 5, 6))
    monkeypatch.setattr(palette, "NUCLEUS_INFECTED_2PLUS_COLOR", (7, 8, 9))

    canvas = window.canvas
    canvas.draw_detections(res, show_overlays=True, show_links=True, show_numbers=True)
    items = canvas._overlay_items

    texts = [it for it in items if hasattr(it, "text") and callable(it.text)]
    assert any(t.text() == palette.format_nucleus_label(7, 3) for t in texts)
    assert any(tuple(t.brush().color().getRgb()[:3]) == (4, 5, 6) for t in texts)

    ellipses = [it for it in items if hasattr(it, "rect") and hasattr(it, "pen")]
    assert any(
        tuple(it.pen().color().getRgb()[:3]) == (7, 8, 9) for it in ellipses
    )
    rings = [
        it
        for it in ellipses
        if it.pen().style() == Qt.DashLine
        and tuple(it.pen().color().getRgb()[:3]) == (1, 2, 3)
    ]
    assert len(rings) == 1
    assert rings[0].rect().width() == pytest.approx(22.0)


# ---------------------------------------------------------------------------
# Ticket 04: batch cancellation, error isolation, and partial status
# ---------------------------------------------------------------------------


def _drain_events(qapp, count: int = 8) -> None:
    for _ in range(count):
        qapp.processEvents()


def test_batch_error_isolation_continues_and_marks_partial(
    window, tmp_path: Path, qapp
):
    folder = tmp_path / "batch_errors"
    folder.mkdir()
    for i in (1, 2, 3):
        ch1 = np.zeros((120, 120, 3), dtype=np.uint8)
        Image.fromarray(ch1).save(folder / f"4hpi_{i}_CH1.tif")
        if i == 2:
            (folder / f"4hpi_{i}_CH2.tif").write_bytes(b"broken tiff")
        else:
            Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8)).save(
                folder / f"4hpi_{i}_CH2.tif"
            )

    window._start_batch_folder(folder)
    worker = window._worker
    assert worker is not None
    assert worker.wait(5000)
    _drain_events(qapp)
    assert window.session is not None
    assert window.session.cancelled is False
    assert len(window.session.results) == 2
    assert len(window.session.errors) == 1
    assert "4hpi_2" in window.session.errors[0][0]
    msg = window.status_bar.currentMessage().lower()
    assert ("error" in msg or "failed" in msg) and "partial" in msg
    assert window._worker is None


def test_batch_cancel_marks_session_partial_and_preserves_results(
    window, tmp_path: Path, qapp
):
    folder = tmp_path / "batch_cancel"
    folder.mkdir()
    for i in (1, 2, 3):
        for ch in ("CH1", "CH2"):
            Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8)).save(
                folder / f"4hpi_{i}_{ch}.tif"
            )

    worker = BatchWorker(folder, DetectionConfig())
    captured: list[SessionData] = []

    def _cancel_on_first_progress(i: int, _n: int, _sid: str) -> None:
        if i == 1:
            worker.cancel()

    worker.progress.connect(_cancel_on_first_progress, Qt.DirectConnection)
    worker.finished_session.connect(captured.append)
    worker.start()
    assert worker.wait(5000)
    qapp.processEvents()
    assert len(captured) == 1
    sess = captured[0]
    assert sess.cancelled is True
    assert len(sess.results) == 1

    window._handle_batch_finished(sess, folder)
    assert window.session is sess
    msg = window.status_bar.currentMessage().lower()
    assert "cancel" in msg and "partial" in msg


# ---------------------------------------------------------------------------
# Ticket 05: QThread lifecycle, single active worker, export snapshot
# ---------------------------------------------------------------------------


class _BlockingThread(QThread):
    def __init__(self, release):
        super().__init__()
        self.release = release
        self.started_work = False

    def run(self) -> None:
        self.started_work = True
        self.release.wait(5.0)


def test_active_worker_guard_blocks_second_batch_or_export(
    window, tmp_path: Path, qapp, monkeypatch
):
    release = threading.Event()
    blocker = _BlockingThread(release)
    blocker.start()
    try:
        for _ in range(50):
            if blocker.started_work:
                break
            qapp.processEvents()
        window._worker = blocker
        res = _make_result(tmp_path)
        window.session = SessionData(
            root_dir=str(tmp_path), config=DetectionConfig(), results=[res]
        )

        infos: list[str] = []
        monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: infos.append(_a[1]))
        window._start_batch_folder(tmp_path)
        assert window._worker is blocker
        assert infos, "second batch launch must notify the user instead of starting"

        infos.clear()
        window._on_export_excel()
        assert window._worker is blocker
        assert infos, "second export launch must notify the user instead of starting"
    finally:
        release.set()
        blocker.wait(5000)
        qapp.processEvents()
        window._worker = None


def test_export_uses_deep_snapshot_and_cleans_up_worker(
    window, tmp_path: Path, qapp, monkeypatch
):
    started = threading.Event()
    release = threading.Event()
    captured: list[list[ImageAnalysisResult]] = []

    def fake_export(results, output_path, embed_images=True):
        assert embed_images is False
        captured.append(results)
        started.set()
        release.wait(3.0)
        return output_path

    monkeypatch.setattr(gui_module, "export_to_excel", fake_export)
    monkeypatch.setattr(
        QFileDialog, "getSaveFileName", lambda *_a, **_k: (str(tmp_path / "out.xlsx"), "")
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_k: QMessageBox.No)
    infos: list[str] = []
    errors: list[str] = []
    monkeypatch.setattr(QMessageBox, "information", lambda *_a, **_k: infos.append(_a[1]))
    monkeypatch.setattr(QMessageBox, "critical", lambda *_a, **_k: errors.append(_a[1]))

    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 50, 50)],
        parasites=[_ama(1, 55, 50, assigned=1, manual=False)],
    )
    res.recompute_association(DetectionConfig())
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window.session = sess
    window.config = sess.config
    window.current_index = 0

    window._on_export_excel()
    assert started.wait(3.0)
    worker = window._worker
    assert isinstance(worker, ExcelExportWorker)
    res.parasites.append(_ama(2, 60, 50, assigned=1, manual=False))
    res.parasites[0].kind = "extracellular"
    release.set()
    assert worker.wait(5000)
    _drain_events(qapp)
    assert len(captured) == 1
    snap = captured[0]
    assert snap is not sess.results and snap[0] is not res
    assert len(snap[0].parasites) == 1
    assert snap[0].parasites[0].kind == "amastigote"
    assert not errors
    assert infos
    assert window._worker is None


def test_close_during_active_batch_cancels_and_waits(
    window, tmp_path: Path, qapp, monkeypatch
):
    folder = tmp_path / "batch_close"
    folder.mkdir()
    for i in (1, 2, 3, 4):
        for ch in ("CH1", "CH2"):
            Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8)).save(
                folder / f"4hpi_{i}_{ch}.tif"
            )

    real_analyze = pipeline_module.analyze_image_set

    def slow_analyze(img_set, cfg):
        time.sleep(0.05)
        return real_analyze(img_set, cfg)

    monkeypatch.setattr(pipeline_module, "analyze_image_set", slow_analyze)
    window._start_batch_folder(folder)
    worker = window._worker
    assert worker is not None
    window.close()
    assert worker.isFinished()
    _drain_events(qapp)
    assert window._worker is None


# ---------------------------------------------------------------------------
# Ticket 08 GUI: orphan/manual amastigotes and border protection
# ---------------------------------------------------------------------------


def test_gui_added_amastigote_without_cells_becomes_extracellular(
    window, tmp_path: Path
):
    res = _make_result(tmp_path, nuclei=[], parasites=[])
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=False)
    window.tool_buttons["add_ama"].setChecked(True)

    window._on_canvas_left_click(40.0, 40.0)

    assert len(res.parasites) == 1
    p = res.parasites[0]
    assert p.kind == "extracellular"
    assert p.assigned_cell_id is None
    assert res.stats.n_amas == 0
    assert res.stats.n_extracellular == 1


def test_gui_delete_nucleus_demotes_manual_orphan_amastigote(
    window, tmp_path: Path
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 50, 50)],
        parasites=[_ama(1, 300, 100, assigned=1, manual=True)],
    )
    res.recompute_association(DetectionConfig())
    assert res.parasites[0].kind == "amastigote"
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=False)

    window._on_canvas_right_click(50.0, 50.0)

    assert res.nuclei == []
    assert res.parasites[0].kind == "extracellular"
    assert res.parasites[0].assigned_cell_id is None
    assert res.stats.n_amas == 0
    assert res.stats.n_extracellular == 1

    window._on_undo()
    assert [n.id for n in res.nuclei] == [1]
    assert res.parasites[0].kind == "amastigote"
    assert res.parasites[0].assigned_cell_id == 1


def test_gui_border_nuclei_survive_session_roundtrip_and_undo(
    window, tmp_path: Path
):
    border = _nuc(-1, 5, 100, radius=20)
    border.touches_border = True
    interior = _nuc(1, 100, 100, radius=20)
    p = _ama(1, 25, 100, assigned=None, manual=False)
    res = _make_result(tmp_path, nuclei=[interior], parasites=[p], border_nuclei=[border])
    res.recompute_association(DetectionConfig())
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == -1
    assert p.count_state == "excluded_border"

    sess_path = tmp_path / "border_session.json"
    SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res]).save(
        sess_path
    )
    loaded = SessionData.load(sess_path)
    lres = loaded.results[0]
    assert len(lres.border_nuclei) == 1
    assert lres.border_nuclei[0].id == -1
    assert lres.border_nuclei[0].touches_border is True
    lres.recompute_association(DetectionConfig())
    assert lres.parasites[0].kind == "amastigote"
    assert lres.parasites[0].assigned_cell_id == -1
    assert lres.parasites[0].count_state == "excluded_border"

    window._load_session_object(loaded, dirty=False)
    window._push_undo()
    lres.border_nuclei = []
    window._on_undo()
    assert [b.id for b in lres.border_nuclei] == [-1]
    window._on_relink_current()
    assert lres.parasites[0].kind == "amastigote"
    assert lres.parasites[0].assigned_cell_id == -1
    assert lres.parasites[0].count_state == "excluded_border"


# ---------------------------------------------------------------------------
# Audit remediation: manual links, close timer, pure widget config
# ---------------------------------------------------------------------------


class _RefusingWorker:
    def isFinished(self) -> bool:
        return False

    def wait(self, _timeout: int = 0) -> bool:
        return False


class _CloseEvent:
    def __init__(self) -> None:
        self.ignored = False

    def ignore(self) -> None:
        self.ignored = True


def test_close_event_keeps_autosave_timer_when_close_is_ignored(window):
    assert window._autosave_timer.isActive()
    window._worker = _RefusingWorker()  # type: ignore[assignment]
    event = _CloseEvent()
    try:
        window.closeEvent(event)  # type: ignore[arg-type]
        assert event.ignored is True
        assert window._autosave_timer.isActive()
    finally:
        window._worker = None
        window._autosave_timer.stop()


def test_relink_auto_assignment_clears_manual_flag(window, tmp_path: Path):
    n = _nuc(1, 100, 100)
    p = _ama(1, 105, 100, assigned=None, manual=True)
    res = _make_result(tmp_path, nuclei=[n], parasites=[p])
    res.recompute_stats_only()
    sess = SessionData(root_dir=str(tmp_path), config=DetectionConfig(), results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0

    window._on_relink_current()

    assert p.kind == "amastigote"
    assert p.assigned_cell_id == 1
    assert p.manual is False


def test_save_config_preserves_active_session_config(
    window, tmp_path: Path, monkeypatch
):
    existing = DetectionConfig(nuclei_min_area=100, max_cytoplasm_distance_px=55.0)
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path), config=existing, results=[res])
    window._load_session_object(sess, dirty=False)
    out_path = tmp_path / "saved_config.json"
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a, **_k: (str(out_path), "JSON Files (*.json)"),
    )

    window.sp_nuc_min_area.setValue(275)
    window.sp_cyto_dist.setValue(12.0)
    window._on_save_config()

    saved = DetectionConfig.load(out_path)
    assert saved.nuclei_min_area == 275
    assert saved.max_cytoplasm_distance_px == 12.0
    assert window.config == existing
    assert window.session.config == existing
    assert window.session.config.nuclei_min_area == 100


def test_start_batch_folder_preserves_existing_session_config(
    window, tmp_path: Path, qapp
):
    existing = DetectionConfig(nuclei_min_area=100, max_cytoplasm_distance_px=55.0)
    res = _make_result(tmp_path)
    prior_session = SessionData(root_dir=str(tmp_path), config=existing, results=[res])
    window._load_session_object(prior_session, dirty=False)

    folder = tmp_path / "failing_batch"
    folder.mkdir()
    Image.fromarray(np.zeros((60, 60, 3), dtype=np.uint8)).save(
        folder / "4hpi_1_CH1.tif"
    )
    (folder / "4hpi_1_CH2.tif").write_bytes(b"not a valid tiff")

    window.sp_nuc_min_area.setValue(275)
    window._start_batch_folder(folder)
    worker = window._worker
    assert worker is not None
    assert worker.config.nuclei_min_area == 275
    assert worker.wait(5000)
    _drain_events(qapp)

    assert window._worker is None
    assert prior_session.config == existing
    assert prior_session.config.nuclei_min_area == 100


# ---------------------------------------------------------------------------
# Ticket 07 review: GUI geometry edits must keep label geometry conforming
# ---------------------------------------------------------------------------


def _circle_contour(
    cx: float, cy: float, radius: float, points: int = 24
) -> list[tuple[float, float]]:
    angles = np.linspace(0.0, 2.0 * np.pi, points, endpoint=False)
    return [
        (float(cx + radius * np.cos(a)), float(cy + radius * np.sin(a)))
        for a in angles
    ]


def _assert_labels_match_geometry(
    res: ImageAnalysisResult, cfg: DetectionConfig
) -> None:
    assert res.labels_conform_to_geometry()
    assert res.nuclei_labels is not None
    shape = (res.image_height, res.image_width)
    if shape[0] <= 0 or shape[1] <= 0:
        shape = (int(res.nuclei_labels.shape[0]), int(res.nuclei_labels.shape[1]))
    expected = rasterize_nuclei_labels(
        res.nuclei,
        res.border_nuclei,
        shape,
        cfg,
    )
    assert expected is not None
    assert np.array_equal(res.nuclei_labels, expected)


def test_gui_resize_nucleus_updates_labels_before_association_and_save(
    window, tmp_path: Path
):
    cfg = DetectionConfig()
    shape = (300, 300)
    nucleus = _nuc(1, 150, 150, radius=10.0)
    parasite = _ama(1, 240, 150)
    res = _make_result(
        tmp_path, nuclei=[nucleus], parasites=[parasite], image_shape=shape
    )
    res.recompute_association(cfg)
    assert parasite.kind == "extracellular"
    assert res.stats.n_amas == 0
    stale_labels = res.nuclei_labels.copy()
    assert res.nuclei_labels is not None

    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0
    window._undo_stack.clear()

    assert window.resize_nucleus(1, 20.0) is True
    assert nucleus.equiv_radius == pytest.approx(30.0)
    assert parasite.kind == "amastigote" and parasite.assigned_cell_id == 1
    assert res.stats.n_amas == 1 and res.stats.n_cells_infected == 1
    _assert_labels_match_geometry(res, cfg)

    # With the new radius but the old cached disk labels, this geometry would
    # still be out of range; proves the label refresh is what drives the fix.
    resized_nucleus = _nuc(1, 150, 150, radius=30.0)
    stale_parasite = _ama(99, 240, 150)
    stale_stats = associate_parasites_to_cells(
        [resized_nucleus],
        [stale_parasite],
        cfg,
        nuclei_labels=stale_labels,
        border_nuclei=res.border_nuclei,
        image_shape=shape,
    )
    assert stale_stats.n_amas == 0
    assert stale_parasite.kind == "extracellular"

    session_path = tmp_path / "resize_roundtrip.json"
    SessionData(root_dir=str(tmp_path), config=cfg, results=[res]).save(session_path)
    loaded = SessionData.load(session_path).results[0]
    _assert_labels_match_geometry(loaded, cfg)
    assert np.array_equal(loaded.nuclei_labels, res.nuclei_labels)
    loaded.recompute_association(cfg)
    assert loaded.stats.n_amas == 1 and loaded.stats.n_cells_infected == 1


def test_gui_move_nucleus_updates_labels_before_association_save_and_undo(
    window, tmp_path: Path
):
    cfg = DetectionConfig()
    shape = (260, 420)
    nucleus = _nuc(1, 100, 130, radius=20.0)
    parasite = _ama(1, 260, 130)
    res = _make_result(
        tmp_path, nuclei=[nucleus], parasites=[parasite], image_shape=shape
    )
    res.recompute_association(cfg)
    assert parasite.kind == "extracellular"
    assert res.stats.n_amas == 0
    stale_labels = res.nuclei_labels.copy()

    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0
    window._undo_stack.clear()

    assert window.move_item("nucleus", 1, 200, 130) is True
    assert nucleus.x == pytest.approx(200.0)
    assert parasite.kind == "amastigote" and parasite.assigned_cell_id == 1
    assert res.stats.n_amas == 1 and res.stats.n_cells_infected == 1
    _assert_labels_match_geometry(res, cfg)
    assert res.nuclei_labels[130, 200] == 1
    assert res.nuclei_labels[130, 100] == 0

    moved_nucleus = _nuc(1, 200, 130, radius=20.0)
    stale_parasite = _ama(99, 260, 130)
    stale_stats = associate_parasites_to_cells(
        [moved_nucleus],
        [stale_parasite],
        cfg,
        nuclei_labels=stale_labels,
        border_nuclei=res.border_nuclei,
        image_shape=shape,
    )
    assert stale_stats.n_amas == 0
    assert stale_parasite.kind == "extracellular"

    session_path = tmp_path / "move_roundtrip.json"
    SessionData(root_dir=str(tmp_path), config=cfg, results=[res]).save(session_path)
    loaded = SessionData.load(session_path).results[0]
    _assert_labels_match_geometry(loaded, cfg)
    assert np.array_equal(loaded.nuclei_labels, res.nuclei_labels)
    loaded.recompute_association(cfg)
    assert loaded.stats.n_amas == 1 and loaded.stats.n_cells_infected == 1

    window._on_undo()
    assert res.nuclei[0].x == pytest.approx(100.0)
    assert res.parasites[0].kind == "extracellular"
    _assert_labels_match_geometry(res, cfg)
    assert res.nuclei_labels[130, 200] == 0
    assert res.nuclei_labels[130, 100] == 1


def test_gui_add_and_delete_nucleus_refresh_labels_and_session_roundtrip(
    window, tmp_path: Path
):
    cfg = DetectionConfig()
    shape = (300, 300)
    existing = _nuc(1, 150, 150, radius=20.0)
    parasite = _ama(1, 50, 50)
    res = _make_result(
        tmp_path, nuclei=[existing], parasites=[parasite], image_shape=shape
    )
    res.recompute_association(cfg)
    assert parasite.kind == "extracellular"
    assert res.stats.n_amas == 0

    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window.current_index = 0
    window._undo_stack.clear()

    window.tool_buttons["add_nuc"].setChecked(True)
    window._on_canvas_left_press(60.0, 50.0)
    window._on_canvas_left_release(60.0, 50.0)
    assert [n.id for n in res.nuclei] == [1, 2]
    added = res.nuclei[-1]
    assert added.x == pytest.approx(60.0) and added.y == pytest.approx(50.0)
    assert parasite.kind == "amastigote" and parasite.assigned_cell_id == 2
    assert res.stats.n_amas == 1 and res.stats.n_cells_infected == 1
    _assert_labels_match_geometry(res, cfg)
    assert res.nuclei_labels[50, 60] == 2

    session_path = tmp_path / "add_roundtrip.json"
    SessionData(root_dir=str(tmp_path), config=cfg, results=[res]).save(session_path)
    loaded = SessionData.load(session_path).results[0]
    _assert_labels_match_geometry(loaded, cfg)
    assert np.array_equal(loaded.nuclei_labels, res.nuclei_labels)
    loaded.recompute_association(cfg)
    assert loaded.stats.n_amas == 1 and loaded.stats.n_cells_infected == 1

    window._on_canvas_right_click(75.0, 65.0)
    assert [n.id for n in res.nuclei] == [1]
    assert parasite.kind == "extracellular"
    assert res.stats.n_amas == 0
    _assert_labels_match_geometry(res, cfg)
    assert np.all(res.nuclei_labels != 2)


def test_gui_nucleus_contour_helpers_stay_synced_with_labels(
    window, tmp_path: Path
):
    cfg = DetectionConfig()
    shape = (260, 320)
    nucleus = _nuc(1, 100, 100, radius=20.0)
    nucleus.contour_xy = _circle_contour(100.0, 100.0, 20.0)
    original_contour = list(nucleus.contour_xy)
    res = _make_result(tmp_path, nuclei=[nucleus], image_shape=shape)
    res.recompute_association(cfg)
    window._load_session_object(
        SessionData(root_dir=str(tmp_path), config=cfg, results=[res]),
        dirty=False,
    )
    window.current_index = 0
    window._undo_stack.clear()

    assert window.resize_nucleus(1, 10.0) is True
    for (ox, oy), (nx, ny) in zip(original_contour, nucleus.contour_xy):
        assert nx == pytest.approx(100.0 + (ox - 100.0) * 1.5)
        assert ny == pytest.approx(100.0 + (oy - 100.0) * 1.5)
    _assert_labels_match_geometry(res, cfg)

    resized_contour = list(nucleus.contour_xy)
    assert window.move_item("nucleus", 1, 130, 110) is True
    for (ox, oy), (nx, ny) in zip(resized_contour, nucleus.contour_xy):
        assert nx == pytest.approx(ox + 30.0)
        assert ny == pytest.approx(oy + 10.0)
    _assert_labels_match_geometry(res, cfg)

    session_path = tmp_path / "contour_roundtrip.json"
    SessionData(root_dir=str(tmp_path), config=cfg, results=[res]).save(session_path)
    loaded = SessionData.load(session_path).results[0]
    assert loaded.nuclei[0].contour_xy is not None
    assert len(loaded.nuclei[0].contour_xy) == len(nucleus.contour_xy)
    _assert_labels_match_geometry(loaded, cfg)


def test_direct_geometry_mutation_is_detected_and_repairs_labels(
    window, tmp_path: Path
):
    cfg = DetectionConfig()
    shape = (260, 320)
    nucleus = _nuc(1, 100, 100, radius=20.0)
    res = _make_result(tmp_path, nuclei=[nucleus], image_shape=shape)
    res.recompute_association(cfg)
    assert res.labels_conform_to_geometry()

    nucleus.x = 180.0
    assert res.labels_conform_to_geometry() is False
    res.recompute_association(cfg)
    _assert_labels_match_geometry(res, cfg)
    assert res.nuclei_labels[100, 180] == 1
    assert res.nuclei_labels[100, 100] == 0


def test_ensure_labels_reuses_cached_shape_when_image_dims_missing(tmp_path: Path):
    cfg = DetectionConfig()
    shape = (260, 320)
    nucleus = _nuc(1, 100, 100, radius=20.0)
    res = _make_result(tmp_path, nuclei=[nucleus])
    assert res.image_height == 0 and res.image_width == 0
    res.nuclei_labels = rasterize_nuclei_labels([nucleus], [], shape, cfg)
    assert res.nuclei_labels is not None
    assert res.nuclei_labels.shape == shape

    nucleus.x = 180.0
    assert res.labels_conform_to_geometry() is False
    repaired = res.ensure_nuclei_labels(cfg)
    assert repaired is not None
    assert repaired.shape == shape
    assert repaired[100, 180] == 1
    assert repaired[100, 100] == 0
    _assert_labels_match_geometry(res, cfg)

    payload = res.to_dict(cfg)
    assert payload["label_map"]["shape"] == list(shape)
    session_path = tmp_path / "zero_dims_roundtrip.json"
    SessionData(root_dir=str(tmp_path), config=cfg, results=[res]).save(session_path)
    loaded = SessionData.load(session_path).results[0]
    assert loaded.image_height == shape[0]
    assert loaded.image_width == shape[1]
    assert loaded.nuclei_labels is not None
    assert loaded.nuclei_labels.shape == shape
    _assert_labels_match_geometry(loaded, cfg)
    assert loaded.nuclei_labels[100, 180] == 1

