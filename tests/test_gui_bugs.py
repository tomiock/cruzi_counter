"""Behavioral regression tests for the Phase 2 GUI/worker/autosave audit bugs."""

from __future__ import annotations

from dataclasses import replace
import json
import os
from pathlib import Path
import threading
import time

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import QPointF, QSettings, Qt, QThread
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QMessageBox,
    QPushButton,
)

from _config_helpers import load_config, make_config
from biocounter.core.config import ConfigValues
from biocounter.ui.gui import BiocounterMainWindow
from biocounter.ui.workers import BatchWorker, ExcelExportWorker
from biocounter.core.models import ImageSet
from biocounter.profiles.tcruzi.association import compute_stats
from biocounter.profiles.tcruzi.io import discover_image_sets
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from _model_helpers import make_host, make_target
from biocounter.core.geometry import rasterize_nuclei_labels
from biocounter.core.models import HostObject, TargetObject
from biocounter.core.api import analyze_image_set
from biocounter.review.api import ReviewedField
from biocounter.review.session import SessionData
from biocounter.review.storage import (
    SESSION_VERSION,
    load_session,
    save_session,
    session_to_dict,
)
from tests._field_helpers import make_field, wrap_result
from biocounter.ui import gui as gui_module
from biocounter.ui import workers as workers_module
from biocounter.profiles.tcruzi import ui as palette
from biocounter.core import api as core_api


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


def _make_window(tmp_path: Path, qapp) -> BiocounterMainWindow:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = BiocounterMainWindow(
        settings=settings,
        autosave_dir=tmp_path / "autosave",
        profile=TCRUZI_PROFILE,
        discover_fn=discover_image_sets,
    )
    qapp.processEvents()
    return win


@pytest.fixture
def window(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    win.resize(1600, 1000)
    win.show()
    win.raise_()
    win.activateWindow()
    qapp.processEvents()
    yield win
    win._dirty = False
    win.editor.stop()
    win.close()
    qapp.processEvents()


def _review_button(win: BiocounterMainWindow, name: str) -> QPushButton:
    button = win.findChild(QPushButton, name)
    assert button is not None, f"missing review button {name!r}"
    return button


def _canvas_click(win: BiocounterMainWindow, x: float, y: float, qapp, button=Qt.LeftButton) -> None:
    canvas = win.editor.canvas
    pos = canvas.mapFromScene(QPointF(float(x), float(y)))
    QTest.mouseClick(canvas.viewport(), button, Qt.NoModifier, pos)
    qapp.processEvents()


def _canvas_drag(
    win: BiocounterMainWindow, x1: float, y1: float, x2: float, y2: float, qapp
) -> None:
    canvas = win.editor.canvas
    viewport = canvas.viewport()
    start = canvas.mapFromScene(QPointF(float(x1), float(y1)))
    end = canvas.mapFromScene(QPointF(float(x2), float(y2)))
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    qapp.processEvents()
    QTest.mouseMove(viewport, end)
    qapp.processEvents()
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, end)
    qapp.processEvents()


def _nuc(nid: int, x: float, y: float, radius: float = 20.0) -> HostObject:
    return make_host(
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
) -> TargetObject:
    return make_target(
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
    nuclei: list[HostObject] | None = None,
    parasites: list[TargetObject] | None = None,
    border_nuclei: list[HostObject] | None = None,
    reviewed: bool = False,
    image_shape: tuple[int, int] | None = None,
) -> ReviewedField:
    candidate = tmp_path / f"{name}_CH1.tif"
    if not candidate.exists():
        height, width = image_shape or (80, 80)
        Image.fromarray(np.zeros((height, width, 3), dtype=np.uint8)).save(candidate)
    hosts = list(nuclei or [])
    targets = list(parasites or [])
    return make_field(
        sample_id=name,
        condition="cond",
        field_label="4hpi_1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=candidate,
        ch2_path=candidate,
        hosts=hosts,
        border_hosts=list(border_nuclei or []),
        targets=targets,
        stats=compute_stats(hosts, targets),
        applied_config=make_config(),
        reviewed=reviewed,
        image_height=image_shape[0] if image_shape is not None else 0,
        image_width=image_shape[1] if image_shape is not None else 0,
    )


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
        assert target == tmp_path / "autosave" / "biocounter_autosave.json"
        assert target != Path.cwd() / "biocounter_autosave.json"
    finally:
        win._dirty = False
        win.close()


# ---------------------------------------------------------------------------
# Ticket 06: autosave must never overwrite named sessions; save errors visible
# ---------------------------------------------------------------------------


def test_autosave_named_session_writes_sidecar_not_named_file(window, tmp_path: Path):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path / "data"), config=make_config(), results=[res])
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
    assert payload["version"] == SESSION_VERSION
    assert len(payload["results"]) == 1


def test_autosave_default_path_uses_injected_dir_not_root_or_cwd(window, tmp_path: Path):
    res = _make_result(tmp_path)
    root = tmp_path / "data_root"
    root.mkdir()
    sess = SessionData(root_dir=str(root), config=make_config(), results=[res])
    window._load_session_object(sess)
    target = window._get_autosave_path()
    assert target.parent == tmp_path / "autosave"
    assert target != Path.cwd() / "biocounter_autosave.json"
    assert root not in target.parents
    saved = window._on_autosave()
    assert saved == target and target.exists()
    assert not (root / "biocounter_autosave.json").exists()


def test_autosave_failure_keeps_dirty_and_reports_status(window, tmp_path: Path):
    res = _make_result(tmp_path)
    blocker = tmp_path / "autosave"
    blocker.write_text("file blocks directory creation", encoding="utf-8")
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=True)
    window._dirty = True

    assert window._on_autosave() is None
    assert window._dirty is True
    assert "fail" in window.status_bar.currentMessage().lower()


def test_save_session_failure_shows_dialog_and_preserves_path_and_dirty(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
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

    window._on_save_session_as()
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
        parasites=[_ama(1, 45, 40, assigned=None, manual=True)],
        border_nuclei=[border],
        reviewed=True,
    )
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)
    assert window._dirty is False

    window.editor.apply_redetection(
        fresh_nuclei=[_nuc(2, 50, 50)],
        fresh_border_nuclei=[],
        fresh_parasites=[],
        image_shape=(80, 80),
    )
    assert window._dirty is True
    assert res.reviewed is False
    assert res.border_nuclei == []
    assert [n.id for n in res.nuclei] == [2]

    window.editor.undo()

    assert window._dirty is True
    assert res.reviewed is True
    assert [b.id for b in res.border_nuclei] == [-1]
    assert [n.id for n in res.nuclei] == [1]
    assert [p.id for p in res.parasites] == [1]


# ---------------------------------------------------------------------------
# Ticket 03: unsaved-session guard and full state reset on session switch
# ---------------------------------------------------------------------------


def test_confirm_discard_or_save_dirty_respects_cancel_and_discard(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(tmp_path)
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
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
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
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
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=True)
    other_path = tmp_path / "other.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=make_config(), results=[]),
        other_path,
        TCRUZI_PROFILE,
    )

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
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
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


def test_load_empty_session_resets_current_index_undo_and_stats(
    window, tmp_path: Path
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(1, 45, 40, assigned=1, manual=True)],
    )
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=True)
    window.editor.apply_redetection(
        fresh_nuclei=[],
        fresh_border_nuclei=[],
        fresh_parasites=[],
        image_shape=(80, 80),
    )
    assert window.editor.undo() is True

    empty = SessionData(root_dir=str(tmp_path), config=make_config(), results=[])
    window._load_session_object(empty, dirty=False)

    assert window.current_index == -1
    assert window.current_result() is None
    assert window.editor.current_index == -1
    assert window.editor.current_result() is None
    assert window.editor.undo() is False
    assert window.list_images.count() == 0
    assert window.lbl_amas.text() == "0"
    assert window.lbl_cel_tot.text() == "0"
    assert window.lbl_pct.text() == "0.0%"
    assert window.lbl_load.text() == "0.00"


def test_load_second_session_clears_undo_and_stale_channels(window, tmp_path: Path):
    first = _make_result(tmp_path, name="first")
    sess1 = SessionData(root_dir=str(tmp_path), config=make_config(), results=[first])
    window._load_session_object(sess1, dirty=False)
    window.editor.apply_redetection(
        fresh_nuclei=[_nuc(5, 40, 40)],
        fresh_border_nuclei=[],
        fresh_parasites=[],
    )
    assert window.editor.undo() is True
    window.editor.apply_redetection(
        fresh_nuclei=[_nuc(6, 40, 40)],
        fresh_border_nuclei=[],
        fresh_parasites=[],
    )
    old_ch1 = window.editor._channels["ch1"]

    second = _make_result(tmp_path, name="second")
    sess2 = SessionData(root_dir=str(tmp_path), config=make_config(), results=[second])
    window._load_session_object(sess2, dirty=False)

    assert window.current_index == 0
    assert window.current_result() is second
    assert window.editor.undo() is False
    assert window.list_images.count() == 1
    assert window.editor._channels["ch1"] is not old_ch1
    assert window.editor._channels["ch1"] is not None
    assert window.editor._channels["ch1"].shape == (80, 80, 3)


# ---------------------------------------------------------------------------
# Ticket 07: relink preserves manual links and avoids no-op undo spam
# ---------------------------------------------------------------------------


def test_relink_preserves_manual_links_and_avoids_noop_undo(window, tmp_path: Path):
    n1 = _nuc(1, 100, 100)
    n2 = _nuc(2, 200, 100)
    manual = _ama(1, 105, 100, assigned=2, manual=True)
    auto = _ama(2, 215, 100, assigned=1, manual=False)
    res = _make_result(tmp_path, nuclei=[n1, n2], parasites=[manual, auto])
    cfg = make_config()
    assert manual.assigned_cell_id == 2 and manual.manual is True
    assert auto.assigned_cell_id == 1 and auto.manual is False
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)

    def assigned_by_id():
        return {int(p.id): p for p in res.parasites}

    assert window.editor.relink_current() is True
    by_id = assigned_by_id()
    assert by_id[1].assigned_cell_id == 2 and by_id[1].manual is True
    assert by_id[2].assigned_cell_id == 2 and by_id[2].manual is False

    assert window.editor.relink_current() is True
    by_id = assigned_by_id()
    assert by_id[1].assigned_cell_id == 2 and by_id[1].manual is True
    assert by_id[2].assigned_cell_id == 2 and by_id[2].manual is False
    assert window.editor.undo() is True
    by_id = assigned_by_id()
    assert by_id[1].assigned_cell_id == 2 and by_id[1].manual is True
    assert by_id[2].assigned_cell_id == 1 and by_id[2].manual is False
    assert window.editor.undo() is False


# ---------------------------------------------------------------------------
# Ticket 09: contour edit recomputes association and coalesces undo
# ---------------------------------------------------------------------------


def test_contour_edit_recomputes_association_and_coalesces_undo(
    window, tmp_path: Path, qapp
):
    _review_button(window, "review_auto").setChecked(False)
    cfg = make_config(max_cytoplasm_distance_px=10.0)
    n = _nuc(1, 100, 100, radius=40.0)
    p = _ama(1, 147, 100, assigned=1, manual=False)
    res = _make_result(tmp_path, nuclei=[n], parasites=[p], image_shape=(200, 200))
    res.recompute_association(cfg)
    assert p.kind == "amastigote" and p.assigned_cell_id == 1
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window._dirty = False
    canvas = window.editor.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_N)
    qapp.processEvents()
    _canvas_click(window, 100, 100, qapp)
    assert canvas.selection == ("nucleus", 1)
    contour = canvas._contours[1]
    vx, vy = max(contour, key=lambda point: point[0])
    _canvas_drag(window, vx, vy, 100.0, 100.0, qapp)

    assert res.review_state is not None and res.review_state.pending_edits == 1
    assert window.editor.recalculate() is True
    # Moving the rightmost contour vertex shrinks the effective nucleus radius,
    # so the parasite at distance 47 px leaves the scaled cytoplasmic reach.
    assert res.parasites[0].kind == "amastigote"
    assert not res.parasites[0].flagellated
    assert res.parasites[0].assigned_cell_id is None
    assert res.stats.n_amas == 0 and res.stats.n_extracellular == 1
    assert window.lbl_amas.text() == "0"
    assert window.lbl_extra.text() == "1"
    assert res.review_state.pending_edits == 0

    assert window.editor.undo() is True
    assert res.nuclei[0].equiv_radius == 40.0
    assert res.parasites[0].kind == "amastigote"
    assert res.parasites[0].assigned_cell_id == 1
    assert window._dirty is True
    assert window.editor.undo() is False


# ---------------------------------------------------------------------------
# Ticket 10: partial image load must not corrupt current UI state
# ---------------------------------------------------------------------------


def test_select_image_partial_load_failure_preserves_previous_state(
    window, tmp_path: Path, monkeypatch
):
    folder = tmp_path / "files"
    folder.mkdir()
    for name in ("4hpi_1", "4hpi_2"):
        for ch in ("ch1", "ch2"):
            value = 10 if name == "4hpi_1" else 30
            Image.fromarray(np.full((60, 60, 3), value, dtype=np.uint8)).save(
                folder / f"{name}_{ch}.tif"
            )
    (folder / "4hpi_2_CH2.tif").write_bytes(b"corrupt image bytes")
    results = []
    for name in ("4hpi_1", "4hpi_2"):
        results.append(
            make_field(
                sample_id=name,
                condition="cond",
                field_label=name,
                field_number=int(name[-1]),
                timepoint="4hpi",
                ch1_path=folder / f"{name}_CH1.tif",
                ch2_path=folder / f"{name}_CH2.tif",
                stats=compute_stats([], []),
                applied_config=make_config(),
            )
        )
    sess = SessionData(root_dir=str(folder), config=make_config(), results=results)
    window._load_session_object(sess, dirty=False)
    window.list_images.setCurrentRow(0)
    original_result = window.current_result()
    original_channels = dict(window.editor._channels)
    warnings: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "warning", lambda *_a, **_k: warnings.append(_a[2])
    )

    window.list_images.setCurrentRow(1)

    assert warnings, "load failure must show QMessageBox.warning"
    assert window.current_index == 0
    assert window.current_result() is original_result
    assert window.list_images.currentRow() == 0
    assert window.editor._channels["ch1"] is original_channels["ch1"]
    assert window.editor._channels["ch2"] is original_channels["ch2"]
    assert window.editor._channels["combined"] is original_channels["combined"]
    assert window.editor.undo() is False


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
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)
    res.result.image_set.channels["ch1"] = tmp_path / "missing_CH1.tif"
    res.result.image_set.channels["ch2"] = tmp_path / "missing_CH2.tif"
    original_min_area = sess.config.nuclei_min_area
    window.sp_nuc_min_area.setValue(350)
    errors: list[str] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_a, **_k: errors.append(_a[2])
    )

    window._on_redetect_current()

    assert errors
    assert window.editor.undo() is False
    assert window._dirty is False
    assert res.reviewed is True
    assert [n.id for n in res.nuclei] == [1]
    assert window.config is sess.config
    assert sess.config.nuclei_min_area == original_min_area


def test_redetect_success_updates_border_resets_reviewed_and_marks_dirty(
    window, tmp_path: Path
):
    yy, xx = np.ogrid[:360, :360]
    ch1 = np.zeros((360, 360, 3), dtype=np.uint8)
    ch1[(xx - 180) ** 2 + (yy - 180) ** 2 <= 28**2, 2] = 180
    ch2 = np.zeros((360, 360, 3), dtype=np.uint8)
    folder, img_set = _make_pair_folder(tmp_path, name="4hpi", ch1=ch1, ch2=ch2)
    old_nuc = _nuc(99, 20, 20, radius=10)
    res = make_field(
        sample_id=img_set.sample_id,
        condition=img_set.condition,
        field_label=img_set.field_label,
        field_number=img_set.field_number,
        timepoint=img_set.timepoint,
        ch1_path=img_set.channels["ch1"],
        ch2_path=img_set.channels["ch2"],
        hosts=[old_nuc],
        targets=[],
        border_hosts=[],
        stats=compute_stats([old_nuc], []),
        applied_config=make_config(),
        reviewed=True,
    )
    sess = SessionData(
        root_dir=str(folder), config=make_config(), results=[res]
    )
    window._load_session_object(sess, dirty=False)
    initial_min_area = res.applied_config.nuclei_min_area
    window.sp_nuc_min_area.setValue(500)

    window._on_redetect_current()

    fresh = analyze_image_set(img_set, TCRUZI_PROFILE, window._active_config())
    assert window._dirty is True
    assert window.editor.current_result() is res
    assert res.reviewed is False
    assert [n.id for n in res.nuclei] == [n.id for n in fresh.hosts]
    assert len(res.border_nuclei) == len(fresh.border_hosts)
    assert res.stats.n_cells_total == fresh.stats.n_cells_total
    assert sess.config.nuclei_min_area == 500
    assert window.config is sess.config
    assert window.editor.config is sess.config
    assert res.applied_config is not None
    assert res.applied_config.nuclei_min_area == 500
    assert window.list_images.item(0).text().startswith("○")
    assert window.editor.undo() is True
    assert res.reviewed is True
    assert [n.id for n in res.nuclei] == [99]
    assert res.applied_config.nuclei_min_area == initial_min_area
    assert window.editor.undo() is False


# ---------------------------------------------------------------------------
# Ticket 13: widget config is pure until explicitly applied
# ---------------------------------------------------------------------------


def test_widget_config_is_pure_until_explicitly_applied(window, tmp_path: Path, qapp):
    cfg = make_config(nuclei_min_area=100, max_cytoplasm_distance_px=95.0)
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 100, 100)],
        parasites=[_ama(1, 100, 100, assigned=1, manual=False)],
    )
    res.recompute_association(cfg)
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=True)

    window.sp_nuc_min_area.setValue(275)
    window.sp_cyto_dist.setValue(12.0)
    assert window._widgets_to_config().nuclei_min_area == 275
    assert window.config.nuclei_min_area == 100
    assert window.session.config.nuclei_min_area == 100

    window._on_relink_current()
    canvas = window.editor.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_A)
    qapp.processEvents()
    _canvas_click(window, 10.0, 10.0, qapp)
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
    res.recompute_association(make_config())
    canvas = window.editor.canvas
    canvas._overlay_style = replace(
        canvas._overlay_style,
        uncertain_ring_color=(1, 2, 3),
        label_infected_color=(4, 5, 6),
        nucleus_infected_color=(7, 8, 9),
    )
    canvas.draw_detections(res, show_overlays=True, show_links=True, show_numbers=True)
    items = canvas._overlay_items

    polygons = [it for it in items if hasattr(it, "polygon") and hasattr(it, "pen")]
    assert any(
        tuple(it.pen().color().getRgb()[:3]) == (7, 8, 9) for it in polygons
    )

    texts = [it for it in items if hasattr(it, "text") and callable(it.text)]
    assert any(t.text() == palette.format_nucleus_label(7, 3) for t in texts)
    assert any(tuple(t.brush().color().getRgb()[:3]) == (4, 5, 6) for t in texts)

    ellipses = [it for it in items if hasattr(it, "rect") and hasattr(it, "pen")]
    rings = [
        it
        for it in ellipses
        if it.pen().style() == Qt.DashLine
        and tuple(it.pen().color().getRgb()[:3]) == (1, 2, 3)
    ]
    assert len(rings) == 1
    assert rings[0].rect().width() == pytest.approx(22.0)


def test_canvas_single_infected_ring_and_sidebar_infected_row(
    window, tmp_path: Path, qapp
):
    host = _nuc(7, 50, 50)
    a1 = _ama(1, 60, 50, assigned=7, manual=False)
    a2 = _ama(2, 70, 50, assigned=7, manual=False)
    canvas = window.editor.canvas
    rings = []
    results = {}
    for count, parasites in ((1, [a1]), (2, [a1, a2])):
        res = _make_result(
            tmp_path,
            name=f"ring_{count}",
            nuclei=[host],
            parasites=parasites,
        )
        res.recompute_association(make_config())
        results[count] = res
        canvas._overlay_style = replace(
            canvas._overlay_style,
            nucleus_infected_color=(7, 8, 9),
            nucleus_infected_width=3.1,
        )
        canvas.draw_detections(
            res, show_overlays=True, show_links=False, show_numbers=False
        )
        found = [
            item
            for item in canvas._overlay_items
            if hasattr(item, "pen")
            and hasattr(item, "polygon")
            and tuple(item.pen().color().getRgb()[:3]) == (7, 8, 9)
        ]
        assert found, f"missing infected nucleus ring for count {count}"
        rings.append(
            (
                tuple(found[0].pen().color().getRgb()[:3]),
                float(found[0].pen().widthF()),
            )
        )
    assert rings[0] == rings[1]
    assert rings[0][1] == pytest.approx(3.1)

    def polygon_colors(res):
        canvas.draw_detections(
            res, show_overlays=True, show_links=False, show_numbers=False
        )
        return {
            tuple(item.pen().color().getRgb()[:3])
            for item in canvas._overlay_items
            if hasattr(item, "pen") and hasattr(item, "polygon")
        }

    res2 = results[2]
    host.border_state = "out"
    border_colors = polygon_colors(res2)
    assert (7, 8, 9) not in border_colors
    assert tuple(canvas._border_out_color.getRgb()[:3]) in border_colors
    host.border_state = "in"

    canvas.set_review_marks(excluded_nuclei={7}, redraw=False)
    excluded_colors = polygon_colors(res2)
    assert (7, 8, 9) not in excluded_colors
    assert tuple(canvas._excluded_color.getRgb()[:3]) in excluded_colors
    canvas.set_review_marks(discarded_nuclei={7}, redraw=False)
    discarded_colors = polygon_colors(res2)
    assert (7, 8, 9) not in discarded_colors
    assert tuple(canvas._discarded_color.getRgb()[:3]) in discarded_colors
    canvas.set_review_marks(redraw=False)

    sess = SessionData(
        root_dir=str(tmp_path),
        config=make_config(),
        results=[results[1]],
    )
    window._load_session_object(sess, dirty=False)
    qapp.processEvents()
    assert window.lbl_inf.text() == "1"
    assert not hasattr(window, "lbl_1ama")
    assert not hasattr(window, "lbl_2ama")
    banner = window.lbl_stats_banner.text()
    assert "1ama" not in banner and "2+" not in banner
    assert "Inf: 1" in banner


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
        for ch in ("ch1", "ch2"):
            Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8)).save(
                folder / f"4hpi_{i}_{ch}.tif"
            )

    worker = BatchWorker(folder, make_config(), profile=TCRUZI_PROFILE, discover_fn=discover_image_sets)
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
            root_dir=str(tmp_path), config=make_config(), results=[res]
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
    captured: list[list[ReviewedField]] = []

    def fake_export(results, output_path, embed_images=True, **kwargs):
        assert embed_images is False
        captured.append(results)
        started.set()
        release.wait(3.0)
        return output_path

    monkeypatch.setattr(workers_module, "export_to_excel", fake_export)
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
    res.recompute_association(make_config())
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)

    window._on_export_excel()
    assert started.wait(3.0)
    worker = window._worker
    assert isinstance(worker, ExcelExportWorker)
    res.parasites.append(_ama(2, 60, 50, assigned=1, manual=False))
    res.parasites[0].assigned_cell_id = None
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
        for ch in ("ch1", "ch2"):
            Image.fromarray(np.zeros((120, 120, 3), dtype=np.uint8)).save(
                folder / f"4hpi_{i}_{ch}.tif"
            )

    real_analyze = core_api.analyze_image_set

    def slow_analyze(img_set, profile, cfg=None, **kwargs):
        time.sleep(0.05)
        return real_analyze(img_set, profile, cfg, **kwargs)

    monkeypatch.setattr(core_api, "analyze_image_set", slow_analyze)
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


def test_gui_added_amastigote_without_cells_stays_unassigned_manual(
    window, tmp_path: Path, qapp
):
    res = _make_result(tmp_path, nuclei=[], parasites=[])
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)
    canvas = window.editor.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_A)
    qapp.processEvents()

    _canvas_click(window, 40.0, 40.0, qapp)

    assert len(res.parasites) == 1
    p = res.parasites[0]
    assert p.kind == "amastigote"
    assert p.id in res.review_state.created_targets
    assert p.assigned_cell_id is None
    assert p.count_state == "unassigned_manual"
    assert res.stats.n_cells_total == 0
    assert res.stats.n_amas == 0
    assert res.stats.n_extracellular == 1


def test_gui_discard_imported_nucleus_suspends_legacy_manual_link_and_undo_restores(
    window, tmp_path: Path, qapp
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 50, 50)],
        parasites=[_ama(1, 74, 50, assigned=1, manual=True)],
        image_shape=(200, 200),
    )
    res.recompute_association(make_config())
    assert res.parasites[0].assigned_cell_id == 1
    assert res.stats.n_amas == 1
    assert res.parasites[0].kind == "amastigote"
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)
    canvas = window.editor.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_1)
    QTest.keyClick(canvas, Qt.Key_R, Qt.ShiftModifier)
    qapp.processEvents()
    _canvas_click(window, 50.0, 50.0, qapp)
    assert canvas.selection == ("nucleus", 1)

    QTest.keyClick(canvas, Qt.Key_D)
    qapp.processEvents()

    assert res.review_state is not None
    assert res.review_state.discarded_hosts == {1}
    assert res.stats.n_cells_total == 0
    assert res.parasites[0].kind == "amastigote"
    assert res.parasites[0].assigned_cell_id == 1
    assert res.parasites[0].count_state == "unassigned_manual"
    assert res.stats.n_amas == 0
    assert res.stats.n_extracellular == 1
    assert window.editor.recalculate() is True
    assert res.parasites[0].assigned_cell_id == 1
    assert res.stats.n_amas == 0
    assert res.stats.n_extracellular == 1

    assert window.editor.undo() is True
    assert res.review_state is not None
    assert res.review_state.discarded_hosts == set()
    assert [n.id for n in res.nuclei] == [1]
    assert res.parasites[0].kind == "amastigote"
    assert res.parasites[0].assigned_cell_id == 1
    assert res.stats.n_amas == 1


def test_gui_border_nuclei_survive_session_roundtrip_and_undo(
    window, tmp_path: Path, qapp
):
    Image.fromarray(np.zeros((200, 200, 3), dtype=np.uint8)).save(
        tmp_path / "sample_CH1.tif"
    )
    border = _nuc(-1, 5, 100, radius=20)
    border.touches_border = True
    interior = _nuc(1, 100, 100, radius=20)
    p = _ama(1, 25, 100, assigned=None, manual=False)
    res = _make_result(
        tmp_path,
        nuclei=[interior],
        parasites=[p],
        border_nuclei=[border],
        image_shape=(200, 200),
    )
    res.recompute_association(make_config())
    assert p.kind == "amastigote" and not p.flagellated
    assert p.assigned_cell_id is None
    assert p.count_state == "unassigned_manual"
    assert res.stats.n_extracellular == 1

    sess_path = tmp_path / "border_session.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=make_config(), results=[res]),
        sess_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(sess_path, TCRUZI_PROFILE)
    lres = loaded.results[0]
    assert len(lres.border_nuclei) == 1
    assert lres.border_nuclei[0].id == -1
    assert lres.border_nuclei[0].touches_border is True
    lres.recompute_association(make_config())
    assert lres.parasites[0].kind == "amastigote" and not lres.parasites[0].flagellated
    assert lres.parasites[0].assigned_cell_id is None
    assert lres.parasites[0].count_state == "unassigned_manual"
    assert lres.stats.n_extracellular == 1
    assert lres.nuclei_labels is not None
    assert np.any(lres.nuclei_labels == -1)

    window._load_session_object(loaded, dirty=False)
    canvas = window.editor.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_R)
    qapp.processEvents()
    _canvas_click(window, 5.0, 100.0, qapp)
    assert canvas.selection == ("nucleus", -1)
    QTest.keyClick(canvas, Qt.Key_D)
    qapp.processEvents()
    assert lres.review_state is not None
    assert lres.review_state.discarded_hosts == {-1}
    assert window.editor.undo() is True
    assert lres.review_state is not None
    assert lres.review_state.discarded_hosts == set()
    assert [b.id for b in lres.border_nuclei] == [-1]
    assert lres.border_nuclei[0].touches_border is True
    window._on_relink_current()
    lp = lres.parasites[0]
    assert lp.kind == "amastigote" and not lp.flagellated
    assert lp.assigned_cell_id is None
    assert lp.count_state == "unassigned_manual"
    assert lres.stats.n_extracellular == 1
    assert lres.nuclei_labels is not None
    assert np.any(lres.nuclei_labels == -1)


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
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)

    window._on_relink_current()

    assert p.kind == "amastigote"
    assert p.assigned_cell_id == 1
    assert p.manual is False


def test_save_config_preserves_active_session_config(
    window, tmp_path: Path, monkeypatch
):
    existing = make_config(nuclei_min_area=100, max_cytoplasm_distance_px=55.0)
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

    saved = load_config(out_path)
    assert saved.nuclei_min_area == 275
    assert saved.max_cytoplasm_distance_px == 12.0
    assert window.config == existing
    assert window.session.config == existing
    assert window.session.config.nuclei_min_area == 100


def test_start_batch_folder_preserves_existing_session_config(
    window, tmp_path: Path, qapp
):
    existing = make_config(nuclei_min_area=100, max_cytoplasm_distance_px=55.0)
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


def _assert_labels_match_geometry(
    res: ReviewedField, cfg: ConfigValues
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


def test_gui_contour_draw_vertex_edit_recalculate_and_reload_keep_labels(
    window, tmp_path: Path, qapp
):
    Image.fromarray(np.zeros((300, 300, 3), dtype=np.uint8)).save(
        tmp_path / "sample_CH1.tif"
    )
    cfg = make_config(max_cytoplasm_distance_px=10.0)
    shape = (300, 300)
    existing = _nuc(1, 220, 150, radius=20.0)
    parasite = _ama(1, 110, 150)
    res = _make_result(
        tmp_path, nuclei=[existing], parasites=[parasite], image_shape=shape
    )
    res.recompute_association(cfg)
    assert parasite.kind == "amastigote" and not parasite.flagellated and parasite.assigned_cell_id is None
    auto_check = window.findChild(QCheckBox, "review_auto")
    if auto_check is not None:
        auto_check.setChecked(False)
    sess = SessionData(root_dir=str(tmp_path), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)

    canvas = window.editor.canvas
    canvas.setFocus()
    QTest.keyClick(canvas, Qt.Key_N)
    qapp.processEvents()
    canvas.command_requested.emit(
        "draw_nucleus", [(60.0, 100.0), (140.0, 150.0), (60.0, 200.0)]
    )
    qapp.processEvents()
    assert not canvas.has_gesture

    drawn = max(res.nuclei, key=lambda nucleus: nucleus.id)
    assert drawn.id == 2
    _assert_labels_match_geometry(res, cfg)
    assert res.nuclei_labels[150, 110] == 2
    assert res.stats.n_cells_total == 2
    assert window.editor.recalculate() is True
    assert parasite.kind == "amastigote" and parasite.assigned_cell_id == 2
    assert res.stats.n_amas == 1

    QTest.keyClick(canvas, Qt.Key_N)
    qapp.processEvents()
    _canvas_click(window, drawn.x, drawn.y, qapp)
    assert canvas.selection == ("nucleus", drawn.id)
    contour = [(float(px), float(py)) for px, py in drawn.contour_xy]
    vx, vy = max(contour, key=lambda point: point[0])
    _canvas_drag(window, vx, vy, 80.0, 150.0, qapp)

    updated = [(float(px), float(py)) for px, py in drawn.contour_xy]
    assert updated != contour
    assert min(
        (px - 80.0) ** 2 + (py - 150.0) ** 2 for px, py in updated
    ) <= 4.0
    _assert_labels_match_geometry(res, cfg)
    assert res.nuclei_labels[150, 110] == 0
    assert res.nuclei_labels[150, 68] == 2
    assert window.editor.recalculate() is True
    assert parasite.kind == "amastigote" and not parasite.flagellated and parasite.assigned_cell_id is None
    assert res.stats.n_amas == 0 and res.stats.n_extracellular == 1

    session_path = tmp_path / "contour_roundtrip.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=cfg, results=[res]),
        session_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(session_path, TCRUZI_PROFILE).results[0]
    _assert_labels_match_geometry(loaded, cfg)
    assert loaded.nuclei_labels[150, 110] == 0
    assert loaded.nuclei_labels[150, 68] == 2
    assert loaded.nuclei_labels[150, 220] == 1
    loaded_drawn = next(n for n in loaded.nuclei if n.id == 2)
    assert loaded_drawn.contour_xy is not None
    assert len(loaded_drawn.contour_xy) == len(drawn.contour_xy)
    assert loaded.parasites[0].kind == "amastigote" and not loaded.parasites[0].flagellated
    loaded.recompute_association(cfg)
    assert loaded.stats.n_amas == 0 and loaded.stats.n_extracellular == 1


def test_direct_geometry_mutation_is_detected_and_repairs_labels(
    window, tmp_path: Path
):
    cfg = make_config()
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
    cfg = make_config()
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

    payload = session_to_dict(
        SessionData(root_dir=str(tmp_path), config=cfg, results=[res]),
        TCRUZI_PROFILE,
    )
    assert payload["version"] == SESSION_VERSION == 6
    assert payload["results"][0]["result"]["host_labels"]["shape"] == list(shape)
    session_path = tmp_path / "zero_dims_roundtrip.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=cfg, results=[res]),
        session_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(session_path, TCRUZI_PROFILE).results[0]
    assert loaded.image_height == shape[0]
    assert loaded.image_width == shape[1]
    assert loaded.nuclei_labels is not None
    assert loaded.nuclei_labels.shape == shape
    repaired_loaded = loaded.ensure_nuclei_labels(cfg)
    assert repaired_loaded is not None
    assert repaired_loaded.shape == shape
    _assert_labels_match_geometry(loaded, cfg)
    assert loaded.nuclei_labels[100, 180] == 1


def _make_two_cell_tiffs(tmp_path: Path, *, dim_extra_parasite: bool = True):
    """Build synthetic 360x360 CH1/CH2 TIFFs with two nuclei and two parasites."""
    yy, xx = np.ogrid[:360, :360]
    ch1 = np.zeros((360, 360, 3), dtype=np.uint8)
    # Bright nucleus left (100, 180) and bright nucleus right (260, 180)
    ch1[(xx - 100) ** 2 + (yy - 180) ** 2 <= 24**2, 2] = 200
    ch1[(xx - 260) ** 2 + (yy - 180) ** 2 <= 24**2, 2] = 200

    ch2 = np.zeros((360, 360, 3), dtype=np.uint8)
    # Bright amastigote near left nucleus (138, 180) — dist from edge ~14px
    ch2[(xx - 138) ** 2 + (yy - 180) ** 2 <= 4**2, 1] = 190
    # Second bright amastigote near right nucleus (298, 180) — dist from edge ~14px
    ch2[(xx - 298) ** 2 + (yy - 180) ** 2 <= 4**2, 1] = 190
    if dim_extra_parasite:
        # Dimmer parasite near right nucleus (260, 222) — caught when threshold drops
        ch2[(xx - 260) ** 2 + (yy - 222) ** 2 <= 4**2, 1] = 35
    return _make_pair_folder(tmp_path, name="4hpi", ch1=ch1, ch2=ch2)


def test_apply_assoc_params_only_skips_detection_and_preserves_locks(
    window, tmp_path: Path, monkeypatch
):
    folder, img_set = _make_two_cell_tiffs(tmp_path, dim_extra_parasite=False)
    cfg = make_config(max_cytoplasm_distance_px=95.0)
    res = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    assert len(res.nuclei) == 2
    assert len(res.parasites) == 2
    sess = SessionData(root_dir=str(folder), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)

    # Lock left nucleus (and its amastigote) and keep right nucleus unlocked.
    left_nuc = min(res.nuclei, key=lambda n: n.x)
    right_nuc = max(res.nuclei, key=lambda n: n.x)
    left_par = next(p for p in res.parasites if p.assigned_cell_id == left_nuc.id)
    right_par = next(p for p in res.parasites if p.assigned_cell_id == right_nuc.id)
    state = window.editor._state_for(res)
    assert state.apply(res, "lock", ("nucleus", left_nuc.id))
    state.update_stats(res)

    # Changing only max_cytoplasm_distance_px must NOT call detect_image_stages.
    def _boom(*_a, **_k):
        raise AssertionError("detect_image_stages should not run for association-only changes")

    monkeypatch.setattr(gui_module, "detect_image_stages", _boom)
    window.sp_cyto_dist.setValue(10.0)
    window._redetect_current()

    assert sess.config.max_cytoplasm_distance_px == 10.0
    assert res.review_state is not None
    assert left_nuc.id in res.review_state.locked_hosts
    assert res.applied_config is not None
    assert res.applied_config.max_cytoplasm_distance_px == 10.0
    by_id = {int(p.id): p for p in res.parasites}
    # Locked left cell kept its amastigote despite shrunken distance.
    assert by_id[left_par.id].assigned_cell_id == left_nuc.id
    # Unlocked right cell lost its amastigote under the stricter distance.
    assert by_id[right_par.id].assigned_cell_id is None
    assert window._dirty is True

    # Undo restores the previous association cleanly.
    assert window.editor.undo() is True
    by_id_after = {int(p.id): p for p in res.parasites}
    assert by_id_after[right_par.id].assigned_cell_id == right_nuc.id
    assert left_nuc.id in res.review_state.locked_hosts
    assert res.applied_config.max_cytoplasm_distance_px == 95.0


def test_apply_ch2_params_preserves_ch1_and_protected_parasites(
    window, tmp_path: Path, monkeypatch
):
    folder, img_set = _make_two_cell_tiffs(tmp_path, dim_extra_parasite=True)
    cfg = make_config(
        parasite_core_min_intensity=45.0,
        parasite_min_peak_intensity=50.0,
    )
    res = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    assert len(res.nuclei) == 2
    assert len(res.parasites) == 2
    sess = SessionData(root_dir=str(folder), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)

    # Edit CH1 (add manual nucleus) + CH2 (reclassify one parasite, discard the other).
    state = window.editor._state_for(res)
    assert state.apply(res, "draw_nucleus", None, [(155, 60), (205, 60), (205, 110), (155, 110)])
    created_nid = next(iter(state.created_hosts))
    left_par = min(res.parasites, key=lambda p: p.x)
    right_par = max(res.parasites, key=lambda p: p.x)
    assert state.apply(res, "reclassify_trypomastigote", ("parasite", left_par.id))
    assert state.apply(res, "discard", ("parasite", right_par.id))
    state.recalculate(res, cfg)
    orig_nuc_ids = [int(n.id) for n in res.nuclei]

    calls: list[tuple[bool, bool]] = []
    orig_detect = gui_module.detect_image_stages

    def _spy(*args, **kwargs):
        stages = kwargs.get("stages") or ()
        calls.append(("host_detection" in stages, "target_detection" in stages))
        return orig_detect(*args, **kwargs)

    monkeypatch.setattr(gui_module, "detect_image_stages", _spy)
    window.sp_par_core.setValue(18.0)
    window.sp_par_peak.setValue(20.0)
    window._redetect_current()

    assert calls == [(False, True)]
    assert [int(n.id) for n in res.nuclei] == orig_nuc_ids
    assert created_nid in res.review_state.created_hosts
    par_by_id = {int(p.id): p for p in res.parasites}
    assert par_by_id[left_par.id].kind == "amastigote"
    assert par_by_id[left_par.id].flagellated is True
    assert right_par.id in res.review_state.discarded_targets
    # Dim parasite at (260, 222) was newly detected while discarded right_par stayed discarded.
    added = [p for p in res.parasites if int(p.id) not in {left_par.id, right_par.id}]
    assert len(added) == 1
    assert abs(added[0].x - 260.0) <= 5.0 and abs(added[0].y - 222.0) <= 5.0


def test_redetect_and_ch1_param_apply_preserve_locks_edits_and_undo(
    window, tmp_path: Path
):
    folder, img_set = _make_two_cell_tiffs(tmp_path, dim_extra_parasite=False)
    cfg = make_config()
    res = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    assert len(res.nuclei) == 2
    sess = SessionData(root_dir=str(folder), config=cfg, results=[res])
    window._load_session_object(sess, dirty=False)

    left_nuc = min(res.nuclei, key=lambda n: n.x)
    right_nuc = max(res.nuclei, key=lambda n: n.x)
    left_par = next(p for p in res.parasites if p.assigned_cell_id == left_nuc.id)
    state = window.editor._state_for(res)
    assert state.apply(res, "lock", ("nucleus", left_nuc.id))
    assert state.apply(res, "draw_nucleus", None, [(155, 60), (205, 60), (205, 110), (155, 110)])
    created_nid = next(iter(state.created_hosts))
    created_territory = [(145.0, 50.0), (215.0, 50.0), (215.0, 120.0), (145.0, 120.0)]
    assert state.apply(res, "draw_territory", ("nucleus", created_nid), created_territory)
    assert state.apply(res, "add_amastigote", None, (180.0, 90.0))
    created_pid = next(iter(state.created_targets))
    state.recalculate(res, cfg)

    # Re-run Auto-Detect (full CH1 + CH2) with changed CH1 min area.
    window.sp_nuc_min_area.setValue(500)
    window._on_redetect_current()

    nuc_ids = {int(n.id) for n in res.nuclei}
    assert left_nuc.id in nuc_ids
    assert created_nid in nuc_ids
    # Unprotected right nucleus was re-detected with a fresh monotonic ID.
    assert right_nuc.id not in nuc_ids
    assert len(res.nuclei) == 3
    assert left_nuc.id in res.review_state.locked_hosts
    assert res.review_state.territories == {created_nid: created_territory}
    par_by_id = {int(p.id): p for p in res.parasites}
    assert left_par.id in par_by_id
    assert par_by_id[left_par.id].assigned_cell_id == left_nuc.id
    assert created_pid in par_by_id

    # Session save + reload passes full validation.
    session_path = tmp_path / "redetect_preserved.json"
    save_session(sess, session_path, TCRUZI_PROFILE)
    reloaded = load_session(session_path, TCRUZI_PROFILE).results[0]
    assert reloaded.review_state is not None
    assert left_nuc.id in reloaded.review_state.locked_hosts
    assert reloaded.review_state.territories == {created_nid: created_territory}

    # Undo restores the exact pre-redetect field (including right_nuc's original ID).
    assert window.editor.undo() is True
    assert right_nuc.id in {int(n.id) for n in res.nuclei}


def test_apply_params_across_two_images_uses_per_field_baseline(
    window, tmp_path: Path, monkeypatch
):
    yy, xx = np.ogrid[:360, :360]
    ch1 = np.zeros((360, 360, 3), dtype=np.uint8)
    ch1[(xx - 120) ** 2 + (yy - 180) ** 2 <= 24**2, 2] = 200
    ch2 = np.zeros((360, 360, 3), dtype=np.uint8)
    ch2[(xx - 155) ** 2 + (yy - 180) ** 2 <= 4**2, 1] = 190
    folder, set1 = _make_pair_folder(tmp_path / "f1", name="4hpi", ch1=ch1, ch2=ch2)
    _, set2 = _make_pair_folder(tmp_path / "f2", name="24hpi", ch1=ch1, ch2=ch2)

    cfg = make_config(nuclei_min_area=420)
    res1 = wrap_result(analyze_image_set(set1, TCRUZI_PROFILE, cfg))
    res2 = wrap_result(analyze_image_set(set2, TCRUZI_PROFILE, cfg))
    sess = SessionData(root_dir=str(folder), config=cfg, results=[res1, res2])
    window._load_session_object(sess, dirty=False)

    calls: list[tuple[str, bool, bool]] = []
    orig_detect = gui_module.detect_image_stages

    def _spy(img_set, *args, **kwargs):
        stages = kwargs.get("stages") or ()
        calls.append(
            (img_set.sample_id, "host_detection" in stages, "target_detection" in stages)
        )
        return orig_detect(img_set, *args, **kwargs)

    monkeypatch.setattr(gui_module, "detect_image_stages", _spy)

    # Apply a CH1 parameter change on image 1.
    window.sp_nuc_min_area.setValue(500)
    window._redetect_current()
    assert calls == [(res1.sample_id, True, False)]

    # Save/reload between applies: each field keeps its own applied config.
    mixed_path = tmp_path / "mixed_applied.json"
    save_session(sess, mixed_path, TCRUZI_PROFILE)
    loaded = load_session(mixed_path, TCRUZI_PROFILE)
    window._load_session_object(loaded, dirty=False)
    res1 = loaded.results[0]
    res2 = loaded.results[1]
    assert res1.applied_config is not None
    assert res2.applied_config is not None
    assert res1.applied_config.nuclei_min_area == 500
    assert res2.applied_config.nuclei_min_area == 420

    # Switch to image 2 (still analyzed with 420) and click Apply Parameters.
    window.list_images.setCurrentRow(1)
    assert window.current_result() is res2
    window._redetect_current()
    assert calls == [
        (res1.sample_id, True, False),
        (res2.sample_id, True, False),
    ]

    # Clicking Apply again on image 2 with unchanged params skips CH1/CH2.
    window._redetect_current()
    assert len(calls) == 2


def test_redetect_failed_transaction_rolls_back_configs(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(1, 45, 40, assigned=1, manual=True)],
        reviewed=True,
    )
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)
    original_cfg = sess.config
    original_min_area = original_cfg.nuclei_min_area
    window.sp_nuc_min_area.setValue(350)
    errors: list[str] = []
    seen_configs: list[int] = []
    monkeypatch.setattr(
        QMessageBox, "critical", lambda *_a, **_k: errors.append(_a[2])
    )

    def _boom(*_a, **_k):
        seen_configs.append(window.config.nuclei_min_area)
        raise RuntimeError("merge failed")

    monkeypatch.setattr(window.editor, "apply_redetection", _boom)

    window._on_redetect_current()

    assert seen_configs == [350]
    assert errors and "merge failed" in errors[0]
    assert window._dirty is False
    assert window.editor.undo() is False
    assert res.reviewed is True
    assert window.config is original_cfg
    assert sess.config is original_cfg
    assert window.editor.config is original_cfg
    assert sess.config.nuclei_min_area == original_min_area


def test_redetect_blocked_transaction_rolls_back_configs(
    window, tmp_path: Path, monkeypatch
):
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(1, 45, 40, assigned=1, manual=True)],
        reviewed=True,
    )
    sess = SessionData(root_dir=str(tmp_path), config=make_config(), results=[res])
    window._load_session_object(sess, dirty=False)
    original_cfg = sess.config
    original_min_area = original_cfg.nuclei_min_area
    window.sp_nuc_min_area.setValue(350)
    real_blocked = window.editor.is_interaction_blocked
    blocked_calls = 0

    def _blocked_on_second_check() -> bool:
        nonlocal blocked_calls
        blocked_calls += 1
        if blocked_calls >= 2:
            return True
        return bool(real_blocked())

    monkeypatch.setattr(
        window.editor, "is_interaction_blocked", _blocked_on_second_check
    )

    window._on_redetect_current()

    assert blocked_calls >= 2
    assert window._dirty is False
    assert window.editor.undo() is False
    assert res.reviewed is True
    assert window.config is original_cfg
    assert sess.config is original_cfg
    assert window.editor.config is original_cfg
    assert sess.config.nuclei_min_area == original_min_area


def test_relink_and_recalculate_use_field_config_after_reload(
    window, tmp_path: Path
):
    yy, xx = np.ogrid[:360, :360]
    ch1 = np.zeros((360, 360, 3), dtype=np.uint8)
    ch1[(xx - 120) ** 2 + (yy - 180) ** 2 <= 24**2, 2] = 200
    ch2 = np.zeros((360, 360, 3), dtype=np.uint8)
    ch2[(xx - 155) ** 2 + (yy - 180) ** 2 <= 4**2, 1] = 190
    _, set1 = _make_pair_folder(tmp_path / "f1", name="4hpi", ch1=ch1, ch2=ch2)
    _, set2 = _make_pair_folder(tmp_path / "f2", name="24hpi", ch1=ch1, ch2=ch2)

    field_cfg = make_config(max_cytoplasm_distance_px=95.0)
    global_cfg = make_config(max_cytoplasm_distance_px=10.0)
    res1 = wrap_result(analyze_image_set(set1, TCRUZI_PROFILE, field_cfg))
    res2 = wrap_result(analyze_image_set(set2, TCRUZI_PROFILE, global_cfg))
    assert res1.parasites
    assert all(p.assigned_cell_id is not None for p in res1.parasites)

    session_path = tmp_path / "mixed_assoc.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path), config=global_cfg, results=[res1, res2]
        ),
        session_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(session_path, TCRUZI_PROFILE)
    window._load_session_object(loaded, dirty=False)
    res1, res2 = loaded.results
    assert res1.applied_config is not None
    assert res2.applied_config is not None
    assert res1.applied_config.max_cytoplasm_distance_px == 95.0
    assert res2.applied_config.max_cytoplasm_distance_px == 10.0
    assert window.sp_cyto_dist.value() == pytest.approx(10.0)

    before = [p.assigned_cell_id for p in res1.parasites]
    assert window.editor.recalculate() is True
    assert [p.assigned_cell_id for p in res1.parasites] == before
    assert res1.applied_config.max_cytoplasm_distance_px == 95.0

    window._on_relink_current()
    assert [p.assigned_cell_id for p in res1.parasites] == before
    assert res1.applied_config.max_cytoplasm_distance_px == 95.0
    assert window.editor.undo() is False


def test_association_only_redetection_keeps_field_channel_config(
    window, tmp_path: Path
):
    field_cfg = make_config(
        nuclei_min_area=420,
        parasite_core_min_intensity=45.0,
        max_cytoplasm_distance_px=95.0,
    )
    res = _make_result(
        tmp_path,
        nuclei=[_nuc(1, 40, 40)],
        parasites=[_ama(3, 45, 40, assigned=1, manual=False)],
    )
    res.applied_config = field_cfg
    sess = SessionData(root_dir=str(tmp_path), config=field_cfg, results=[res])
    window._load_session_object(sess, dirty=False)
    window.editor.config = make_config(
        nuclei_min_area=999,
        parasite_core_min_intensity=75.0,
        max_cytoplasm_distance_px=10.0,
    )

    assert window.editor.apply_redetection() is True
    assert res.applied_config.nuclei_min_area == 420
    assert res.applied_config.parasite_core_min_intensity == 45.0
    assert res.applied_config.max_cytoplasm_distance_px == 10.0

    assert window.editor.undo() is True
    assert res.applied_config.nuclei_min_area == 420
    assert res.applied_config.parasite_core_min_intensity == 45.0
    assert res.applied_config.max_cytoplasm_distance_px == 95.0


def _make_multi_field_session(tmp_path: Path, count: int = 3) -> SessionData:
    results = []
    for i in range(count):
        res = _make_result(
            tmp_path,
            nuclei=[_nuc(1, 40, 40)],
            parasites=[_ama(1, 45, 40, assigned=1, manual=False)],
        )
        res.result.sample_id = f"field_{i}"
        results.append(res)
    return SessionData(root_dir=str(tmp_path), config=make_config(), results=results)


def test_exclude_and_restore_clean_field_via_toolbar(
    window, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QLabel

    called = []
    monkeypatch.setattr(
        window, "_confirm_exclude_field", lambda _r: called.append(True) or True
    )
    sess = _make_multi_field_session(tmp_path, count=2)
    window._load_session_object(sess, dirty=False)

    assert window.lbl_queue.text() == "Images (0 / 2 reviewed)"
    assert window.act_exclude_photo.text() == "Excluir foto"
    item0 = window.list_images.item(0)
    eye0 = window.list_images.itemWidget(item0).findChild(QLabel, "field_eye_icon")
    assert eye0 is not None
    assert eye0.accessibleName() == "Foto incluida"

    window.act_exclude_photo.trigger()
    assert called == []
    assert sess.results[0].excluded is True
    assert window._dirty is True
    assert window.lbl_queue.text() == "Images (0 / 1 reviewed) \u00b7 1 excluidas"
    assert window.current_index == 1
    assert item0.text().endswith("(excluida)")
    assert item0.font().strikeOut() is True
    row0 = window.list_images.itemWidget(item0)
    name0 = row0.findChild(QLabel, "field_name_label")
    assert name0 is not None and name0.text().endswith("(excluida)")
    assert name0.font().strikeOut() is True
    eye0 = row0.findChild(QLabel, "field_eye_icon")
    assert eye0.accessibleName() == "Foto excluida"

    window.list_images.setCurrentRow(0)
    assert window.act_exclude_photo.text() == "Restaurar foto"
    assert window.btn_restore_excluded.isVisibleTo(window) is True
    window.act_exclude_photo.trigger()
    assert called == []
    assert sess.results[0].excluded is False
    assert window.lbl_queue.text() == "Images (0 / 2 reviewed)"
    assert "(excluida)" not in item0.text()
    assert item0.font().strikeOut() is False
    eye0 = window.list_images.itemWidget(item0).findChild(QLabel, "field_eye_icon")
    assert eye0.accessibleName() == "Foto incluida"
    assert window.act_exclude_photo.text() == "Excluir foto"


def test_exclude_edited_field_requires_confirmation(
    window, tmp_path: Path, monkeypatch
):
    sess = _make_multi_field_session(tmp_path, count=2)
    res0 = sess.results[0]
    from biocounter.review.state import ReviewState
    res0.review_state = ReviewState(TCRUZI_PROFILE)
    res0.review_state.pending_edits = 1
    window._load_session_object(sess, dirty=False)

    calls = []
    monkeypatch.setattr(
        window, "_confirm_exclude_field", lambda r: calls.append(r.sample_id) or False
    )
    window.act_exclude_photo.trigger()
    assert calls == [res0.sample_id]
    assert res0.excluded is False
    assert res0.review_state.pending_edits == 1

    monkeypatch.setattr(
        window, "_confirm_exclude_field", lambda r: calls.append(r.sample_id) or True
    )
    window.act_exclude_photo.trigger()
    assert len(calls) == 2
    assert res0.excluded is True
    assert res0.review_state.pending_edits == 1

    # Restoring never asks confirmation.
    window.list_images.setCurrentRow(0)
    window.btn_restore_excluded.click()
    assert len(calls) == 2
    assert res0.excluded is False


def test_context_menu_exclude_and_restore_action(
    window, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QMenu

    captured = []

    class FakeMenu:
        def __init__(self, _parent=None):
            self._actions = []

        def addAction(self, text):
            class FakeAction:
                def __init__(self, label):
                    self._label = label
                    self._cb = None
                    self.triggered = self

                def text(self):
                    return self._label

                def connect(self, cb):
                    self._cb = cb

                def trigger(self):
                    if self._cb is not None:
                        self._cb()

            act = FakeAction(text)
            self._actions.append(act)
            return act

        def actions(self):
            return self._actions

        def exec(self, _pos):
            captured.append([a.text() for a in self._actions])
            if self._actions:
                self._actions[0].trigger()
            return self._actions[0] if self._actions else None

    monkeypatch.setattr("biocounter.ui.gui.QMenu", FakeMenu)
    sess = _make_multi_field_session(tmp_path, count=2)
    window._load_session_object(sess, dirty=False)

    pos = window.list_images.visualItemRect(window.list_images.item(0)).center()
    window._on_image_list_context_menu(pos)
    assert captured[-1] == ["Excluir foto"]
    assert sess.results[0].excluded is True

    window._on_image_list_context_menu(pos)
    assert captured[-1] == ["Restaurar foto"]
    assert sess.results[0].excluded is False


def test_excluded_field_is_read_only_and_restore_resumes_auto_timer(
    window, tmp_path: Path, monkeypatch
):
    sess = _make_multi_field_session(tmp_path, count=2)
    res0 = sess.results[0]
    from biocounter.review.state import ReviewState
    state0 = ReviewState(TCRUZI_PROFILE)
    res0.review_state = state0
    state0.pending_edits = 2
    state0.locked_targets.add(1)
    res0.excluded = True
    window._load_session_object(sess, dirty=False)

    # Session load selects first included field (row 1).
    assert window.current_index == 1

    # Direct click on excluded row loads read-only view.
    window.list_images.setCurrentRow(0)
    assert window.current_index == 0
    assert "Foto excluida" in window.lbl_stats_banner.text()
    assert window.btn_restore_excluded.isVisibleTo(window) is True
    assert window.chk_reviewed.isEnabled() is False
    assert window.editor._field_excluded is True

    # Mutating paths are blocked and leave ReviewState intact.
    window.editor._dispatch("tool:add_target")
    assert window.editor._tool == "review"
    window.editor._dispatch("discard")
    assert window.editor.recalculate() is False
    assert window.editor.relink_current() is False
    assert window.editor.apply_redetection() is False
    assert window.editor.undo() is False
    window.editor._schedule_auto(10)
    assert window.editor._auto_timer.isActive() is False
    assert res0.review_state.pending_edits == 2
    assert 1 in res0.review_state.locked_targets
    monkeypatch.setattr(
        "biocounter.ui.gui.detect_image_stages",
        lambda *_a, **_k: (_ for _ in ()).throw(
            AssertionError("redetect should be blocked while excluded")
        ),
    )
    window._on_redetect_current()
    window._redetect_current()
    assert res0.review_state.pending_edits == 2

    # Restore preserves exact state and resumes auto-recalc timer.
    window.editor._auto_enabled = True
    window.btn_restore_excluded.click()
    assert res0.excluded is False
    assert res0.review_state.pending_edits == 2
    assert 1 in res0.review_state.locked_targets
    assert window.chk_reviewed.isEnabled() is True
    assert window.editor._auto_timer.isActive() is True
    window.editor._auto_timer.stop()


def test_navigation_skips_excluded_and_all_excluded_stays_readonly(
    window, tmp_path: Path
):
    sess = _make_multi_field_session(tmp_path, count=4)
    sess.results[1].excluded = True
    window._load_session_object(sess, dirty=False)

    assert window.current_index == 0
    window._step_image(1)
    assert window.current_index == 2
    window._step_image(-1)
    assert window.current_index == 0

    window._on_mark_reviewed_and_next()
    assert sess.results[0].reviewed is True
    assert window.current_index == 2

    # Mark reviewed on excluded row is ignored.
    window.list_images.setCurrentRow(1)
    window._on_mark_reviewed_and_next()
    assert sess.results[1].reviewed is False

    # Excluding current advances to next included, then falls back to prev, then stays.
    window.list_images.setCurrentRow(2)
    window.act_exclude_photo.trigger()
    assert window.current_index == 3
    window.act_exclude_photo.trigger()
    assert window.current_index == 0
    window.act_exclude_photo.trigger()
    assert window.current_index == 0
    assert all(r.excluded for r in sess.results)
    assert window.editor._field_excluded is True


def test_export_filters_excluded_and_blocks_all_excluded(
    window, tmp_path: Path, monkeypatch
):
    from PySide6.QtWidgets import QFileDialog

    sess = _make_multi_field_session(tmp_path, count=2)
    sess.results[0].excluded = True
    window._load_session_object(sess, dirty=False)

    captured_results = []

    class DummyWorker:
        def __init__(self, results, *_args, **_kwargs):
            captured_results.extend(results)
            self.finished_export = self
            self.failed = self
            self.finished = self

        def connect(self, _cb):
            return None

        def isFinished(self):
            return True

        def start(self):
            return None
    monkeypatch.setattr("biocounter.ui.gui.ExcelExportWorker", DummyWorker)
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a, **_kw: (str(tmp_path / "out.xlsx"), "Excel (*.xlsx)"),
    )
    monkeypatch.setattr(QMessageBox, "question", lambda *_a, **_kw: QMessageBox.No)
    window._on_export_excel()
    assert [r.sample_id for r in captured_results] == [sess.results[1].sample_id]
    window._worker = None

    # All excluded: info dialog, no file dialog, no worker.
    sess.results[1].excluded = True
    info_calls = []
    monkeypatch.setattr(
        QMessageBox,
        "information",
        lambda _p, _t, text: info_calls.append(text),
    )
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_a, **_kw: (_ for _ in ()).throw(AssertionError("should not open")),
    )
    window._on_export_excel()
    assert any("No hay fotos incluidas para exportar" in t for t in info_calls)


def test_gui_session_save_load_preserves_excluded_v5(window, tmp_path: Path):
    sess = _make_multi_field_session(tmp_path, count=2)
    sess.results[0].excluded = True
    session_path = tmp_path / "excluded_v5.json"
    save_session(sess, session_path, TCRUZI_PROFILE)

    loaded = load_session(session_path, TCRUZI_PROFILE)
    assert loaded.results[0].excluded is True
    assert loaded.results[1].excluded is False
    window._load_session_object(loaded, dirty=False)
    assert window.current_index == 1
    assert window.lbl_queue.text() == "Images (0 / 1 reviewed) \u00b7 1 excluidas"


def test_autosave_persists_excluded_state(window, tmp_path: Path):
    sess = _make_multi_field_session(tmp_path, count=2)
    window._load_session_object(sess, dirty=False)
    window.act_exclude_photo.trigger()
    assert window._dirty is True

    saved = window._on_autosave()
    assert saved is not None
    loaded = load_session(saved, TCRUZI_PROFILE)
    assert loaded.results[0].excluded is True
    assert loaded.results[1].excluded is False

