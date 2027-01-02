"""End-to-end Qt regression tests for the production review editor.

Drives the real ``BiocounterMainWindow`` shell through its editor controls, real
mouse/keyboard canvas gestures and radial menu widgets. Assertions read the
per-field analysis results (nuclei/parasites/stats) rather than private state.
"""

from __future__ import annotations

import ctypes
import math
import os
import time
from ctypes import wintypes
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, QSettings, Qt
from PySide6.QtGui import QCursor, QKeyEvent, QMouseEvent, QWheelEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QLabel,
    QMessageBox,
    QPushButton,
    QWidget,
)

import biocounter.ui.editor as review_editor_module
from biocounter.profiles.tcruzi import ui as palette
from biocounter.profiles.tcruzi.association import compute_stats
from _config_helpers import make_config
from _model_helpers import make_host, make_target
from biocounter.core.geometry import rasterize_nuclei_labels
from biocounter.core.models import HostObject, TargetObject
from biocounter.core.storage import result_to_dict
from biocounter.core.api import StageDetections
from biocounter.ui.gui import BiocounterMainWindow
from biocounter.review.api import ReviewedField, ReviewState
from biocounter.review.session import SessionData
from biocounter.review.storage import load_session, save_session
from biocounter.ui.canvas import ContourCanvas
from biocounter.ui.editor import ReviewEditor
from biocounter.ui.radial import RadialMenu
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from tests._field_helpers import make_field


WIDTH = 520
HEIGHT = 360


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    app = QApplication.instance() or QApplication([])
    yield app


def _nucleus(nid: int, x: float, y: float, radius: float = 24.0) -> HostObject:
    return make_host(
        id=nid,
        x=float(x),
        y=float(y),
        area=int(round(np.pi * radius * radius)),
        equiv_radius=float(radius),
        solidity=1.0,
        mean_intensity=180.0,
        touches_border=False,
        manual=False,
        border_state="in",
    )


def _parasite(
    pid: int,
    x: float,
    y: float,
    kind: str = "amastigote",
    owner: int | None = None,
) -> TargetObject:
    flagellated = kind == "trypomastigote"
    target = make_target(
        id=pid,
        x=float(x),
        y=float(y),
        class_id="amastigote",
        core_area=30,
        peak_intensity=180.0,
        tail_length=6.0,
        aspect_ratio=1.1,
        solidity=0.95,
        assigned_cell_id=None if flagellated else owner,
        distance_to_nucleus=None,
        uncertain=False,
        manual=owner is not None or kind != "amastigote",
    )
    target.flagellated = flagellated
    return target


def _write_image(path: Path, value: int) -> Path:
    Image.fromarray(np.full((HEIGHT, WIDTH, 3), value, dtype=np.uint8)).save(path)
    return path


def _make_field(tmp_path: Path, sample_id: str, background: int = 30) -> ReviewedField:
    """Two identical-geometry synthetic fields with known deterministic counts.

    Nuclei: #1 (90,90) r24, #2 (240,90) r24, #3 (420,260) r20.
    Parasites: #1 ama owned by #1, #2 ama owned by #1, #3 trypo, #4 extracellular.
    Counts: 3 cells (1 infected with 2 amas), 2 amas, 1 trypo, 1 extracellular.
    """
    ch1 = _write_image(tmp_path / f"{sample_id}_ch1.png", background)
    ch2 = _write_image(tmp_path / f"{sample_id}_ch2.png", background + 20)
    nuclei = [
        _nucleus(1, 90.0, 90.0),
        _nucleus(2, 240.0, 90.0),
        _nucleus(3, 420.0, 260.0, radius=20.0),
    ]
    parasites = [
        _parasite(1, 102.0, 94.0, owner=1),
        _parasite(2, 78.0, 98.0, owner=1),
        _parasite(3, 180.0, 230.0, kind="trypomastigote"),
        _parasite(4, 470.0, 60.0, kind="extracellular"),
    ]
    return make_field(
        sample_id=sample_id,
        condition="synthetic",
        field_label="synthetic",
        field_number=1,
        timepoint="0hpi",
        ch1_path=ch1,
        ch2_path=ch2,
        hosts=nuclei,
        targets=parasites,
        border_hosts=[],
        stats=compute_stats(nuclei, parasites),
        image_width=WIDTH,
        image_height=HEIGHT,
        applied_config=make_config(),
        reviewed=False,
        review_state=ReviewState(TCRUZI_PROFILE),
    )


def _make_session(tmp_path: Path) -> SessionData:
    return SessionData(
        root_dir=str(tmp_path),
        config=make_config(),
        results=[
            _make_field(tmp_path, "field-A", 30),
            _make_field(tmp_path, "field-B", 45),
        ],
    )


def _make_window(
    tmp_path: Path,
    qapp,
    *,
    session: SessionData | None = None,
) -> BiocounterMainWindow:
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = BiocounterMainWindow(
        settings=settings,
        autosave_dir=tmp_path / "autosave",
        profile=TCRUZI_PROFILE,
        discover_fn=lambda _root: [],
    )
    # The production shell adds a queue and inspector panel around the editor;
    # keep enough viewport area for edge/lens and cursor hit-testing coverage.
    win.resize(1600, 1000)
    win.show()
    qapp.processEvents()
    win._load_session_object(
        session if session is not None else _make_session(tmp_path),
        dirty=False,
    )
    qapp.processEvents()
    win.editor.fit_view()
    qapp.processEvents()
    win.editor.act_auto.setChecked(False)
    qapp.processEvents()
    return win


def _close_window(win: BiocounterMainWindow, qapp) -> None:
    win._autosave_timer.stop()
    win.editor.stop()
    win.close()
    qapp.processEvents()


def _button(win: BiocounterMainWindow, name: str) -> QPushButton:
    button = win.findChild(QPushButton, name)
    assert button is not None, f"missing host control {name!r}"
    return button


_TOOL_KEYS = {
    "review": (Qt.Key_R, Qt.ShiftModifier),
    "edit": (Qt.Key_N, Qt.NoModifier),
    "add_amastigote": (Qt.Key_A, Qt.NoModifier),
    "add_trypomastigote": (Qt.Key_T, Qt.NoModifier),
    "add_extracellular": (Qt.Key_6, Qt.NoModifier),
    "assign": (Qt.Key_G, Qt.NoModifier),
}
_ACTION_KEYS = {
    "exclude": (Qt.Key_E, Qt.NoModifier),
    "discard": (Qt.Key_D, Qt.NoModifier),
    "lock": (Qt.Key_K, Qt.NoModifier),
    "unassign": (Qt.Key_G, Qt.ShiftModifier),
    "delete": (Qt.Key_Delete, Qt.NoModifier),
}


def _tool_target_text(win: BiocounterMainWindow) -> str:
    return _visible_text(win, "review_tool_target")


def _open_radial_for_selection(win, canvas, qapp, target_kind: str) -> None:
    selection = canvas.selection
    assert selection is not None, "no selected target for radial action"
    result = win.current_result()
    if selection[0] == "nucleus":
        item = next(
            (n for n in (*result.nuclei, *result.border_nuclei) if n.id == selection[1]),
            None,
        )
    else:
        item = next((p for p in result.parasites if p.id == selection[1]), None)
    assert item is not None, f"selected {selection!r} is not in the current result"
    _scene_click(canvas, item.x, item.y, qapp, button=Qt.RightButton)
    chooser = _visible_widgets(win, QPushButton, f"review_radial_choose_{target_kind}")
    if chooser:
        QTest.mouseClick(chooser[0], Qt.LeftButton)
        qapp.processEvents()


def _tool(win: BiocounterMainWindow, tool: str, qapp) -> None:
    canvas = _canvas(win)
    if tool in {"move_parasite", "draw_territory"}:
        target_kind = "parasite" if tool == "move_parasite" else "nucleus"
        _open_radial_for_selection(win, canvas, qapp, target_kind)
        _click_radial(
            win,
            "review_radial_move_parasite"
            if tool == "move_parasite"
            else "review_radial_draw_territory",
            qapp,
        )
        return
    key, modifier = _TOOL_KEYS[tool]
    canvas.setFocus()
    QTest.keyClick(canvas, key, modifier)
    qapp.processEvents()


def _apply_action(win: BiocounterMainWindow, action: str, qapp) -> None:
    canvas = _canvas(win)
    if action.startswith("reclassify_"):
        _open_radial_for_selection(win, canvas, qapp, "parasite")
        _click_radial(win, f"review_radial_{action}", qapp)
        return
    key, modifier = _ACTION_KEYS[action]
    canvas.setFocus()
    QTest.keyClick(canvas, key, modifier)
    qapp.processEvents()


def _view_pos(canvas, x: float, y: float):
    return canvas.mapFromScene(QPointF(float(x), float(y)))


def _scene_click(canvas, x: float, y: float, qapp, *, button=Qt.LeftButton, modifier=Qt.NoModifier) -> None:
    QTest.mouseClick(canvas.viewport(), button, modifier, _view_pos(canvas, x, y))
    qapp.processEvents()


def _scene_drag(canvas, x1: float, y1: float, x2: float, y2: float, qapp) -> None:
    viewport = canvas.viewport()
    start = _view_pos(canvas, x1, y1)
    end = _view_pos(canvas, x2, y2)
    QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
    qapp.processEvents()
    QTest.mouseMove(viewport, end)
    qapp.processEvents()
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, end)
    qapp.processEvents()


def _wheel(canvas, view_pos: QPointF, angle_delta: int, qapp) -> None:
    """Send a real QWheelEvent to the viewport at an explicit view position."""
    viewport = canvas.viewport()
    event = QWheelEvent(
        view_pos,
        QPointF(viewport.mapToGlobal(view_pos.toPoint())),
        QPoint(0, 0),
        QPoint(0, int(angle_delta)),
        Qt.NoButton,
        Qt.NoModifier,
        Qt.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(viewport, event)
    qapp.processEvents()


def _assert_scene_anchor(canvas, view_pos: QPointF, scene_pt: QPointF, tol: float = 1.5) -> None:
    moved = canvas.mapFromScene(scene_pt)
    drift = math.hypot(moved.x() - view_pos.x(), moved.y() - view_pos.y())
    assert drift <= tol, f"wheel zoom drifted scene anchor by {drift:.2f} viewport px"


def _select_field(win: BiocounterMainWindow, index: int, qapp) -> None:
    assert 0 <= index < win.list_images.count()
    win.list_images.setCurrentRow(index)
    qapp.processEvents()
    win.editor.fit_view()
    qapp.processEvents()


def _recalculate(win: BiocounterMainWindow, qapp) -> None:
    win.editor.act_recalculate.trigger()
    qapp.processEvents()


def _undo(win: BiocounterMainWindow, qapp) -> None:
    QTest.mouseClick(_button(win, "review_undo"), Qt.LeftButton)
    qapp.processEvents()


def _canvas(win: BiocounterMainWindow) -> ContourCanvas:
    editor = win.editor
    assert isinstance(editor, ReviewEditor), f"editor seam is {type(editor)!r}"
    canvas = editor.canvas
    assert isinstance(canvas, ContourCanvas)
    assert canvas.objectName() == "review_canvas"
    return canvas


def _select_parasite(win: BiocounterMainWindow, pid: int, qapp) -> None:
    _tool(win, "review", qapp)
    canvas = _canvas(win)
    parasite = next(p for p in win.current_result().parasites if p.id == pid)
    _scene_click(canvas, parasite.x, parasite.y, qapp)
    chooser = _visible_widgets(win, QPushButton, "review_radial_choose_parasite")
    if chooser:
        QTest.mouseClick(chooser[0], Qt.LeftButton)
        qapp.processEvents()
    assert canvas.selection == ("parasite", pid), f"expected parasite #{pid}, got {canvas.selection!r}"


def _select_nucleus(win: BiocounterMainWindow, nid: int, qapp) -> None:
    _tool(win, "review", qapp)
    canvas = _canvas(win)
    nucleus = next(n for n in win.current_result().nuclei if n.id == nid)
    _scene_click(canvas, nucleus.x, nucleus.y, qapp, modifier=Qt.ShiftModifier)
    assert canvas.selection == ("nucleus", nid), f"expected nucleus #{nid}, got {canvas.selection!r}"


def test_field_isolation_discard_and_undo_are_per_field(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        field_a, field_b = win.session.results[0], win.session.results[1]
        assert field_a.stats.n_tripos == 1
        assert field_b.stats.n_tripos == 1
        assert field_b.stats.n_extracellular == 1

        b_before = result_to_dict(field_b.result)
        b_stats = field_b.stats.to_dict()

        # Edit field A: discard its trypomastigote via the real host controls.
        _select_parasite(win, 3, qapp)
        _apply_action(win, "discard", qapp)
        assert field_a.stats.n_tripos == 0
        # A's edit must not leak into field B at all.
        assert result_to_dict(field_b.result) == b_before
        assert field_b.stats.to_dict() == b_stats

        # Switch to field B and discard its extracellular parasite.
        _select_field(win, 1, qapp)
        assert win.current_result() is field_b
        _select_parasite(win, 4, qapp)
        _apply_action(win, "discard", qapp)
        assert field_b.stats.n_extracellular == 0
        assert field_b.stats.n_tripos == 1
        # Field A keeps its own edit untouched.
        assert field_a.stats.n_tripos == 0

        # Undo on B restores only B; A's pending edit survives.
        _undo(win, qapp)
        assert field_b.stats.n_extracellular == 1
        assert field_a.stats.n_tripos == 0

        # Back on A, its own undo restores the trypomastigote.
        _select_field(win, 0, qapp)
        assert win.current_result() is field_a
        _undo(win, qapp)
        assert field_a.stats.n_tripos == 1
        assert field_b.stats.n_extracellular == 1
        assert field_b.stats.to_dict() == b_stats
    finally:
        _close_window(win, qapp)


def test_nucleus_tool_draws_closes_and_edits_contour(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        initial_ids = {n.id for n in result.nuclei}
        initial_cells = result.stats.n_cells_total

        QTest.keyClick(canvas, Qt.Key_N)
        qapp.processEvents()
        existing = next(n for n in result.nuclei if n.id == 1)
        _scene_click(canvas, existing.x, existing.y, qapp)
        assert canvas.selection == ("nucleus", 1) and not canvas.has_gesture

        # An arbitrary quadrilateral, through the canvas command.
        canvas.command_requested.emit(
            "draw_nucleus",
            [(200.0, 270.0), (270.0, 270.0), (270.0, 330.0), (200.0, 330.0)],
        )
        qapp.processEvents()
        assert "nuclei (n)" in _tool_target_text(win).lower()

        new_ids = {n.id for n in result.nuclei} - initial_ids
        assert len(new_ids) == 1
        new_id = new_ids.pop()
        nucleus = next(n for n in result.nuclei if n.id == new_id)
        assert nucleus.manual
        assert nucleus.contour_xy is not None and len(nucleus.contour_xy) == 4
        assert abs(nucleus.x - 235.0) <= 3.0
        assert abs(nucleus.y - 300.0) <= 3.0
        assert nucleus.area > 1000
        assert result.stats.n_cells_total == initial_cells + 1
        assert result.stats.n_cells_uninfected == 3

        _tool(win, "edit", qapp)
        _scene_click(canvas, nucleus.x, nucleus.y, qapp)
        assert canvas.selection == ("nucleus", new_id) and not canvas.has_gesture

        before_contour = [(float(px), float(py)) for px, py in nucleus.contour_xy]
        before_center = (nucleus.x, nucleus.y, nucleus.area)
        vx, vy = min(before_contour, key=lambda p: (p[0] - 200.0) ** 2 + (p[1] - 270.0) ** 2)
        _scene_drag(canvas, vx, vy, 182.0, 252.0, qapp)

        after_contour = [(float(px), float(py)) for px, py in nucleus.contour_xy]
        assert after_contour != before_contour
        assert min(
            (px - 182.0) ** 2 + (py - 252.0) ** 2 for px, py in after_contour
        ) <= 4.0
        assert (nucleus.x, nucleus.y, nucleus.area) != before_center
        assert result.stats.n_cells_total == initial_cells + 1
        assert "nuclei (n)" in _tool_target_text(win).lower()
        assert canvas.selection == ("nucleus", new_id)
        QTest.mouseMove(canvas.viewport(), _view_pos(canvas, 182.0, 252.0))
        QTest.keyClick(canvas, Qt.Key_X)
        qapp.processEvents()
        assert len(nucleus.contour_xy) == 3
        assert result.stats.n_cells_total == initial_cells + 1

        QTest.mousePress(
            canvas.viewport(), Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 350, 260)
        )
        QTest.mouseMove(canvas.viewport(), _view_pos(canvas, 390, 285))
        assert canvas.has_gesture
        QTest.keyClick(canvas, Qt.Key_Escape)
        QTest.mouseRelease(
            canvas.viewport(), Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 390, 285)
        )
        qapp.processEvents()
        assert not canvas.has_gesture
        assert {n.id for n in result.nuclei} == initial_ids | {new_id}
    finally:
        _close_window(win, qapp)


def test_zoom_in_and_out_keep_the_image_fixed_under_the_cursor(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        canvas = _canvas(win)
        pointer = QPointF(_view_pos(canvas, 95, 78))
        for delta in (-120, 120, 120, 120, -120):
            anchor = canvas.mapToScene(pointer.toPoint())
            scale = canvas.transform().m11()
            _wheel(canvas, pointer, delta, qapp)
            assert (canvas.transform().m11() - scale) * delta > 0
            _assert_scene_anchor(canvas, pointer, anchor)
    finally:
        _close_window(win, qapp)


def test_add_three_kinds_reclassify_and_move(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        assert result.stats.n_tripos == 1
        assert result.stats.n_extracellular == 1
        assert result.stats.n_amas == 2

        # Add a trypomastigote.
        _tool(win, "add_trypomastigote", qapp)
        _scene_click(canvas, 320, 300, qapp)
        tripo = max(result.parasites, key=lambda p: p.id)
        assert tripo.kind == "amastigote" and tripo.flagellated is True
        assert tripo.manual
        assert abs(tripo.x - 320.0) <= 2.0 and abs(tripo.y - 300.0) <= 2.0
        assert result.stats.n_tripos == 2

        # Add a non-flagellated (derived extracellular) parasite.
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 400, 340, qapp)
        extra = max(result.parasites, key=lambda p: p.id)
        assert extra.kind == "amastigote" and not extra.flagellated and extra.assigned_cell_id is None
        assert extra.manual
        assert result.stats.n_extracellular == 2

        # Add an amastigote, then assign it to nucleus #2 through the assign tool.
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 300, 280, qapp)
        ama = max(result.parasites, key=lambda p: p.id)
        assert ama.kind == "amastigote"
        assert ama.manual
        assert ama.assigned_cell_id is None
        _select_parasite(win, ama.id, qapp)
        _tool(win, "assign", qapp)
        _scene_click(canvas, 240, 90, qapp)
        assert ama.assigned_cell_id == 2
        assert result.stats.n_amas == 3
        assert result.stats.per_host_counts[2] == 1
        assert result.stats.n_cells_1_ama == 1
        assert result.stats.n_cells_2plus_ama == 1

        # Reclassify the added trypomastigote -> amastigote (non-flag) -> trypomastigote.
        _select_parasite(win, tripo.id, qapp)
        _apply_action(win, "reclassify_amastigote", qapp)
        assert tripo.kind == "amastigote" and not tripo.flagellated
        assert result.stats.n_tripos == 1
        assert result.stats.n_extracellular == 3
        _apply_action(win, "reclassify_trypomastigote", qapp)
        assert tripo.kind == "amastigote" and tripo.flagellated is True
        assert result.stats.n_tripos == 2
        assert result.stats.n_extracellular == 2

        # Move a selected parasite through the move tool (centroid updates, stats stay).
        _select_parasite(win, extra.id, qapp)
        _tool(win, "move_parasite", qapp)
        _scene_click(canvas, 450, 120, qapp)
        assert abs(extra.x - 450.0) <= 2.0 and abs(extra.y - 120.0) <= 2.0
        assert extra.manual
        assert extra.kind == "amastigote" and not extra.flagellated and extra.assigned_cell_id is None
        assert result.stats.n_extracellular == 2
        assert result.stats.n_amas == 3
    finally:
        _close_window(win, qapp)


def test_manual_override_and_unassign_survive_recalculation(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        p1 = next(p for p in result.parasites if p.id == 1)
        p2 = next(p for p in result.parasites if p.id == 2)
        assert p1.assigned_cell_id == 1 and p2.assigned_cell_id == 1
        assert result.stats.per_host_counts[1] == 2

        # Move p1's ownership manually to nucleus #2 (far from its position).
        _select_parasite(win, 1, qapp)
        _tool(win, "assign", qapp)
        _scene_click(canvas, 240, 90, qapp)
        assert p1.assigned_cell_id == 2
        assert result.stats.per_host_counts[1] == 1
        assert result.stats.per_host_counts[2] == 1
        assert result.stats.n_cells_1_ama == 2
        assert result.stats.n_cells_2plus_ama == 0

        _apply_action(win, "lock", qapp)
        _apply_action(win, "lock", qapp)

        # Recalculate: manual owner survives even though p1 sits inside nucleus #1.
        _recalculate(win, qapp)
        assert p1.assigned_cell_id == 2
        assert p2.assigned_cell_id == 1
        assert result.stats.per_host_counts[1] == 1
        assert result.stats.per_host_counts[2] == 1
        assert result.stats.n_amas == 2
        assert result.stats.n_cells_1_ama == 2
        assert result.stats.n_cells_2plus_ama == 0
        assert result.stats.n_cells_infected == 2

        # Explicit unassign keeps amastigote kind/absence and removes it from counts.
        _select_parasite(win, 1, qapp)
        _apply_action(win, "unassign", qapp)
        assert p1.kind == "amastigote"
        assert p1.assigned_cell_id is None
        assert p1.count_state == "unassigned_manual"
        assert result.stats.n_amas == 1
        assert result.stats.n_extracellular == 2
        assert result.stats.per_host_counts.get(1) == 1
        assert result.stats.per_host_counts.get(2, 0) == 0

        # Recalculate must not auto-reassign the manually unassigned parasite.
        _recalculate(win, qapp)
        assert p1.kind == "amastigote"
        assert p1.assigned_cell_id is None
        assert p1.count_state == "unassigned_manual"
        assert result.stats.n_amas == 1
        assert result.stats.n_extracellular == 2
        assert result.stats.n_cells_total == 3
        assert result.stats.per_host_counts.get(1) == 1
        assert result.stats.n_cells_infected == 1
    finally:
        _close_window(win, qapp)


def test_assign_extracellular_via_radial_key_and_undo(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        p4 = next(p for p in result.parasites if p.id == 4)
        n2 = next(n for n in result.nuclei if n.id == 2)
        assert p4.kind == "amastigote" and not p4.flagellated and p4.assigned_cell_id is None
        assert result.stats.n_amas == 2
        assert result.stats.n_extracellular == 1
        assert result.stats.n_total_parasites == 3
        base_stats = result.stats.to_dict()
        base_pending = state.pending_edits

        _select_parasite(win, 4, qapp)
        _scene_click(canvas, p4.x, p4.y, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_assign")
        assert _visible_widgets(win, QPushButton, "review_radial_unassign")
        _click_radial(win, "review_radial_assign", qapp)
        _scene_click(canvas, n2.x, n2.y, qapp)
        p4 = next(p for p in result.parasites if p.id == 4)
        assert p4.kind == "amastigote"
        assert p4.assigned_cell_id == 2
        assert p4.manual is True
        assert p4.count_state is None
        assert result.stats.n_amas == 3
        assert result.stats.n_extracellular == 0
        assert result.stats.n_total_parasites == 4
        assert result.stats.per_host_counts[2] == 1
        assert state.pending_edits == base_pending + 1

        _ctrl_z(win, qapp)
        p4 = next(p for p in result.parasites if p.id == 4)
        assert p4.kind == "amastigote" and not p4.flagellated
        assert p4.assigned_cell_id is None
        assert result.stats.to_dict() == base_stats
        assert _review_state(win).pending_edits == base_pending

        _select_parasite(win, 4, qapp)
        _tool(win, "assign", qapp)
        _scene_click(canvas, n2.x, n2.y, qapp)
        p4 = next(p for p in result.parasites if p.id == 4)
        assert p4.kind == "amastigote"
        assert p4.assigned_cell_id == 2
        _recalculate(win, qapp)
        p4 = next(p for p in result.parasites if p.id == 4)
        assert p4.kind == "amastigote"
        assert p4.assigned_cell_id == 2
        assert result.stats.n_amas == 3
        assert result.stats.n_extracellular == 0
        assert result.stats.per_host_counts[2] == 1
        assert 4 in _review_state(win).manual_kind_targets
        assert 4 in _review_state(win).explicit_owner_targets
    finally:
        _close_window(win, qapp)


def test_lasso_group_assign_converts_extracellular_and_undo_restores(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 300, 160, qapp)
        extra = max(result.parasites, key=lambda p: p.id)
        assert extra.kind == "amastigote" and not extra.flagellated and extra.assigned_cell_id is None
        [ama_id] = _add_amas(win, canvas, qapp, ((340, 170),))
        ama = next(p for p in result.parasites if p.id == ama_id)
        assert ama.kind == "amastigote" and ama.assigned_cell_id is None
        state = _review_state(win)
        assert result.stats.n_amas == 2
        assert result.stats.n_extracellular == 3
        base_stats = result.stats.to_dict()
        base_pending = state.pending_edits
        base_manual_kind = set(state.manual_kind_targets)

        _lasso_scene(canvas, qapp, _LASSO_CLUSTER)
        group = canvas.lasso_selection
        assert set(group) == {
            ("parasite", extra.id),
            ("parasite", ama.id),
        }
        assert _lasso_count_text(win) == "2 marks"

        _scene_click(canvas, 320, 300, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_assign")
        assert _visible_widgets(win, QPushButton, "review_radial_unassign")
        _click_radial(win, "review_radial_assign", qapp)
        _scene_click(canvas, 240, 90, qapp)
        extra = next(p for p in result.parasites if p.id == extra.id)
        ama = next(p for p in result.parasites if p.id == ama.id)
        assert extra.kind == "amastigote" and extra.assigned_cell_id == 2
        assert ama.kind == "amastigote" and ama.assigned_cell_id == 2
        assert result.stats.n_amas == 4
        assert result.stats.n_extracellular == 1
        assert result.stats.per_host_counts[2] == 2
        assert state.pending_edits == base_pending + 1
        assert extra.id in state.manual_kind_targets
        assert ama.id in state.manual_kind_targets

        _ctrl_z(win, qapp)
        extra = next(p for p in result.parasites if p.id == extra.id)
        ama = next(p for p in result.parasites if p.id == ama.id)
        assert extra.kind == "amastigote" and not extra.flagellated and extra.assigned_cell_id is None
        assert ama.kind == "amastigote" and ama.assigned_cell_id is None
        assert result.stats.to_dict() == base_stats
        restored_state = _review_state(win)
        assert restored_state.pending_edits == base_pending
        assert restored_state.manual_kind_targets == base_manual_kind
    finally:
        _close_window(win, qapp)


def test_manual_class_survives_without_explicit_owner(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 90, 75, qapp)
        ama = max(result.parasites, key=lambda parasite: parasite.id)
        _recalculate(win, qapp)
        assert ama.assigned_cell_id == 1

        _select_parasite(win, ama.id, qapp)
        _tool(win, "move_parasite", qapp)
        _scene_click(canvas, 240, 90, qapp)
        _recalculate(win, qapp)
        assert ama.assigned_cell_id == 2
        assert result.stats.per_host_counts[2] == 1

        _select_nucleus(win, 2, qapp)
        _apply_action(win, "lock", qapp)
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 240, 110, qapp)
        newcomer = max(result.parasites, key=lambda parasite: parasite.id)
        _recalculate(win, qapp)
        assert newcomer.kind == "amastigote"
        assert newcomer.assigned_cell_id is None
        assert result.stats.per_host_counts[2] == 1

        _select_nucleus(win, 2, qapp)
        _apply_action(win, "lock", qapp)
        _select_parasite(win, ama.id, qapp)
        _tool(win, "move_parasite", qapp)
        _scene_click(canvas, 30, 300, qapp)
        _recalculate(win, qapp)
        assert ama.kind == "amastigote"
        assert ama.assigned_cell_id is None
        assert result.stats.n_extracellular == 2
    finally:
        _close_window(win, qapp)


def test_explicit_assignment_preserved_through_move_and_host_discard(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        canvas = _canvas(win)
        result = win.current_result()
        _select_parasite(win, 3, qapp)
        _apply_action(win, "reclassify_amastigote", qapp)
        _tool(win, "assign", qapp)
        _scene_click(canvas, 240, 90, qapp)
        _tool(win, "move_parasite", qapp)
        _scene_click(canvas, 90, 72, qapp)
        _recalculate(win, qapp)
        corrected = next(p for p in result.parasites if p.id == 3)
        assert (corrected.x, corrected.y) == pytest.approx((90, 72), abs=1.0)
        assert corrected.kind == "amastigote" and corrected.assigned_cell_id == 2
        assert result.stats.per_host_counts[2] == 1

        _select_nucleus(win, 2, qapp)
        _apply_action(win, "discard", qapp)
        _recalculate(win, qapp)
        assert corrected.assigned_cell_id == 2
        assert result.stats.n_amas == 2  # The discarded host cannot contribute or force a relink.
        _select_nucleus(win, 2, qapp)
        _apply_action(win, "discard", qapp)
        _recalculate(win, qapp)
        assert corrected.assigned_cell_id == 2
        assert result.stats.per_host_counts[2] == 1 and result.stats.n_amas == 3
    finally:
        _close_window(win, qapp)


def test_exclusion_retains_association_and_removes_stats(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        p1 = next(p for p in result.parasites if p.id == 1)
        p2 = next(p for p in result.parasites if p.id == 2)

        _select_nucleus(win, 1, qapp)
        _apply_action(win, "exclude", qapp)

        assert result.stats.n_cells_total == 2
        assert result.stats.n_amas == 0
        assert result.stats.n_cells_infected == 0
        assert result.stats.n_cells_uninfected == 2
        assert result.stats.n_extracellular == 1
        assert result.stats.n_total_parasites == 1
        assert p1.assigned_cell_id == 1 and p2.assigned_cell_id == 1
        assert p1.kind == "amastigote" and p2.kind == "amastigote"
        assert p1.count_state == "excluded_manual"
        assert p2.count_state == "excluded_manual"

        # Recalculation keeps the exclusion filter, the association and the stats.
        _recalculate(win, qapp)
        assert result.stats.n_cells_total == 2
        assert result.stats.n_amas == 0
        assert result.stats.n_extracellular == 1
        assert p1.assigned_cell_id == 1 and p2.assigned_cell_id == 1
        assert p1.kind == "amastigote" and p2.kind == "amastigote"

        # Toggle exclusion off: everything comes back into counts.
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "exclude", qapp)
        assert result.stats.n_cells_total == 3
        assert result.stats.n_amas == 2
        assert result.stats.n_cells_infected == 1
        assert result.stats.per_host_counts[1] == 2
        assert p1.assigned_cell_id == 1
        assert p2.assigned_cell_id == 1
        assert p1.count_state != "excluded_manual"
        assert p2.count_state != "excluded_manual"
    finally:
        _close_window(win, qapp)


def test_discard_excludes_reversibly_and_releases_nucleus_parasites(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        p1 = next(p for p in result.parasites if p.id == 1)
        p2 = next(p for p in result.parasites if p.id == 2)

        # Discard one amastigote: it leaves counts but keeps kind and owner.
        _select_parasite(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        assert p1 in result.parasites
        assert p1.kind == "amastigote"
        assert p1.assigned_cell_id == 1
        assert p1.count_state == "excluded_manual"
        assert result.stats.n_amas == 1
        assert result.stats.per_host_counts[1] == 1
        assert result.stats.n_extracellular == 1

        # Discard is a reversible toggle for parasites.
        _select_parasite(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        assert p1.count_state != "excluded_manual"
        assert result.stats.n_amas == 2
        assert result.stats.per_host_counts[1] == 2

        # Discarding the host nucleus releases its owned parasites (association cleared).
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        assert result.stats.n_cells_total == 2
        assert result.stats.n_amas == 0
        assert result.stats.n_cells_infected == 0
        assert result.stats.n_cells_uninfected == 2
        assert result.stats.n_extracellular == 3
        assert result.stats.n_total_parasites == 1
        for parasite in (p1, p2):
            assert parasite.kind == "amastigote"
            assert parasite.assigned_cell_id is None
            assert parasite.count_state != "excluded_manual"

        # Undo restores the pre-discard association and stats in full.
        _undo(win, qapp)
        assert result.stats.n_cells_total == 3
        assert result.stats.n_amas == 2
        assert result.stats.n_cells_infected == 1
        assert result.stats.per_host_counts[1] == 2
        owners = {
            p.id: (p.assigned_cell_id, p.kind) for p in result.parasites
        }
        assert owners[1] == owners[2] == (1, "amastigote")
    finally:
        _close_window(win, qapp)


def test_delete_only_removes_added_marks_and_discard_survives_recalculation(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        _select_nucleus(win, 2, qapp)
        _apply_action(win, "delete", qapp)
        assert {n.id for n in result.nuclei} == {1, 2, 3}

        _select_parasite(win, 3, qapp)
        _apply_action(win, "reclassify_amastigote", qapp)
        QTest.keyClick(canvas, Qt.Key_Delete)
        qapp.processEvents()
        assert {p.id for p in result.parasites} == {1, 2, 3, 4}
        assert "discard" in win.statusBar().currentMessage().lower()
        _apply_action(win, "discard", qapp)
        _recalculate(win, qapp)
        rejected = next(p for p in result.parasites if p.id == 3)
        assert (rejected.x, rejected.y, rejected.kind, rejected.flagellated, rejected.assigned_cell_id) == (180.0, 230.0, "amastigote", False, None)
        assert result.stats.n_extracellular == 1
        _select_parasite(win, 3, qapp)
        _apply_action(win, "discard", qapp)
        _recalculate(win, qapp)
        assert result.stats.n_extracellular == 2

        _tool(win, "add_trypomastigote", qapp)
        _scene_click(canvas, 350, 160, qapp)
        added = max(result.parasites, key=lambda p: p.id)
        _select_parasite(win, added.id, qapp)
        _apply_action(win, "lock", qapp)
        _apply_action(win, "delete", qapp)
        assert any(p.id == added.id for p in result.parasites)
        _apply_action(win, "lock", qapp)
        _apply_action(win, "delete", qapp)
        _recalculate(win, qapp)
        assert all(p.id != added.id for p in result.parasites)
        _undo(win, qapp)
        assert next(p.flagellated for p in result.parasites if p.id == added.id) is True
        _select_parasite(win, added.id, qapp)
        _apply_action(win, "delete", qapp)
        assert all(p.id != added.id for p in result.parasites)
    finally:
        _close_window(win, qapp)


def _click_radial(win: BiocounterMainWindow, name: str, qapp) -> None:
    candidates = [b for b in win.findChildren(QPushButton, name) if b.isVisible()]
    assert candidates, f"visible radial button {name!r} not found"
    QTest.mouseClick(candidates[0], Qt.LeftButton)
    qapp.processEvents()


def test_radial_actions_undo_and_rmb_cancels_draft(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        p4 = next(p for p in result.parasites if p.id == 4)
        initial_nuclei = len(result.nuclei)
        initial_cells = result.stats.n_cells_total

        # Radial reclassify on p4 acts through the shared review command path.
        _scene_click(canvas, p4.x, p4.y, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_reclassify_trypomastigote", qapp)
        assert p4.kind == "amastigote" and p4.flagellated is True
        assert result.stats.n_tripos == 2
        assert result.stats.n_extracellular == 0

        # The same reclassification through the keyboard add tool swaps it
        # in place and keeps that kind armed for the next click.
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, p4.x, p4.y, qapp)
        assert p4.kind == "amastigote" and not p4.flagellated and p4.assigned_cell_id is None
        assert "mark amastigote (a)" in _tool_target_text(win).lower()
        assert result.stats.n_tripos == 1
        assert result.stats.n_extracellular == 1

        # Both routes recorded undo steps.
        _undo(win, qapp)
        assert next(p for p in result.parasites if p.id == 4).flagellated is True
        assert result.stats.n_tripos == 2
        assert result.stats.n_extracellular == 0
        _undo(win, qapp)
        assert next(p for p in result.parasites if p.id == 4).kind == "amastigote" and not next(p for p in result.parasites if p.id == 4).flagellated and next(p for p in result.parasites if p.id == 4).assigned_cell_id is None
        assert result.stats.n_tripos == 1
        assert result.stats.n_extracellular == 1

        # Radial discard on a parasite follows the same reversible discard contract.
        p3 = next(p for p in result.parasites if p.id == 3)
        _scene_click(canvas, p3.x, p3.y, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_discard", qapp)
        assert p3.count_state == "excluded_manual"
        assert p3.kind == "amastigote" and p3.flagellated is True
        assert result.stats.n_tripos == 0
        _apply_action(win, "discard", qapp)
        assert p3.count_state != "excluded_manual"
        assert result.stats.n_tripos == 1

        # Radial "draw nucleus" sizes a nucleus from the menu-opening point:
        # Esc and right-click cancel, nothing is created until a left click.
        for cancel in (
            lambda: QTest.keyClick(canvas, Qt.Key_Escape),
            lambda: _scene_click(canvas, 390, 160, qapp, button=Qt.RightButton),
        ):
            _scene_click(canvas, 350, 160, qapp, button=Qt.RightButton)
            _click_radial(win, "review_radial_draw_nucleus", qapp)
            assert "nuclei (n)" in _tool_target_text(win).lower()
            assert canvas.has_gesture
            cancel()
            qapp.processEvents()
            assert not canvas.has_gesture
            assert not _visible_widgets(win, QPushButton, "review_radial_fit")
            assert len(result.nuclei) == initial_nuclei
            assert result.stats.n_cells_total == initial_cells
        # A left click away from the menu-opening point confirms the size.
        _scene_click(canvas, 350, 160, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_draw_nucleus", qapp)
        QTest.mouseMove(canvas.viewport(), _view_pos(canvas, 390, 160))
        _scene_click(canvas, 390, 160, qapp)
        assert not canvas.has_gesture
        assert len(result.nuclei) == initial_nuclei + 1
        assert result.nuclei[-1].equiv_radius == pytest.approx(40.0, abs=4.0)
    finally:
        _close_window(win, qapp)


def test_nucleus_one_gesture_sizes_trims_and_undoes(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        canvas = _canvas(win)
        result = win.current_result()
        QTest.keyClick(canvas, Qt.Key_N)
        qapp.processEvents()
        count = len(result.nuclei)
        viewport = canvas.viewport()

        def created():
            assert len(result.nuclei) == count + 1
            nucleus = result.nuclei[-1]
            assert canvas.selection == ("nucleus", nucleus.id)
            assert 3 <= len(nucleus.contour_xy) <= 10
            assert all(
                0 <= x <= WIDTH - 1 and 0 <= y <= HEIGHT - 1
                for x, y in nucleus.contour_xy
            )
            return nucleus

        # Nothing is drawn on press; the drag length is the radius.
        QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 200, 300))
        qapp.processEvents()
        assert canvas.has_gesture and not canvas._preview_items
        QTest.mouseMove(viewport, _view_pos(canvas, 230, 300))
        qapp.processEvents()
        assert canvas._preview_items
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 230, 300))
        qapp.processEvents()
        nucleus = created()
        assert len(nucleus.contour_xy) == 10
        assert nucleus.equiv_radius == pytest.approx(30.0, abs=3.0)
        _undo(win, qapp)
        assert len(result.nuclei) == count

        # A plain click takes the median radius of the field (24 px).
        _scene_click(canvas, 200, 300, qapp)
        assert created().equiv_radius == pytest.approx(24.0, abs=3.0)
        _undo(win, qapp)

        # Radius limits follow the profile area limits (420..28000 px).
        zoom = canvas.transform().m11()
        _scene_drag(canvas, 200, 300, 200 + 7.0 / zoom, 300, qapp)
        assert created().area >= 420
        _undo(win, qapp)
        _scene_drag(canvas, 330, 200, 500, 200, qapp)
        assert created().area <= 28000
        _undo(win, qapp)

        # Centered next to nucleus 1 (90, 90, r24) the outline is trimmed.
        _scene_drag(canvas, 130, 90, 170, 90, qapp)
        trimmed = created()
        assert min(math.hypot(x - 90, y - 90) for x, y in trimmed.contour_xy) >= 20.0
        _undo(win, qapp)

        # Center in the image corner.
        _scene_drag(canvas, 1, 1, 41, 1, qapp)
        created()
        _undo(win, qapp)

        # Right-click while dragging cancels without changes.
        QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 200, 300))
        QTest.mousePress(viewport, Qt.RightButton, Qt.NoModifier, _view_pos(canvas, 230, 300))
        QTest.mouseRelease(viewport, Qt.RightButton, Qt.NoModifier, _view_pos(canvas, 230, 300))
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 230, 300))
        qapp.processEvents()
        assert not canvas.has_gesture and not canvas._preview_items
        assert len(result.nuclei) == count
    finally:
        _close_window(win, qapp)


def test_english_canvas_legend_and_toolbar_mnemonics(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        canvas = _canvas(win)
        viewport = canvas.viewport()
        legend, = _visible_widgets(win, QLabel, "review_hint")
        for width, height in ((1280, 820), (1000, 720)):
            win.resize(width, height)
            qapp.processEvents()
            assert legend.parentWidget() is viewport
            assert viewport.rect().contains(legend.geometry())
            assert abs(viewport.rect().center().x() - legend.geometry().center().x()) <= 2
            assert 0 < viewport.rect().bottom() - legend.geometry().bottom() <= 24
            assert viewport.childAt(legend.geometry().center()) is not legend

        for button_name, label in (
            ("review_links", "L\u0332inks"),
            ("review_mask", "Borders"),
            ("review_undo", "Undo (Ctrl+Z)"),
        ):
            text = _button(win, button_name).text()
            assert text == label and "&" not in text
        assert win.editor.act_recalculate.text() == "R\u0332ecalculate"
        assert win.findChildren(QComboBox) == []
        assert win.list_images.count() == 2
        assert win.findChild(QWidget, "review_apply_action") is None
        assert win.findChild(QWidget, "review_direct") is None
        assert win.findChild(QWidget, "review_radial") is None

        result = win.current_result()
        state = _review_state(win)
        nucleus = result.nuclei[1]
        _scene_click(canvas, nucleus.x, nucleus.y, qapp)
        assert canvas.selection == ("nucleus", nucleus.id)
        canvas.setFocus()
        for button_name, key in (("review_links", Qt.Key_L),):
            button = _button(win, button_name)
            before = button.isChecked()
            QTest.keyClick(canvas, key)
            qapp.processEvents()
            assert button.isChecked() != before
            QTest.keyClick(canvas, key)
            qapp.processEvents()
            assert button.isChecked() == before

        _select_nucleus(win, nucleus.id, qapp)
        canvas.setFocus()
        assert result.stats.n_cells_total == 3
        QTest.keyClick(canvas, Qt.Key_E)
        qapp.processEvents()
        assert result.stats.n_cells_total == 2
        assert nucleus.id in state.excluded_hosts
        QTest.keyClick(canvas, Qt.Key_R)
        qapp.processEvents()
        assert result.stats.n_cells_total == 2
        QTest.keyClick(canvas, Qt.Key_E)
        qapp.processEvents()
        assert result.stats.n_cells_total == 3
        assert nucleus.id not in state.excluded_hosts

        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        _select_nucleus(win, nucleus.id, qapp)
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.geometry_locked_hosts == {nucleus.id}
        assert state.locked_hosts == set()
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.geometry_locked_hosts == set()
        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        _select_parasite(win, 3, qapp)
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.locked_targets == {3}
        assert state.locked_hosts == set()
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.locked_targets == set()
        QTest.keyClick(canvas, Qt.Key_3)
        qapp.processEvents()
        _select_nucleus(win, nucleus.id, qapp)
        canvas.setFocus()

        if qapp.platformName() != "offscreen":
            for key in (Qt.Key_L, Qt.Key_S, Qt.Key_E, Qt.Key_K, Qt.Key_R):
                links = _button(win, "review_links").isChecked()
                mask = _button(win, "review_mask").isChecked()
                excluded = set(state.excluded_hosts)
                locks = (
                    set(state.locked_hosts),
                    set(state.geometry_locked_hosts),
                    set(state.locked_targets),
                )
                stats = result.stats.to_dict()
                QTest.keyClick(canvas, key, Qt.AltModifier)
                QTest.qWait(130)
                assert _button(win, "review_links").isChecked() == links
                assert _button(win, "review_mask").isChecked() == mask
                assert set(state.excluded_hosts) == excluded
                assert (
                    set(state.locked_hosts),
                    set(state.geometry_locked_hosts),
                    set(state.locked_targets),
                ) == locks
                assert result.stats.to_dict() == stats
    finally:
        _close_window(win, qapp)


def test_bare_r_recalculates_pending_association_and_shift_r_reviews_only(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)

        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 90, 75, qapp)
        added = max(result.parasites, key=lambda parasite: parasite.id)
        _recalculate(win, qapp)
        assert added.assigned_cell_id == 1

        _select_parasite(win, added.id, qapp)
        _tool(win, "move_parasite", qapp)
        _scene_click(canvas, 240, 90, qapp)
        assert added.assigned_cell_id == 1, "move must stay pending until recalculation"

        _select_nucleus(win, 3, qapp)
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_E)
        qapp.processEvents()
        assert result.stats.n_cells_total == 2
        assert added.assigned_cell_id == 1, "bare E must only change exclusion"

        _tool(win, "edit", qapp)
        assert "nuclei (n)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_R, Qt.ShiftModifier)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()

        QTest.keyClick(canvas, Qt.Key_R)
        qapp.processEvents()
        assert added.assigned_cell_id == 2
        assert result.stats.per_host_counts[2] == 1
        assert result.stats.n_cells_total == 2
    finally:
        _close_window(win, qapp)


_CLASS_SLOT_ANGLES = {"amastigote": 90.0, "trypomastigote": 45.0}


def _widget_center(widget: QWidget, window: QWidget) -> QPoint:
    return widget.mapTo(window, widget.rect().center())


def test_radial_sector_hit_regions_and_round_delete(qapp):
    parent = QWidget()
    parent.resize(480, 480)
    parent.show()
    chosen = []
    actions = [
        (f"review_radial_{name}", label, lambda name=name: chosen.append(name))
        for name, label in (
            ("add_amastigote", "Add amastigote"),
            ("add_trypomastigote", "Add trypomastigote"),
            ("delete", "Delete"),
        )
    ]

    def open_menu():
        menu = RadialMenu(parent, QPoint(240, 240), actions, lambda: None, ui_metadata=TCRUZI_PROFILE.ui, center_label="+")
        menu.show()
        qapp.processEvents()
        return menu

    try:
        menu = open_menu()
        center = menu.center_label_widget.geometry().center()
        add = menu.buttons["review_radial_add_amastigote"]
        delete = menu.buttons["review_radial_delete"]
        radius = center.y() - add.geometry().center().y()

        def on_ring(angle):
            theta = math.radians(angle)
            return center + QPoint(round(radius * math.sin(theta)), -round(radius * math.cos(theta)))

        assert not menu.activate_at(menu.mapToParent(center))
        assert not menu.activate_at(menu.mapToParent(on_ring(22.5)))  # Gap between actions.
        assert not menu.activate_at(menu.mapToParent(delete.geometry().topLeft()))
        assert chosen == []
        sector = on_ring(18)
        assert not add.geometry().contains(sector)
        QTest.mouseClick(menu, Qt.LeftButton, pos=sector)
        assert chosen == ["add_amastigote"]

        menu = open_menu()
        delete = menu.buttons["review_radial_delete"]
        assert menu.activate_at(menu.mapToParent(delete.geometry().center()))
        assert chosen == ["add_amastigote", "delete"]
    finally:
        parent.close()


@pytest.mark.parametrize("kind", _CLASS_SLOT_ANGLES)
def test_radial_class_slots_stay_fixed_when_adding_then_reclassifying(tmp_path: Path, qapp, kind):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        x, y = 350.0, 24.0  # Near the top, both action menus must clamp identically.
        ids = {p.id for p in result.parasites}
        _scene_click(canvas, x, y, qapp, button=Qt.RightButton)
        center = _widget_center(_visible_widgets(win, QLabel, "review_radial_center")[0], win)
        positions = {}
        for name, angle in _CLASS_SLOT_ANGLES.items():
            action = _visible_widgets(win, QPushButton, f"review_radial_add_{name}")[0]
            pos = positions[name] = _widget_center(action, win)
            delta = pos - center
            assert math.degrees(math.atan2(-delta.y(), delta.x())) == pytest.approx(angle, abs=2)
        canvas.scale(1.5, 1.5)
        qapp.processEvents()
        assert {p.id for p in result.parasites} == ids
        _click_radial(win, f"review_radial_add_{kind}", qapp)
        added, = [p for p in result.parasites if p.id not in ids]
        assert added.kind == "amastigote" and bool(added.flagellated) == (kind == "trypomastigote")
        assert (added.x, added.y) == pytest.approx((x, y), abs=1.0)

        win.editor.fit_view()
        qapp.processEvents()
        _scene_click(canvas, x, y, qapp, button=Qt.RightButton)
        alternatives = _CLASS_SLOT_ANGLES.keys() - {kind}
        for name in _CLASS_SLOT_ANGLES:
            assert not _visible_widgets(win, QPushButton, f"review_radial_add_{name}")
            buttons = _visible_widgets(win, QPushButton, f"review_radial_reclassify_{name}")
            if name in alternatives:
                button, = buttons
                assert _widget_center(button, win) == positions[name]
            else:
                assert not buttons
        alternative = "trypomastigote" if kind != "trypomastigote" else "amastigote"
        xy = added.x, added.y
        _click_radial(win, f"review_radial_reclassify_{alternative}", qapp)
        assert {p.id for p in result.parasites} == ids | {added.id}
        assert added.kind == "amastigote" and bool(added.flagellated) == (alternative == "trypomastigote") and (added.x, added.y) == xy
        _undo(win, qapp)
        assert bool(next(p.flagellated for p in result.parasites if p.id == added.id)) == (kind == "trypomastigote")
        _undo(win, qapp)
        assert {p.id for p in result.parasites} == ids
    finally:
        _close_window(win, qapp)


def _dismiss_radial(canvas, qapp) -> None:
    QTest.keyClick(canvas, Qt.Key_Escape)
    qapp.processEvents()


def test_default_launch_right_click_selects_under_cursor_and_opens_radial(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)

        p4 = next(p for p in result.parasites if p.id == 4)
        _scene_click(canvas, p4.x, p4.y, qapp, button=Qt.RightButton)
        assert canvas.selection == ("parasite", 4), (
            f"right-click over parasite #4 left selection {canvas.selection!r}"
        )
        discard = [
            b for b in win.findChildren(QPushButton, "review_radial_discard") if b.isVisible()
        ]
        assert discard, "right-click over a parasite did not open a visible contextual radial"

        _dismiss_radial(canvas, qapp)
        n2 = next(n for n in result.nuclei if n.id == 2)
        _scene_click(canvas, n2.x, n2.y, qapp, button=Qt.RightButton)
        assert canvas.selection == ("nucleus", 2), (
            f"right-click over nucleus #2 left selection {canvas.selection!r}"
        )
        lock = [
            b for b in win.findChildren(QPushButton, "review_radial_lock") if b.isVisible()
        ]
        assert lock, "right-click over a nucleus did not open a visible contextual radial"
    finally:
        _close_window(win, qapp)


def _visible_widgets(win, cls, name: str):
    return [w for w in win.findChildren(cls, name) if w.isVisible()]


def _visible_text(win, name: str) -> str:
    chunks: list[str] = []
    for widget in win.findChildren(QWidget, name):
        if not widget.isVisible():
            continue
        text = str(getattr(widget, "text", lambda: "")())
        chunks.append(text.lower())
        for label in widget.findChildren(QLabel):
            if label.isVisible():
                chunks.append(label.text().lower())
    return " ".join(chunks)


def test_overlap_chooser_proposes_parasite_then_explicit_target_actions(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        p1 = next(p for p in result.parasites if p.id == 1)
        p2 = next(p for p in result.parasites if p.id == 2)
        initial_stats = result.stats.to_dict()
        assert win.editor.view_buttons["combined"].isChecked()
        assert canvas.scope == "combined"

        # Mixed left-click asks first: no immediate selection, mutation or actions.
        _scene_click(canvas, p1.x, p1.y, qapp)
        assert canvas.selection is None
        assert result.stats.to_dict() == initial_stats
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        assert not _visible_widgets(win, QPushButton, "review_radial_delete")
        assert not _visible_widgets(win, QPushButton, "review_radial_lock")
        proposed = _visible_widgets(win, QPushButton, "review_radial_choose_parasite")
        nucleus_pill = _visible_widgets(win, QPushButton, "review_radial_choose_nucleus")
        assert len(proposed) == 1 and len(nucleus_pill) == 1
        assert proposed[0].property("proposed") is True
        assert nucleus_pill[0].property("proposed") is False
        assert "parasite #1" in proposed[0].text().lower()
        assert "nucleus #1" in nucleus_pill[0].text().lower()
        assert "proposed" in proposed[0].toolTip().lower()
        assert "proposed" not in nucleus_pill[0].toolTip().lower()
        center = _visible_text(win, "review_radial_center")
        hint = _visible_text(win, "review_radial_hint")
        assert "?" in center
        assert "overlap" in hint and "nucl" in hint and "parasite" in hint

        # Explicit left choice selects only that class and closes without mutations.
        QTest.mouseClick(nucleus_pill[0], Qt.LeftButton)
        qapp.processEvents()
        assert canvas.selection == ("nucleus", 1)
        assert not _visible_widgets(win, QWidget, "review_radial_menu")
        assert result.stats.to_dict() == initial_stats

        # Right-click overlap: choosing parasite rebuilds its action menu.
        _scene_click(canvas, p1.x, p1.y, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_choose_parasite", qapp)
        assert canvas.selection == ("parasite", 1)
        assert _visible_widgets(win, QPushButton, "review_radial_move_parasite")
        assert not [b for b in win.findChildren(QPushButton) if b.isVisible() and b.objectName().startswith("review_radial_add_")]
        assert not _visible_widgets(win, QPushButton, "review_radial_delete")
        assert not _visible_widgets(win, QPushButton, "review_radial_exclude")
        assert result.stats.to_dict() == initial_stats
        _dismiss_radial(canvas, qapp)

        # Right-click overlap again: choose nucleus, hover reveals label, exclude acts.
        _scene_click(canvas, p1.x, p1.y, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_choose_nucleus", qapp)
        assert canvas.selection == ("nucleus", 1)
        assert _visible_widgets(win, QPushButton, "review_radial_exclude")
        assert not [b for b in win.findChildren(QPushButton) if b.isVisible() and b.objectName().startswith("review_radial_add_")]
        assert result.stats.to_dict() == initial_stats
        lock = _visible_widgets(win, QPushButton, "review_radial_lock")[0]
        ring_buttons = [
            b for b in win.findChildren(QPushButton) if b.isVisible() and b.property("role") == "ring"
        ]
        assert ring_buttons and all(b.text() == "" for b in ring_buttons), (
            "ring actions must be icon-only; labels belong to hover tooltips"
        )
        assert all(b.toolTip().strip() for b in ring_buttons)
        assert lock.toolTip().lower() == "lock"
        _click_radial(win, "review_radial_exclude", qapp)
        assert result.stats.n_cells_total == 2
        assert result.stats.n_amas == 0
        assert result.stats.n_cells_infected == 0
        assert result.stats.n_cells_uninfected == 2
        assert result.stats.n_extracellular == 1
        assert result.stats.n_total_parasites == 1
        assert p1 in result.parasites and p2 in result.parasites
        assert p1.assigned_cell_id == 1 and p2.assigned_cell_id == 1
        assert p1.kind == "amastigote" and p2.kind == "amastigote"
        assert p1.count_state == "excluded_manual"
        assert p2.count_state == "excluded_manual"
    finally:
        _close_window(win, qapp)


def _drag_right_move(viewport, pos: QPoint, qapp) -> None:
    """Forward a held right-button move to the viewport like Qt's mouse capture."""
    event = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(pos),
        QPointF(viewport.mapToGlobal(pos)),
        Qt.NoButton,
        Qt.RightButton,
        Qt.NoModifier,
    )
    QApplication.sendEvent(viewport, event)
    qapp.processEvents()


def _outside_menu_point(viewport, menu, start: QPoint) -> QPoint:
    corners = (
        QPoint(3, 3),
        QPoint(viewport.width() - 4, 3),
        QPoint(3, viewport.height() - 4),
        QPoint(viewport.width() - 4, viewport.height() - 4),
    )
    outside = [pt for pt in corners if not menu.geometry().contains(pt)]
    assert outside, "no viewport corner lies outside the radial menu"
    point = max(outside, key=lambda pt: math.hypot(pt.x() - start.x(), pt.y() - start.y()))
    assert math.hypot(point.x() - start.x(), point.y() - start.y()) >= 4.0
    return point


def test_right_hold_drag_previews_labels_and_releases_once(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        viewport = canvas.viewport()
        before = result.stats.to_dict()
        commands: list[str] = []
        canvas.command_requested.connect(lambda command, _arg: commands.append(command))
        n2 = next(n for n in result.nuclei if n.id == 2)
        start = _view_pos(canvas, n2.x, n2.y)

        QTest.mousePress(viewport, Qt.RightButton, Qt.NoModifier, start)
        qapp.processEvents()
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        assert canvas.selection is None, "right press must defer target selection until release"
        assert result.stats.to_dict() == before

        menu = _visible_widgets(win, QWidget, "review_radial_menu")[0]
        exclude = _visible_widgets(win, QPushButton, "review_radial_exclude")[0]
        lock = _visible_widgets(win, QPushButton, "review_radial_lock")[0]
        territory = _visible_widgets(win, QPushButton, "review_radial_draw_territory")[0]
        exclude_pt = exclude.mapTo(viewport, exclude.rect().center())
        lock_pt = lock.mapTo(viewport, lock.rect().center())
        territory_pt = territory.mapTo(viewport, territory.rect().center())

        _drag_right_move(viewport, exclude_pt, qapp)
        hover = _visible_widgets(win, QLabel, "review_radial_hover_label")
        assert len(hover) == 1, "hovered action did not show its label"
        assert hover[0].textFormat() == Qt.RichText
        assert hover[0].text() == "<u>E</u>xclude"
        assert exclude.property("label") == "Exclude"
        assert exclude.accessibleName() == "Exclude"
        assert exclude.toolTip() == "Exclude"
        assert commands == [] and result.stats.to_dict() == before
        assert canvas.selection is None

        _drag_right_move(viewport, lock_pt, qapp)
        hover = _visible_widgets(win, QLabel, "review_radial_hover_label")
        assert len(hover) == 1 and hover[0].text() == "Loc<u>k</u>"
        assert lock.property("label") == "Lock"
        assert lock.accessibleName() == "Lock"
        assert commands == [] and result.stats.to_dict() == before

        # Territory has no keyboard shortcut: its hover label stays plain.
        _drag_right_move(viewport, territory_pt, qapp)
        hover = _visible_widgets(win, QLabel, "review_radial_hover_label")
        assert len(hover) == 1 and hover[0].text() == "Territory"
        assert "<u>" not in hover[0].text()
        assert territory.property("label") == "Territory"
        assert territory.accessibleName() == "Territory"
        assert commands == [] and result.stats.to_dict() == before
        assert canvas.selection is None

        outside = _outside_menu_point(viewport, menu, start)
        _drag_right_move(viewport, outside, qapp)
        assert not _visible_widgets(win, QLabel, "review_radial_hover_label")
        assert commands == [] and result.stats.to_dict() == before

        _drag_right_move(viewport, exclude_pt, qapp)
        hover = _visible_widgets(win, QLabel, "review_radial_hover_label")
        assert len(hover) == 1 and hover[0].text() == "<u>E</u>xclude"
        QTest.mouseRelease(viewport, Qt.RightButton, Qt.NoModifier, exclude_pt)
        qapp.processEvents()
        assert commands == ["exclude"]
        assert result.stats.n_cells_total == 2
        assert result.stats.n_amas == 2 and result.stats.n_extracellular == 1
        assert result.stats.to_dict() != before
        assert canvas.selection == ("nucleus", 2)
        assert not _visible_widgets(win, QWidget, "review_radial_menu")
        assert not _visible_widgets(win, QLabel, "review_radial_hover_label")

        # Releasing a meaningful drag outside cancels without mutating or reselecting.
        after_exclude = result.stats.to_dict()
        n3 = next(n for n in result.nuclei if n.id == 3)
        start3 = _view_pos(canvas, n3.x, n3.y)
        QTest.mousePress(viewport, Qt.RightButton, Qt.NoModifier, start3)
        qapp.processEvents()
        menu3 = _visible_widgets(win, QWidget, "review_radial_menu")[0]
        outside3 = _outside_menu_point(viewport, menu3, start3)
        _drag_right_move(viewport, outside3, qapp)
        assert not _visible_widgets(win, QLabel, "review_radial_hover_label")
        commands.clear()
        QTest.mouseRelease(viewport, Qt.RightButton, Qt.NoModifier, outside3)
        qapp.processEvents()
        assert commands == []
        assert result.stats.to_dict() == after_exclude
        assert canvas.selection == ("nucleus", 2)
        assert not _visible_widgets(win, QWidget, "review_radial_menu")
        assert not _visible_widgets(win, QLabel, "review_radial_hover_label")
    finally:
        _close_window(win, qapp)


def test_radial_hover_label_underlines_shortcut_fallbacks_and_compound_keys(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        original_ids = {p.id for p in result.parasites}

        def assert_hover(button_name: str, expected: str, plain: str) -> None:
            button = _visible_widgets(win, QPushButton, button_name)[0]
            assert button.property("label") == plain
            assert button.accessibleName() == plain
            assert button.toolTip() == plain
            menu = button.parentWidget()
            local = button.mapTo(menu, button.rect().center())
            QApplication.sendEvent(
                menu,
                QMouseEvent(
                    QEvent.MouseMove, QPointF(local), QPointF(menu.mapToGlobal(local)),
                    Qt.NoButton, Qt.NoButton, Qt.NoModifier,
                ),
            )
            qapp.processEvents()
            hover = _visible_widgets(win, QLabel, "review_radial_hover_label")
            assert len(hover) == 1, f"hover on {button_name} did not show a label"
            assert hover[0].textFormat() == Qt.RichText
            assert hover[0].text() == expected

        # Empty-area radial: numeric shortcut is not in the plain action name.
        _scene_click(canvas, 350, 160, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        assert_hover(
            "review_radial_add_amastigote",
            "<u>A</u>dd amastigote (no flagellum) here",
            "Add amastigote (no flagellum) here",
        )
        _click_radial(win, "review_radial_add_amastigote", qapp)
        added, = [p for p in result.parasites if p.id not in original_ids]
        assert added.kind == "amastigote"
        assert (added.x, added.y) == pytest.approx((350.0, 160.0), abs=1.0)

        # Created amastigote radial: compound Shift+G and Delete-key fallbacks.
        _scene_click(canvas, added.x, added.y, qapp, button=Qt.RightButton)
        assert canvas.selection == ("parasite", added.id)
        assert_hover("review_radial_unassign", "Unassign (<u>Shift+G</u>)", "Unassign")
        assert_hover("review_radial_delete", "<u>Del</u>ete", "Delete")
        _dismiss_radial(canvas, qapp)

        # Discarded target switches Discard to Restore: missing letter D appends.
        _select_parasite(win, added.id, qapp)
        _apply_action(win, "discard", qapp)
        added = next(p for p in result.parasites if p.id == added.id)
        assert added.count_state == "excluded_manual"
        _scene_click(canvas, added.x, added.y, qapp, button=Qt.RightButton)
        assert_hover("review_radial_discard", "Restore (<u>D</u>)", "Restore")
    finally:
        _close_window(win, qapp)


def test_stationary_right_click_esc_and_left_release_action(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        viewport = canvas.viewport()
        before = result.stats.to_dict()
        commands: list[str] = []
        canvas.command_requested.connect(lambda command, _arg: commands.append(command))
        n2 = next(n for n in result.nuclei if n.id == 2)
        start = _view_pos(canvas, n2.x, n2.y)

        QTest.mousePress(viewport, Qt.RightButton, Qt.NoModifier, start)
        qapp.processEvents()
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        assert canvas.selection is None and result.stats.to_dict() == before
        QTest.mouseRelease(viewport, Qt.RightButton, Qt.NoModifier, start)
        qapp.processEvents()
        assert _visible_widgets(win, QWidget, "review_radial_menu"), (
            "stationary right click must leave the radial open for a left click"
        )
        assert canvas.selection == ("nucleus", 2)
        assert commands == [] and result.stats.to_dict() == before

        exclude = _visible_widgets(win, QPushButton, "review_radial_exclude")[0]
        QTest.mousePress(exclude, Qt.LeftButton)
        qapp.processEvents()
        assert result.stats.to_dict() == before, "button press alone must not run the action"
        assert commands == []
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        QTest.mouseRelease(exclude, Qt.LeftButton)
        qapp.processEvents()
        assert commands == ["exclude"]
        assert result.stats.n_cells_total == 2
        assert result.stats.to_dict() != before
        assert not _visible_widgets(win, QWidget, "review_radial_menu")

        # Esc closes a stationary-opened radial without mutating or dispatching.
        n3 = next(n for n in result.nuclei if n.id == 3)
        after_exclude = result.stats.to_dict()
        _scene_click(canvas, n3.x, n3.y, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        assert canvas.selection == ("nucleus", 3)
        commands.clear()
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert not _visible_widgets(win, QWidget, "review_radial_menu")
        assert commands == []
        assert result.stats.to_dict() == after_exclude

        # The mixed-overlap chooser remains usable after the mark gesture changes.
        p1 = next(p for p in result.parasites if p.id == 1)
        _scene_click(canvas, p1.x, p1.y, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_choose_parasite")
        assert _visible_widgets(win, QPushButton, "review_radial_choose_nucleus")
        assert result.stats.to_dict() == after_exclude
        _click_radial(win, "review_radial_choose_nucleus", qapp)
        assert canvas.selection == ("nucleus", 1)
        assert _visible_widgets(win, QPushButton, "review_radial_exclude")
        assert result.stats.to_dict() == after_exclude
    finally:
        _close_window(win, qapp)


def test_idle_rmb_with_armed_placement_tool_opens_radial(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        parasites_before = len(result.parasites)
        _tool(win, "add_amastigote", qapp)

        _scene_click(canvas, 350, 160, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_fit"), (
            "idle right-click with armed placement tool did not open the radial"
        )
        assert len(result.parasites) == parasites_before
        _dismiss_radial(canvas, qapp)

        p1 = next(p for p in result.parasites if p.id == 1)
        _scene_click(canvas, p1.x, p1.y, qapp, button=Qt.RightButton)
        assert canvas.selection is None, (
            f"armed-tool right-click over mixed overlap selected {canvas.selection!r}"
        )
        assert _visible_widgets(win, QPushButton, "review_radial_choose_parasite")
        assert not _visible_widgets(win, QPushButton, "review_radial_move_parasite")
        _click_radial(win, "review_radial_choose_parasite", qapp)
        assert canvas.selection == ("parasite", 1)
        assert _visible_widgets(win, QPushButton, "review_radial_move_parasite")
        assert len(result.parasites) == parasites_before
    finally:
        _close_window(win, qapp)


def test_placing_and_drawing_then_ordinary_left_click_selects(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)

        initial_nuclei = {n.id for n in result.nuclei}

        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 300, 280, qapp)
        placed = max(result.parasites, key=lambda p: p.id)
        assert placed.manual and placed.kind == "amastigote"
        assert "mark amastigote (a)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()
        _scene_click(canvas, placed.x, placed.y, qapp)
        assert canvas.selection == ("parasite", placed.id), (
            f"ordinary LMB after placing selected {canvas.selection!r}"
        )
        _tool(win, "edit", qapp)
        _scene_drag(canvas, 170, 280, 195, 280, qapp)
        new_ids = {n.id for n in result.nuclei} - initial_nuclei
        assert len(new_ids) == 1
        new_id = new_ids.pop()
        assert "nuclei (n)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()
        _scene_click(canvas, 170, 280, qapp)
        assert canvas.selection == ("nucleus", new_id), (
            f"ordinary LMB after drawing selected {canvas.selection!r}"
        )
    finally:
        _close_window(win, qapp)


def test_default_window_shows_quick_legend_and_tool_target(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        hint = _visible_text(win, "review_hint")
        assert "right-click" in hint and "space+drag" in hint, (
            f"quick legend not visible with expected controls: {hint!r}"
        )
        assert _visible_widgets(win, QWidget, "review_tool_target"), (
            "active mode/target indicator is not visible"
        )
        assert [n.id for n in result.nuclei] == [1, 2, 3]
        assert [
            (p.id, p.kind, bool(p.flagellated), p.assigned_cell_id) for p in result.parasites
        ] == [
            (1, "amastigote", False, 1),
            (2, "amastigote", False, 1),
            (3, "amastigote", True, None),
            (4, "amastigote", False, None),
        ]
        assert result.stats.n_cells_total == 3
        assert result.stats.n_amas == 2
        assert result.stats.n_tripos == 1
        assert result.stats.n_extracellular == 1
        assert result.stats.per_host_counts[1] == 2

        p4 = next(p for p in result.parasites if p.id == 4)
        _scene_click(canvas, p4.x, p4.y, qapp, button=Qt.RightButton)
        picked = _visible_text(win, "review_tool_target")
        assert "4" in picked, f"picked target not reported: {picked!r}"
    finally:
        _close_window(win, qapp)


def _review_state(win: BiocounterMainWindow) -> ReviewState:
    state = win.current_result().review_state
    assert state is not None, "active field review state was not initialized"
    return state


def _visible_scene_items(canvas: ContourCanvas):
    return [item for item in canvas.scene().items() if item.isVisible()]


def _grab(canvas: ContourCanvas):
    return canvas.viewport().grab().toImage()


def _rgb(image, x: int, y: int) -> tuple[int, int, int]:
    color = image.pixelColor(int(x), int(y))
    return (color.red(), color.green(), color.blue())


def _near_white(image, x: int, y: int, spread: int = 3) -> bool:
    for dx in range(-spread, spread + 1):
        for dy in range(-spread, spread + 1):
            if min(_rgb(image, x + dx, y + dy)) >= 235:
                return True
    return False


def _draw_polygon_nucleus(win, canvas, qapp, points):
    """Add an arbitrarily shaped nucleus through the canvas command."""
    _tool(win, "edit", qapp)
    canvas.command_requested.emit(
        "draw_nucleus", [(float(x), float(y)) for x, y in points]
    )
    qapp.processEvents()
    result = win.current_result()
    return max(result.nuclei, key=lambda nucleus: nucleus.id)


def _wait_v_hold(canvas, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while not canvas.v_hold_active and time.monotonic() < deadline:
        QTest.qWait(20)
    assert canvas.v_hold_active, "holding V did not activate the magnifier lens"


def test_radial_lock_icon_state_delete_orbit_and_ch2_scope(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        _tool(win, "add_amastigote", qapp)
        _scene_click(canvas, 350, 160, qapp)
        added = max(result.parasites, key=lambda p: p.id)
        before_stats = result.stats.to_dict()

        _scene_click(canvas, added.x, added.y, qapp, button=Qt.RightButton)
        assert canvas.selection == ("parasite", added.id)
        menu = _visible_widgets(win, QWidget, "review_radial_menu")[0]
        move = _visible_widgets(win, QPushButton, "review_radial_move_parasite")[0]
        lock = _visible_widgets(win, QPushButton, "review_radial_lock")[0]
        delete = _visible_widgets(win, QPushButton, "review_radial_delete")[0]
        assert lock.property("lockState") == "unlocked"
        assert lock.property("iconKind") == "lock_open"
        assert delete.property("danger") == "true"
        assert _visible_widgets(win, QPushButton, "review_radial_assign")
        menu_center = menu.rect().center()

        def dist(button):
            mapped = button.mapTo(menu, button.rect().center())
            return math.hypot(mapped.x() - menu_center.x(), mapped.y() - menu_center.y())

        assert dist(delete) > dist(move) + 8.0, "delete must sit on the farther outer orbit"
        assert dist(move) > 0.0

        _click_radial(win, "review_radial_lock", qapp)
        assert added.id in state.locked_targets
        assert canvas.armed_command == "lock"
        assert "lock / unlock (k)" in _tool_target_text(win).lower()
        assert result.stats.to_dict() == before_stats
        assert not _visible_widgets(win, QWidget, "review_radial_menu")

        _scene_click(canvas, added.x, added.y, qapp, button=Qt.RightButton)
        lock = _visible_widgets(win, QPushButton, "review_radial_lock")[0]
        assert lock.property("lockState") == "locked"
        assert lock.property("iconKind") == "lock_closed"
        assert lock.toolTip().lower() == "unlock"
        _click_radial(win, "review_radial_lock", qapp)
        assert added.id not in state.locked_targets
        assert canvas.armed_command == "lock"

        # Escape drops the armed action so ordinary left-click selects again.
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert canvas.armed_command is None
        assert "review (shift+r)" in _tool_target_text(win).lower()

        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        assert canvas.scope == "ch2"
        _scene_click(canvas, added.x, added.y, qapp)
        assert canvas.selection == ("parasite", added.id)
        _scene_click(canvas, added.x, added.y, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_lock")
        _click_radial(win, "review_radial_lock", qapp)
        assert added.id in state.locked_targets
        assert state.geometry_locked_hosts == set()
        assert state.locked_hosts == set()
        assert result.stats.to_dict() == before_stats
    finally:
        _close_window(win, qapp)


def test_scope_keys_combo_filter_reset_and_nucleus_editor_guard(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        p3 = next(p for p in result.parasites if p.id == 3)
        n2 = next(n for n in result.nuclei if n.id == 2)
        views = win.editor.view_buttons
        assert views["combined"].isChecked()
        assert canvas.scope == "combined"
        assert {scope: button.text() for scope, button in views.items()} == {
            "ch1": "Nuclei  1",
            "ch2": "Parasites  2",
            "combined": "Combined  3",
        }
        assert "id: ch1" in views["ch1"].toolTip()
        assert "role: host" in views["ch1"].toolTip()
        assert "id: ch2" in views["ch2"].toolTip()
        assert "role: target" in views["ch2"].toolTip()
        assert set(win.editor._display_settings) == {"ch1", "ch2"}

        _select_parasite(win, 3, qapp)
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        assert canvas.scope == "ch1" and views["ch1"].isChecked()
        assert canvas.selection is None
        _scene_click(canvas, p3.x, p3.y, qapp)
        assert canvas.selection is None
        _scene_click(canvas, n2.x, n2.y, qapp)
        assert canvas.selection == ("nucleus", 2)

        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        assert canvas.scope == "ch2" and views["ch2"].isChecked()
        assert canvas.selection is None
        _scene_click(canvas, n2.x, n2.y, qapp)
        assert canvas.selection is None
        _scene_click(canvas, p3.x, p3.y, qapp)
        assert canvas.selection == ("parasite", 3)

        QTest.keyClick(canvas, Qt.Key_3)
        qapp.processEvents()
        assert canvas.scope == "combined" and views["combined"].isChecked()
        assert canvas.selection == ("parasite", 3)
        _scene_click(canvas, p3.x, p3.y, qapp)
        assert canvas.selection == ("parasite", 3)
        _scene_click(canvas, n2.x, n2.y, qapp)
        assert canvas.selection == ("nucleus", 2)

        views["ch2"].click()
        qapp.processEvents()
        assert canvas.scope == "ch2" and canvas.selection is None
        views["combined"].click()
        qapp.processEvents()
        assert canvas.scope == "combined"

        # Nucleus editor shortcut is independent of channel; CH2 refuses it cleanly.
        QTest.keyClick(canvas, Qt.Key_N)
        qapp.processEvents()
        assert "nuclei (n)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_R, Qt.ShiftModifier)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        QTest.keyClick(canvas, Qt.Key_N)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_R, Qt.ShiftModifier)
        qapp.processEvents()
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        QTest.keyClick(canvas, Qt.Key_N)
        qapp.processEvents()
        assert "nuclei (n)" in _tool_target_text(win).lower()

        # Leaving CH1 cancels an in-progress nucleus and clears edit mode.
        QTest.mousePress(
            canvas.viewport(), Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 350, 280)
        )
        assert canvas.has_gesture
        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        assert not canvas.has_gesture
        assert "review (shift+r)" in _tool_target_text(win).lower()
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        QTest.keyClick(canvas, Qt.Key_N)
        qapp.processEvents()
        QTest.mousePress(
            canvas.viewport(), Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 350, 280)
        )
        assert canvas.has_gesture
        views["ch2"].click()
        qapp.processEvents()
        assert not canvas.has_gesture
        assert "review (shift+r)" in _tool_target_text(win).lower()
    finally:
        _close_window(win, qapp)


def test_ch1_geometry_lock_isolated_from_assigned_parasite_and_undo(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        _select_nucleus(win, 1, qapp)
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()

        assert state.geometry_locked_hosts == {1}
        assert state.locked_hosts == set()
        assert state.locked_targets == set()
        assert state.is_geometry_locked(("nucleus", 1), result)
        assert not state.is_geometry_locked(("parasite", 1), result)
        assert result.stats.n_amas == 2
        assert result.stats.per_host_counts[1] == 2

        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        _select_parasite(win, 1, qapp)
        _tool(win, "move_parasite", qapp)
        _scene_click(canvas, 200, 150, qapp)
        p1 = next(p for p in result.parasites if p.id == 1)
        assert abs(p1.x - 200.0) <= 2.0 and abs(p1.y - 150.0) <= 2.0

        QTest.keyClick(canvas, Qt.Key_3)
        qapp.processEvents()
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "lock", qapp)
        assert 1 in state.locked_hosts
        _select_parasite(win, 1, qapp)
        _tool(win, "move_parasite", qapp)
        before = (p1.x, p1.y)
        _scene_click(canvas, 300, 300, qapp)
        assert (p1.x, p1.y) == before, "full CH4 lock must freeze an owned parasite"

        _undo(win, qapp)
        state = _review_state(win)
        assert 1 not in state.locked_hosts and 1 in state.geometry_locked_hosts
        p1 = next(p for p in result.parasites if p.id == 1)
        assert abs(p1.x - 200.0) <= 2.0 and abs(p1.y - 150.0) <= 2.0
        _undo(win, qapp)
        state = _review_state(win)
        p1 = next(p for p in result.parasites if p.id == 1)
        assert abs(p1.x - 102.0) <= 2.0 and abs(p1.y - 94.0) <= 2.0
        assert p1.assigned_cell_id == 1
        _undo(win, qapp)
        state = _review_state(win)
        assert state.geometry_locked_hosts == set()
        assert state.locked_hosts == set()
        assert result.stats.per_host_counts[1] == 2
    finally:
        _close_window(win, qapp)


def test_ch1_geometry_lock_and_parasite_lock_undo_steps(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        _select_nucleus(win, 1, qapp)
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.geometry_locked_hosts == {1}
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.geometry_locked_hosts == set()
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.geometry_locked_hosts == {1}
        _undo(win, qapp)
        state = _review_state(win)
        assert state.geometry_locked_hosts == set()
        assert not state.is_geometry_locked(("nucleus", 1), result)
        _undo(win, qapp)
        state = _review_state(win)
        assert state.geometry_locked_hosts == {1}
        _undo(win, qapp)
        state = _review_state(win)
        assert state.geometry_locked_hosts == set()

        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        p3 = next(p for p in result.parasites if p.id == 3)
        before = result.stats.to_dict()
        _scene_click(canvas, p3.x, p3.y, qapp)
        assert canvas.selection == ("parasite", 3)
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.locked_targets == {3}
        assert state.geometry_locked_hosts == set()
        assert state.locked_hosts == set()
        assert result.stats.to_dict() == before
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.locked_targets == set()
        QTest.keyClick(canvas, Qt.Key_K)
        qapp.processEvents()
        assert state.locked_targets == {3}
        _undo(win, qapp)
        state = _review_state(win)
        assert state.locked_targets == set()
    finally:
        _close_window(win, qapp)


def test_midpoint_insert_adjacent_merge_and_invalid_edits(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        _canvas(win).zoom_1to1()
        qapp.processEvents()
        result = win.current_result()
        canvas = _canvas(win)
        commits: list[tuple[int, list[tuple[float, float]]]] = []
        canvas.geometry_committed.connect(
            lambda nid, pts: commits.append((int(nid), [(float(x), float(y)) for x, y in pts]))
        )
        nucleus = _draw_polygon_nucleus(
            win, canvas, qapp, ((200, 270), (270, 270), (270, 330), (200, 330))
        )
        nid = nucleus.id
        assert len(nucleus.contour_xy) == 4
        assert abs(nucleus.x - 235.0) <= 4.0 and abs(nucleus.y - 300.0) <= 4.0
        _tool(win, "edit", qapp)
        _scene_click(canvas, nucleus.x, nucleus.y, qapp)
        assert canvas.selection == ("nucleus", nid)
        viewport = canvas.viewport()
        interior_cursor = viewport.cursor().pixmap().toImage()
        mid = _view_pos(canvas, 235.0, 270.0)
        QTest.mouseMove(viewport, mid)
        qapp.processEvents()
        assert viewport.cursor().shape() == Qt.BitmapCursor
        assert canvas.cursor_action_icon == ("contour", None, False)
        assert viewport.cursor().pixmap().toImage() != interior_cursor

        before_vertices = len(nucleus.contour_xy)
        before_commits = len(commits)
        QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, mid)
        qapp.processEvents()
        nucleus = next(n for n in result.nuclei if n.id == nid)
        assert len(nucleus.contour_xy) == before_vertices + 1
        inserted = min(
            nucleus.contour_xy,
            key=lambda p: (float(p[0]) - 235.0) ** 2 + (float(p[1]) - 270.0) ** 2,
        )
        assert math.hypot(float(inserted[0]) - 235.0, float(inserted[1]) - 270.0) <= 2.0
        assert len(commits) == before_commits + 1 and commits[-1][0] == nid
        dest = (float(inserted[0]), float(inserted[1]))

        # Dragging adjacent A onto the inserted vertex merges only A, keeps dest.
        _scene_drag(canvas, 200.0, 270.0, dest[0], dest[1], qapp)
        nucleus = next(n for n in result.nuclei if n.id == nid)
        assert len(nucleus.contour_xy) == before_vertices
        assert min(
            math.hypot(float(px) - dest[0], float(py) - dest[1])
            for px, py in nucleus.contour_xy
        ) <= 1.0
        assert min(
            math.hypot(float(px) - 200.0, float(py) - 270.0)
            for px, py in nucleus.contour_xy
        ) > 5.0
        assert len(commits) == before_commits + 2

        _undo(win, qapp)
        nucleus = next(n for n in result.nuclei if n.id == nid)
        assert len(nucleus.contour_xy) == before_vertices + 1
        assert min(
            math.hypot(float(px) - 200.0, float(py) - 270.0)
            for px, py in nucleus.contour_xy
        ) <= 1.0
        _scene_click(canvas, nucleus.x, nucleus.y, qapp)
        assert canvas.selection == ("nucleus", nid)

        # Dragging A near a non-adjacent vertex only moves it, never merges.
        _scene_drag(canvas, 200.0, 270.0, 265.0, 324.0, qapp)
        nucleus = next(n for n in result.nuclei if n.id == nid)
        assert len(nucleus.contour_xy) == before_vertices + 1
        assert min(
            math.hypot(float(px) - 265.0, float(py) - 324.0)
            for px, py in nucleus.contour_xy
        ) <= 2.0
        assert min(
            math.hypot(float(px) - 270.0, float(py) - 330.0)
            for px, py in nucleus.contour_xy
        ) <= 1.0
        assert len(commits) == before_commits + 3
        _undo(win, qapp)

        # A press with tiny movement is selection-safe and leaves geometry alone.
        nucleus = next(n for n in result.nuclei if n.id == nid)
        _scene_click(canvas, nucleus.x, nucleus.y, qapp)
        assert canvas.selection == ("nucleus", nid)
        contour_before = [(float(px), float(py)) for px, py in nucleus.contour_xy]
        commits_before = len(commits)
        start = _view_pos(canvas, 200.0, 270.0)
        nudged = QPoint(start.x() + 2, start.y())
        QTest.mousePress(viewport, Qt.LeftButton, Qt.NoModifier, start)
        QTest.mouseMove(viewport, nudged)
        qapp.processEvents()
        QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, nudged)
        qapp.processEvents()
        nucleus = next(n for n in result.nuclei if n.id == nid)
        assert [(float(px), float(py)) for px, py in nucleus.contour_xy] == contour_before
        assert len(commits) == commits_before
        assert not canvas.has_gesture

        # Merging two vertices of a triangle would leave <3 vertices: revert all.
        triangle = _draw_polygon_nucleus(
            win, canvas, qapp, ((320, 40), (400, 40), (400, 110))
        )
        _tool(win, "edit", qapp)
        _scene_click(canvas, 373, 63, qapp)
        assert canvas.selection == ("nucleus", triangle.id)
        tri_before = [(float(px), float(py)) for px, py in triangle.contour_xy]
        assert len(tri_before) == 3
        commits_before = len(commits)
        _scene_drag(canvas, 320.0, 40.0, 400.0, 40.0, qapp)
        triangle = next(n for n in result.nuclei if n.id == triangle.id)
        assert [(float(px), float(py)) for px, py in triangle.contour_xy] == tri_before
        assert len(commits) == commits_before
        assert not canvas.has_gesture
    finally:
        _close_window(win, qapp)


def test_edit_press_over_parasite_keeps_nucleus_edit_context(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        commits: list[int] = []
        canvas.geometry_committed.connect(lambda nid, _pts: commits.append(int(nid)))
        nucleus = _draw_polygon_nucleus(
            win, canvas, qapp, ((430, 60), (510, 60), (510, 130), (430, 130))
        )
        _tool(win, "edit", qapp)
        _scene_click(canvas, nucleus.x, nucleus.y, qapp)
        assert canvas.selection == ("nucleus", nucleus.id)
        before_vertices = len(nucleus.contour_xy)
        p4 = next(p for p in result.parasites if p.id == 4)
        _scene_click(canvas, p4.x, p4.y, qapp)
        assert canvas.selection == ("nucleus", nucleus.id)
        assert not _visible_widgets(win, QPushButton, "review_radial_choose_parasite")
        nucleus = next(n for n in result.nuclei if n.id == nucleus.id)
        assert len(nucleus.contour_xy) == before_vertices + 1
        assert commits == [nucleus.id]
        assert any(p.id == 4 for p in result.parasites)
        assert result.stats.n_extracellular == 1
    finally:
        _close_window(win, qapp)


def test_v_tap_hides_markup_and_hold_lens_hides_only_inside_white_circle(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        _canvas(win).zoom_1to1()
        qapp.processEvents()
        result = win.current_result()
        canvas = _canvas(win)
        viewport = canvas.viewport()
        p3 = next(p for p in result.parasites if p.id == 3)
        p4 = next(p for p in result.parasites if p.id == 4)
        p4_view = _view_pos(canvas, p4.x, p4.y)
        p3_view = _view_pos(canvas, p3.x, p3.y)
        visible_before = len(_visible_scene_items(canvas))
        before = _grab(canvas)

        # V tap toggles all markup off and back on; H no longer hides anything.
        QTest.keyClick(canvas, Qt.Key_V)
        qapp.processEvents()
        assert canvas.annotations_hidden is True
        assert len(_visible_scene_items(canvas)) < visible_before
        bare = _grab(canvas)
        QTest.keyClick(canvas, Qt.Key_V)
        qapp.processEvents()
        assert canvas.annotations_hidden is False
        assert len(_visible_scene_items(canvas)) == visible_before

        # Pick the strongest visible marker pixel near p4 as the lens centre.
        best = (-1, p4_view.x(), p4_view.y())
        for yy in range(p4_view.y() - 14, p4_view.y() + 15):
            for xx in range(p4_view.x() - 14, p4_view.x() + 15):
                diff = sum(abs(a - b) for a, b in zip(_rgb(before, xx, yy), _rgb(bare, xx, yy)))
                if diff > best[0]:
                    best = (diff, xx, yy)
        assert best[0] >= 120, f"no bright p4 marker found near {p4_view}: {best[0]}"
        px, py = best[1], best[2]
        before_px = _rgb(before, px, py)
        bare_px = _rgb(bare, px, py)
        QTest.mouseMove(viewport, QPoint(px, py))
        qapp.processEvents()

        QTest.keyPress(canvas, Qt.Key_V)
        _wait_v_hold(canvas)
        assert canvas.annotations_hidden is False
        assert len(_visible_scene_items(canvas)) == visible_before
        held = _grab(canvas)
        center = _rgb(held, px, py)
        assert max(before_px) >= 180 and max(center) <= 120
        assert center == bare_px, f"lens shows different pixels from the bare image: {center} vs {bare_px}"
        for step in range(8):
            angle = step * math.pi / 4.0
            rx = px + int(round(72.0 * math.cos(angle)))
            ry = py + int(round(72.0 * math.sin(angle)))
            assert _near_white(held, rx, ry), f"missing white lens boundary near {(rx, ry)}"
        p3x, p3y = p3_view.x(), p3_view.y()
        assert math.hypot(p3x - px, p3y - py) > 90.0
        assert _rgb(held, p3x, p3y) == _rgb(before, p3x, p3y), (
            "V hold changed markup outside the lens circle"
        )

        QTest.keyRelease(canvas, Qt.Key_V)
        qapp.processEvents()
        assert not canvas.v_hold_active
        assert canvas.annotations_hidden is False
        assert _rgb(_grab(canvas), px, py) == before_px

        # Hold temporarily reveals markup even from the hidden tap state, then
        # release restores the prior hidden toggle.
        QTest.keyClick(canvas, Qt.Key_V)
        qapp.processEvents()
        assert canvas.annotations_hidden is True
        QTest.keyPress(canvas, Qt.Key_V)
        _wait_v_hold(canvas)
        assert canvas.annotations_hidden is False
        assert len(_visible_scene_items(canvas)) == visible_before
        hidden_hold = _grab(canvas)
        assert _rgb(hidden_hold, px, py) != before_px
        QTest.keyRelease(canvas, Qt.Key_V)
        qapp.processEvents()
        assert not canvas.v_hold_active
        assert canvas.annotations_hidden is True
        QTest.keyClick(canvas, Qt.Key_V)
        qapp.processEvents()
        assert canvas.annotations_hidden is False
        restored = _grab(canvas)
        assert _rgb(restored, px, py) == before_px
        assert _rgb(restored, p3x, p3y) == _rgb(before, p3x, p3y)
    finally:
        _close_window(win, qapp)


def test_radial_sticky_add_cursor_glyphs_and_click_semantics(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        viewport = canvas.viewport()
        original_ids = {p.id for p in result.parasites}

        _scene_click(canvas, 350, 160, qapp, button=Qt.RightButton)
        ring = [
            b
            for b in win.findChildren(QPushButton)
            if b.isVisible() and b.property("role") == "ring"
        ]
        assert ring, "right-click did not open radial ring actions"
        assert all(not b.icon().isNull() for b in ring), (
            "radial actions must render custom bitmap icons"
        )
        _click_radial(win, "review_radial_add_amastigote", qapp)

        first_ids = {p.id for p in result.parasites} - original_ids
        assert len(first_ids) == 1, "sticky radial add must apply once immediately"
        first = next(p for p in result.parasites if p.id in first_ids)
        assert first.manual and first.kind == "amastigote"
        assert (first.x, first.y) == pytest.approx((350.0, 160.0), abs=1.0)
        assert "mark amastigote (a)" in _tool_target_text(win).lower()
        assert canvas.armed_command is None

        # Cursor glyphs are custom pixmap cursors per (glyph, badge, danger).
        QTest.mouseMove(viewport, _view_pos(canvas, 300, 300))
        qapp.processEvents()
        assert canvas.cursor_action_icon == ("amastigote", "add", False)
        add_cursor = viewport.cursor()
        add_key = ("cross", "amastigote", "add", False)
        assert add_key in canvas._mode_cursors
        assert not add_cursor.pixmap().isNull()
        assert (
            add_cursor.pixmap().cacheKey()
            == canvas._mode_cursors[add_key].pixmap().cacheKey()
        )

        # The armed kind stays active: the next empty click adds another mark.
        second_ids = {p.id for p in result.parasites} - original_ids - first_ids
        assert not second_ids
        _scene_click(canvas, 320, 300, qapp)
        second_ids = {p.id for p in result.parasites} - original_ids - first_ids
        assert len(second_ids) == 1, "sticky add did not stay armed after first click"
        second = next(p for p in result.parasites if p.id in second_ids)
        assert second.kind == "amastigote" and second.manual
        assert (second.x, second.y) == pytest.approx((320.0, 300.0), abs=1.0)
        after_adds = {p.id for p in result.parasites}

        # Hovering another kind shows the swap badge; click replaces in place.
        p3 = next(p for p in result.parasites if p.id == 3)
        QTest.mouseMove(viewport, _view_pos(canvas, p3.x, p3.y))
        qapp.processEvents()
        assert canvas.cursor_action_icon == ("amastigote", "swap", False)
        swap_cursor = viewport.cursor()
        assert swap_cursor.pixmap().cacheKey() != add_cursor.pixmap().cacheKey()
        count_before_swap = len(result.parasites)
        _scene_click(canvas, p3.x, p3.y, qapp)
        assert p3.kind == "amastigote"
        assert len(result.parasites) == count_before_swap
        assert {p.id for p in result.parasites} == after_adds

        # Hovering the same kind is a plain glyph with no badge; click no-ops.
        QTest.mouseMove(viewport, _view_pos(canvas, p3.x, p3.y))
        qapp.processEvents()
        assert canvas.cursor_action_icon == ("amastigote", None, False)
        plain_cursor = viewport.cursor()
        assert not plain_cursor.pixmap().isNull()
        assert plain_cursor.pixmap().cacheKey() not in (
            add_cursor.pixmap().cacheKey(),
            swap_cursor.pixmap().cacheKey(),
        )
        stats_before_noop = result.stats.to_dict()
        selection_before_noop = canvas.selection
        _scene_click(canvas, p3.x, p3.y, qapp)
        assert {p.id for p in result.parasites} == after_adds
        assert result.stats.to_dict() == stats_before_noop
        assert canvas.selection == selection_before_noop

        # Clicks on blank canvas outside the image never add a clamped mark.
        # Pick a point in whichever letterbox margin the production shell
        # viewport actually has around the fitted image.
        top_left = canvas.mapFromScene(QPointF(0.0, 0.0))
        bottom_right = canvas.mapFromScene(QPointF(float(WIDTH), float(HEIGHT)))
        margins = {
            "left": top_left.x(),
            "top": top_left.y(),
            "right": viewport.width() - bottom_right.x(),
            "bottom": viewport.height() - bottom_right.y(),
        }
        side = max(margins, key=margins.get)
        assert margins[side] >= 4, f"fitted image leaves no blank margin: {margins}"
        if side == "left":
            outside = QPoint(1, viewport.height() // 2)
        elif side == "right":
            outside = QPoint(viewport.width() - 2, viewport.height() // 2)
        elif side == "top":
            outside = QPoint(viewport.width() // 2, 1)
        else:
            outside = QPoint(viewport.width() // 2, viewport.height() - 2)
        outside_scene = canvas.mapToScene(outside)
        assert not (
            0.0 <= outside_scene.x() <= float(WIDTH)
            and 0.0 <= outside_scene.y() <= float(HEIGHT)
        ), f"expected off-image point, got scene {outside_scene}"
        assert viewport.rect().contains(outside)
        QTest.mouseMove(viewport, outside)
        qapp.processEvents()
        assert canvas.cursor_action_icon == ("amastigote", None, False)
        QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, outside)
        qapp.processEvents()
        assert {p.id for p in result.parasites} == after_adds
        assert result.stats.to_dict() == stats_before_noop

        # V hold takes precedence over the armed tool without cancelling it.
        QTest.mouseMove(viewport, _view_pos(canvas, 300, 300))
        qapp.processEvents()
        assert canvas.cursor_action_icon == ("amastigote", "add", False)
        QTest.keyPress(canvas, Qt.Key_V)
        _wait_v_hold(canvas)
        assert canvas.v_hold_active
        assert canvas.cursor_action_icon is None
        QTest.keyRelease(canvas, Qt.Key_V)
        qapp.processEvents()
        assert not canvas.v_hold_active
        QTest.mouseMove(viewport, _view_pos(canvas, 300, 300))
        qapp.processEvents()
        assert canvas.cursor_action_icon == ("amastigote", "add", False)
        assert "mark amastigote (a)" in _tool_target_text(win).lower()

        # Escape resets an idle armed tool; in a draft it cancels only gesture.
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()
        assert canvas.cursor_action_icon is None

        _tool(win, "edit", qapp)
        QTest.mousePress(
            canvas.viewport(), Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 300, 140)
        )
        assert canvas.has_gesture
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert not canvas.has_gesture
        assert "nuclei (n)" in _tool_target_text(win).lower()
        # QTest keeps the button held across windows unless it is released.
        QTest.mouseRelease(canvas.viewport(), Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, 300, 140))
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert "review (shift+r)" in _tool_target_text(win).lower()
    finally:
        _close_window(win, qapp)


def test_armed_radial_review_action_persists_until_escape_or_channel_reset(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        n1 = next(n for n in result.nuclei if n.id == 1)
        _scene_click(canvas, 240, 90, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_exclude", qapp)
        assert result.stats.n_cells_total == 2
        assert canvas.armed_command == "exclude"
        assert "exclude (e)" in _tool_target_text(win).lower()

        # Armed review commands stay active for subsequent left clicks.
        _scene_click(canvas, n1.x, n1.y, qapp)
        assert result.stats.n_cells_total == 1
        assert canvas.armed_command == "exclude"

        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert canvas.armed_command is None
        assert "review (shift+r)" in _tool_target_text(win).lower()

        # Arm again by restoring nucleus #2 through the radial, then switch to
        # an incompatible channel: armed exclude must clear while stats hold.
        _scene_click(canvas, 240, 90, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_exclude", qapp)
        assert result.stats.n_cells_total == 2
        assert canvas.armed_command == "exclude"
        stats_before_channel = result.stats.to_dict()
        QTest.keyClick(canvas, Qt.Key_2)
        qapp.processEvents()
        assert canvas.scope == "ch2"
        assert canvas.armed_command is None
        target_text = _tool_target_text(win).lower()
        assert "review (shift+r)" in target_text and "parasites" in target_text
        assert result.stats.to_dict() == stats_before_channel
        _scene_click(canvas, 180, 230, qapp)
        assert canvas.selection == ("parasite", 3)
        assert result.stats.to_dict() == stats_before_channel
    finally:
        _close_window(win, qapp)


class _CursorInfo(ctypes.Structure):
    _fields_ = [
        ("size", wintypes.DWORD),
        ("flags", wintypes.DWORD),
        ("handle", wintypes.HANDLE),
        ("point", wintypes.POINT),
    ]


@pytest.fixture
def native_user32(qapp):
    if qapp.platformName() != "windows":
        pytest.skip("requires native Windows QPA; run with QT_QPA_PLATFORM=windows")
    user32 = ctypes.windll.user32
    user32.GetCursorInfo.argtypes = [ctypes.POINTER(_CursorInfo)]
    user32.GetCursorInfo.restype = wintypes.BOOL
    user32.mouse_event.argtypes = [wintypes.DWORD] * 4 + [ctypes.c_size_t]
    user32.mouse_event.restype = None
    user32.SetForegroundWindow.argtypes = [wintypes.HWND]
    user32.SetForegroundWindow.restype = wintypes.BOOL
    user32.GetForegroundWindow.restype = wintypes.HWND
    return user32


def _native_cursor_handle(user32):
    info = _CursorInfo(size=ctypes.sizeof(_CursorInfo))
    assert user32.GetCursorInfo(ctypes.byref(info))
    assert info.flags & 1 and info.handle
    return info.handle


@pytest.mark.parametrize("mark_with_rmb", [True, False], ids=["drag-release", "click-then-choose"])
def test_native_windows_radial_activates_parasite_cursor(tmp_path, qapp, native_user32, mark_with_rmb):
    # QTest.mouseClick bypasses the Windows release/context-menu sequence.
    left_down, left_up, right_down, right_up = 0x0002, 0x0004, 0x0008, 0x0010
    saved_pos = QCursor.pos()
    win = _make_window(tmp_path, qapp)
    held_buttons = 0

    def button_event(flag):
        nonlocal held_buttons
        if flag in (left_down, right_down):
            held_buttons |= flag
        else:
            held_buttons &= ~(flag >> 1)
        native_user32.mouse_event(flag, 0, 0, 0, 0)
        QTest.qWait(80)

    try:
        win.activateWindow()
        win.raise_()
        hwnd = int(win.winId())
        native_user32.SetForegroundWindow(hwnd)
        canvas = _canvas(win)
        viewport = canvas.viewport()
        win.editor.view_buttons["ch2"].click()
        QCursor.setPos(viewport.mapToGlobal(_view_pos(canvas, 320, 160)))
        QTest.qWait(80)
        QCursor.setPos(viewport.mapToGlobal(_view_pos(canvas, 350, 160)))
        QTest.qWait(80)
        assert native_user32.GetForegroundWindow() == hwnd
        arrow = _native_cursor_handle(native_user32)
        result = win.current_result()
        original_ids = {p.id for p in result.parasites}

        button_event(right_down)
        if not mark_with_rmb:
            button_event(right_up)
        sectors = _visible_widgets(win, QPushButton, "review_radial_add_amastigote")
        assert sectors, "native RMB did not leave the add sector available"
        sector, = sectors
        QCursor.setPos(sector.mapToGlobal(sector.rect().center()))
        QTest.qWait(80)
        hover, = _visible_widgets(win, QLabel, "review_radial_hover_label")
        assert hover.text() == "Add amastigote here (<u>4</u>)"
        if mark_with_rmb:
            button_event(right_up)
        else:
            button_event(left_down)
            button_event(left_up)

        added, = [p for p in result.parasites if p.id not in original_ids]
        assert added.manual and added.kind == "amastigote"
        assert (added.x, added.y) == pytest.approx((350.0, 160.0), abs=1.0)
        assert _native_cursor_handle(native_user32) != arrow

        QCursor.setPos(viewport.mapToGlobal(_view_pos(canvas, 300, 300)))
        QTest.qWait(80)
        assert canvas.cursor_action_icon == ("amastigote", "add", False)
        add_cursor = _native_cursor_handle(native_user32)
        assert add_cursor != arrow

        QCursor.setPos(viewport.mapToGlobal(_view_pos(canvas, 180, 230)))
        QTest.qWait(80)
        assert canvas.cursor_action_icon == ("amastigote", "swap", False)
        assert _native_cursor_handle(native_user32) not in (arrow, add_cursor)
    finally:
        if held_buttons:
            native_user32.mouse_event(held_buttons << 1, 0, 0, 0, 0)
            QTest.qWait(80)
        _close_window(win, qapp)
        QCursor.setPos(saved_pos)


def test_production_editor_edits_dirty_named_save_reload_pending_and_decisions(
    tmp_path: Path, qapp, monkeypatch
):
    def fail_dialog(*_args, **_kwargs):
        raise AssertionError("unexpected modal dialog during session save/load")

    monkeypatch.setattr(QMessageBox, "critical", fail_dialog)
    monkeypatch.setattr(QMessageBox, "warning", fail_dialog)
    session = _make_session(tmp_path)
    # Unreviewed fields carry an empty per-field review state until edited.
    win = _make_window(tmp_path, qapp, session=session)
    try:
        _select_field(win, 0, qapp)
        assert not win.editor.act_auto.isChecked(), "auto-recalculate must be off for deterministic edits"
        assert win._dirty is False
        field_a, field_b = win.session.results
        assert field_a.review_state is not None and field_a.review_state.is_empty()
        assert field_b.review_state is not None and field_b.review_state.is_empty()
        b_stats_before = field_b.stats.to_dict()
        row_a_before = win.list_images.item(0)
        row_a_snapshot = (
            row_a_before.text(),
            row_a_before.icon().cacheKey(),
            row_a_before.toolTip(),
        )
        row_b_before = win.list_images.item(1)
        row_b_snapshot = (
            row_b_before.text(),
            row_b_before.icon().cacheKey(),
            row_b_before.toolTip(),
        )

        # Real reviewer edits on field A only: discard a trypomastigote and
        # exclude a nucleus through the editor's tested gesture/command surface.
        _select_parasite(win, 3, qapp)
        _apply_action(win, "discard", qapp)
        assert field_a.stats.n_tripos == 0
        _select_nucleus(win, 2, qapp)
        _apply_action(win, "exclude", qapp)
        assert field_a.stats.n_cells_total == 2

        state_a = field_a.review_state
        assert state_a is not None
        assert state_a.discarded_targets == {3}
        assert state_a.excluded_hosts == {2}
        assert state_a.pending_edits > 0
        pending_saved = state_a.pending_edits
        assert win._dirty is True
        # The untouched inactive field gains neither decisions nor dirty state.
        assert field_b.review_state is not None and field_b.review_state.is_empty()
        assert field_b.stats.to_dict() == b_stats_before
        row_a_after = win.list_images.item(0)
        assert (
            row_a_after.text(),
            row_a_after.icon().cacheKey(),
            row_a_after.toolTip(),
        ) != row_a_snapshot
        row_b_after = win.list_images.item(1)
        assert (
            row_b_after.text(),
            row_b_after.icon().cacheKey(),
            row_b_after.toolTip(),
        ) == row_b_snapshot

        saved_path = tmp_path / "review-session.json"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda *_args, **_kwargs: (str(saved_path), "JSON Files (*.json)"),
        )
        win._on_save_session()
        qapp.processEvents()
        assert saved_path.exists()
        assert win._session_path == saved_path
        assert win._dirty is False
        # Named save persists the per-field pending counter and decisions.
        assert field_a.review_state is state_a
        assert field_a.review_state.pending_edits == pending_saved
        assert field_a.review_state.discarded_targets == {3}
        assert field_a.review_state.excluded_hosts == {2}

        # Reload the named session through the production load flow.
        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda *_args, **_kwargs: (str(saved_path), "JSON Files (*.json)"),
        )
        win._on_load_session()
        qapp.processEvents()
        assert win._session_path == saved_path
        assert win._dirty is False
        assert len(win.session.results) == 2
        reloaded_a, reloaded_b = win.session.results
        assert reloaded_a.review_state is not None
        assert reloaded_a.review_state.discarded_targets == {3}
        assert reloaded_a.review_state.excluded_hosts == {2}
        assert reloaded_a.review_state.pending_edits == pending_saved
        assert reloaded_a.stats.n_tripos == 0
        assert reloaded_a.stats.n_cells_total == 2
        # Per-field isolation survives the disk round-trip: B stays untouched.
        assert reloaded_b.review_state is not None and reloaded_b.review_state.is_empty()
        assert reloaded_b.stats.to_dict() == b_stats_before

        # Switching fields in the production queue keeps A's decisions intact.
        _select_field(win, 1, qapp)
        assert win.editor.canvas.annotations_hidden is False
        _select_field(win, 0, qapp)
        current = win.current_result()
        assert current is reloaded_a
        assert current.review_state is not None
        assert current.review_state.discarded_targets == {3}
        assert current.review_state.excluded_hosts == {2}
    finally:
        _close_window(win, qapp)


def test_draw_two_nuclei_inside_discarded_detection(tmp_path: Path, qapp):
    ch1 = _write_image(tmp_path / "merged_ch1.png", 30)
    ch2 = _write_image(tmp_path / "merged_ch2.png", 50)
    merged = _nucleus(1, 260.0, 180.0, radius=80.0)
    field = make_field(
        sample_id="merged",
        condition="synthetic",
        field_label="merged",
        field_number=1,
        timepoint="0hpi",
        ch1_path=ch1,
        ch2_path=ch2,
        hosts=[merged],
        targets=[],
        border_hosts=[],
        stats=compute_stats([merged], []),
        applied_config=make_config(),
        image_width=WIDTH,
        image_height=HEIGHT,
        review_state=ReviewState(TCRUZI_PROFILE),
        reviewed=False,
    )
    original_labels = field.ensure_nuclei_labels()
    assert original_labels is not None
    # A hole distinguishes exact restoration from rebuilding the radius-80 disk.
    original_labels[172:175, 253:257] = 0
    session = SessionData(
        root_dir=str(tmp_path),
        config=make_config(),
        results=[field],
    )
    win = _make_window(tmp_path, qapp, session=session)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        assert result.stats.n_cells_total == 1
        assert result.parasites == []

        # Target nuclei (CH1), select the merged detection and discard it.
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        state = _review_state(win)
        assert state.discarded_hosts == {1}
        assert merged in result.nuclei
        assert result.stats.n_cells_total == 0

        # Two disjoint squares wholly inside the merged detection's r=80 disk.
        polygon_a = [(215.0, 165.0), (245.0, 165.0), (245.0, 200.0), (215.0, 200.0)]
        polygon_b = [(275.0, 165.0), (305.0, 165.0), (305.0, 200.0), (275.0, 200.0)]
        first = _draw_polygon_nucleus(win, canvas, qapp, polygon_a)
        second = _draw_polygon_nucleus(win, canvas, qapp, polygon_b)

        new_ids = {n.id for n in result.nuclei if n.id != 1}
        assert len(new_ids) == 2, (
            "expected two new nuclei inside the discarded detection, "
            f"got ids {sorted(n.id for n in result.nuclei)}"
        )
        assert first.id in new_ids and second.id in new_ids and first.id != second.id
        assert state.created_hosts == new_ids
        assert state.discarded_hosts == {1}
        assert merged in result.nuclei
        assert result.stats.n_cells_total == 2
        assert result.stats.n_cells_uninfected == 2
        assert result.stats.n_cells_infected == 0
        assert result.stats.n_amas == 0
        assert result.stats.n_tripos == 0
        assert result.stats.n_extracellular == 0

        drawn = {n.id: n for n in result.nuclei if n.id in new_ids}
        for nid, polygon in ((first.id, polygon_a), (second.id, polygon_b)):
            nucleus = drawn[nid]
            assert nucleus.manual
            assert nucleus.contour_xy is not None
            assert len(nucleus.contour_xy) == len(polygon)
            for (px, py), (qx, qy) in zip(nucleus.contour_xy, polygon):
                assert math.hypot(px - qx, py - qy) <= 1.0

        labels = result.nuclei_labels
        assert labels is not None
        # Both masks survive recalculation without claiming the gap.
        _recalculate(win, qapp)
        assert result.stats.n_cells_total == 2
        np.testing.assert_array_equal(result.nuclei_labels, labels)
        assert not np.any(labels == 1)
        assert int(labels[180, 260]) == 0
        assert int(labels[180, 230]) == first.id
        assert int(labels[180, 290]) == second.id

        # The old center remains selectable for Restore, but restoring into
        # either replacement must not change the result.
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        assert "overlap" in win.status_bar.currentMessage().lower()
        assert _review_state(win).discarded_hosts == {1}
        assert result.stats.n_cells_total == 2
        np.testing.assert_array_equal(result.nuclei_labels, labels)

        path = tmp_path / "split.json"
        save_session(session, path, TCRUZI_PROFILE)
        loaded_session = load_session(path, TCRUZI_PROFILE)
        loaded = loaded_session.results[0]
        np.testing.assert_array_equal(loaded.nuclei_labels, labels)
        assert loaded.stats.n_cells_total == 2
        # Even a rebuild must not bring the archived nucleus back into the raster.
        loaded.invalidate_nuclei_labels()
        rebuilt = loaded.ensure_nuclei_labels()
        assert rebuilt[180, 260] == 0
        np.testing.assert_array_equal(rebuilt[180, [230, 290]], [first.id, second.id])

        # Undo from the original live field returns the exact prior raster.
        _undo(win, qapp)
        _undo(win, qapp)
        assert {n.id for n in result.nuclei} == {1}
        assert _review_state(win).discarded_hosts == {1}
        np.testing.assert_array_equal(result.nuclei_labels, original_labels)

        # Restore must also work in a reopened session with no undo history.
        win._load_session_object(loaded_session, session_path=path, dirty=False)
        qapp.processEvents()
        QTest.keyClick(canvas, Qt.Key_1)
        qapp.processEvents()
        first_mask = loaded.nuclei_labels == first.id
        _select_nucleus(win, first.id, qapp)
        _apply_action(win, "discard", qapp)
        _select_nucleus(win, second.id, qapp)
        _apply_action(win, "delete", qapp)
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        assert loaded.stats.n_cells_total == 1
        assert _review_state(win).discarded_hosts == {first.id}
        np.testing.assert_array_equal(loaded.nuclei_labels, original_labels)

        # A discarded enclosing mask must not hide a smaller archived contour.
        _select_nucleus(win, 1, qapp)
        _apply_action(win, "discard", qapp)
        _select_nucleus(win, first.id, qapp)
        _apply_action(win, "discard", qapp)
        assert _review_state(win).discarded_hosts == {1}
        np.testing.assert_array_equal(loaded.nuclei_labels == first.id, first_mask)
    finally:
        _close_window(win, qapp)


def _draw_territory_region(win, points, qapp) -> None:
    canvas = _canvas(win)
    _tool(win, "draw_territory", qapp)
    for x, y in points:
        _scene_click(canvas, x, y, qapp)
    QTest.keyClick(canvas, Qt.Key_Return)
    qapp.processEvents()


def _nucleus_shape_snapshot(nucleus) -> tuple:
    contour = (
        None
        if nucleus.contour_xy is None
        else [(float(x), float(y)) for x, y in nucleus.contour_xy]
    )
    return (
        int(nucleus.id),
        float(nucleus.x),
        float(nucleus.y),
        int(nucleus.area),
        float(nucleus.equiv_radius),
        float(nucleus.solidity),
        contour,
    )


def _nearest_point_distance(points, target: tuple[float, float]) -> float:
    return min(
        (math.hypot(float(x) - target[0], float(y) - target[1]) for x, y in points),
        default=float("inf"),
    )


def test_territory_draw_starts_at_click_and_shared_edit_helpers(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        nucleus1 = next(n for n in result.nuclei if n.id == 1)
        original_labels = result.ensure_nuclei_labels(make_config()).copy()
        original_shape = _nucleus_shape_snapshot(nucleus1)

        # With no territory, radial Territory starts a draft from the user's
        # first click outside the nucleus; nothing is seeded at the nucleus/RMB.
        _select_nucleus(win, 1, qapp)
        _open_radial_for_selection(win, canvas, qapp, "nucleus")
        draw_button = _visible_widgets(win, QPushButton, "review_radial_draw_territory")[0]
        assert draw_button.accessibleName() == "Territory"
        _click_radial(win, "review_radial_draw_territory", qapp)
        expected = [(50.0, 50.0), (140.0, 50.0), (140.0, 140.0), (50.0, 140.0)]
        for x, y in expected:
            _scene_click(canvas, x, y, qapp)
            assert state.territories == {}
        QTest.keyClick(canvas, Qt.Key_Return)
        qapp.processEvents()
        points = state.territories[1]
        assert len(points) == 4
        for actual, target in zip(points, expected):
            assert math.hypot(float(actual[0]) - target[0], float(actual[1]) - target[1]) <= 2.0
        assert _nearest_point_distance(points, (90.0, 90.0)) > 5.0
        assert _nucleus_shape_snapshot(
            next(n for n in result.nuclei if n.id == 1)
        ) == original_shape
        np.testing.assert_array_equal(
            result.ensure_nuclei_labels(make_config()), original_labels
        )
        pending_after_draw = state.pending_edits

        # Existing territory uses the same radial action as an editor with
        # shared vertex drag/insert/X helpers, not as a replacement draft.
        _select_nucleus(win, 1, qapp)
        _open_radial_for_selection(win, canvas, qapp, "nucleus")
        edit_button = _visible_widgets(win, QPushButton, "review_radial_draw_territory")[0]
        assert edit_button.accessibleName() == "Edit territory"
        _click_radial(win, "review_radial_draw_territory", qapp)

        _scene_drag(canvas, 50.0, 50.0, 40.0, 40.0, qapp)
        points = state.territories[1]
        assert len(points) == 4
        assert _nearest_point_distance(points, (40.0, 40.0)) <= 2.0
        assert _nearest_point_distance(points, (50.0, 50.0)) > 5.0
        assert state.pending_edits > pending_after_draw

        right_pts = sorted(
            [p for p in points if float(p[0]) > 100.0], key=lambda p: float(p[1])
        )
        assert len(right_pts) == 2
        right_mid = (
            (float(right_pts[0][0]) + float(right_pts[1][0])) / 2.0,
            (float(right_pts[0][1]) + float(right_pts[1][1])) / 2.0,
        )
        _scene_click(canvas, right_mid[0], right_mid[1], qapp)
        points = state.territories[1]
        assert len(points) == 5
        assert _nearest_point_distance(points, right_mid) <= 2.0

        left_pts = sorted(
            [p for p in points if float(p[0]) < 100.0], key=lambda p: float(p[1])
        )
        assert len(left_pts) == 2
        left_mid = (
            (float(left_pts[0][0]) + float(left_pts[1][0])) / 2.0,
            (float(left_pts[0][1]) + float(left_pts[1][1])) / 2.0,
        )
        viewport = canvas.viewport()
        pos = _view_pos(canvas, *left_mid)
        QApplication.sendEvent(
            viewport,
            QMouseEvent(
                QEvent.MouseMove, QPointF(pos), QPointF(viewport.mapToGlobal(pos)),
                Qt.NoButton, Qt.NoButton, Qt.NoModifier,
            ),
        )
        qapp.processEvents()
        QTest.keyClick(canvas, Qt.Key_C)
        qapp.processEvents()
        points = state.territories[1]
        assert len(points) == 6
        assert _nearest_point_distance(points, left_mid) <= 2.0

        _scene_click(canvas, left_mid[0], left_mid[1], qapp)
        QTest.keyClick(canvas, Qt.Key_X)
        qapp.processEvents()
        points = state.territories[1]
        assert len(points) == 5
        assert _nearest_point_distance(points, left_mid) > 2.0
        assert _nearest_point_distance(points, right_mid) <= 2.0
        assert state.pending_edits > pending_after_draw
        assert _nucleus_shape_snapshot(
            next(n for n in result.nuclei if n.id == 1)
        ) == original_shape
        assert next(n for n in result.nuclei if n.id == 1).contour_xy is None
    finally:
        _close_window(win, qapp)


def test_territory_radial_delete_undo_and_production_roundtrip(tmp_path: Path, qapp, monkeypatch):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        nucleus1 = next(n for n in result.nuclei if n.id == 1)
        nucleus_shape = _nucleus_shape_snapshot(nucleus1)
        nuclei_ids = [int(n.id) for n in result.nuclei]

        _select_nucleus(win, 1, qapp)
        _draw_territory_region(
            win, [(50, 50), (140, 50), (140, 140), (50, 140)], qapp
        )
        saved_points = [(float(x), float(y)) for x, y in state.territories[1]]
        assert len(saved_points) == 4

        saved_path = tmp_path / "territory-session.json"
        monkeypatch.setattr(
            QFileDialog,
            "getSaveFileName",
            lambda *_args, **_kwargs: (str(saved_path), "JSON Files (*.json)"),
        )
        win._on_save_session()
        qapp.processEvents()
        assert saved_path.exists()
        assert win._session_path == saved_path
        assert win._dirty is False

        monkeypatch.setattr(
            QFileDialog,
            "getOpenFileName",
            lambda *_args, **_kwargs: (str(saved_path), "JSON Files (*.json)"),
        )
        win._on_load_session()
        qapp.processEvents()
        win.editor.fit_view()
        qapp.processEvents()
        reloaded_result = win.current_result()
        reloaded_state = _review_state(win)
        assert reloaded_state.territories == {1: saved_points}
        assert [int(n.id) for n in reloaded_result.nuclei] == nuclei_ids
        assert _nucleus_shape_snapshot(
            next(n for n in reloaded_result.nuclei if n.id == 1)
        ) == nucleus_shape

        # Explicit radial Delete territory removes only the region, keeping the
        # owner nucleus and its distinct outline.
        canvas = _canvas(win)
        _select_nucleus(win, 1, qapp)
        _open_radial_for_selection(win, canvas, qapp, "nucleus")
        delete_button = _visible_widgets(
            win, QPushButton, "review_radial_delete_territory"
        )[0]
        assert delete_button.accessibleName() == "Delete territory"
        _click_radial(win, "review_radial_delete_territory", qapp)
        assert reloaded_state.territories == {}
        assert [int(n.id) for n in reloaded_result.nuclei] == nuclei_ids
        assert _nucleus_shape_snapshot(
            next(n for n in reloaded_result.nuclei if n.id == 1)
        ) == nucleus_shape

        # Ctrl+Z restores the deleted region through the shared snapshot.
        undo_action = win.editor.act_undo
        assert undo_action.shortcut().toString() == "Ctrl+Z"
        undo_action.trigger()
        qapp.processEvents()
        restored_state = _review_state(win)
        restored_result = win.current_result()
        assert restored_state.territories == {1: saved_points}
        assert _nucleus_shape_snapshot(
            next(n for n in restored_result.nuclei if n.id == 1)
        ) == nucleus_shape
    finally:
        _close_window(win, qapp)


def test_territory_illegal_shrink_and_owner_move_rejected_without_undo(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        state = _review_state(win)
        cfg = make_config()

        _select_nucleus(win, 1, qapp)
        _draw_territory_region(
            win, [(50, 50), (140, 50), (140, 140), (50, 140)], qapp
        )
        assert set(state.territories) == {1}

        # Shrinking the territory over the owner nucleus is rejected, with no
        # state/label/undo change and a readable status reason.
        _select_nucleus(win, 1, qapp)
        _tool(win, "draw_territory", qapp)
        before_points = {1: list(state.territories[1])}
        before_labels = result.ensure_nuclei_labels(cfg).copy()
        before_pending = state.pending_edits
        before_shape = _nucleus_shape_snapshot(
            next(n for n in result.nuclei if n.id == 1)
        )
        _scene_drag(canvas, 50.0, 50.0, 90.0, 90.0, qapp)
        state = _review_state(win)
        assert state.territories == before_points
        np.testing.assert_array_equal(result.ensure_nuclei_labels(cfg), before_labels)
        assert state.pending_edits == before_pending
        assert _nucleus_shape_snapshot(
            next(n for n in result.nuclei if n.id == 1)
        ) == before_shape
        message = win.statusBar().currentMessage().lower()
        assert "estimated territory" in message and "whole nucleus" in message
        _undo(win, qapp)
        assert _review_state(win).territories == {}

        # Redraw owner 1's territory, add a new nucleus and its own territory.
        _select_nucleus(win, 1, qapp)
        _draw_territory_region(
            win, [(50, 50), (140, 50), (140, 140), (50, 140)], qapp
        )
        state = _review_state(win)
        result = win.current_result()
        territory1_points = list(state.territories[1])

        new_nucleus = _draw_polygon_nucleus(
            win, canvas, qapp, ((330, 40), (390, 40), (390, 100), (330, 100))
        )
        nid = int(new_nucleus.id)
        assert nid == 4
        _select_nucleus(win, nid, qapp)
        _draw_territory_region(
            win, [(320, 30), (400, 30), (400, 110), (320, 110)], qapp
        )
        state = _review_state(win)
        result = win.current_result()
        assert set(state.territories) == {1, nid}

        # Moving the owner nucleus contour outside its territory is rejected.
        _tool(win, "edit", qapp)
        current_new = next(n for n in result.nuclei if n.id == nid)
        _scene_click(canvas, float(current_new.x), float(current_new.y), qapp)
        assert canvas.selection == ("nucleus", nid)
        before_points = {owner: list(points) for owner, points in state.territories.items()}
        before_labels = result.ensure_nuclei_labels(cfg).copy()
        before_pending = state.pending_edits
        before_shape = _nucleus_shape_snapshot(current_new)
        start_x, start_y = current_new.contour_xy[0]
        _scene_drag(canvas, float(start_x), float(start_y), 300.0, float(start_y), qapp)
        state = _review_state(win)
        assert state.territories == before_points
        np.testing.assert_array_equal(result.ensure_nuclei_labels(cfg), before_labels)
        assert state.pending_edits == before_pending
        assert _nucleus_shape_snapshot(
            next(n for n in result.nuclei if n.id == nid)
        ) == before_shape
        message = win.statusBar().currentMessage().lower()
        assert "estimated territory" in message and "whole nucleus" in message

        # The failed edit recorded no undo step: one Undo removes the last legal
        # territory draw and leaves owner 1's region and nucleus #4 untouched.
        _undo(win, qapp)
        after_undo = _review_state(win)
        after_result = win.current_result()
        assert after_undo.territories == {1: territory1_points}
        assert _nucleus_shape_snapshot(
            next(n for n in after_result.nuclei if n.id == nid)
        ) == before_shape
    finally:
        _close_window(win, qapp)


# --------------------------------------------------------- lasso selection

_LASSO_CLUSTER = (
    (282, 140),
    (315, 132),
    (350, 138),
    (402, 142),
    (412, 178),
    (382, 198),
    (338, 196),
    (295, 188),
    (282, 172),
    (282, 140),
)


def _lasso_scene(canvas, qapp, points, *, scan: int = 0) -> None:
    """Freehand Shift+LMB lasso that drops Shift before the LMB release."""
    viewport = canvas.viewport()
    canvas.setFocus()
    QApplication.sendEvent(
        canvas, QKeyEvent(QEvent.KeyPress, Qt.Key_Shift, Qt.ShiftModifier, scan, 0, 0)
    )
    qapp.processEvents()
    QTest.mousePress(viewport, Qt.LeftButton, Qt.ShiftModifier, _view_pos(canvas, *points[0]))
    qapp.processEvents()
    for x, y in points[1:]:
        QTest.mouseMove(viewport, _view_pos(canvas, x, y))
        qapp.processEvents()
    QApplication.sendEvent(
        canvas, QKeyEvent(QEvent.KeyRelease, Qt.Key_Shift, Qt.NoModifier, scan, 0, 0)
    )
    qapp.processEvents()
    QTest.mouseRelease(viewport, Qt.LeftButton, Qt.NoModifier, _view_pos(canvas, *points[-1]))
    qapp.processEvents()


def _lasso_count_text(win) -> str:
    labels = _visible_widgets(win, QLabel, "review_lasso_count")
    return labels[0].text().strip() if labels else ""


def _add_amas(win, canvas, qapp, positions) -> list[int]:
    added: list[int] = []
    result = win.current_result()
    _tool(win, "add_amastigote", qapp)
    for x, y in positions:
        _scene_click(canvas, x, y, qapp)
        added.append(max(result.parasites, key=lambda p: p.id).id)
    _tool(win, "review", qapp)
    return added


def _ctrl_z(win, qapp) -> None:
    action = win.editor.act_undo
    assert action.shortcut().toString() == "Ctrl+Z"
    action.trigger()
    qapp.processEvents()


def test_freehand_lasso_assigns_selected_group_and_one_ctrl_z_restores(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        inside = _add_amas(
            win, canvas, qapp, ((300, 160), (340, 170), (380, 150))
        )
        outside = _add_amas(win, canvas, qapp, ((460, 200),))[0]
        _scene_click(canvas, 500, 330, qapp)
        assert canvas.selection is None
        state = _review_state(win)
        base_pending = state.pending_edits
        base_stats = result.stats.to_dict()
        base_owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert all(base_owners[pid] is None for pid in (*inside, outside))

        _lasso_scene(canvas, qapp, _LASSO_CLUSTER, scan=0x36)
        assert canvas.lasso_selection == ()
        _lasso_scene(canvas, qapp, _LASSO_CLUSTER, scan=0x2A)
        group = canvas.lasso_selection
        expected = {("parasite", pid) for pid in inside}
        assert len(group) == 3 and set(group) == expected
        assert ("parasite", outside) not in group
        assert canvas.selection is None  # lasso is UI-only, not singleton selection
        assert _lasso_count_text(win) == "3 marks"
        assert "group: 3 marks" in _tool_target_text(win)
        assert result.stats.to_dict() == base_stats
        assert _review_state(win).pending_edits == base_pending
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners

        # Right-click anywhere after the lasso opens the group radial.
        _scene_click(canvas, 320, 260, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        assert _visible_widgets(win, QPushButton, "review_radial_assign")
        assert _visible_widgets(win, QPushButton, "review_radial_unassign")
        assert _visible_text(win, "review_radial_center").strip() == "3 marks"

        # Batch Assign arms one owner pick and mutates nothing until that click.
        _click_radial(win, "review_radial_assign", qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert _review_state(win).pending_edits == base_pending
        assert canvas.lasso_selection == group
        _scene_click(canvas, 320, 260, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert canvas.lasso_selection == group
        _scene_click(canvas, 240, 90, qapp)
        owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert all(owners[pid] == 2 for pid in inside)
        assert owners[outside] is None
        assert all(owners[pid] == base_owners[pid] for pid in (*range(1, 5), outside))
        assert result.stats.per_host_counts[2] == 3
        assert _review_state(win).pending_edits == base_pending + 1
        assert canvas.selection is None
        assert canvas.lasso_selection == group  # group remains for repeat operations

        # One Ctrl+Z restores the whole batch in one undo step.
        _ctrl_z(win, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert result.stats.to_dict() == base_stats
        assert _review_state(win).pending_edits == base_pending
    finally:
        _close_window(win, qapp)


def test_group_lasso_mixed_infected_cell_filters_actions_and_targets(
    tmp_path: Path, qapp
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        win.editor.view_buttons["combined"].click()
        qapp.processEvents()
        base_owners = {p.id: p.assigned_cell_id for p in result.parasites}
        base_flags = {p.id: p.flagellated for p in result.parasites}
        base_kinds = {p.id: p.kind for p in result.parasites}
        base_stats = result.stats.to_dict()

        _lasso_scene(
            canvas,
            qapp,
            ((60, 70), (120, 70), (120, 115), (60, 115), (60, 70)),
        )
        group = canvas.lasso_selection
        assert set(group) == {
            ("nucleus", 1),
            ("parasite", 1),
            ("parasite", 2),
        }
        assert _lasso_count_text(win) == "3 marks"

        _scene_click(canvas, 470, 300, qapp, button=Qt.RightButton)
        for name in (
            "review_radial_assign",
            "review_radial_unassign",
            "review_radial_reclassify_trypomastigote",
            "review_radial_exclude",
        ):
            assert _visible_widgets(win, QPushButton, name), name
        assert not _visible_widgets(win, QPushButton, "review_radial_reclassify_amastigote")

        # Assign arms a host pick for the amastigotes only; reopening the
        # group radial cancels that pick instead of blocking batch dispatch.
        _click_radial(win, "review_radial_assign", qapp)
        _scene_click(canvas, 470, 300, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_unassign", qapp)
        owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert owners[1] is None and owners[2] is None
        assert owners[3] == base_owners[3] and owners[4] == base_owners[4]
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert result.stats.to_dict() == base_stats
        assert canvas.lasso_selection == group

        # Assignment moves only the selected amastigotes to nucleus #2.
        _scene_click(canvas, 470, 300, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_assign", qapp)
        _scene_click(canvas, 240, 90, qapp)
        owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert owners[1] == 2 and owners[2] == 2
        assert owners[3] == base_owners[3] and owners[4] == base_owners[4]
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners

        # Reclassification applies only to the selected parasites, not the
        # mixed-in nucleus, and still records one undo step.
        _scene_click(canvas, 470, 300, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_reclassify_trypomastigote", qapp)
        flags = {p.id: p.flagellated for p in result.parasites}
        assert flags[1] and flags[2]
        assert flags[3] == base_flags[3] and flags[4] == base_flags[4]
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert {p.id: p.flagellated for p in result.parasites} == base_flags

        # Exclusion applies only to the selected nucleus, not the parasites,
        # and still records one undo step.
        _scene_click(canvas, 470, 300, qapp, button=Qt.RightButton)
        _click_radial(win, "review_radial_exclude", qapp)
        assert _review_state(win).excluded_hosts == {1}
        assert {p.id: p.kind for p in result.parasites} == base_kinds
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert _review_state(win).excluded_hosts == set()
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
    finally:
        _close_window(win, qapp)


def test_group_lasso_keyboard_shortcuts_apply_to_group(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        win.editor.view_buttons["combined"].click()
        qapp.processEvents()
        base_owners = {p.id: p.assigned_cell_id for p in result.parasites}
        base_kinds = {p.id: p.kind for p in result.parasites}
        base_stats = result.stats.to_dict()

        _lasso_scene(
            canvas,
            qapp,
            ((60, 70), (120, 70), (120, 115), (60, 115), (60, 70)),
        )
        group = canvas.lasso_selection
        assert set(group) == {
            ("nucleus", 1),
            ("parasite", 1),
            ("parasite", 2),
        }

        # G arms the filtered host pick instead of rejecting the single tool.
        QTest.keyClick(canvas, Qt.Key_G)
        qapp.processEvents()
        assert "Select a parasite first" not in win.statusBar().currentMessage()
        assert canvas.lasso_selection == group
        _scene_click(canvas, 240, 90, qapp)
        owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert owners[1] == 2 and owners[2] == 2
        assert owners[3] == base_owners[3] and owners[4] == base_owners[4]
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert result.stats.to_dict() == base_stats

        # Shift+G from an open group radial dismisses it and unassigns.
        _scene_click(canvas, 470, 300, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QWidget, "review_radial_menu")
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_G, Qt.ShiftModifier)
        qapp.processEvents()
        assert not _visible_widgets(win, QWidget, "review_radial_menu")
        owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert owners[1] is None and owners[2] is None
        assert owners[3] == base_owners[3] and owners[4] == base_owners[4]
        assert canvas.lasso_selection == group
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners

        # E excludes only the eligible nucleus inside the mixed group.
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_E)
        qapp.processEvents()
        assert _review_state(win).excluded_hosts == {1}
        assert {p.id: p.kind for p in result.parasites} == base_kinds
        assert _review_state(win).pending_edits == 1
        _ctrl_z(win, qapp)
        assert _review_state(win).excluded_hosts == set()

        # D discards the whole compatible group as one undoable action.
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_D)
        qapp.processEvents()
        state = _review_state(win)
        assert state.discarded_hosts == {1}
        assert state.discarded_targets == {1, 2}
        assert state.pending_edits == 1
        _ctrl_z(win, qapp)
        state = _review_state(win)
        assert state.discarded_hosts == set()
        assert state.discarded_targets == set()

        # K and Del are unavailable for these real, linked marks: no mutation.
        for key, expected in (
            (Qt.Key_K, "group action omitted"),
            (Qt.Key_Delete, "delete only applies"),
        ):
            canvas.setFocus()
            QTest.keyClick(canvas, key)
            qapp.processEvents()
            assert expected in win.statusBar().currentMessage().lower()
            assert result.stats.to_dict() == base_stats
    finally:
        _close_window(win, qapp)


def test_lasso_group_resets_on_click_escape_mode_scope_and_field(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        canvas = _canvas(win)
        inside = _add_amas(win, canvas, qapp, ((300, 160), (340, 170), (380, 150)))
        expected = set(("parasite", pid) for pid in inside)
        _scene_click(canvas, 500, 330, qapp)

        _lasso_scene(canvas, qapp, _LASSO_CLUSTER)
        group = canvas.lasso_selection
        assert set(group) == expected and len(group) == 3
        assert _lasso_count_text(win) == "3 marks"

        # An overlay refresh keeps a still-valid group.
        win.editor.act_links.trigger()
        qapp.processEvents()
        assert canvas.lasso_selection == group
        assert _lasso_count_text(win) == "3 marks"

        # A normal left-click clears the completed group.
        _scene_click(canvas, 300, 310, qapp)
        assert canvas.lasso_selection == ()
        assert _lasso_count_text(win) == ""
        assert "group:" not in _tool_target_text(win)

        # Escape clears the completed group too.
        _lasso_scene(canvas, qapp, _LASSO_CLUSTER)
        assert set(canvas.lasso_selection) == expected
        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert canvas.lasso_selection == ()

        # Switching active tool clears it.
        _lasso_scene(canvas, qapp, _LASSO_CLUSTER)
        assert set(canvas.lasso_selection) == expected
        _tool(win, "edit", qapp)
        assert canvas.lasso_selection == ()
        _tool(win, "review", qapp)

        # A parasite group can move between CH2 and Combined for assignment,
        # but clears when its marks are out of scope.
        _lasso_scene(canvas, qapp, _LASSO_CLUSTER)
        assert set(canvas.lasso_selection) == expected
        win.editor.view_buttons["ch2"].click()
        qapp.processEvents()
        assert set(canvas.lasso_selection) == expected
        win.editor.view_buttons["ch1"].click()
        qapp.processEvents()
        assert canvas.lasso_selection == ()
        assert _lasso_count_text(win) == ""
        win.editor.view_buttons["combined"].click()
        qapp.processEvents()

        # Switching field clears it.
        _lasso_scene(canvas, qapp, _LASSO_CLUSTER)
        assert set(canvas.lasso_selection) == expected
        _select_field(win, 1, qapp)
        assert canvas.lasso_selection == ()
    finally:
        _close_window(win, qapp)


def test_batch_failure_rolls_back_atomically_and_mixed_toggle_is_omitted(tmp_path: Path, qapp):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        added = _add_amas(win, canvas, qapp, ((300, 280),))[0]
        _scene_click(canvas, 500, 330, qapp)
        state = _review_state(win)
        base_pending = state.pending_edits
        assert base_pending == 1
        base_stats = result.stats.to_dict()
        base_owners = {p.id: p.assigned_cell_id for p in result.parasites}

        # A batch where the second target rejects Assign must not keep the first
        # target's partial mutation or record an undo snapshot.
        canvas.batch_command_requested.emit(
            "assign", (("parasite", 1), ("parasite", 3)), 2
        )
        qapp.processEvents()
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert result.stats.to_dict() == base_stats
        assert _review_state(win).pending_edits == base_pending
        assert "host-assignable" in win.statusBar().currentMessage().lower()

        # A mixed toggle (one locked, one unlocked) is omitted, not applied to
        # only the eligible subset, and records no undo step.
        _select_parasite(win, 1, qapp)
        _apply_action(win, "lock", qapp)
        state = _review_state(win)
        assert state.locked_targets == {1}
        assert state.pending_edits == base_pending + 1
        locked_stats = result.stats.to_dict()
        canvas.batch_command_requested.emit(
            "lock", (("parasite", 1), ("parasite", 2)), None
        )
        qapp.processEvents()
        state = _review_state(win)
        assert state.locked_targets == {1}
        assert state.pending_edits == base_pending + 1
        assert result.stats.to_dict() == locked_stats
        assert "mixed" in win.statusBar().currentMessage().lower()

        # One undo removes the lock; one more removes the originally added mark:
        # neither failed batch command left a phantom snapshot behind.
        _undo(win, qapp)
        state = _review_state(win)
        assert state.locked_targets == set()
        assert state.pending_edits == base_pending
        _undo(win, qapp)
        assert added not in [p.id for p in result.parasites]
        assert _review_state(win).pending_edits == base_pending - 1
    finally:
        _close_window(win, qapp)


def _marker_render_extent(canvas, x: float, y: float, scale: float) -> float:
    """Farthest saturated marker pixel from the rendered scene point's center."""
    image = _grab(canvas)
    center = _view_pos(canvas, x, y)
    reach = int(round(10.0 * scale)) + 4
    hits: list[float] = []
    for yy in range(int(center.y()) - reach, int(center.y()) + reach + 1):
        for xx in range(int(center.x()) - reach, int(center.x()) + reach + 1):
            if not (0 <= xx < image.width() and 0 <= yy < image.height()):
                continue
            red, green, blue = _rgb(image, xx, yy)
            if max(red, green, blue) - min(red, green, blue) > 70 and max(red, green, blue) > 140:
                hits.append(math.hypot(xx - center.x(), yy - center.y()))
    assert hits, f"no rendered colored marker near scene {(x, y)!r} at scale {scale}"
    return max(hits)


def _zoom_notches(canvas, qapp, scene_x: float, scene_y: float, notches: int = 4) -> float:
    anchor = QPointF(_view_pos(canvas, scene_x, scene_y))
    for _ in range(notches):
        _wheel(canvas, anchor, 120, qapp)
    return float(canvas.transform().m11())


def test_zoom_scaled_parasite_hit_areas_follow_rendered_circle_and_cross(tmp_path: Path, qapp):
    session = _make_session(tmp_path)
    session.results[0].nuclei[1].contour_xy = [
        (216.0, 66.0), (264.0, 66.0), (264.0, 114.0), (216.0, 114.0)
    ]
    win = _make_window(tmp_path, qapp, session=session)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        p3 = next(p for p in result.parasites if p.id == 3)  # rendered as a cross
        p4 = next(p for p in result.parasites if p.id == 4)  # rendered as a circle
        assert not palette.should_show_uncertain_ring(p3)
        assert not palette.should_show_uncertain_ring(p4)

        canvas.zoom_1to1()
        qapp.processEvents()
        assert float(canvas.transform().m11()) == pytest.approx(1.0)

        # At 1x the cross renders visibly and a click 12 scene px right of its
        # center (outside the old fixed 9 view-px radius) still selects it.
        assert _marker_render_extent(canvas, p3.x, p3.y, 1.0) >= 4.0
        _scene_click(canvas, p3.x + 12.0, p3.y, qapp)
        assert canvas.selection == ("parasite", p3.id)
        _scene_click(canvas, 250, 230, qapp)
        assert canvas.selection is None

        # The circle renders visibly and a click 9.5 scene px right of its center
        # (outside the drawn rim but inside the padded hit area) selects it.
        assert _marker_render_extent(canvas, p4.x, p4.y, 1.0) >= 4.0
        _scene_click(canvas, p4.x + 9.5, p4.y, qapp)
        assert canvas.selection == ("parasite", p4.id)
        _scene_click(canvas, 470, 130, qapp)
        assert canvas.selection is None

        # Zoom in ~2x: the same scene-space offsets now span ~18-23 view px,
        # proving the hit area scales with render zoom instead of staying fixed.
        zoom_scale = _zoom_notches(canvas, qapp, p4.x, p4.y)
        assert zoom_scale > 1.8
        assert _marker_render_extent(canvas, p4.x, p4.y, zoom_scale) >= 4.0 * zoom_scale
        _scene_click(canvas, p4.x + 9.5, p4.y, qapp)
        assert canvas.selection == ("parasite", p4.id)
        _scene_click(canvas, 470, 130, qapp)
        assert canvas.selection is None

        canvas.zoom_1to1()
        qapp.processEvents()
        zoom_scale = _zoom_notches(canvas, qapp, p3.x, p3.y)
        assert zoom_scale > 1.8
        assert _marker_render_extent(canvas, p3.x, p3.y, zoom_scale) >= 4.0 * zoom_scale
        _scene_click(canvas, p3.x + 12.0, p3.y, qapp)
        assert canvas.selection == ("parasite", p3.id)

        # Nucleus halo is also scene-scaled: 4.5 scene px outside the contour
        # selects nucleus #2 at both 1x and zoomed views.
        canvas.zoom_1to1()
        qapp.processEvents()
        _scene_click(canvas, 240, 180, qapp)
        assert canvas.selection is None
        _scene_click(canvas, 268.5, 90, qapp)
        assert canvas.selection == ("nucleus", 2)
        _scene_click(canvas, 240, 180, qapp)
        assert canvas.selection is None
        zoom_scale = _zoom_notches(canvas, qapp, 240, 90)
        assert zoom_scale > 1.8
        _scene_click(canvas, 240, 180, qapp)
        assert canvas.selection is None
        _scene_click(canvas, 268.5, 90, qapp)
        assert canvas.selection == ("nucleus", 2)
    finally:
        _close_window(win, qapp)


# ------------------------------- native Win32 physical Shift side regression


def _native_shift_drag(user32, viewport, view_points, vk: int, scan: int) -> None:
    left_down, left_up, key_up = 0x0002, 0x0004, 0x0002
    shift_pressed = False
    button_pressed = False
    try:
        user32.keybd_event(vk, scan, 0, 0)
        shift_pressed = True
        QTest.qWait(80)
        QCursor.setPos(viewport.mapToGlobal(view_points[0]))
        QTest.qWait(60)
        user32.mouse_event(left_down, 0, 0, 0, 0)
        button_pressed = True
        QTest.qWait(60)
        for point in view_points[1:]:
            QCursor.setPos(viewport.mapToGlobal(point))
            QTest.qWait(50)
        # Release the physical Shift before the physical left button up.
        user32.keybd_event(vk, scan, key_up, 0)
        shift_pressed = False
        QTest.qWait(60)
        user32.mouse_event(left_up, 0, 0, 0, 0)
        button_pressed = False
        QTest.qWait(80)
    finally:
        if button_pressed:
            user32.mouse_event(left_up, 0, 0, 0, 0)
        if shift_pressed:
            user32.keybd_event(vk, scan, key_up, 0)


def test_native_windows_physical_left_shift_lassos_and_right_shift_does_not(
    tmp_path: Path, qapp, native_user32
):
    user32 = native_user32
    user32.keybd_event.argtypes = [wintypes.BYTE, wintypes.BYTE, wintypes.DWORD, ctypes.c_size_t]
    user32.keybd_event.restype = None
    user32.MapVirtualKeyW.argtypes = [wintypes.UINT, wintypes.UINT]
    user32.MapVirtualKeyW.restype = wintypes.UINT
    saved_pos = QCursor.pos()
    win = _make_window(tmp_path, qapp)
    vk_lshift, vk_rshift = 0xA0, 0xA1
    try:
        win.activateWindow()
        win.raise_()
        hwnd = int(win.winId())
        user32.SetForegroundWindow(hwnd)
        QTest.qWait(80)
        assert user32.GetForegroundWindow() == hwnd
        canvas = _canvas(win)
        canvas.setFocus()
        qapp.processEvents()
        viewport = canvas.viewport()
        polygon = ((40, 40), (150, 40), (150, 150), (40, 150), (40, 40))
        view_points = [_view_pos(canvas, x, y) for x, y in polygon]

        scan_l = int(user32.MapVirtualKeyW(vk_lshift, 0)) & 0xFF
        _native_shift_drag(user32, viewport, view_points, vk_lshift, scan_l)
        assert canvas.lasso_selection == (
            ("nucleus", 1),
            ("parasite", 1),
            ("parasite", 2),
        )

        canvas.setFocus()
        QTest.keyClick(canvas, Qt.Key_Escape)
        qapp.processEvents()
        assert canvas.lasso_selection == ()

        before_stats = win.current_result().stats.to_dict()
        scan_r = int(user32.MapVirtualKeyW(vk_rshift, 0)) & 0xFF
        _native_shift_drag(user32, viewport, view_points, vk_rshift, scan_r)
        assert canvas.lasso_selection == ()
        assert win.current_result().stats.to_dict() == before_stats
    finally:
        _close_window(win, qapp)
        QCursor.setPos(saved_pos)


def test_lasso_redetect_area_empty_offers_scope_stages_adds_inside_only_and_undoes(
    tmp_path: Path, qapp, monkeypatch
):
    win = _make_window(tmp_path, qapp)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        calls: list[dict] = []

        def fake_detect(
            img_set, profile, config=None, *, stages=None, expected_shape=None
        ):
            run_ch1 = stages is None or "host_detection" in stages
            run_ch2 = stages is None or "target_detection" in stages
            calls.append(
                {
                    "img_set": img_set,
                    "config": config,
                    "run_ch1": run_ch1,
                    "run_ch2": run_ch2,
                    "expected_shape": expected_shape,
                }
            )
            call_number = len(calls)
            if run_ch1:
                fresh_nuclei = [
                    _nucleus(1, 350.0, 250.0, radius=14.0),
                    _nucleus(2, 480.0, 320.0, radius=14.0),  # outside area
                ]
                fresh_labels = rasterize_nuclei_labels(
                    fresh_nuclei, [], (HEIGHT, WIDTH), config
                )
            else:
                fresh_nuclei, fresh_labels = None, None
            if run_ch2:
                if call_number == 1:
                    fresh_parasites = [
                        _parasite(1, 340.0, 260.0),
                        _parasite(2, 370.0, 240.0),
                        _parasite(3, 480.0, 300.0),  # outside area
                        _parasite(4, 461.0, 201.0),  # outside area near manual mark
                    ]
                else:
                    fresh_parasites = [
                        _parasite(1, 100.0, 285.0),
                        _parasite(2, 480.0, 300.0),  # outside area
                    ]
            else:
                fresh_parasites = None
            return StageDetections(
                hosts=fresh_nuclei,
                border_hosts=[] if run_ch1 else None,
                host_labels=fresh_labels,
                targets=fresh_parasites,
                image_shape=(HEIGHT, WIDTH),
            )

        monkeypatch.setattr(
            review_editor_module, "detect_image_stages", fake_detect
        )
        # A manual mark and a locked mark outside the empty area must survive.
        manual_id = _add_amas(win, canvas, qapp, ((460, 200),))[0]
        _select_parasite(win, 4, qapp)
        _apply_action(win, "lock", qapp)
        state = _review_state(win)
        assert state.locked_targets == {4}
        base_stats = result.stats.to_dict()
        base_pending = state.pending_edits
        base_ids = {p.id for p in result.parasites}
        base_nuc_ids = {n.id for n in result.nuclei}
        base_manual_kind = next(p for p in result.parasites if p.id == manual_id).kind

        # Live sidepanel drafts (no Apply) govern lasso redetection; only
        # association parameters become the field's baseline afterward.
        win.sp_par_split.setValue(13)
        win.sp_cyto_dist.setValue(150.0)
        qapp.processEvents()
        assert result.applied_config == make_config()
        assert win.session.config == make_config()

        area = ((300, 200), (410, 200), (410, 295), (300, 295))
        _lasso_scene(canvas, qapp, area)
        assert canvas.lasso_selection == ()
        assert canvas.lasso_polygon  # empty-area region is retained
        _scene_click(canvas, 350, 240, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_redetect_area")
        assert not _visible_widgets(
            win, QPushButton, "review_radial_recalculate_selection"
        )
        _click_radial(win, "review_radial_redetect_area", qapp)

        assert len(calls) == 1
        call = calls[0]
        assert call["run_ch1"] and call["run_ch2"]
        assert call["expected_shape"] == (HEIGHT, WIDTH)
        assert call["img_set"].channels["ch1"] == result.result.image_set.channels["ch1"]
        assert call["img_set"].channels["ch2"] == result.result.image_set.channels["ch2"]
        assert call["config"] == make_config(
            parasite_split_min_distance=13, max_cytoplasm_distance_px=150.0
        )
        assert result.applied_config == make_config(
            max_cytoplasm_distance_px=150.0
        )
        assert result.applied_config.max_cytoplasm_distance_px == 150.0
        assert win.session.config == make_config()
        assert win.sp_par_split.value() == 13
        assert win.sp_cyto_dist.value() == 150.0
        # New marks were added only inside the lasso polygon.
        new_nuclei = [n for n in result.nuclei if n.id not in base_nuc_ids]
        assert len(new_nuclei) == 1
        assert abs(new_nuclei[0].x - 350.0) <= 2.0
        assert abs(new_nuclei[0].y - 250.0) <= 2.0
        new_parasites = [p for p in result.parasites if p.id not in base_ids]
        assert len(new_parasites) == 2
        assert all(
            min(math.hypot(p.x - x, p.y - y) for x, y in ((340, 260), (370, 240)))
            <= 1.0
            for p in new_parasites
        )
        # Manual and locked marks retained; counts refreshed; pending untouched.
        kept_manual = next(p for p in result.parasites if p.id == manual_id)
        assert kept_manual.kind == base_manual_kind
        assert kept_manual.manual is True
        assert state.locked_targets == {4}
        locked = next(p for p in result.parasites if p.id == 4)
        assert locked.kind == "amastigote" and not locked.flagellated and locked.assigned_cell_id is None
        assert result.stats.to_dict() != base_stats
        assert _review_state(win).pending_edits == base_pending

        _undo(win, qapp)
        assert {p.id for p in result.parasites} == base_ids
        assert {n.id for n in result.nuclei} == base_nuc_ids
        assert result.stats.to_dict() == base_stats
        assert _review_state(win).locked_targets == {4}
        assert result.applied_config == make_config()

        # CH2-only scope runs only the parasite stage and adds only inside.
        win.editor.view_buttons["ch2"].click()
        win.sp_par_core.setValue(40.0)
        qapp.processEvents()
        ch2_area = ((60, 250), (150, 250), (150, 320), (60, 320))
        _lasso_scene(canvas, qapp, ch2_area)
        assert canvas.lasso_selection == ()
        _scene_click(canvas, 100, 285, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_redetect_area")
        _click_radial(win, "review_radial_redetect_area", qapp)
        assert len(calls) == 2
        assert not calls[1]["run_ch1"] and calls[1]["run_ch2"]
        assert calls[1]["expected_shape"] == (HEIGHT, WIDTH)
        assert calls[1]["config"] == make_config(
            parasite_split_min_distance=13,
            parasite_core_min_intensity=40.0,
            max_cytoplasm_distance_px=150.0,
        )
        assert result.applied_config == make_config(
            max_cytoplasm_distance_px=150.0
        )
        assert win.session.config == make_config()
        assert win.sp_par_split.value() == 13
        assert win.sp_par_core.value() == 40.0
        added_ch2 = [p for p in result.parasites if p.id not in base_ids]
        assert len(added_ch2) == 1
        assert abs(added_ch2[0].x - 100.0) <= 1.0
        assert abs(added_ch2[0].y - 285.0) <= 1.0
        assert {n.id for n in result.nuclei} == base_nuc_ids
    finally:
        _close_window(win, qapp)


def test_lasso_redetect_tight_selection_applies_panel_params_to_nucleus(
    tmp_path: Path, qapp, monkeypatch
):
    session = _make_session(tmp_path)
    field = session.results[0]
    for parasite in field.parasites:
        parasite.manual = False
    field.stats = compute_stats(field.nuclei, field.parasites)
    win = _make_window(tmp_path, qapp, session=session)
    try:
        result = win.current_result()
        canvas = _canvas(win)
        old_ids = {int(n.id) for n in result.nuclei}
        old_owners = {int(p.id): p.assigned_cell_id for p in result.parasites}
        assert old_owners[1] == 1 and old_owners[2] == 1
        calls: list[tuple[bool, bool, int]] = []

        def fake_detect(
            img_set, profile, config=None, *, stages=None, expected_shape=None
        ):
            run_ch1 = stages is None or "host_detection" in stages
            run_ch2 = stages is None or "target_detection" in stages
            calls.append(
                (bool(run_ch1), bool(run_ch2), int(config.nuclei_min_area))
            )
            return StageDetections(
                hosts=[] if run_ch1 else None,
                border_hosts=[] if run_ch1 else None,
                host_labels=(
                    np.zeros((HEIGHT, WIDTH), dtype=np.int32) if run_ch1 else None
                ),
                targets=[] if run_ch2 else None,
                image_shape=(HEIGHT, WIDTH),
            )

        monkeypatch.setattr(review_editor_module, "detect_image_stages", fake_detect)
        win.sp_nuc_min_area.setValue(2000)
        qapp.processEvents()

        # The lasso selects nucleus #1 by its center, but cuts part of its mask.
        area = ((84.0, 84.0), (96.0, 84.0), (96.0, 96.0), (84.0, 96.0))
        _lasso_scene(canvas, qapp, area)
        assert ("nucleus", 1) in canvas.lasso_selection
        _scene_click(canvas, 200.0, 200.0, qapp, button=Qt.RightButton)
        assert _visible_widgets(win, QPushButton, "review_radial_redetect_area")
        _click_radial(win, "review_radial_redetect_area", qapp)

        assert calls == [(True, True, 2000)]
        assert 1 not in {int(n.id) for n in result.nuclei}
        assert old_ids - {1} <= {int(n.id) for n in result.nuclei}
        owners_after = {int(p.id): p.assigned_cell_id for p in result.parasites}
        assert owners_after[1] is None and owners_after[2] is None
        assert win.editor.undo() is True
        assert {int(n.id) for n in result.nuclei} == old_ids
        assert {
            int(p.id): p.assigned_cell_id for p in result.parasites
        } == old_owners
    finally:
        _close_window(win, qapp)


def test_lasso_recalculate_selection_updates_parasite_counts_and_undo(
    tmp_path: Path, qapp
):
    session = _make_session(tmp_path)
    field = session.results[0]
    selected = next(p for p in field.parasites if p.id == 3)
    selected.kind = "amastigote"
    selected.flagellated = False
    selected.manual = False
    selected.assigned_cell_id = None
    control = next(p for p in field.parasites if p.id == 1)
    control.kind = "amastigote"
    control.manual = False
    control.assigned_cell_id = None
    field.stats = compute_stats(field.nuclei, field.parasites)
    win = _make_window(tmp_path, qapp, session=session)
    try:
        result = win.current_result()
        assert result is field
        canvas = _canvas(win)
        base_stats = result.stats.to_dict()
        base_owners = {p.id: p.assigned_cell_id for p in result.parasites}
        assert base_owners[1] is None and base_owners[3] is None

        # A live sidepanel draft (no Apply) widens the scaled association radius
        # from 57 px to 150 px, reaching nucleus #2 at ~128 px from parasite #3.
        win.sp_cyto_dist.setValue(250.0)
        qapp.processEvents()
        assert result.applied_config == make_config()
        assert win.session.config == make_config()
        assert win.sp_cyto_dist.value() == 250.0

        area = ((170, 220), (190, 220), (190, 240), (170, 240))
        _lasso_scene(canvas, qapp, area)
        assert canvas.lasso_selection == (("parasite", 3),)
        _scene_click(canvas, 150, 150, qapp, button=Qt.RightButton)
        assert _visible_widgets(
            win, QPushButton, "review_radial_recalculate_selection"
        )
        _click_radial(win, "review_radial_recalculate_selection", qapp)

        by_id = {p.id: p for p in result.parasites}
        # Selected parasite links to nucleus #2 using the live draft distance,
        # which the applied 95 px config would never reach.
        assert by_id[3].assigned_cell_id == 2
        assert by_id[3].kind == "amastigote"
        assert by_id[3].manual is False
        # Control parasite outside the lasso would link under 250 px but is untouched.
        assert by_id[1].assigned_cell_id is None
        assert by_id[1].kind == "amastigote"
        assert by_id[1].manual is False
        assert by_id[2].assigned_cell_id == 1
        assert by_id[4].kind == "amastigote" and not by_id[4].flagellated and by_id[4].assigned_cell_id is None
        assert result.stats.to_dict() != base_stats
        assert result.stats.per_host_counts[2] >= 1
        assert result.applied_config == make_config(
            max_cytoplasm_distance_px=250.0
        )
        assert result.review_state is not None
        assert win.session.config == make_config()
        assert win.sp_cyto_dist.value() == 250.0
        # A later whole-field recalculation uses the recorded association
        # baseline and keeps the selected link instead of reverting it.
        assert win.editor.recalculate() is True
        by_id = {p.id: p for p in result.parasites}
        assert by_id[3].assigned_cell_id == 2

        _ctrl_z(win, qapp)
        assert {p.id: p.assigned_cell_id for p in result.parasites} == base_owners
        assert result.stats.to_dict() == base_stats
        restored = {p.id: p for p in result.parasites}
        assert restored[1].kind == "amastigote" and restored[1].manual is False
        assert restored[3].kind == "amastigote" and restored[3].manual is False
        assert result.applied_config == make_config()
        assert win.session.config == make_config()
    finally:
        _close_window(win, qapp)


def test_declared_channel_colors_tint_canvas_after_display_adjustments(
    tmp_path: Path, qapp
):
    from dataclasses import replace

    from biocounter.profiles.tcruzi.io import CHANNELS

    host_spec = replace(CHANNELS[0], color=(0, 255, 0))
    target_spec = replace(CHANNELS[1], color=(255, 0, 0))
    alt_profile = replace(
        TCRUZI_PROFILE, channels=(host_spec, target_spec)
    )
    win = _make_window(tmp_path, qapp)
    try:
        win.editor._profile = alt_profile
        win.editor.select_field(0)
        win.editor._select_channel_scope("combined")
        qapp.processEvents()

        def _pixel() -> tuple[int, int, int]:
            image = win.editor.canvas._pixmap_item.pixmap().toImage()
            color = image.pixelColor(0, 0)
            return (color.red(), color.green(), color.blue())

        # Field background: host=30, target=50. Combined = max(green*tint, red*tint).
        assert _pixel() == (50, 30, 0)
        host_settings = replace(
            win.editor.get_display_settings("ch1"), gain=0.5
        )
        win.editor.set_display_settings("ch1", host_settings)
        qapp.processEvents()
        # Color is applied after display adjustments: 30*0.5=15.
        assert _pixel() == (50, 15, 0)
    finally:
        _close_window(win, qapp)