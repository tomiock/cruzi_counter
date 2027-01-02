"""Keyboard shortcut registry and the keys that act on more than one mark."""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt
from PySide6.QtTest import QTest

from biocounter.profiles.tcruzi.ui import TCRUZI_CLASS_UI
from biocounter.ui.keymap import KEYS, shortcut_for
from test_review_clusters_integration import _make_window_with_field, _target
from _model_helpers import make_host


def _window(tmp_path):
    hosts = [
        make_host(1, 80.0, 50.0, equiv_radius=20.0),
        make_host(2, 220.0, 50.0, equiv_radius=20.0),
    ]
    targets = [
        _target(1, 100.0, 100.0, host_id=1),
        _target(2, 106.0, 100.0, host_id=1),
    ]
    win, result, app = _make_window_with_field(tmp_path, hosts, targets)
    win.show()
    app.setActiveWindow(win)
    win.editor.canvas.setFocus()
    app.processEvents()
    return win, result, app


def _close(win, app) -> None:
    win._dirty = False
    win.close()
    app.processEvents()


def test_only_the_radial_arrows_share_keys() -> None:
    actions_by_key: dict[str, set[str]] = {}
    for action, key in KEYS.items():
        actions_by_key.setdefault(key, set()).add(action)
    assert {k: v for k, v in actions_by_key.items() if len(v) > 1} == {
        "Left": {"previous_photo", "radial_previous"},
        "Right": {"next_photo", "radial_next"},
    }
    assert [
        shortcut_for(name, TCRUZI_CLASS_UI)
        for name in ("add_amastigote", "add_trypomastigote", "edit", "assign")
    ] == ["A", "T", "N", "G"]


def test_tool_keys_and_retired_numbers(tmp_path) -> None:
    win, _result, app = _window(tmp_path)
    try:
        editor = win.editor
        for key, tool in (
            (Qt.Key_A, "add_amastigote"),
            (Qt.Key_T, "add_trypomastigote"),
            (Qt.Key_G, "assign"),
            (Qt.Key_N, "edit"),  # last: the nuclei tool leaves the combined view
        ):
            if tool == "assign":
                editor.canvas._set_selection(("parasite", 1))
            QTest.keyClick(editor.canvas, key)
            assert editor._tool == tool
        for key in (Qt.Key_4, Qt.Key_5):
            QTest.keyClick(editor.canvas, key)
            assert editor._tool == "edit"
    finally:
        _close(win, app)


def test_arrows_cycle_overlapping_radial_targets(tmp_path) -> None:
    win, _result, app = _window(tmp_path)
    try:
        canvas = win.editor.canvas
        QTest.mouseClick(
            canvas.viewport(),
            Qt.RightButton,
            Qt.NoModifier,
            canvas.mapFromScene(QPointF(103.0, 100.0)),
        )
        app.processEvents()
        first = canvas.selection
        QTest.keyClick(canvas, Qt.Key_Right)
        app.processEvents()
        assert canvas.selection != first
        QTest.keyClick(canvas, Qt.Key_Left)
        app.processEvents()
        assert canvas.selection == first
    finally:
        _close(win, app)


def test_keys_act_on_the_whole_lasso_group(tmp_path) -> None:
    win, result, app = _window(tmp_path)
    try:
        canvas = win.editor.canvas
        group = (("parasite", 1), ("parasite", 2))

        canvas._lasso_selection = group
        QTest.keyClick(canvas, Qt.Key_G, Qt.ShiftModifier)
        app.processEvents()
        assert [t.host_id for t in result.targets] == [None, None]

        canvas._lasso_selection = group
        QTest.keyClick(canvas, Qt.Key_E)  # parasites cannot be excluded
        app.processEvents()
        assert "unlocked nucleus" in win.editor.status.currentMessage()

        QTest.keyClick(canvas, Qt.Key_D)
        app.processEvents()
        assert result.review_state.discarded_targets == {1, 2}
    finally:
        _close(win, app)
