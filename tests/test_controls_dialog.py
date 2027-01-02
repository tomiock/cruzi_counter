"""Rebinding shortcuts from the Controls screen."""

from __future__ import annotations

import json

import pytest
from PySide6.QtCore import QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QPushButton

from biocounter.profiles.tcruzi.ui import TCRUZI_CLASS_UI
from biocounter.ui import keymap
from biocounter.ui.controls_dialog import ControlsDialog
from test_keymap import _close, _window


@pytest.fixture(autouse=True)
def _default_keys():
    keymap.set_bindings({})
    yield
    keymap.set_bindings({})


def _dialog() -> ControlsDialog:
    return ControlsDialog(list(TCRUZI_CLASS_UI), keymap.bindings())


def _slot(dialog: ControlsDialog, name: str) -> QPushButton:
    return dialog.findChild(QPushButton, f"controls_{name}")


def test_captured_key_moves_to_the_new_action(tmp_path) -> None:
    win, _result, app = _window(tmp_path)
    try:
        dialog = _dialog()
        dialog.show()
        slot = _slot(dialog, "assign_0")
        slot.click()
        QTest.keyClick(slot, Qt.Key_E)
        assert dialog.bindings["assign"] == ("E", "")
        assert dialog.bindings["exclude"] == ("", "")

        # Esc cancels a capture and right click clears; neither closes the dialog.
        slot.click()
        QTest.keyClick(slot, Qt.Key_Escape)
        assert dialog.bindings["assign"] == ("E", "") and dialog.isVisible()
        QTest.mouseClick(_slot(dialog, "undo_0"), Qt.RightButton)
        assert dialog.bindings["undo"] == ("", "")
        _slot(dialog, "assign_reset").click()
        assert dialog.bindings["assign"] == ("G", "")
        dialog.close()
    finally:
        _close(win, app)


def test_saved_keys_apply_live_and_after_restart(tmp_path) -> None:
    win, _result, app = _window(tmp_path)
    try:
        keymap.set_bindings({"add_target_1": ["J", "M"], "pan": ["B", ""]})
        keymap.save_bindings(win._settings)
        win._apply_keys()
        editor = win.editor
        editor.apply_keys()
        QTest.keyClick(editor.canvas, Qt.Key_A)
        assert editor._tool != "add_amastigote"
        for key in (Qt.Key_J, Qt.Key_M):
            QTest.keyClick(editor.canvas, Qt.Key_Escape)
            QTest.keyClick(editor.canvas, key)
            assert editor._tool == "add_amastigote"
        QTest.keyPress(editor.canvas, Qt.Key_B)
        assert editor.canvas._space_down
        QTest.keyRelease(editor.canvas, Qt.Key_B)
        assert not editor.canvas._space_down

        keymap.set_bindings({})
        keymap.load_bindings(win._settings)
        assert keymap.bindings()["add_target_1"] == ("J", "M")
    finally:
        _close(win, app)


def test_broken_or_clashing_settings_fall_back_to_defaults(tmp_path) -> None:
    settings = QSettings(str(tmp_path / "s.ini"), QSettings.IniFormat)
    for stored in ("not json", "[1]"):
        settings.setValue("controls", stored)
        keymap.load_bindings(settings)
        assert keymap.bindings() == dict(keymap.DEFAULTS)

    settings.setValue(
        "controls",
        json.dumps(
            {
                "gone_action": ["Q", ""],
                "assign": ["NotAKey", ""],
                "lock": 7,
                "discard": ["Esc", ""],
                "exclude": ["T", ""],
            }
        ),
    )
    keymap.load_bindings(settings)
    current = keymap.bindings()
    assert current["assign"] == ("G", "") and current["lock"] == ("K", "")
    assert current["discard"] == ("", "")
    # The user's key wins over another action's default.
    assert current["exclude"] == ("T", "") and current["add_target_2"] == ("", "")
