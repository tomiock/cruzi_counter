"""The "Controls" screen: rebind the keyboard shortcuts of :mod:`.keymap`."""

from __future__ import annotations

from typing import Mapping, Sequence

from PySide6.QtCore import QEvent, QKeyCombination, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QGridLayout,
    QGroupBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from . import keymap

_HINT = "Click: change · Right click: clear · Esc: cancel"
_MODIFIERS = {Qt.Key_Shift, Qt.Key_Control, Qt.Key_Alt, Qt.Key_Meta, Qt.Key_AltGr}
# The dialog inherits the window theme; these only mark the state of a key.
_STYLE = """
QPushButton[capturing="true"] { background-color: #2f6feb; color: #ffffff; }
QPushButton[changed="true"] { border: 1px solid #4c86f9; }
QPushButton[stolen="true"] { border: 1px solid #ff7b72; color: #ff7b72; }
"""


def _categories(
    class_ids: Sequence[str],
) -> tuple[tuple[str, tuple[tuple[str, str], ...]], ...]:
    """``(title, ((action, label), ...))`` for every rebindable action."""
    adds = tuple(
        (f"add_target_{i}", f"Add {class_id}")
        for i, class_id in enumerate(class_ids, 1)
        if f"add_target_{i}" in keymap.DEFAULTS
    )
    return (
        (
            "Marking",
            (*adds, ("nuclei", "Nucleus tool"), ("review", "Back to review mode")),
        ),
        (
            "Assignment and clusters",
            (
                ("assign", "Assign to nucleus"),
                ("unassign", "Unassign"),
                ("split_cluster", "Split cluster"),
                ("merge_clusters", "Join into one cluster"),
            ),
        ),
        (
            "Editing",
            (
                ("exclude", "Exclude"),
                ("discard", "Discard / restore"),
                ("lock", "Lock / unlock"),
                ("delete", "Delete"),
                ("undo", "Undo"),
                ("recalculate", "Recalculate"),
                ("insert_vertex", "Insert vertex"),
                ("remove_vertex", "Remove vertex"),
                ("close_contour", "Close contour"),
            ),
        ),
        (
            "View",
            (
                ("view_1", "Nuclei view"),
                ("view_2", "Parasites view"),
                ("view_3", "Combined view"),
                ("fit", "Fit image"),
                ("one_to_one", "Actual size 1:1"),
                ("links", "Show links"),
                ("marks", "Hide marks / peek"),
                ("pan", "Pan (hold)"),
            ),
        ),
        (
            "Photos and files",
            (
                ("previous_photo", "Previous photo"),
                ("next_photo", "Next photo"),
                ("mark_reviewed", "Mark reviewed and next"),
                ("save", "Save"),
                ("save_as", "Save as"),
                ("export", "Export to Excel"),
            ),
        ),
    )


def _set_state(widget: QWidget, name: str, value: bool) -> None:
    widget.setProperty(name, value)
    widget.style().unpolish(widget)
    widget.style().polish(widget)


class _KeySlot(QPushButton):
    """Left click, then press the new combination. Right click clears."""

    def __init__(self, dialog: "ControlsDialog", action: str, slot: int) -> None:
        super().__init__(dialog)
        self._dialog, self._action, self._slot = dialog, action, slot
        self._capturing = False
        self.setObjectName(f"controls_{action}_{slot}")
        self.setMinimumWidth(130)
        self.setAutoDefault(False)
        self.clicked.connect(self._start)

    def _start(self) -> None:
        self._capturing = True
        self.setText("Press a key…")
        _set_state(self, "capturing", True)
        self.setFocus()
        self.grabKeyboard()

    def _stop(self) -> None:
        self._capturing = False
        self.releaseKeyboard()
        _set_state(self, "capturing", False)

    def event(self, event) -> bool:
        if self._capturing:
            # Keep Tab, Esc and shortcuts from acting while a key is read.
            if event.type() == QEvent.ShortcutOverride:
                event.accept()
                return True
            if event.type() == QEvent.KeyPress:
                self._read(event)
                return True
        return super().event(event)

    def _read(self, event) -> None:
        key = Qt.Key(event.key())
        if key in _MODIFIERS or key == Qt.Key_unknown:
            return
        self._stop()
        if key == Qt.Key_Escape:
            self._dialog.refresh()
            return
        modifiers = event.modifiers() & ~Qt.KeypadModifier
        text = QKeySequence(QKeyCombination(modifiers, key)).toString()
        self._dialog.assign(self._action, self._slot, text)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.RightButton:
            if self._capturing:
                self._stop()
            self._dialog.assign(self._action, self._slot, "")
            return
        super().mousePressEvent(event)

    def focusOutEvent(self, event) -> None:
        if self._capturing:
            self._stop()
            self._dialog.refresh()
        super().focusOutEvent(event)


class ControlsDialog(QDialog):
    """Edits a copy of the bindings; read :attr:`bindings` after accepting."""

    def __init__(
        self,
        class_ids: Sequence[str],
        current: Mapping[str, tuple[str, str]],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Controls")
        self.setStyleSheet(_STYLE)
        self.resize(620, 760)
        self.bindings = dict(current)
        self._stolen: set[tuple[str, int]] = set()

        layout = QVBoxLayout(self)
        self.search = QLineEdit(self)
        self.search.setPlaceholderText("Search by action or key…")
        self.search.textChanged.connect(self._filter)
        layout.addWidget(self.search)

        body = QWidget()
        column = QVBoxLayout(body)
        self._labels: dict[str, str] = {}
        self._slots: dict[str, tuple[_KeySlot, _KeySlot]] = {}
        self._resets: dict[str, QPushButton] = {}
        self._groups: list[tuple[QGroupBox, dict[str, list[QWidget]]]] = []
        for title, actions in _categories(class_ids):
            group = QGroupBox(title)
            grid = QGridLayout(group)
            grid.setColumnStretch(0, 1)
            rows: dict[str, list[QWidget]] = {}
            for row, (action, label) in enumerate(actions):
                name = QLabel(label)
                name.setStyleSheet("font-weight: normal;")
                slots = (_KeySlot(self, action, 0), _KeySlot(self, action, 1))
                reset = QPushButton("\u21ba")
                reset.setObjectName(f"controls_{action}_reset")
                reset.setFixedWidth(30)
                reset.setAutoDefault(False)
                reset.setToolTip("Reset to default")
                reset.clicked.connect(
                    lambda _checked=False, a=action: self._reset(a)
                )
                policy = reset.sizePolicy()
                policy.setRetainSizeWhenHidden(True)
                reset.setSizePolicy(policy)
                rows[action] = [name, *slots, reset]
                for col, widget in enumerate(rows[action]):
                    grid.addWidget(widget, row, col)
                self._labels[action] = label
                self._slots[action] = slots
                self._resets[action] = reset
            column.addWidget(group)
            self._groups.append((group, rows))
        column.addStretch(1)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setWidget(body)
        layout.addWidget(scroll)

        self.notice = QLabel(_HINT)
        self.notice.setWordWrap(True)
        layout.addWidget(self.notice)

        buttons = QDialogButtonBox(
            QDialogButtonBox.Save
            | QDialogButtonBox.Cancel
            | QDialogButtonBox.RestoreDefaults
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.RestoreDefaults).clicked.connect(
            self._reset_all
        )
        for button in buttons.buttons():
            button.setAutoDefault(False)
        layout.addWidget(buttons)
        self.refresh()

    def assign(self, action: str, slot: int, key: str) -> None:
        """Give ``key`` to an action, taking it away from whoever had it."""
        self._stolen = set()
        if key and not keymap.is_valid_key(key) or key == keymap.KEYS["cancel"]:
            self.notice.setText(f"{key} cannot be assigned.")
            self.refresh()
            return
        taken = []
        if key:
            for other, keys in self.bindings.items():
                for i, old in enumerate(keys):
                    if old == key and (other, i) != (action, slot):
                        self._put(other, i, "")
                        self._stolen.add((other, i))
                        taken.append(self._labels.get(other, other))
        self._put(action, slot, key)
        self.notice.setText(
            f'{key} now does "{self._labels[action]}"; '
            f'removed from "{", ".join(taken)}".'
            if taken
            else _HINT
        )
        self.refresh()

    def _put(self, action: str, slot: int, key: str) -> None:
        pair = list(self.bindings[action])
        pair[slot] = key
        self.bindings[action] = (pair[0], pair[1])

    def _reset(self, action: str) -> None:
        for slot, key in enumerate(keymap.DEFAULTS[action]):
            # Only changed slots, so the "removed from" notice is not lost.
            if self.bindings[action][slot] != key:
                self.assign(action, slot, key)

    def _reset_all(self) -> None:
        self.bindings = dict(keymap.DEFAULTS)
        self._stolen = set()
        self.notice.setText("Defaults restored.")
        self.refresh()

    def refresh(self) -> None:
        for action, slots in self._slots.items():
            default = keymap.DEFAULTS[action]
            for i, button in enumerate(slots):
                button.setText(self.bindings[action][i] or "—")
                _set_state(button, "changed", self.bindings[action][i] != default[i])
                _set_state(button, "stolen", (action, i) in self._stolen)
        self._filter(self.search.text())

    def _filter(self, query: str) -> None:
        query = query.strip().lower()
        for group, rows in self._groups:
            any_visible = False
            for action, widgets in rows.items():
                visible = (
                    not query
                    or query in self._labels[action].lower()
                    or query in (key.lower() for key in self.bindings[action])
                )
                any_visible |= visible
                for widget in widgets:
                    widget.setVisible(visible)
                self._resets[action].setVisible(
                    visible and self.bindings[action] != keymap.DEFAULTS[action]
                )
            group.setVisible(any_visible)
