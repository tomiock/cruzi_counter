"""Disposable prototype: radial contour editing and review window.

Run with existing processed fields:
    python -m cruzi_counter.prototype_contour --data <processed_root>

Right-click is the only action surface. A chosen action stays armed (Esc
returns to Review); the cursor carries its icon, including add/swap while
marking parasites. No save, export, redetection or writes to project data.
Review state lives in memory and is independent of the production session.
"""

from __future__ import annotations

import argparse
import copy
import math
from pathlib import Path
import sys
import tempfile
from typing import Any, Optional

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QSettings, Qt, QTimer
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QLabel,
    QMainWindow,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)
from skimage.measure import regionprops

from .config import DetectionConfig
from .io_utils import discover_image_sets, load_rgb_image, make_merged_rgb
from .nuclei import NucleusDetection
from .pipeline import ImageAnalysisResult, SessionData, analyze_image_set
from .prototype_contour_canvas import ContourCanvas
from .prototype_nuclear_review import review_nuclei
from .prototype_review import ReviewState


TOOLS = {
    "review": ("Review (Shift+R)", ""),
    "edit": (
        "Nuclei (N)",
        "Click inside: edit; outside: draw. Click an edge: insert vertex. Drag to merge.",
    ),
    "add_amastigote": ("Mark amastigote (4)", "Click empty to add; click another kind to replace it."),
    "add_trypomastigote": (
        "Mark trypomastigote (5)",
        "Click empty to add; click another kind to replace it.",
    ),
    "add_extracellular": (
        "Mark extracellular (6)",
        "Click empty to add; click another kind to replace it.",
    ),
    "draw_territory": (
        "Draw estimated territory",
        "Draws the selected nucleus territory; not a measured boundary.",
    ),
    "move_parasite": (
        "Move parasite",
        "Click the new center of the selected parasite.",
    ),
    "assign": ("Assign amastigote (A)", "Click the target nucleus."),
}
ARMED_LABELS = {
    "exclude": ("Exclude (E)", "Click a nucleus to exclude or restore it."),
    "discard": ("Discard / restore (D)", "Click a mark to discard or restore it."),
    "lock": ("Lock / unlock (K)", "Click a mark to lock or unlock it."),
    "unassign": ("Unassign (Shift+A)", "Click an amastigote to unassign it."),
    "delete": ("Delete added mark (Del)", "Click a mark you added to delete it."),
}
CHANNEL_KEYS = (("1", "CH1"), ("2", "CH2"), ("3", "CH4"))
CHANNEL_LABELS = {"CH1": "Nuclei", "CH2": "Parasites", "CH4": "Combined"}

SAMPLE_FIELD_IDS = ("MOI10/New/4hpi_2", "MOI20/New/24hpi_1")
AUTO_RECALC_DELAY_MS = 1500
AUTO_RECALC_EDIT_THRESHOLD = 8
AUTO_RECALC_RETRY_MS = 250
UNDO_LIMIT = 40
ONE_TO_ONE = "1:1"

PROVENANCE_TEXT = "CH1 shows the nucleus. The drawn cell territory is a separate estimate."

HINT_TEXT = (
    "<b>Right-click</b> actions (stays armed) · <b>Left-click</b> applies · "
    "<b>Esc</b> Review · <b>Wheel</b> zoom · <b>Space+drag</b> pan · <b>V</b> marks"
)
HINT_DETAILS = (
    "Right-click opens radial actions; choosing one keeps it armed until Esc or another choice. "
    "The icon beside the cursor shows the active action: empty adds, hovering another parasite kind swaps it on click. "
    "Left-click applies the armed action or selects in Review. Wheel zooms; Space+drag or middle-drag pans; "
    "F fits the view; Shift+F shows actual size 1:1; Ctrl+Z undoes. R recalculates; Shift+R review mode. "
    "V tap toggles marks, hold for a loupe without marks. "
    "Nuclei (N): click inside to edit, outside to draw, click an edge to insert a vertex, drag to merge. "
    "Enter or clicking the start point closes a contour; Esc cancels the gesture then returns to Review. "
    "1/2/3 channels (Nuclei/Parasites/Combined); 4–6 arm a parasite kind; A/Shift+A assign/unassign in Combined; "
    "L shows links; S shows the segmented border; E excludes; K locks/unlocks. "
    "Discard/Delete: D discards or restores any mark — Discard rejects a detection from the tally "
    "while keeping it restorable; Del deletes only marks you added, never detector or imported detections."
)


def _channel_allows(channel: str, action: str) -> bool:
    if channel == "CH4":
        return True
    if action in {"assign", "unassign"}:
        return False
    if action in {"edit", "draw_nucleus", "draw_territory", "exclude", "lock_geometry"}:
        return channel == "CH1"
    if action.startswith(("add_", "reclassify_")) or action == "move_parasite":
        return channel == "CH2"
    return True


def _normalize_contour(contour: Any) -> list[tuple[float, float]]:
    points: list[tuple[float, float]] = []
    for point in contour or []:
        if hasattr(point, "x") and callable(point.x):
            x, y = float(point.x()), float(point.y())
        else:
            x, y = float(point[0]), float(point[1])
        if not (math.isfinite(x) and math.isfinite(y)):
            raise ValueError("contour contains a non-finite coordinate")
        points.append((x, y))
    if len(points) < 3:
        raise ValueError("contour needs at least 3 points")
    return points


def _polygon_area_centroid(
    points: list[tuple[float, float]],
) -> tuple[float, float, float]:
    if len(points) < 3:
        return 0.0, 0.0, 0.0
    arr = np.asarray(points, dtype=np.float64)
    x = arr[:, 0]
    y = arr[:, 1]
    nx = np.roll(x, -1)
    ny = np.roll(y, -1)
    cross = x * ny - nx * y
    signed_twice = float(cross.sum())
    signed_area = 0.5 * signed_twice
    if abs(signed_area) <= 1e-9:
        return 0.0, float(x.mean()), float(y.mean())
    cx = float(((x + nx) * cross).sum() / (3.0 * signed_twice))
    cy = float(((y + ny) * cross).sum() / (3.0 * signed_twice))
    return abs(signed_area), cx, cy


def _same_closed_polygons(
    first: list[tuple[float, float]],
    second: list[tuple[float, float]],
    tolerance: float = 1e-3,
) -> bool:
    if len(first) != len(second):
        return False
    n = len(first)
    tol2 = tolerance * tolerance

    def _matches(seq: list[tuple[float, float]]) -> bool:
        for start in range(n):
            bx0, by0 = seq[start]
            ax0, ay0 = first[0]
            if (ax0 - bx0) ** 2 + (ay0 - by0) ** 2 > tol2:
                continue
            if all(
                (first[i][0] - seq[(start + i) % n][0]) ** 2
                + (first[i][1] - seq[(start + i) % n][1]) ** 2
                <= tol2
                for i in range(1, n)
            ):
                return True
        return False

    return _matches(second) or _matches(list(reversed(second)))


class ContourPrototypeWindow(QMainWindow):
    """Disposable host window for radial contour editing and review."""

    def __init__(
        self,
        data_dir: Any = None,
        settings: Optional[QSettings] = None,
        autosave_dir: Optional[Path] = None,
    ):
        super().__init__()

        # Also tolerate the parent-facing positional form
        # ContourPrototypeWindow(settings, autosave_dir).
        if isinstance(data_dir, QSettings):
            qsettings = data_dir
            original_second = settings
            settings = qsettings
            autosave_dir = (
                original_second
                if isinstance(original_second, (str, Path))
                else None
            )
            data_dir = None

        self._temp_dir: Optional[tempfile.TemporaryDirectory] = None
        if settings is None:
            self._temp_dir = tempfile.TemporaryDirectory(
                prefix="cruzi_contour_proto_"
            )
            settings = QSettings(
                str(Path(self._temp_dir.name) / "prototype.ini"),
                QSettings.IniFormat,
            )
        self._settings = settings
        # Accepted for signature compatibility with the product window, but this
        # prototype deliberately has no autosave and never writes here.
        self._autosave_dir = Path(autosave_dir) if autosave_dir else None

        self.config = DetectionConfig()
        self.results: list[ImageAnalysisResult] = []
        self._review: list[ReviewState] = []
        self._channels: dict[str, np.ndarray] = {}
        self._nucleus_review: dict[int, dict[int, str]] = {}
        self.current_index = -1
        self._undo_stacks: dict[int, list[dict[str, Any]]] = {}
        self._pending: dict[int, int] = {}
        self._auto_enabled = True
        self._tool = "review"
        self._scope = "CH4"
        self._switching_field = False
        self._last_selected_text = ""

        self.setWindowTitle("Cruzi Counter · review prototype (no save)")
        self.resize(1365, 768)

        self._build_ui()
        self._connect_canvas()
        self._connect_commands()

        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._on_auto_timeout)

        self._update_inspector()

        if data_dir is not None:
            if isinstance(data_dir, (str, Path)):
                self.load_real_samples(data_dir)
            else:
                self._load_session_object(data_dir)

    # ------------------------------------------------------------------ UI

    def _make_button(
        self,
        text: str,
        name: str,
        *,
        checkable: bool = False,
        checked: bool = False,
        tooltip: str = "",
    ) -> QPushButton:
        button = QPushButton(text, self)
        button.setObjectName(name)
        button.setCheckable(checkable)
        button.setChecked(checked)
        if tooltip:
            button.setToolTip(tooltip)
        button.setFocusPolicy(Qt.NoFocus)
        return button

    def _build_ui(self) -> None:
        self.setStyleSheet(
            """
            QMainWindow, QWidget { background-color: #1b1e24; color: #e4e8ef; font-size: 12px; }
            QToolBar { background-color: #232830; border-bottom: 1px solid #323946; spacing: 4px; padding: 3px; }
            QPushButton { background-color: #2c3442; color: #e4e8ef; border: 1px solid #3f4b5e; border-radius: 4px; padding: 3px 8px; }
            QPushButton:hover { background-color: #394456; }
            QPushButton:checked { background-color: #1f6feb; color: #ffffff; border-color: #58a6ff; }
            QComboBox { background-color: #14171c; color: #e4e8ef; border: 1px solid #3f4b5e; border-radius: 3px; padding: 3px 5px; }
            QComboBox QAbstractItemView { background-color: #14171c; color: #e4e8ef; selection-background-color: #1f6feb; }
            QStatusBar { background-color: #232830; border-top: 1px solid #323946; }
            QSplitter::handle { background-color: #323946; width: 3px; }
            """
        )

        self.act_fit = QAction("F̲it view", self)
        self.act_fit.setObjectName("prototype_action_fit")
        self.act_fit.setShortcut(QKeySequence("F"))
        self.act_fit.setShortcutContext(Qt.WindowShortcut)

        self.act_fit_actual = QAction("Actual size 1:1", self)
        self.act_fit_actual.setObjectName("prototype_action_one_to_one")
        self.act_fit_actual.setShortcut(QKeySequence("Shift+F"))
        self.act_fit_actual.setShortcutContext(Qt.WindowShortcut)

        self.act_review = QAction("Review mode", self)
        self.act_review.setObjectName("prototype_action_review")
        self.act_review.setShortcut(QKeySequence("Shift+R"))
        self.act_review.setShortcutContext(Qt.WindowShortcut)

        self.act_contour = QAction("N̲uclei", self)
        self.act_contour.setObjectName("prototype_action_contour")
        self.act_contour.setShortcut(QKeySequence("N"))
        self.act_contour.setShortcutContext(Qt.WindowShortcut)

        self.act_recalculate = QAction("R̲ecalculate", self)
        self.act_recalculate.setObjectName("prototype_action_recalculate")
        self.act_recalculate.setShortcut(QKeySequence("R"))
        self.act_recalculate.setShortcutContext(Qt.WindowShortcut)

        self.act_undo = QAction("Undo", self)
        self.act_undo.setObjectName("prototype_action_undo")
        self.act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        self.act_undo.setShortcutContext(Qt.WindowShortcut)

        for action in (
            self.act_fit,
            self.act_fit_actual,
            self.act_review,
            self.act_contour,
            self.act_recalculate,
            self.act_undo,
        ):
            self.addAction(action)

        toolbar = QToolBar("Prototype", self)
        toolbar.setMovable(False)
        toolbar.setFloatable(False)
        toolbar.setFocusPolicy(Qt.NoFocus)
        self.addToolBar(Qt.TopToolBarArea, toolbar)

        title = QLabel("PROTOTYPE")
        title.setToolTip(HINT_DETAILS)
        title.setStyleSheet(
            "font-weight: bold; color: #ffb86b; padding: 0 6px 0 2px;"
        )
        toolbar.addWidget(title)
        toolbar.addSeparator()

        toolbar.addWidget(QLabel("Field:"))
        self.cmb_field = QComboBox(self)
        self.cmb_field.setObjectName("prototype_field")
        self.cmb_field.setFocusPolicy(Qt.NoFocus)
        self.cmb_field.setMinimumWidth(190)
        self.cmb_field.setToolTip("Prototype field picker (two real fields)")
        toolbar.addWidget(self.cmb_field)
        toolbar.addSeparator()

        self.cmb_channel = QComboBox(self)
        self.cmb_channel.setObjectName("prototype_channel")
        for label in ("CH4", "CH1", "CH2"):
            self.cmb_channel.addItem(label)
        self.cmb_channel.setToolTip("1 · CH1: nuclei | 2 · CH2: parasites | 3 · CH4: combined")
        toolbar.addWidget(self.cmb_channel)
        self.addToolBarBreak(Qt.TopToolBarArea)
        annotation_toolbar = QToolBar("Review", self)
        annotation_toolbar.setMovable(False)
        annotation_toolbar.setFloatable(False)
        self.addToolBar(Qt.TopToolBarArea, annotation_toolbar)
        toolbar = annotation_toolbar

        self.btn_recalculate = self._make_button(
            "R̲ecalculate",
            "prototype_recalculate",
            tooltip="Recalculate associations/statistics for the current field (R)",
        )
        self.btn_undo = self._make_button(
            "Undo (Ctrl+Z)",
            "prototype_undo",
            tooltip="Undoes the last change in this field (Ctrl+Z)",
        )
        self.btn_auto = self._make_button(
            "Auto recalculate",
            "prototype_auto",
            checkable=True,
            checked=True,
            tooltip=(
                "Auto recalculate after 8 edits or 1.5 s; paused during gestures, "
                "menus/modals, and inactive fields"
            ),
        )
        toolbar.addWidget(self.btn_recalculate)
        toolbar.addWidget(self.btn_undo)
        toolbar.addWidget(self.btn_auto)
        toolbar.addSeparator()

        self.btn_fit = self._make_button(
            "F̲it (F)", "prototype_fit", tooltip="Fit the field to the view (F)"
        )
        self.btn_one_to_one = self._make_button(
            "Size 1:1 (Shift+F)",
            "prototype_one_to_one",
            tooltip="Actual pixel size 1:1 (Shift+F)",
        )
        self.btn_inspector = self._make_button(
            "Info",
            "prototype_inspector",
            checkable=True,
            checked=False,
            tooltip="Collapse or show the compact inspector",
        )
        toolbar.addWidget(self.btn_fit)
        toolbar.addWidget(self.btn_one_to_one)
        toolbar.addWidget(self.btn_inspector)
        self.btn_links = self._make_button(
            "L̲inks", "prototype_links", checkable=True,
            tooltip="Show parasite-to-nucleus links (L)",
        )
        toolbar.addWidget(self.btn_links)
        self.act_links = QAction(self)
        self.act_links.setObjectName("prototype_action_links")
        self.act_links.setShortcut(QKeySequence("L"))
        self.act_links.setShortcutContext(Qt.WindowShortcut)
        self.act_links.triggered.connect(
            lambda: self.btn_links.toggle() if self.btn_links.isEnabled() else None
        )
        self.addAction(self.act_links)
        self.btn_mask = self._make_button(
            "S̲egmented border", "prototype_mask", checkable=True,
            tooltip="Show the segmented mask boundary of the selected nucleus (S)",
        )
        mask_shortcut = QAction(self)
        mask_shortcut.setShortcut(QKeySequence("S"))
        mask_shortcut.setShortcutContext(Qt.WindowShortcut)
        mask_shortcut.triggered.connect(
            lambda: self.btn_mask.toggle() if self.btn_mask.isEnabled() else None
        )
        self.addAction(mask_shortcut)
        toolbar.addWidget(self.btn_mask)

        spacer = QWidget(self)
        spacer.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
        toolbar.addWidget(spacer)

        self.splitter = QSplitter(Qt.Horizontal, self)
        self.canvas = ContourCanvas(self)
        self.canvas.setObjectName("prototype_canvas")
        self.canvas.setFocusPolicy(Qt.StrongFocus)
        self.canvas.setMinimumWidth(420)
        self.splitter.addWidget(self.canvas)

        self.inspector = self._build_inspector()
        self.inspector.setMinimumWidth(195)
        self.inspector.setMaximumWidth(230)
        self.splitter.addWidget(self.inspector)
        self.splitter.setStretchFactor(0, 1)
        self.splitter.setStretchFactor(1, 0)
        self.splitter.setCollapsible(0, False)
        self.splitter.setCollapsible(1, True)
        self.splitter.setSizes([1125, 220])
        central = QWidget(self)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        self.hint_label = QLabel(HINT_TEXT, self.canvas.viewport())
        self.hint_label.setObjectName("prototype_hint")
        self.hint_label.setWordWrap(True)
        self.hint_label.setTextFormat(Qt.RichText)
        self.hint_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.hint_label.setTextInteractionFlags(Qt.NoTextInteraction)
        self.hint_label.setFocusPolicy(Qt.NoFocus)
        self.hint_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.hint_label.setToolTip(HINT_DETAILS)
        self.hint_label.setStyleSheet(
            "QLabel#prototype_hint {"
            " background-color: rgba(0, 0, 0, 150); color: #f0f3f8;"
            " border-radius: 4px; padding: 3px 9px;"
            "}"
        )
        self.canvas.viewport().installEventFilter(self)
        self.hint_label.installEventFilter(self)
        self.lbl_tool_target = QLabel()
        self.lbl_tool_target.setTextFormat(Qt.PlainText)
        # A longer action hint must not move the image under an armed cursor.
        self.lbl_tool_target.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_tool_target.setObjectName("prototype_tool_target")
        self.lbl_tool_target.setStyleSheet("color: #e4e8ef; padding: 4px 8px;")
        layout.addWidget(self.lbl_tool_target)
        layout.addWidget(self.splitter, 1)
        self.setCentralWidget(central)
        self.inspector.hide()

        self.status = QStatusBar(self)
        self.setStatusBar(self.status)
        self.lbl_summary = QLabel()
        self.status.addPermanentWidget(self.lbl_summary)
        self.status.showMessage("In-memory prototype. No changes are saved.")
        self._reposition_hint()

    def _reposition_hint(self) -> None:
        label = getattr(self, "hint_label", None)
        viewport = getattr(getattr(self, "canvas", None), "viewport", lambda: None)()
        if label is None or viewport is None or viewport.width() <= 0:
            return
        available = max(1, min(640, viewport.width() - 16))
        label.ensurePolished()
        label.setMaximumWidth(16777215)
        label.setWordWrap(False)
        natural_width = label.sizeHint().width()
        label.setWordWrap(True)
        label.setMaximumWidth(available)
        width = min(max(natural_width, 1), available)
        height = label.heightForWidth(width) if label.hasHeightForWidth() else label.sizeHint().height()
        if height <= 0:
            height = label.sizeHint().height()
        height = max(height, 1)
        label.resize(width, height)
        self._anchor_hint(label)
        if not label.isVisible():
            label.show()

    @staticmethod
    def _anchor_hint(label: QLabel) -> None:
        viewport = label.parentWidget()
        label.move(
            (viewport.width() - label.width()) // 2,
            max(0, viewport.height() - label.height() - 8),
        )

    def eventFilter(self, watched, event) -> bool:
        label = getattr(self, "hint_label", None)
        if label is not None:
            if watched is label.parentWidget() and event.type() in (QEvent.Resize, QEvent.Show):
                self._reposition_hint()
            elif watched is label and event.type() == QEvent.Move:
                # QGraphicsView scrolls its viewport's children with the image.
                self._anchor_hint(label)
        return super().eventFilter(watched, event)

    def _build_inspector(self) -> QWidget:
        panel = QWidget(self)
        panel.setObjectName("prototype_inspector_panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        heading = QLabel("Inspector")
        heading.setStyleSheet(
            "font-weight: bold; color: #9db4d0; padding-bottom: 2px;"
        )
        layout.addWidget(heading)

        self.lbl_field = QLabel("Field: none loaded")
        self.lbl_field.setObjectName("prototype_field_info")
        self.lbl_field.setWordWrap(True)
        layout.addWidget(self.lbl_field)

        selected_heading = QLabel("Selection")
        selected_heading.setStyleSheet("font-weight: bold; color: #9db4d0;")
        layout.addWidget(selected_heading)

        self.lbl_selection = QLabel("No selection")
        self.lbl_selection.setObjectName("prototype_selected")
        self.lbl_selection.setWordWrap(True)
        layout.addWidget(self.lbl_selection)

        provenance_heading = QLabel("Geometry")
        provenance_heading.setStyleSheet("font-weight: bold; color: #9db4d0;")
        layout.addWidget(provenance_heading)

        self.lbl_provenance = QLabel(PROVENANCE_TEXT)
        self.lbl_provenance.setObjectName("prototype_provenance")
        self.lbl_provenance.setWordWrap(True)
        self.lbl_provenance.setStyleSheet("color: #c9d1d9;")
        layout.addWidget(self.lbl_provenance)

        pending_heading = QLabel("Recalculation state")
        pending_heading.setStyleSheet("font-weight: bold; color: #9db4d0;")
        layout.addWidget(pending_heading)

        self.lbl_pending = QLabel("Pending: —")
        self.lbl_pending.setObjectName("prototype_pending")
        self.lbl_pending.setWordWrap(True)
        layout.addWidget(self.lbl_pending)

        stats_heading = QLabel("Counts")
        stats_heading.setStyleSheet("font-weight: bold; color: #9db4d0;")
        layout.addWidget(stats_heading)

        self.lbl_stats = QLabel("Last calculated statistics: no field loaded")
        self.lbl_stats.setObjectName("prototype_stats")
        self.lbl_stats.setWordWrap(True)
        layout.addWidget(self.lbl_stats)

        note = QLabel(
            "Edits are in memory only. Auto recalc fires after 8 edits or a 1.5 s "
            "timer, and pauses during gestures, open menus/modals, and inactive "
            "fields."
        )
        note.setObjectName("prototype_note")
        note.setWordWrap(True)
        note.setStyleSheet("color: #8b949e; font-size: 11px; padding-top: 4px;")
        layout.addWidget(note)
        layout.addStretch()
        return panel

    # -------------------------------------------------------------- wiring

    def _connect_canvas(self) -> None:
        self.canvas.geometry_committed.connect(self._on_geometry_committed)
        self.canvas.recalculate_requested.connect(
            lambda: self.recalculate(from_canvas=True)
        )
        self.canvas.undo_requested.connect(lambda: self.undo(from_canvas=True))
        self.canvas.contour_mode_requested.connect(
            lambda: self.set_contour_mode(True)
        )
        self.canvas.gesture_finished.connect(self._on_gesture_finished)
        self.canvas.command_requested.connect(self._dispatch)
        self.canvas.selection_changed.connect(self._sync_selection_label)
        self.canvas.mode_changed.connect(
            lambda: self._sync_selection_label(force=True)
        )

    def _connect_commands(self) -> None:
        self.act_fit.triggered.connect(self.fit_view)
        self.act_fit_actual.triggered.connect(self.one_to_one)
        self.act_review.triggered.connect(lambda: self.set_contour_mode(False))
        self.act_contour.triggered.connect(lambda: self.set_contour_mode(True))
        self.act_recalculate.triggered.connect(lambda: self.recalculate())
        self.act_undo.triggered.connect(lambda: self.undo())

        self.btn_recalculate.clicked.connect(self._on_recalculate_clicked)
        self.btn_undo.clicked.connect(self._on_undo_clicked)
        self.btn_auto.toggled.connect(self._on_auto_toggled)
        self.btn_fit.clicked.connect(self.fit_view)
        self.btn_one_to_one.clicked.connect(self.one_to_one)
        self.btn_inspector.toggled.connect(self.inspector.setVisible)
        self.btn_links.toggled.connect(self._refresh_overlays)
        self.btn_mask.toggled.connect(self.canvas.set_show_exact_boundary)
        self.cmb_field.currentIndexChanged.connect(self._on_field_combo_changed)
        self.cmb_channel.currentTextChanged.connect(self._show_channel)
        for key, channel in CHANNEL_KEYS:
            action = QAction(f"{CHANNEL_LABELS[channel]} ({channel})", self)
            action.setShortcut(QKeySequence(key))
            action.setShortcutContext(Qt.WindowShortcut)
            action.triggered.connect(
                lambda _checked=False, value=channel: self.cmb_channel.setCurrentText(value)
            )
            self.addAction(action)
        for key, command in (
            ("4", "tool:add_amastigote"),
            ("5", "tool:add_trypomastigote"),
            ("6", "tool:add_extracellular"),
            ("A", "tool:assign"),
            ("Shift+A", "unassign"),
            ("E", "exclude"),
            ("D", "discard"),
            ("K", "lock"),
            ("Delete", "delete"),
        ):
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.setShortcutContext(Qt.WindowShortcut)
            action.triggered.connect(lambda _checked=False, cmd=command: self._dispatch(cmd))
            self.addAction(action)

    def _on_gesture_finished(self) -> None:
        self._sync_selection_label()
        if self._switching_field:
            return
        if self._auto_enabled and self._pending.get(self.current_index, 0) > 0:
            self._schedule_auto(AUTO_RECALC_DELAY_MS)

    def _on_field_combo_changed(self, row: int) -> None:
        if self._switching_field or row == self.current_index:
            return
        self.select_field(row, fit=True)
        self.canvas.setFocus(Qt.OtherFocusReason)

    # -------------------------------------------------------------- loading

    def load_real_samples(self, data_dir: str | Path) -> None:
        root = Path(data_dir)
        if not root.exists():
            raise FileNotFoundError(f"Processed data root does not exist: {root}")
        image_sets = discover_image_sets(root)
        by_id = {img_set.sample_id: img_set for img_set in image_sets}
        chosen = [
            by_id[sample_id]
            for sample_id in SAMPLE_FIELD_IDS
            if sample_id in by_id
        ]
        if len(chosen) < len(SAMPLE_FIELD_IDS):
            for img_set in image_sets:
                if img_set not in chosen:
                    chosen.append(img_set)
                if len(chosen) >= len(SAMPLE_FIELD_IDS):
                    break
        if not chosen:
            raise RuntimeError(f"No CH1/CH2 image sets found under {root}")
        results = [analyze_image_set(img_set, self.config) for img_set in chosen]
        self._load_session_object(results)

    def _load_session_object(
        self,
        session_or_results: Any,
        session_path: Optional[Path] = None,
        dirty: bool = False,
    ) -> None:
        if isinstance(session_or_results, SessionData):
            results = list(session_or_results.results)
            self.config = copy.deepcopy(session_or_results.config)
        elif isinstance(session_or_results, dict) and "results" in session_or_results:
            results = list(session_or_results["results"])
            config = session_or_results.get("config")
            if isinstance(config, DetectionConfig):
                self.config = copy.deepcopy(config)
        elif isinstance(session_or_results, ImageAnalysisResult):
            results = [session_or_results]
        elif isinstance(session_or_results, (list, tuple)):
            results = list(session_or_results)
        else:
            raise TypeError(
                "Expected SessionData, list[ImageAnalysisResult], or "
                "ImageAnalysisResult"
            )

        self._auto_timer.stop()
        self._switching_field = True
        try:
            self.canvas.cancel_gesture()
        finally:
            self._switching_field = False
        self.results = results
        self._review = [ReviewState(self.config) for _ in results]
        self._channels.clear()
        self._nucleus_review.clear()
        self.current_index = -1
        self._undo_stacks.clear()
        self._pending.clear()
        self._populate_field_combo()
        self.canvas.clear_image()
        if self.results:
            self.select_field(0, fit=True)
        else:
            self._update_inspector()

    def _populate_field_combo(self) -> None:
        self.cmb_field.blockSignals(True)
        self.cmb_field.clear()
        for result in self.results:
            self.cmb_field.addItem(
                f"{result.sample_id}  [{result.field_label}]", result.sample_id
            )
        self.cmb_field.setCurrentIndex(self.current_index)
        self.cmb_field.blockSignals(False)

    def current_result(self) -> Optional[ImageAnalysisResult]:
        if 0 <= self.current_index < len(self.results):
            return self.results[self.current_index]
        return None

    def select_field(self, index: int, *, fit: bool = True) -> None:
        if not (0 <= index < len(self.results)):
            return
        self._auto_timer.stop()
        self._switching_field = True
        try:
            try:
                self.canvas.cancel_gesture()
            except Exception:
                pass
        finally:
            self._switching_field = False

        self.current_index = index
        self._set_tool("review")
        self.cmb_field.blockSignals(True)
        self.cmb_field.setCurrentIndex(index)
        self.cmb_field.blockSignals(False)

        result = self.results[index]
        try:
            ch1 = load_rgb_image(result.ch1_path)
            ch2 = load_rgb_image(result.ch2_path)
            ch4 = (
                load_rgb_image(result.ch4_path)
                if result.ch4_path is not None and Path(result.ch4_path).exists()
                else make_merged_rgb(ch1, ch2)
            )
            self._channels = {"CH1": ch1, "CH2": ch2, "CH4": ch4}
            self._show_channel(self.cmb_channel.currentText(), fit=fit)
        except Exception as exc:
            self._channels.clear()
            self.canvas.clear_image()
            self.status.showMessage(
                f"Could not load display image for {result.sample_id}: {exc}"
            )

        self._update_inspector()
        self.canvas.setFocus(Qt.OtherFocusReason)
        if self._pending.get(index, 0) > 0 and self._auto_enabled:
            self._schedule_auto(AUTO_RECALC_DELAY_MS)

    def _show_channel(self, channel: str, *, fit: bool = False) -> None:
        self._scope = channel
        self.canvas.set_scope(channel)
        armed = self.canvas.armed_command
        if not _channel_allows(channel, self._tool) or (
            armed is not None and not _channel_allows(channel, armed)
        ):
            self._set_tool("review")
        self.btn_links.setEnabled(channel == "CH4")
        self.btn_mask.setEnabled(channel != "CH2")
        if channel in self._channels:
            self.canvas.cancel_gesture()
            self.canvas.set_base_image(self._channels[channel], fit=fit)
            self._refresh_overlays()
        self._sync_selection_label(force=True)

    def _refresh_overlays(self) -> None:
        result = self.current_result()
        if result is None:
            self.canvas.clear_overlays()
            return
        labels = result.ensure_nuclei_labels(self.config)
        index = self.current_index
        if index not in self._nucleus_review and labels is not None and "CH1" in self._channels:
            self._nucleus_review[index] = review_nuclei(self._channels["CH1"], labels)
        reasons = self._nucleus_review.get(index, {})
        self.canvas.set_nucleus_review(
            {
                n.id: reasons[n.id]
                for n in (*result.nuclei, *result.border_nuclei)
                if n.id in reasons and not n.manual
            },
            redraw=False,
        )
        state = self._review[self.current_index]
        self.canvas.set_review_marks(
            state.excluded_nuclei, state.discarded_nuclei,
            state.discarded_parasites, state.territories, redraw=False,
            locked_nuclei=state.locked_nuclei,
            locked_parasites=state.locked_parasites,
            geometry_locked_nuclei=state.geometry_locked_nuclei,
            created_nuclei=state.created_nuclei,
            created_parasites=state.created_parasites,
        )
        self.canvas.draw_detections(
            result,
            show_overlays=True,
            show_links=self.btn_links.isChecked(),
            show_numbers=True,
            selected_parasite_id=None,
        )

    # ------------------------------------------------------------- commands

    def set_contour_mode(self, enabled: bool) -> None:
        self._set_tool("edit" if enabled else "review")

    def _set_tool(self, tool: str) -> None:
        if tool not in TOOLS:
            return
        selection = self.canvas.selection
        message = None
        if not _channel_allows(self._scope, tool):
            message = "Switch to a compatible channel: 1 Nuclei, 2 Parasites, 3 Combined."
        elif tool == "draw_territory":
            if selection is None or selection[0] != "nucleus" or selection[1] < 0:
                message = "Select an interior nucleus to draw an estimated territory."
        elif tool in {"move_parasite", "assign"}:
            if selection is None or selection[0] != "parasite":
                message = "Select a parasite first."
        if message is not None:
            self.status.showMessage(message)
            return
        self._tool = tool
        self.canvas.set_tool(tool)
        self.canvas.setFocus(Qt.OtherFocusReason)
        self._sync_selection_label(force=True)

    # ------------------------------------------------------ field commands

    def fit_view(self) -> None:
        self.canvas.fit_to_window()
        self.canvas.setFocus(Qt.OtherFocusReason)
        self.status.showMessage("Fit view (F)")

    def one_to_one(self) -> None:
        viewport_center = self.canvas.viewport().rect().center()
        scene_center = self.canvas.mapToScene(viewport_center)
        self.canvas.resetTransform()
        self.canvas.centerOn(scene_center)
        self.canvas.setFocus(Qt.OtherFocusReason)
        self.status.showMessage("Actual size 1:1 (Shift+F)")

    def _on_recalculate_clicked(self) -> None:
        self.recalculate()
        self.canvas.setFocus(Qt.OtherFocusReason)

    def _on_undo_clicked(self) -> None:
        self.undo()
        self.canvas.setFocus(Qt.OtherFocusReason)

    def _on_auto_toggled(self, checked: bool) -> None:
        self._auto_enabled = bool(checked)
        if not self._auto_enabled:
            self._auto_timer.stop()
            self.status.showMessage(
                "Auto recalc OFF — use R/Recalc for deterministic manual comparison"
            )
        else:
            self.status.showMessage("Auto recalc ON — 8 edits or 1.5 s timer")
            if self.current_index >= 0 and self._pending.get(self.current_index, 0) > 0:
                self._schedule_auto(AUTO_RECALC_DELAY_MS)

    # --------------------------------------------------------------- edits

    def _dispatch(self, command: str, payload: Any = None) -> None:
        if command.startswith("tool:"):
            self._set_tool(command.removeprefix("tool:"))
            return
        result = self.current_result()
        if result is None:
            return
        if self.canvas.annotations_hidden:
            self.status.showMessage("Press V to show the marks again before editing.")
            return
        if self.canvas.has_gesture and payload is None:
            self.status.showMessage("Finish or cancel the current gesture first.")
            return
        selection = self.canvas.selection
        expected = "nucleus" if self._scope == "CH1" else "parasite"
        if not _channel_allows(self._scope, command) or (
            self._scope != "CH4" and selection is not None and selection[0] != expected
        ):
            self.status.showMessage("Action unavailable in this channel. Use 1, 2 or 3 to switch.")
            return
        if command == "lock" and self._scope == "CH1":
            command = "lock_geometry"
        index = self.current_index
        state = self._review[index]
        snapshot = self._snapshot(result, index)
        try:
            if not state.apply(result, command, selection, payload):
                return
            state.update_stats(result)
        except ValueError as exc:
            self._restore_snapshot(result, snapshot)
            self._refresh_overlays()
            self.status.showMessage(str(exc))
            return
        self._record_edit(result, snapshot, index)

    def _record_edit(self, result: ImageAnalysisResult, snapshot: dict[str, Any], index: int) -> None:
        stack = self._undo_stacks.setdefault(index, [])
        stack.append(snapshot)
        if len(stack) > UNDO_LIMIT:
            stack.pop(0)
        self._pending[index] = self._pending.get(index, 0) + 1
        self._refresh_overlays()
        self._update_inspector()
        self.status.showMessage(f"{result.sample_id}: {self._pending[index]} pending change(s) awaiting reassociation.")
        self._after_edit(index)

    def _on_geometry_committed(self, nucleus_id: int, contour: Any) -> None:
        result = self.current_result()
        if result is None or self._scope == "CH2" or self.canvas.annotations_hidden:
            return
        state = self._review[self.current_index]
        if (
            nucleus_id in state.discarded_nuclei
            or state.is_geometry_locked(("nucleus", nucleus_id), result)
        ):
            self.status.showMessage("Restore or unlock the nucleus before editing its contour.")
            return
        nucleus = next(
            (item for item in (*result.nuclei, *result.border_nuclei) if item.id == nucleus_id),
            None,
        )
        if nucleus is None:
            self.status.showMessage(
                f"Committed contour ignored: nucleus #{nucleus_id} is not in current field"
            )
            return
        try:
            points = _normalize_contour(contour)
        except (TypeError, ValueError, IndexError) as exc:
            self.status.showMessage(f"Committed contour rejected: {exc}")
            return

        if self._contour_is_unchanged(nucleus, points):
            self.status.showMessage(
                f"Nucleus #{nucleus.id} contour unchanged — no edit recorded"
            )
            self._sync_selection_label()
            return

        index = self.current_index
        snapshot = self._snapshot(result, index)
        try:
            self._apply_contour_geometry(result, nucleus, points)
        except Exception as exc:
            self._restore_snapshot(result, snapshot)
            self._refresh_overlays()
            self.status.showMessage(
                f"Contour edit for nucleus #{nucleus.id} failed: {exc}"
            )
            return

        self._record_edit(result, snapshot, index)

    def _contour_is_unchanged(
        self,
        nucleus: NucleusDetection,
        points: list[tuple[float, float]],
    ) -> bool:
        if nucleus.contour_xy is not None:
            old = [(float(px), float(py)) for px, py in nucleus.contour_xy]
            return _same_closed_polygons(old, points)
        area, cx, cy = _polygon_area_centroid(points)
        if area <= 0.0:
            return True
        return (
            abs(area - float(nucleus.area)) <= 0.5
            and math.hypot(cx - float(nucleus.x), cy - float(nucleus.y)) <= 0.05
        )

    def _apply_contour_geometry(
        self,
        result: ImageAnalysisResult,
        nucleus: NucleusDetection,
        points: list[tuple[float, float]],
    ) -> None:
        labels = result.ensure_nuclei_labels(self.config)
        if labels is None:
            raise ValueError("field has no label map shape")
        # Replace only this footprint; re-rasterizing the field would turn untouched
        # nuclei without stored contours into circles. Existing neighbors win overlap.
        footprint = np.zeros(labels.shape, dtype=np.uint8)
        polygon = np.rint(np.asarray(points) * 256).astype(np.int32)
        cv2.fillPoly(footprint, [polygon], 1, shift=8)
        mask = (footprint != 0) & ((labels == 0) | (labels == int(nucleus.id)))
        ys, xs = np.nonzero(mask)
        if xs.size == 0:
            raise ValueError("contour does not rasterize inside the image")
        area = int(xs.size)
        binary = mask.astype(np.uint8)
        solidity = float(regionprops(binary)[0].solidity)
        radius = math.sqrt(area / math.pi)
        if nucleus.id < 0:
            if (
                area < self.config.border_blocker_min_area
                or solidity < self.config.nuclei_min_solidity
                or cv2.connectedComponents(binary, connectivity=8)[0] != 2
            ):
                raise ValueError("Border contour must keep a single valid component; use Discard if it is not a nucleus.")
            # The production association resolves touching negative labels as one component.
            adjacent = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8))
            if np.any((adjacent != 0) & (labels < 0) & (labels != nucleus.id)):
                raise ValueError("The contour would touch another border nucleus.")
            radius = min(radius, self.config.border_blocker_max_radius_px)
        labels = labels.copy()
        labels[labels == nucleus.id] = 0
        labels[mask] = nucleus.id
        nucleus.contour_xy = points
        nucleus.manual = True
        center_x = float(xs.mean())
        center_y = float(ys.mean())
        nucleus.x = center_x
        nucleus.y = center_y
        nucleus.area = area
        nucleus.equiv_radius = radius
        nucleus.solidity = solidity
        # Replace the raster so undo snapshots keep the previous geometry.
        result.nuclei_labels = labels

    # ------------------------------------------------------------- timer

    def _schedule_auto(self, delay_ms: int) -> None:
        if not self._auto_enabled:
            return
        index = self.current_index
        if index < 0 or self._pending.get(index, 0) <= 0:
            return
        delay_ms = int(delay_ms)
        if not self._auto_timer.isActive():
            self._auto_timer.start(delay_ms)
        elif self._auto_timer.remainingTime() > delay_ms:
            self._auto_timer.start(delay_ms)

    def _after_edit(self, index: int) -> None:
        if not self._auto_enabled:
            return
        if self._pending.get(index, 0) >= AUTO_RECALC_EDIT_THRESHOLD:
            if not self._is_interaction_blocked():
                self.recalculate(automatic=True)
            else:
                self._schedule_auto(AUTO_RECALC_RETRY_MS)
        else:
            self._auto_timer.start(AUTO_RECALC_DELAY_MS)

    def _on_auto_timeout(self) -> None:
        if not self._auto_enabled:
            return
        index = self.current_index
        if index < 0 or self._pending.get(index, 0) <= 0:
            return
        if self._is_interaction_blocked():
            self._auto_timer.start(AUTO_RECALC_RETRY_MS)
            return
        self.recalculate(automatic=True)

    def _is_interaction_blocked(self) -> bool:
        return (
            QApplication.activeModalWidget() is not None
            or QApplication.activePopupWidget() is not None
            or self.canvas.has_gesture
        )

    # ----------------------------------------------------------- commands

    def recalculate(
        self,
        automatic: bool = False,
        *,
        from_canvas: bool = False,
    ) -> bool:
        result = self.current_result()
        if result is None:
            return False
        index = self.current_index
        pending = self._pending.get(index, 0)
        if automatic:
            if not self._auto_enabled or pending <= 0:
                return False
            if self._is_interaction_blocked():
                self._auto_timer.start(AUTO_RECALC_RETRY_MS)
                return False
        elif not from_canvas and self._is_interaction_blocked():
            self.status.showMessage(
                "Finish or cancel the current canvas gesture/menu before recalculating"
            )
            return False

        self._auto_timer.stop()
        snapshot = self._snapshot(result, index)
        try:
            self._review[index].recalculate(result)
        except Exception as exc:
            self._restore_snapshot(result, snapshot)
            self._refresh_overlays()
            self.status.showMessage(f"Recalculation failed: {exc}")
            return False

        self._pending[index] = 0
        self._refresh_overlays()
        self._update_inspector()
        prefix = "Auto-recalculated" if automatic else "Recalculated"
        self.status.showMessage(
            f"{prefix} {result.sample_id}: {result.stats.n_cells_total} cells, "
            f"{result.stats.n_amas} amas, {result.stats.n_tripos} tripos, "
            f"{result.stats.pct_infected:.1f}% infected"
        )
        return True

    def undo(self, *, from_canvas: bool = False) -> bool:
        result = self.current_result()
        if result is None:
            return False
        index = self.current_index
        stack = self._undo_stacks.get(index)
        if not stack:
            self.status.showMessage("Nothing to undo on this field")
            return False
        if not from_canvas and self._is_interaction_blocked():
            self.status.showMessage(
                "Finish or cancel the current canvas gesture/menu before undoing"
            )
            return False

        self._auto_timer.stop()
        self._switching_field = True
        try:
            try:
                self.canvas.cancel_gesture()
            except Exception:
                pass
        finally:
            self._switching_field = False
        self._auto_timer.stop()

        snapshot = stack.pop()
        self._restore_snapshot(result, snapshot)
        self._pending[index] = int(snapshot.get("pending", 0))
        self._refresh_overlays()
        self._update_inspector()
        self.status.showMessage(
            f"Undo restored geometry and associated state for {result.sample_id}"
        )
        if self._auto_enabled and self._pending.get(index, 0) > 0:
            self._schedule_auto(AUTO_RECALC_DELAY_MS)
        return True

    # ---------------------------------------------------------- snapshots

    def _snapshot(
        self, result: ImageAnalysisResult, index: int
    ) -> dict[str, Any]:
        return {
            "nuclei": copy.deepcopy(result.nuclei),
            "border_nuclei": copy.deepcopy(result.border_nuclei),
            "parasites": copy.deepcopy(result.parasites),
            "stats": copy.deepcopy(result.stats),
            "nuclei_labels": result.nuclei_labels,
            "reviewed": bool(result.reviewed),
            "r_mem_px": float(result.r_mem_px),
            "reference_info": copy.deepcopy(result.reference_info),
            "border_eval_state": str(result.border_eval_state),
            "membrane_unknown": bool(result.membrane_unknown),
            "border_warning": result.border_warning,
            "image_width": int(result.image_width),
            "image_height": int(result.image_height),
            "pending": int(self._pending.get(index, 0)),
            "review_state": copy.deepcopy(self._review[index]),
        }

    def _restore_snapshot(
        self, result: ImageAnalysisResult, snapshot: dict[str, Any]
    ) -> None:
        result.nuclei = snapshot["nuclei"]
        result.border_nuclei = snapshot["border_nuclei"]
        result.parasites = snapshot["parasites"]
        result.stats = snapshot["stats"]
        result.nuclei_labels = snapshot["nuclei_labels"]
        result.reviewed = snapshot["reviewed"]
        result.r_mem_px = snapshot["r_mem_px"]
        result.reference_info = snapshot["reference_info"]
        result.border_eval_state = snapshot["border_eval_state"]
        result.membrane_unknown = snapshot["membrane_unknown"]
        result.border_warning = snapshot["border_warning"]
        result.image_width = snapshot["image_width"]
        result.image_height = snapshot["image_height"]
        self._review[self.current_index] = snapshot["review_state"]

    # ------------------------------------------------------------ inspector

    def _update_inspector(self) -> None:
        result = self.current_result()
        if result is None:
            self.lbl_summary.clear()
            self.lbl_field.setText("Field: none loaded")
            self.lbl_stats.setText("Last calculated statistics: no field loaded")
            self.lbl_pending.setText("Pending: —")
            self.lbl_pending.setStyleSheet(
                "padding: 4px; border-radius: 3px; background-color: #30363d; "
                "color: #c9d1d9;"
            )
            self._last_selected_text = ""
            self._sync_selection_label(force=True)
            return

        self.lbl_field.setText(
            f"Field: {result.sample_id}\n"
            f"Condition: {result.condition} · {result.field_label} · {result.timepoint}"
        )
        pending = int(self._pending.get(self.current_index, 0))
        if pending > 0:
            self.lbl_pending.setText(
                f"Pending reassociation: {pending}. Press R or wait for auto recalculate."
            )
            self.lbl_pending.setStyleSheet(
                "padding: 4px; border-radius: 3px; background-color: #6b3b12; "
                "color: #ffd7a8; font-weight: bold;"
            )
        else:
            self.lbl_pending.setText("Associations up to date")
            self.lbl_pending.setStyleSheet(
                "padding: 4px; border-radius: 3px; background-color: #123d24; "
                "color: #b7f7cb;"
            )

        stats = result.stats
        suffix = f" · Pending reassociation: {pending}" if pending else ""
        self.lbl_summary.setText(
            f"Cells: {stats.n_cells_total} · Amas: {stats.n_amas} · "
            f"Tripos: {stats.n_tripos}{suffix}"
        )
        self.lbl_stats.setText(
            f"Cells: {stats.n_cells_total} · "
            f"{stats.n_cells_uninfected} uninfected · "
            f"{stats.n_cells_1_ama} with 1 ama · "
            f"{stats.n_cells_2plus_ama} with 2+ amas\n"
            f"Infected: {stats.n_cells_infected} ({stats.pct_infected:.1f}%) · "
            f"Amas per infected cell: {stats.amas_per_infected_cell:.2f}\n"
            f"Amastigotes: {stats.n_amas} · Trypomastigotes: {stats.n_tripos} · "
            f"Extracellular: {stats.n_extracellular}"
        )
        self._sync_selection_label(force=True)

    def _sync_selection_label(self, force: bool = False) -> None:
        result = self.current_result()
        selection = self.canvas.selection
        text = "No selection"
        if result is not None and selection is not None:
            kind, target = selection
            state = self._review[self.current_index]
            flags = ["locked"] if state.is_locked(selection, result) else []
            # A full lock already protects the contour as well as membership.
            if not flags and kind == "nucleus" and target in state.geometry_locked_nuclei:
                flags.append("contour locked")
            if kind == "nucleus":
                nucleus = next((n for n in (*result.nuclei, *result.border_nuclei) if n.id == target), None)
                if nucleus is not None:
                    flags += ["discarded"] if target in state.discarded_nuclei else []
                    flags += ["manually excluded"] if target in state.excluded_nuclei else []
                    flags += ["outside border"] if nucleus.border_state == "out" else []
                    flags += ["estimated territory"] if target in state.territories else []
                    origin = "manual contour" if nucleus.contour_xy is not None else "CH1 detection"
                    text = f"Nucleus #{target} · {origin} · {nucleus.area} px²"
                    if not nucleus.manual:
                        reason = self._nucleus_review.get(self.current_index, {}).get(target)
                        if reason:
                            flags.append(f"Review CH1: {reason}")
            else:
                parasite = next((p for p in result.parasites if p.id == target), None)
                if parasite is not None:
                    flags += ["discarded"] if target in state.discarded_parasites else []
                    flags += ["excluded from count"] if parasite.count_state else []
                    owner = f"nucleus #{parasite.assigned_cell_id}" if parasite.assigned_cell_id is not None else "unowned"
                    text = f"Parasite #{target} · {parasite.kind} · {owner}"
            if flags:
                text += "\n" + " · ".join(flags)
        if force or text != self._last_selected_text:
            self._last_selected_text = text
            self.lbl_selection.setText(text)
            armed = self.canvas.armed_command
            if armed is not None:
                tool, hint = ARMED_LABELS.get(armed, (armed, ""))
            else:
                tool, hint = TOOLS.get(self._tool, (self._tool, ""))
            target_text = text.replace("\n", " · ")
            tool_target = (
                f"{CHANNEL_LABELS[self._scope]} · {tool} · {target_text}"
                + (f"  |  {hint}" if hint else "")
            )
            self.lbl_tool_target.setText(tool_target)
            self.lbl_tool_target.setToolTip(f"{tool_target}\n\n{HINT_DETAILS}")

    # ---------------------------------------------------------------- close

    def closeEvent(self, event) -> None:
        self._switching_field = True
        self._auto_timer.stop()
        try:
            self.canvas.cancel_gesture()
        except Exception:
            pass
        # Detach the canvas' window/viewport event filters before Qt tears down
        # scene items, avoiding callbacks against already-deleted graphics items.
        try:
            self.removeEventFilter(self.canvas)
            self.canvas.viewport().removeEventFilter(self.canvas)
            self.canvas.viewport().removeEventFilter(self)
        except Exception:
            pass
        if self._temp_dir is not None:
            try:
                self._settings.sync()
            except Exception:
                pass
            try:
                self._temp_dir.cleanup()
            except Exception:
                pass
        super().closeEvent(event)


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Disposable PySide6 radial contour-editing prototype. Loads two real "
            "processed fields; writes nothing outside a temporary settings folder."
        )
    )
    parser.add_argument(
        "--data",
        type=Path,
        required=True,
        help="Processed dataset root containing CH1/CH2 TIFF fields",
    )
    args = parser.parse_args(argv)

    app = QApplication.instance()
    if app is None:
        app = QApplication(sys.argv)
    window = ContourPrototypeWindow(data_dir=args.data)
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
