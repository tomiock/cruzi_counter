"""Embedded radial contour review editor.

The editor owns the canvas, review toolbar, display gains, inspector and the
per-field review edit commands.  Workspace loading/saving, the image queue,
autosave, export, workers and detection parameters belong to the surrounding
application window.
"""

from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QEvent, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSplitter,
    QStatusBar,
    QVBoxLayout,
    QWidget,
)
from skimage.measure import regionprops

from .config import (
    ASSOC_PARAM_FIELDS,
    CH1_PARAM_FIELDS,
    CH2_PARAM_FIELDS,
    DetectionConfig,
)
from .io_utils import load_rgb_image, make_merged_rgb
from .nuclear_review import review_nuclei
from .nuclei import NucleusDetection
from .pipeline import ImageAnalysisResult, SessionData, detect_image_stages
from .review_canvas import ContourCanvas
from .review_state import ReviewState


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
        "Estimated territory",
        "Click empty to draw or edit vertices to adjust; not a measured boundary.",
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
_BATCH_COMMANDS = frozenset(
    {
        "assign",
        "unassign",
        "exclude",
        "lock",
        "lock_geometry",
        "discard",
        "delete",
        "reclassify_amastigote",
        "reclassify_trypomastigote",
        "reclassify_extracellular",
    }
)

AUTO_RECALC_DELAY_MS = 1500
AUTO_RECALC_EDIT_THRESHOLD = 8
AUTO_RECALC_RETRY_MS = 250
UNDO_LIMIT = 40

PROVENANCE_TEXT = "CH1 shows the nucleus. The drawn cell territory is a separate estimate."

HINT_TEXT = (
    "<b>Right-click</b> actions (stays armed) · <b>Left-click</b> applies · "
    "<b>Esc</b> Review · <b>Wheel</b> zoom · <b>Space+drag</b> pan · <b>V</b> marks · "
    "<b>Shift+drag</b> lasso"
)
HINT_DETAILS = (
    "Right-click opens radial actions; choosing one keeps it armed until Esc or another choice. "
    "Shift+drag (LShift + left button) draws a freehand lasso; releasing the left button selects "
    "every mark whose center is inside the loop. Right-click for group and area actions. "
    "Recalculate links updates the selected parasites; Redetect area uses the displayed channel "
    "and works even if no marks are selected. Both read the current Parameters panel values "
    "without applying channel settings to the whole field; association settings are kept for "
    "later recalculations. Each action can be undone with Ctrl+Z. "
    "Assigning a group chooses one owner nucleus with the next left-click. "
    "The icon beside the cursor shows the active action: empty adds, hovering another parasite kind swaps it on click. "
    "Left-click applies the armed action or selects in Review. Wheel zooms; Space+drag or middle-drag pans; "
    "F fits the view; Shift+F shows actual size 1:1; Ctrl+Z undoes. R recalculates; Shift+R review mode. "
    "V tap toggles marks, hold for a loupe without marks. "
    "Nuclei (N): click inside to edit, outside to draw, click an edge to insert a vertex, drag to merge. "
    "Territory: click empty to draw the selected nucleus's estimated territory, or drag/edit its vertices when present; "
    "right-click the nucleus to edit or delete its estimated territory. "
    "Enter or clicking the start point closes a contour; Esc cancels the gesture then returns to Review. "
    "1/2/3 channels (Nuclei/Parasites/Combined); 4–6 arm a parasite kind; A/Shift+A assign/unassign in Combined; "
    "L shows links; S shows the segmented border; E excludes; K locks/unlocks. "
    "Discard/Delete: D discards or restores any mark — Discard rejects a detection from the tally "
    "while keeping it restorable; Del deletes only marks you added, never detector or imported detections."
)


def _channel_allows(channel: str, action: str) -> bool:
    if action == "delete_territory":
        return channel in {"CH1", "CH4"}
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


def _stage_merged_config(
    base: DetectionConfig,
    desired: DetectionConfig,
    *,
    update_ch1: bool,
    update_ch2: bool,
) -> DetectionConfig:
    """Return base updated only for the stages actually applied."""
    merged = copy.deepcopy(base)
    for name in ASSOC_PARAM_FIELDS:
        setattr(merged, name, getattr(desired, name))
    if update_ch1:
        for name in CH1_PARAM_FIELDS:
            setattr(merged, name, getattr(desired, name))
    if update_ch2:
        for name in CH2_PARAM_FIELDS:
            setattr(merged, name, getattr(desired, name))
    return merged


class ReviewEditor(QWidget):
    """Embedded radial contour and review editor for one session."""

    field_edited = Signal()

    def __init__(
        self,
        status: QStatusBar,
        parent: Optional[QWidget] = None,
        *,
        parameter_config: Optional[Callable[[], DetectionConfig]] = None,
    ):
        super().__init__(parent)
        self.status = status
        self.config = DetectionConfig()
        self._parameter_config = parameter_config
        self.results: list[ImageAnalysisResult] = []
        self._channels: dict[str, np.ndarray] = {}
        self._nucleus_review: dict[int, dict[int, str]] = {}
        self.current_index = -1
        self._undo_stacks: dict[int, list[dict[str, Any]]] = {}
        self._auto_enabled = True
        self._tool = "review"
        self._scope = "CH4"
        self._switching_field = False
        self._last_selection_key: Optional[
            tuple[str, tuple[tuple[str, int], ...]]
        ] = None
        self._stopped = False

        self._build_ui()
        self._connect_canvas()
        self._connect_commands()

        self._auto_timer = QTimer(self)
        self._auto_timer.setSingleShot(True)
        self._auto_timer.timeout.connect(self._on_auto_timeout)

        self._update_inspector()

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
        self.act_fit = QAction("F̲it view", self)
        self.act_fit.setObjectName("review_action_fit")
        self.act_fit.setShortcut(QKeySequence("F"))
        self.act_fit.setShortcutContext(Qt.WindowShortcut)

        self.act_fit_actual = QAction("Actual size 1:1", self)
        self.act_fit_actual.setObjectName("review_action_one_to_one")
        self.act_fit_actual.setShortcut(QKeySequence("Shift+F"))
        self.act_fit_actual.setShortcutContext(Qt.WindowShortcut)

        self.act_review = QAction("Review mode", self)
        self.act_review.setObjectName("review_action_review")
        self.act_review.setShortcut(QKeySequence("Shift+R"))
        self.act_review.setShortcutContext(Qt.WindowShortcut)

        self.act_contour = QAction("N̲uclei", self)
        self.act_contour.setObjectName("review_action_contour")
        self.act_contour.setShortcut(QKeySequence("N"))
        self.act_contour.setShortcutContext(Qt.WindowShortcut)

        self.act_recalculate = QAction("R̲ecalculate", self)
        self.act_recalculate.setObjectName("review_action_recalculate")
        self.act_recalculate.setShortcut(QKeySequence("R"))
        self.act_recalculate.setShortcutContext(Qt.WindowShortcut)

        self.act_undo = QAction("Undo", self)
        self.act_undo.setObjectName("review_action_undo")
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

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        display_bar = QHBoxLayout()
        display_bar.setContentsMargins(4, 3, 4, 3)
        display_bar.setSpacing(6)
        display_bar.addWidget(QLabel("View:", self))
        self.cmb_channel = QComboBox(self)
        self.cmb_channel.setObjectName("review_channel")
        for label in ("CH4", "CH1", "CH2"):
            self.cmb_channel.addItem(label)
        self.cmb_channel.setToolTip("1 · CH1: nuclei | 2 · CH2: parasites | 3 · CH4: combined")
        display_bar.addWidget(self.cmb_channel)

        display_bar.addWidget(QLabel("CH1 Gain:", self))
        self.sld_ch1 = QSlider(Qt.Horizontal, self)
        self.sld_ch1.setObjectName("review_gain_ch1")
        self.sld_ch1.setRange(50, 350)
        self.sld_ch1.setValue(100)
        self.sld_ch1.setFixedWidth(100)
        self.sld_ch1.setToolTip("CH1 display gain (does not alter image data)")
        display_bar.addWidget(self.sld_ch1)

        display_bar.addWidget(QLabel("CH2 Gain:", self))
        self.sld_ch2 = QSlider(Qt.Horizontal, self)
        self.sld_ch2.setObjectName("review_gain_ch2")
        self.sld_ch2.setRange(50, 350)
        self.sld_ch2.setValue(100)
        self.sld_ch2.setFixedWidth(100)
        self.sld_ch2.setToolTip("CH2 display gain (does not alter image data)")
        display_bar.addWidget(self.sld_ch2)
        display_bar.addStretch(1)
        root.addLayout(display_bar)

        review_bar = QHBoxLayout()
        review_bar.setContentsMargins(4, 0, 4, 3)
        review_bar.setSpacing(6)

        self.btn_recalculate = self._make_button(
            "R\u0332ecalculate",
            "review_recalculate",
            tooltip="Recalculate associations/statistics for the current field (R)",
        )
        self.btn_undo = self._make_button(
            "Undo (Ctrl+Z)",
            "review_undo",
            tooltip="Undoes the last change in this field (Ctrl+Z)",
        )
        self.btn_auto = self._make_button(
            "Auto recalculate",
            "review_auto",
            checkable=True,
            checked=True,
            tooltip=(
                "Auto recalculate after 8 edits or 1.5 s; paused during gestures, "
                "menus/modals, and inactive fields"
            ),
        )
        review_bar.addWidget(self.btn_recalculate)
        review_bar.addWidget(self.btn_undo)
        review_bar.addWidget(self.btn_auto)
        review_bar.addSpacing(8)

        self.btn_fit = self._make_button(
            "F\u0332it (F)", "review_fit", tooltip="Fit the field to the view (F)"
        )
        self.btn_one_to_one = self._make_button(
            "Size 1:1 (Shift+F)",
            "review_one_to_one",
            tooltip="Actual pixel size 1:1 (Shift+F)",
        )
        self.btn_inspector = self._make_button(
            "Info",
            "review_inspector",
            checkable=True,
            checked=False,
            tooltip="Collapse or show the compact inspector",
        )
        self.btn_links = self._make_button(
            "L\u0332inks",
            "review_links",
            checkable=True,
            tooltip="Show parasite-to-nucleus links (L)",
        )
        self.btn_mask = self._make_button(
            "S\u0332egmented border",
            "review_mask",
            checkable=True,
            tooltip="Show the segmented mask boundary of the selected nucleus (S)",
        )
        review_bar.addWidget(self.btn_fit)
        review_bar.addWidget(self.btn_one_to_one)
        review_bar.addWidget(self.btn_inspector)
        review_bar.addWidget(self.btn_links)
        review_bar.addWidget(self.btn_mask)

        self.act_links = QAction(self)
        self.act_links.setObjectName("review_action_links")
        self.act_links.setShortcut(QKeySequence("L"))
        self.act_links.setShortcutContext(Qt.WindowShortcut)
        self.act_links.triggered.connect(
            lambda: self.btn_links.toggle() if self.btn_links.isEnabled() else None
        )
        self.addAction(self.act_links)
        self.act_mask = QAction(self)
        self.act_mask.setObjectName("review_action_mask")
        self.act_mask.setShortcut(QKeySequence("S"))
        self.act_mask.setShortcutContext(Qt.WindowShortcut)
        self.act_mask.triggered.connect(
            lambda: self.btn_mask.toggle() if self.btn_mask.isEnabled() else None
        )
        self.addAction(self.act_mask)

        review_bar.addStretch(1)
        root.addLayout(review_bar)

        self.lbl_tool_target = QLabel(self)
        self.lbl_tool_target.setTextFormat(Qt.PlainText)
        # A longer action hint must not move the image under an armed cursor.
        self.lbl_tool_target.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_tool_target.setObjectName("review_tool_target")
        self.lbl_tool_target.setStyleSheet("padding: 3px 8px;")
        root.addWidget(self.lbl_tool_target)
        self.lbl_lasso_count = QLabel("", self)
        self.lbl_lasso_count.setObjectName("review_lasso_count")
        self.lbl_lasso_count.setTextFormat(Qt.PlainText)
        self.lbl_lasso_count.setStyleSheet("padding: 3px 8px;")
        self.lbl_lasso_count.setVisible(False)
        root.addWidget(self.lbl_lasso_count)

        self.splitter = QSplitter(Qt.Horizontal, self)
        self.canvas = ContourCanvas(self)
        self.canvas.setObjectName("review_canvas")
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
        root.addWidget(self.splitter, 1)

        self.hint_label = QLabel(HINT_TEXT, self.canvas.viewport())
        self.hint_label.setObjectName("review_hint")
        self.hint_label.setWordWrap(True)
        self.hint_label.setTextFormat(Qt.RichText)
        self.hint_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.hint_label.setTextInteractionFlags(Qt.NoTextInteraction)
        self.hint_label.setFocusPolicy(Qt.NoFocus)
        self.hint_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        self.hint_label.setToolTip(HINT_DETAILS)
        self.hint_label.setStyleSheet(
            "QLabel#review_hint {"
            " background-color: rgba(0, 0, 0, 150); color: #f0f3f8;"
            " border-radius: 4px; padding: 3px 9px;"
            "}"
        )
        self.canvas.viewport().installEventFilter(self)
        self.hint_label.installEventFilter(self)
        self.inspector.hide()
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
        height = (
            label.heightForWidth(width)
            if label.hasHeightForWidth()
            else label.sizeHint().height()
        )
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
            if watched is label.parentWidget() and event.type() in (
                QEvent.Resize,
                QEvent.Show,
            ):
                self._reposition_hint()
            elif watched is label and event.type() == QEvent.Move:
                # QGraphicsView scrolls its viewport's children with the image.
                self._anchor_hint(label)
        return super().eventFilter(watched, event)

    def _build_inspector(self) -> QWidget:
        panel = QWidget(self)
        panel.setObjectName("review_inspector_panel")
        layout = QVBoxLayout(panel)
        layout.setContentsMargins(8, 8, 8, 8)
        layout.setSpacing(4)

        heading = QLabel("Inspector", panel)
        heading.setStyleSheet("font-weight: bold; padding-bottom: 2px;")
        layout.addWidget(heading)

        self.lbl_field = QLabel("Field: none loaded", panel)
        self.lbl_field.setObjectName("review_field_info")
        self.lbl_field.setWordWrap(True)
        layout.addWidget(self.lbl_field)

        selected_heading = QLabel("Selection", panel)
        selected_heading.setStyleSheet("font-weight: bold;")
        layout.addWidget(selected_heading)

        self.lbl_selection = QLabel("No selection", panel)
        self.lbl_selection.setObjectName("review_selected")
        self.lbl_selection.setWordWrap(True)
        layout.addWidget(self.lbl_selection)

        provenance_heading = QLabel("Geometry", panel)
        provenance_heading.setStyleSheet("font-weight: bold;")
        layout.addWidget(provenance_heading)

        self.lbl_provenance = QLabel(PROVENANCE_TEXT, panel)
        self.lbl_provenance.setObjectName("review_provenance")
        self.lbl_provenance.setWordWrap(True)
        layout.addWidget(self.lbl_provenance)

        pending_heading = QLabel("Recalculation state", panel)
        pending_heading.setStyleSheet("font-weight: bold;")
        layout.addWidget(pending_heading)

        self.lbl_pending = QLabel("Pending: —", panel)
        self.lbl_pending.setObjectName("review_pending")
        self.lbl_pending.setWordWrap(True)
        layout.addWidget(self.lbl_pending)

        stats_heading = QLabel("Counts", panel)
        stats_heading.setStyleSheet("font-weight: bold;")
        layout.addWidget(stats_heading)

        self.lbl_stats = QLabel("Last calculated statistics: no field loaded", panel)
        self.lbl_stats.setObjectName("review_stats")
        self.lbl_stats.setWordWrap(True)
        layout.addWidget(self.lbl_stats)

        note = QLabel(
            "Auto recalc fires after 8 edits or a 1.5 s timer, and pauses during "
            "gestures, open menus/modals, and inactive fields.",
            panel,
        )
        note.setObjectName("review_note")
        note.setWordWrap(True)
        note.setStyleSheet("font-size: 11px; padding-top: 4px;")
        layout.addWidget(note)
        layout.addStretch()
        return panel

    # -------------------------------------------------------------- wiring

    def _connect_canvas(self) -> None:
        self.canvas.geometry_committed.connect(self._on_geometry_committed)
        self.canvas.territory_geometry_committed.connect(
            self._on_territory_geometry_committed
        )
        self.canvas.recalculate_requested.connect(
            lambda: self.recalculate(from_canvas=True)
        )
        self.canvas.undo_requested.connect(lambda: self.undo(from_canvas=True))
        self.canvas.contour_mode_requested.connect(
            lambda: self.set_contour_mode(True)
        )
        self.canvas.gesture_finished.connect(self._on_gesture_finished)
        self.canvas.command_requested.connect(self._dispatch)
        self.canvas.batch_command_requested.connect(self._dispatch_batch)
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
        self.cmb_channel.currentTextChanged.connect(self._on_channel_changed)
        self.sld_ch1.valueChanged.connect(self._on_gain_changed)
        self.sld_ch2.valueChanged.connect(self._on_gain_changed)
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
        result = self.current_result()
        if (
            self._auto_enabled
            and result is not None
            and self._pending(result) > 0
        ):
            self._schedule_auto(AUTO_RECALC_DELAY_MS)

    # -------------------------------------------------------------- loading

    def _field_config(self, result: ImageAnalysisResult) -> DetectionConfig:
        """Return the config that currently governs one field."""
        if result.applied_config is not None:
            return result.applied_config
        state = result.review_state
        if state is not None:
            return state.config
        return self.config

    def _lasso_config(self, result: ImageAnalysisResult) -> DetectionConfig:
        """Return the live Parameters panel config for lasso actions."""
        if self._parameter_config is not None:
            return self._parameter_config()
        return self._field_config(result)

    def _record_lasso_config(
        self,
        result: ImageAnalysisResult,
        state: ReviewState,
        requested: DetectionConfig,
    ) -> None:
        """Record association parameters from a lasso action as the baseline.

        Channel parameters stay at the field baseline because a regional
        redetection did not apply them to the whole image.
        """
        base = result.applied_config or state.config or self.config
        recorded = _stage_merged_config(
            base, requested, update_ch1=False, update_ch2=False
        )
        state.config = copy.deepcopy(recorded)
        result.applied_config = copy.deepcopy(recorded)

    def _state_for(self, result: ImageAnalysisResult) -> ReviewState:
        """Return the field's review state, creating it only for a real edit."""
        state = result.review_state
        if state is None:
            state = ReviewState.from_unreviewed(
                self._field_config(result), result.parasites
            )
            result.review_state = state
        return state

    @staticmethod
    def _pending(result: ImageAnalysisResult) -> int:
        state = result.review_state
        return int(state.pending_edits) if state is not None else 0

    def load_session(self, session: SessionData) -> None:
        """Bind a session, reset field state, and leave selection to the shell."""
        if not isinstance(session, SessionData):
            raise TypeError("ReviewEditor.load_session expects SessionData")

        self._auto_timer.stop()
        self._switching_field = True
        try:
            try:
                self.canvas.cancel_gesture()
            except Exception:
                pass
        finally:
            self._switching_field = False

        self.config = session.config if isinstance(session.config, DetectionConfig) else DetectionConfig()
        self.results = session.results
        for result in self.results:
            state = result.review_state
            if state is not None and bool(result.reviewed):
                state.update_stats(result)

        self._channels.clear()
        self._nucleus_review.clear()
        self.current_index = -1
        self._undo_stacks.clear()
        self._tool = "review"
        self.canvas.clear_image()
        self.canvas.clear_overlays()
        self._update_inspector()

    def current_result(self) -> Optional[ImageAnalysisResult]:
        if 0 <= self.current_index < len(self.results):
            return self.results[self.current_index]
        return None

    def select_field(self, index: int, *, fit: bool = True) -> None:
        """Switch to field index atomically, loading all display channels first."""
        if not isinstance(index, int) or not (0 <= index < len(self.results)):
            raise IndexError(f"Field index out of range: {index!r}")
        result = self.results[index]

        ch1 = load_rgb_image(result.ch1_path)
        ch2 = load_rgb_image(result.ch2_path)
        ch4 = None
        if result.ch4_path is not None:
            try:
                if Path(result.ch4_path).exists():
                    ch4 = load_rgb_image(result.ch4_path)
            except Exception:
                ch4 = None
        if ch4 is None:
            ch4 = make_merged_rgb(ch1, ch2)

        # All display data is ready; now mutate editor state.
        self._auto_timer.stop()
        self._switching_field = True
        try:
            try:
                self.canvas.cancel_gesture()
            except Exception:
                pass
        finally:
            self._switching_field = False

        self._channels = {"CH1": ch1, "CH2": ch2, "CH4": ch4}
        self.current_index = index
        self._set_tool("review")
        self._show_channel(self.cmb_channel.currentText(), fit=fit)
        self._update_inspector()
        self.canvas.setFocus(Qt.OtherFocusReason)
        if self._pending(result) > 0 and self._auto_enabled:
            self._schedule_auto(AUTO_RECALC_DELAY_MS)

    def _display_image(self, channel: str) -> Optional[np.ndarray]:
        if "CH1" not in self._channels or "CH2" not in self._channels:
            return None
        ch1 = self._channels["CH1"]
        ch2 = self._channels["CH2"]
        g1 = self.sld_ch1.value() / 100.0
        g2 = self.sld_ch2.value() / 100.0
        if channel == "CH1":
            if abs(g1 - 1.0) < 0.01:
                return ch1
            return np.clip(ch1.astype(np.float32) * g1, 0, 255).astype(np.uint8)
        if channel == "CH2":
            if abs(g2 - 1.0) < 0.01:
                return ch2
            return np.clip(ch2.astype(np.float32) * g2, 0, 255).astype(np.uint8)
        if (
            abs(g1 - 1.0) < 0.01
            and abs(g2 - 1.0) < 0.01
            and "CH4" in self._channels
        ):
            return self._channels["CH4"]
        c1 = np.clip(ch1.astype(np.float32) * g1, 0, 255)
        c2 = np.clip(ch2.astype(np.float32) * g2, 0, 255)
        return np.maximum(c1, c2).astype(np.uint8)

    def _on_gain_changed(self, _value: int) -> None:
        if self.current_index < 0:
            return
        image = self._display_image(self._scope)
        if image is not None:
            self.canvas.set_base_image(image, fit=False)

    def _on_channel_changed(self, channel: str) -> None:
        self._show_channel(channel, fit=False)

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
            image = self._display_image(channel)
            if image is not None:
                self.canvas.set_base_image(image, fit=fit)
            self._refresh_overlays()
        self._sync_selection_label(force=True)

    def _refresh_overlays(self) -> None:
        result = self.current_result()
        if result is None:
            self.canvas.clear_overlays()
            return
        labels = result.ensure_nuclei_labels(self._field_config(result))
        index = self.current_index
        if (
            index not in self._nucleus_review
            and labels is not None
            and "CH1" in self._channels
        ):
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
        state = result.review_state
        if state is None:
            self.canvas.set_review_marks(
                (), (), (), (), redraw=False, territories_needing_repair=()
            )
        else:
            self.canvas.set_review_marks(
                state.excluded_nuclei,
                state.discarded_nuclei,
                state.discarded_parasites,
                state.territories,
                redraw=False,
                locked_nuclei=state.locked_nuclei,
                locked_parasites=state.locked_parasites,
                geometry_locked_nuclei=state.geometry_locked_nuclei,
                created_nuclei=state.created_nuclei,
                created_parasites=state.created_parasites,
                territories_needing_repair=state.territories_needing_repair,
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
                message = "Select an interior nucleus to draw or edit its estimated territory."
            else:
                result = self.current_result()
                state = result.review_state if result is not None else None
                if state is not None and selection[1] in state.discarded_nuclei:
                    message = "Restore the discarded nucleus before editing its territory."
                elif (
                    result is not None
                    and state is not None
                    and state.is_geometry_locked(selection, result)
                ):
                    message = "Unlock the nucleus before editing its territory."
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
            result = self.current_result()
            if result is not None and self._pending(result) > 0:
                self._schedule_auto(AUTO_RECALC_DELAY_MS)

    # --------------------------------------------------------------- edits

    def _dispatch(self, command: str, payload: Any = None) -> None:
        if command == "tool:assign" and self._run_group_shortcut("assign"):
            return
        if command in {
            "unassign", "exclude", "discard", "lock", "delete"
        } and self._run_group_shortcut(command):
            return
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
            self._scope != "CH4"
            and selection is not None
            and selection[0] != expected
        ):
            self.status.showMessage(
                "Action unavailable in this channel. Use 1, 2 or 3 to switch."
            )
            return
        if command == "lock" and self._scope == "CH1":
            command = "lock_geometry"
        self._run_transaction(result, command, (selection,), payload)

    def _run_group_shortcut(self, command: str) -> bool:
        if not self.canvas.lasso_selection:
            return False
        if self.canvas.annotations_hidden:
            self.status.showMessage("Press V to show the marks again before editing.")
            return True
        message = self.canvas.run_group_command(command)
        if message:
            self.status.showMessage(message)
        return True

    @staticmethod
    def _batch_toggled(
        command: str,
        target: tuple[str, int],
        state: Optional[ReviewState],
        result: ImageAnalysisResult,
    ) -> bool:
        if state is None:
            return False
        kind, object_id = target
        if command == "lock":
            return state.is_locked(target, result)
        if command == "lock_geometry":
            return kind == "nucleus" and object_id in state.geometry_locked_nuclei
        if command == "discard":
            if kind == "nucleus":
                return object_id in state.discarded_nuclei
            return object_id in state.discarded_parasites
        return kind == "nucleus" and object_id in state.excluded_nuclei

    def _dispatch_batch(
        self, command: str, targets: tuple[tuple[str, int], ...], payload: Any = None
    ) -> None:
        if command not in _BATCH_COMMANDS and command not in {
            "recalculate_selection", "redetect_area"
        }:
            self.status.showMessage("Action unavailable for a group selection.")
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
        if command == "recalculate_selection":
            parasite_ids = {oid for kind, oid in targets if kind == "parasite"}
            if parasite_ids:
                def recalc(res: ImageAnalysisResult, state: ReviewState) -> None:
                    config = self._lasso_config(res)
                    state.recalculate(res, config, parasite_ids=parasite_ids)
                    self._record_lasso_config(res, state, config)

                self._run_recompute(
                    recalc,
                    prefix="Recalculated selection in",
                    preserve_pending=True,
                )
            return
        if command == "redetect_area":
            self._redetect_area(payload)
            return
        if not targets:
            self.status.showMessage("Select a group of marks first.")
            return
        if command == "lock" and self._scope == "CH1":
            command = "lock_geometry"
        expected = "nucleus" if self._scope == "CH1" else "parasite"
        if not _channel_allows(self._scope, command) or (
            self._scope != "CH4"
            and any(kind != expected for kind, _ in targets)
        ):
            self.status.showMessage(
                "Action unavailable in this channel. Use 1, 2 or 3 to switch."
            )
            return

        if command in {"lock", "lock_geometry", "discard", "exclude"}:
            statuses = {
                self._batch_toggled(command, target, result.review_state, result)
                for target in targets
            }
            if len(statuses) != 1:
                self.status.showMessage(
                    "Group action omitted: selected marks are in mixed states."
                )
                return
        self._run_transaction(result, command, targets, payload)

    def _run_transaction(
        self,
        result: ImageAnalysisResult,
        command: str,
        selections: tuple[tuple[str, int] | None, ...],
        payload: Any,
    ) -> None:
        index = self.current_index
        snapshot = self._snapshot(result, index)
        created_state = result.review_state is None
        state = self._state_for(result)
        if command == "delete" and len(selections) > 1:
            # Deleting selected parasites can free a selected host for deletion.
            selections = selections[::-1]
        changed = False
        try:
            for selection in selections:
                if state.apply(result, command, selection, payload):
                    changed = True
            if changed:
                state.update_stats(result)
        except Exception as exc:
            self._restore_snapshot(result, snapshot)
            self._refresh_overlays()
            self._update_inspector()
            self.status.showMessage(str(exc))
            return
        if not changed:
            if created_state:
                result.review_state = None
            if command == "delete_territory":
                self._refresh_overlays()
                self.status.showMessage("No estimated territory to delete.")
            return
        self._record_edit(result, snapshot, index)

    def _record_edit(
        self,
        result: ImageAnalysisResult,
        snapshot: dict[str, Any],
        index: int,
    ) -> None:
        state = self._state_for(result)
        state.pending_edits = int(state.pending_edits) + 1
        result.reviewed = False
        self._nucleus_review.pop(index, None)
        stack = self._undo_stacks.setdefault(index, [])
        stack.append(snapshot)
        if len(stack) > UNDO_LIMIT:
            stack.pop(0)
        self._refresh_overlays()
        self._update_inspector()
        self.status.showMessage(
            f"{result.sample_id}: {state.pending_edits} pending change(s) awaiting reassociation."
        )
        self.field_edited.emit()
        self._after_edit(index)

    def _on_geometry_committed(self, nucleus_id: int, contour: Any) -> None:
        result = self.current_result()
        if result is None or self._scope == "CH2" or self.canvas.annotations_hidden:
            return
        state = result.review_state
        if state is not None and (
            nucleus_id in state.discarded_nuclei
            or state.is_geometry_locked(("nucleus", nucleus_id), result)
        ):
            self.status.showMessage("Restore or unlock the nucleus before editing its contour.")
            return
        nucleus = next(
            (
                item
                for item in (*result.nuclei, *result.border_nuclei)
                if item.id == nucleus_id
            ),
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
            self._update_inspector()
            self.status.showMessage(
                f"Contour edit for nucleus #{nucleus.id} failed: {exc}"
            )
            return

        self._record_edit(result, snapshot, index)

    def _on_territory_geometry_committed(
        self, nucleus_id: int, contour: Any
    ) -> None:
        if self.canvas.selection != ("nucleus", int(nucleus_id)):
            return
        if not _channel_allows(self._scope, "draw_territory"):
            return
        self._dispatch("draw_territory", contour)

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
        cfg = self._field_config(result)
        labels = result.ensure_nuclei_labels(cfg)
        if labels is None:
            raise ValueError("field has no label map shape")
        state = result.review_state
        if state is None:
            state = self._state_for(result)
        labels = state.copy_active_nuclei_labels(labels)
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
                area < cfg.border_blocker_min_area
                or solidity < cfg.nuclei_min_solidity
                or cv2.connectedComponents(binary, connectivity=8)[0] != 2
            ):
                raise ValueError(
                    "Border contour must keep a single valid component; use Discard if it is not a nucleus."
                )
            # The production association resolves touching negative labels as one component.
            adjacent = cv2.dilate(binary, np.ones((3, 3), dtype=np.uint8))
            if np.any((adjacent != 0) & (labels < 0) & (labels != nucleus.id)):
                raise ValueError("The contour would touch another border nucleus.")
            radius = min(radius, cfg.border_blocker_max_radius_px)
        labels[labels == nucleus.id] = 0
        labels[mask] = nucleus.id
        state.validate_nucleus_territories(labels, nucleus.id)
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
        state.commit_nuclei_labels(result, labels)

    # ------------------------------------------------------------- timer

    def _schedule_auto(self, delay_ms: int) -> None:
        if not self._auto_enabled or self._stopped:
            return
        result = self.current_result()
        if result is None or self._pending(result) <= 0:
            return
        delay_ms = int(delay_ms)
        if not self._auto_timer.isActive():
            self._auto_timer.start(delay_ms)
        elif self._auto_timer.remainingTime() > delay_ms:
            self._auto_timer.start(delay_ms)

    def _after_edit(self, index: int) -> None:
        if not self._auto_enabled:
            return
        result = self.current_result()
        if result is None:
            return
        if self._pending(result) >= AUTO_RECALC_EDIT_THRESHOLD:
            if not self._is_interaction_blocked():
                self.recalculate(automatic=True)
            else:
                self._schedule_auto(AUTO_RECALC_RETRY_MS)
        else:
            self._auto_timer.start(AUTO_RECALC_DELAY_MS)

    def _on_auto_timeout(self) -> None:
        if not self._auto_enabled:
            return
        result = self.current_result()
        if result is None or self._pending(result) <= 0:
            return
        if self._is_interaction_blocked():
            self._auto_timer.start(AUTO_RECALC_RETRY_MS)
            return
        self.recalculate(automatic=True)

    def is_interaction_blocked(self) -> bool:
        return (
            self._stopped
            or QApplication.activeModalWidget() is not None
            or QApplication.activePopupWidget() is not None
            or self.canvas.has_gesture
        )

    def _is_interaction_blocked(self) -> bool:
        return self.is_interaction_blocked()

    # ----------------------------------------------------------- commands

    def recalculate(
        self,
        automatic: bool = False,
        *,
        from_canvas: bool = False,
    ) -> bool:
        prefix = "Auto-recalculated" if automatic else "Recalculated"
        return self._run_recompute(
            lambda res, state: state.recalculate(res, self._field_config(res)),
            automatic=automatic,
            from_canvas=from_canvas,
            undo_on_change=False,
            prefix=prefix,
        )

    def relink_current(self) -> bool:
        """Recompute automatic links while preserving manual links, undoable."""
        return self._run_recompute(
            lambda res, state: state.recalculate(res, self._field_config(res)),
            automatic=False,
            from_canvas=False,
            undo_on_change=True,
            prefix="Re-linked",
            blocked_action="relinking",
        )

    def _redetect_area(self, points: tuple[tuple[float, float], ...]) -> None:
        def merge(res: ImageAnalysisResult, state: ReviewState) -> None:
            config = self._lasso_config(res)
            stages = detect_image_stages(
                res.image_set(),
                config,
                run_ch1=self._scope != "CH2",
                run_ch2=self._scope != "CH1",
                expected_shape=res._image_shape(),
            )
            assert stages.image_shape is not None
            mask = np.zeros(stages.image_shape, dtype=np.uint8)
            vertices = np.rint(np.asarray(points) * 256).astype(np.int32)
            cv2.fillPoly(mask, [vertices], 1, shift=8)
            state.merge_redetection(
                res,
                config,
                fresh_nuclei=stages.nuclei,
                fresh_border_nuclei=stages.border_nuclei,
                fresh_nuclei_labels=stages.nuclei_labels,
                fresh_parasites=stages.parasites,
                image_shape=stages.image_shape,
                region=mask.view(np.bool_),
            )
            self._record_lasso_config(res, state, config)

        self._run_recompute(
            merge,
            prefix="Re-detected area in",
            blocked_action="re-detecting",
            preserve_pending=True,
        )

    def apply_redetection(
        self,
        *,
        fresh_nuclei: Optional[list[NucleusDetection]] = None,
        fresh_border_nuclei: Optional[list[NucleusDetection]] = None,
        fresh_nuclei_labels: Optional[np.ndarray] = None,
        fresh_parasites: Optional[list[Any]] = None,
        image_shape: Optional[tuple[int, int]] = None,
        prefix: str = "Re-detected",
    ) -> bool:
        """Merge fresh CH1/CH2 detections and recalculate while preserving locks/edits."""
        def _merge(res: ImageAnalysisResult, state: ReviewState) -> None:
            base_cfg = res.applied_config or state.config or self.config
            merged_cfg = _stage_merged_config(
                base_cfg,
                self.config,
                update_ch1=fresh_nuclei is not None,
                update_ch2=fresh_parasites is not None,
            )
            state.config = copy.deepcopy(base_cfg)
            state.merge_redetection(
                res,
                merged_cfg,
                fresh_nuclei=fresh_nuclei,
                fresh_border_nuclei=fresh_border_nuclei,
                fresh_nuclei_labels=fresh_nuclei_labels,
                fresh_parasites=fresh_parasites,
                image_shape=image_shape,
            )
            res.applied_config = copy.deepcopy(merged_cfg)

        return self._run_recompute(
            _merge,
            automatic=False,
            from_canvas=False,
            undo_on_change=True,
            prefix=prefix,
            blocked_action="re-detecting",
            raise_on_error=True,
        )

    def _run_recompute(
        self,
        operation: Callable[[ImageAnalysisResult, ReviewState], Any],
        *,
        automatic: bool = False,
        from_canvas: bool = False,
        undo_on_change: bool = True,
        prefix: str = "Recalculated",
        blocked_action: str = "recalculating",
        raise_on_error: bool = False,
        preserve_pending: bool = False,
    ) -> bool:
        result = self.current_result()
        if result is None:
            return False
        index = self.current_index
        pending = self._pending(result)
        if automatic:
            if not self._auto_enabled or pending <= 0:
                return False
            if self.is_interaction_blocked():
                self._auto_timer.start(AUTO_RECALC_RETRY_MS)
                return False
        elif not from_canvas and self.is_interaction_blocked():
            self.status.showMessage(
                f"Finish or cancel the current canvas gesture/menu before {blocked_action}"
            )
            return False

        self._auto_timer.stop()
        snapshot = self._snapshot(result, index)
        created_state = snapshot["review_state"] is None
        state = self._state_for(result)
        try:
            operation(result, state)
        except Exception as exc:
            self._restore_snapshot(result, snapshot)
            self._refresh_overlays()
            self._update_inspector()
            self.status.showMessage(f"Recalculation failed: {exc}")
            if preserve_pending:
                self._schedule_auto(AUTO_RECALC_DELAY_MS)
            if raise_on_error:
                raise
            return False

        state = result.review_state
        if state is not None:
            if not preserve_pending:
                state.pending_edits = 0
            if created_state and state.is_empty():
                result.review_state = None
        changed = self._snapshot_differs(
            snapshot, result, result.review_state
        )
        if changed:
            if result.reviewed:
                result.reviewed = False
            self._nucleus_review.pop(index, None)
            if undo_on_change:
                stack = self._undo_stacks.setdefault(index, [])
                stack.append(snapshot)
                if len(stack) > UNDO_LIMIT:
                    stack.pop(0)
        self._refresh_overlays()
        self._update_inspector()
        self.status.showMessage(
            f"{prefix} {result.sample_id}: {result.stats.n_cells_total} cells, "
            f"{result.stats.n_amas} amas, {result.stats.n_tripos} tripos, "
            f"{result.stats.pct_infected:.1f}% infected"
        )
        if preserve_pending:
            self._schedule_auto(AUTO_RECALC_DELAY_MS)
        if changed:
            self.field_edited.emit()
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
        self._nucleus_review.pop(index, None)
        self._refresh_overlays()
        self._update_inspector()
        self.status.showMessage(
            f"Undo restored geometry and associated state for {result.sample_id}"
        )
        if self._auto_enabled and self._pending(result) > 0:
            self._schedule_auto(AUTO_RECALC_DELAY_MS)
        self.field_edited.emit()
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
            "review_state": copy.deepcopy(result.review_state),
            "applied_config": copy.deepcopy(result.applied_config),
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
        result.review_state = snapshot["review_state"]
        result.applied_config = snapshot["applied_config"]
        self._nucleus_review.pop(self.current_index, None)

    def _result_differs(
        self,
        snapshot: dict[str, Any],
        result: ImageAnalysisResult,
    ) -> bool:
        if result.nuclei_labels is not snapshot["nuclei_labels"]:
            return True
        return any(
            (
                result.nuclei != snapshot["nuclei"],
                result.border_nuclei != snapshot["border_nuclei"],
                result.parasites != snapshot["parasites"],
                result.stats != snapshot["stats"],
                float(result.r_mem_px) != snapshot["r_mem_px"],
                result.reference_info != snapshot["reference_info"],
                str(result.border_eval_state) != snapshot["border_eval_state"],
                bool(result.membrane_unknown) != snapshot["membrane_unknown"],
                result.border_warning != snapshot["border_warning"],
                int(result.image_width) != snapshot["image_width"],
                int(result.image_height) != snapshot["image_height"],
                result.applied_config != snapshot["applied_config"],
            )
        )

    def _snapshot_differs(
        self,
        snapshot: dict[str, Any],
        result: ImageAnalysisResult,
        state: Optional[ReviewState],
    ) -> bool:
        previous_state = snapshot["review_state"]
        if previous_state is None:
            if state is not None:
                return True
        elif state != previous_state:
            return True
        return self._result_differs(snapshot, result)

    # ------------------------------------------------------------ inspector

    def _update_inspector(self) -> None:
        result = self.current_result()
        if result is None:
            self.lbl_field.setText("Field: none loaded")
            self.lbl_stats.setText("Last calculated statistics: no field loaded")
            self.lbl_pending.setText("Pending: —")
            self.lbl_pending.setStyleSheet(
                "padding: 4px; border-radius: 3px; background-color: #30363d; "
                "color: #c9d1d9;"
            )
            self._last_selection_key = ("", ())
            self._sync_selection_label(force=True)
            return

        self.lbl_field.setText(
            f"Field: {result.sample_id}\n"
            f"Condition: {result.condition} · {result.field_label} · {result.timepoint}"
        )
        pending = self._pending(result)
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
        lasso = tuple(self.canvas.lasso_selection or ())
        count = len(lasso)
        lasso_count = f"{count} mark{'s' if count != 1 else ''}" if lasso else ""
        self.lbl_lasso_count.setText(lasso_count)
        self.lbl_lasso_count.setVisible(bool(lasso))
        group_summary = ""
        group_hint = ""
        if lasso:
            group_summary = f"group: {lasso_count}"
            group_hint = "Right-click group actions · Esc clears"
            text = f"{lasso_count}\n{group_hint}"
        elif result is not None and selection is not None:
            kind, target = selection
            state = result.review_state
            flags = (
                ["locked"]
                if state is not None and state.is_locked(selection, result)
                else []
            )
            # A full lock already protects the contour as well as membership.
            if (
                state is not None
                and not flags
                and kind == "nucleus"
                and target in state.geometry_locked_nuclei
            ):
                flags.append("contour locked")
            if kind == "nucleus":
                nucleus = next(
                    (
                        n
                        for n in (*result.nuclei, *result.border_nuclei)
                        if n.id == target
                    ),
                    None,
                )
                if nucleus is not None:
                    if state is not None:
                        flags += (
                            ["discarded"] if target in state.discarded_nuclei else []
                        )
                        flags += (
                            ["manually excluded"]
                            if target in state.excluded_nuclei
                            else []
                        )
                        flags += (
                            ["estimated territory"]
                            if target in state.territories
                            else []
                        )
                    flags += ["outside border"] if nucleus.border_state == "out" else []
                    origin = (
                        "manual contour"
                        if nucleus.contour_xy is not None
                        else "CH1 detection"
                    )
                    text = f"Nucleus #{target} · {origin} · {nucleus.area} px²"
                    if not nucleus.manual:
                        reason = self._nucleus_review.get(self.current_index, {}).get(
                            target
                        )
                        if reason:
                            flags.append(f"Review CH1: {reason}")
            else:
                parasite = next(
                    (p for p in result.parasites if p.id == target), None
                )
                if parasite is not None:
                    if state is not None:
                        flags += (
                            ["discarded"]
                            if target in state.discarded_parasites
                            else []
                        )
                    flags += (
                        ["excluded from count"] if parasite.count_state else []
                    )
                    owner = (
                        f"nucleus #{parasite.assigned_cell_id}"
                        if parasite.assigned_cell_id is not None
                        else "unowned"
                    )
                    text = f"Parasite #{target} · {parasite.kind} · {owner}"
            if flags:
                text += "\n" + " · ".join(flags)
        key = (text, lasso)
        if force or key != self._last_selection_key:
            self._last_selection_key = key
            self.lbl_selection.setText(text)
            armed = self.canvas.armed_command
            if armed is not None:
                tool, hint = ARMED_LABELS.get(armed, (armed, ""))
            else:
                tool, hint = TOOLS.get(self._tool, (self._tool, ""))
            if group_hint:
                hint = group_hint
            target_text = (
                group_summary if lasso else text.replace("\n", " · ")
            )
            tool_target = (
                f"{CHANNEL_LABELS.get(self._scope, self._scope)} · {tool} · {target_text}"
                + (f"  |  {hint}" if hint else "")
            )
            self.lbl_tool_target.setText(tool_target)
            self.lbl_tool_target.setToolTip(f"{tool_target}\n\n{HINT_DETAILS}")

    # ---------------------------------------------------------------- close

    def stop(self) -> None:
        """Stop timers, cancel any gesture and detach event filters safely."""
        if self._stopped:
            return
        self._stopped = True
        self._switching_field = True
        self._auto_timer.stop()
        try:
            self.canvas.cancel_gesture()
        except Exception:
            pass
        finally:
            self._switching_field = False
        # Detach event filters before Qt tears down scene items/children.
        try:
            self.removeEventFilter(self.canvas)
            self.canvas.viewport().removeEventFilter(self.canvas)
            self.canvas.viewport().removeEventFilter(self)
            self.hint_label.removeEventFilter(self)
            self.hint_label.removeEventFilter(self.hint_label)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
