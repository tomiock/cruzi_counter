"""Phase 3: Interactive PySide6 desktop GUI for batch auto-counting & human verification."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

import numpy as np
from PySide6.QtCore import (
    QPointF,
    QSettings,
    QStandardPaths,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import (
    QAction,
    QBrush,
    QColor,
    QFont,
    QImage,
    QKeySequence,
    QPainter,
    QPen,
    QPixmap,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGraphicsItem,
    QGraphicsPixmapItem,
    QGraphicsScene,
    QGraphicsView,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from . import palette
from .associate import distance_to_nucleus_border
from .config import DetectionConfig
from .export_excel import export_to_excel
from .io_utils import ImageSet, load_rgb_image, make_merged_rgb
from .nuclei import NucleusDetection
from .parasites import ParasiteDetection
from .pipeline import ImageAnalysisResult, SessionData, analyze_image_set, run_batch


class BatchWorker(QThread):
    """Runs CPU traditional-CV detection over a folder in a background thread."""

    progress = Signal(int, int, str)
    finished_session = Signal(object)
    failed = Signal(str)

    def __init__(self, root_dir: Path, config: DetectionConfig):
        super().__init__()
        self.root_dir = root_dir
        self.config = copy.deepcopy(config)
        self._cancelled = False

    def cancel(self) -> None:
        self._cancelled = True

    def run(self) -> None:
        try:
            def _progress(i: int, n: int, sid: str) -> None:
                self.progress.emit(i, n, sid)

            session = run_batch(
                self.root_dir,
                self.config,
                progress_cb=_progress,
                cancel_check=lambda: self._cancelled,
            )
            if not session.results and not session.errors and not session.cancelled:
                self.failed.emit(
                    f"No matched CH1/CH2 TIFF pairs found under:\n{self.root_dir}"
                )
                return
            self.finished_session.emit(session)
        except Exception as exc:
            self.failed.emit(str(exc))


class ExcelExportWorker(QThread):
    """Exports Excel workbook (including optional overlay images) without blocking UI."""

    finished_export = Signal(str)
    failed = Signal(str)

    def __init__(self, results: list[ImageAnalysisResult], output_path: Path, embed_images: bool):
        super().__init__()
        self.results = results
        self.output_path = output_path
        self.embed_images = embed_images

    def run(self) -> None:
        try:
            out = export_to_excel(self.results, self.output_path, embed_images=self.embed_images)
            self.finished_export.emit(str(out))
        except Exception as exc:
            self.failed.emit(str(exc))


class ImageCanvasView(QGraphicsView):
    """Zoomable, pannable microscopy canvas that emits image-coordinate interactions."""

    left_clicked = Signal(float, float)
    left_pressed = Signal(float, float)
    left_dragged = Signal(float, float)
    left_released = Signal(float, float)
    right_clicked = Signal(float, float)
    cursor_moved = Signal(float, float)
    ctrl_wheel = Signal(float, float, int)

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setTransformationAnchor(QGraphicsView.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.AnchorUnderMouse)
        self.setBackgroundBrush(QBrush(QColor(18, 20, 24)))
        self.setMouseTracking(True)

        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._overlay_items: list[QGraphicsItem] = []
        self._preview_items: list[QGraphicsItem] = []
        self._panning = False
        self._left_down = False
        self._pan_start = QPointF()
        self._img_w = 0
        self._img_h = 0

    def set_base_image(self, rgb: np.ndarray, fit: bool = False) -> None:
        h, w, _ = rgb.shape
        self._img_w, self._img_h = w, h
        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        if self._pixmap_item is None:
            self._pixmap_item = self.scene().addPixmap(pix)
            self._pixmap_item.setZValue(0)
            self.setSceneRect(0, 0, w, h)
        else:
            self._pixmap_item.setPixmap(pix)
            self.setSceneRect(0, 0, w, h)
        if fit:
            self.fit_to_window()

    def fit_to_window(self) -> None:
        if self._pixmap_item is not None:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    def clear_image(self) -> None:
        self.clear_overlays()
        self.clear_preview()
        if self._pixmap_item is not None:
            self.scene().removeItem(self._pixmap_item)
            self._pixmap_item = None
        self._img_w = 0
        self._img_h = 0

    def clear_overlays(self) -> None:
        for item in self._overlay_items:
            self.scene().removeItem(item)
        self._overlay_items.clear()

    def clear_preview(self) -> None:
        for item in self._preview_items:
            self.scene().removeItem(item)
        self._preview_items.clear()

    def set_preview_circle(self, cx: float, cy: float, radius: float) -> None:
        self.clear_preview()
        pen = QPen(QColor(80, 230, 255, 230), 2.0, Qt.DashLine)
        ell = self.scene().addEllipse(cx - radius, cy - radius, 2 * radius, 2 * radius, pen)
        ell.setZValue(30)
        self._preview_items.append(ell)

    def set_preview_line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.clear_preview()
        pen = QPen(QColor(80, 240, 255, 235), 2.2, Qt.DashLine)
        line = self.scene().addLine(x1, y1, x2, y2, pen)
        line.setZValue(30)
        self._preview_items.append(line)

    def draw_detections(
        self,
        result: ImageAnalysisResult,
        show_overlays: bool = True,
        show_links: bool = True,
        show_numbers: bool = True,
        selected_parasite_id: Optional[int] = None,
    ) -> None:
        self.clear_overlays()
        if not show_overlays:
            return

        scene = self.scene()
        nuc_map = {n.id: n for n in result.nuclei}

        # 1. Links from amastigotes to host nuclei
        if show_links:
            pen_link = QPen(
                QColor(*palette.LINK_COLOR, palette.LINK_ALPHA), palette.LINK_WIDTH
            )
            for p in result.parasites:
                if p.kind == "amastigote" and p.assigned_cell_id in nuc_map:
                    n = nuc_map[p.assigned_cell_id]
                    line = scene.addLine(p.x, p.y, n.x, n.y, pen_link)
                    line.setZValue(5)
                    self._overlay_items.append(line)

        # 2. Nuclei circles & labels
        font_num = QFont("Sans", 9, QFont.Bold)
        for n in result.nuclei:
            ama_cnt = result.stats.per_cell_ama_counts.get(n.id, 0)
            r = max(palette.NUCLEUS_MIN_RADIUS, n.equiv_radius)
            if ama_cnt == 0:
                pen = QPen(
                    QColor(*palette.NUCLEUS_UNINFECTED_COLOR, palette.NUCLEUS_UNINFECTED_ALPHA),
                    palette.NUCLEUS_UNINFECTED_WIDTH,
                )
            elif ama_cnt == 1:
                pen = QPen(
                    QColor(*palette.NUCLEUS_INFECTED_1_COLOR, palette.NUCLEUS_INFECTED_1_ALPHA),
                    palette.NUCLEUS_INFECTED_1_WIDTH,
                )
                r += palette.NUCLEUS_RING_GAP
            else:
                pen = QPen(
                    QColor(*palette.NUCLEUS_INFECTED_2PLUS_COLOR, palette.NUCLEUS_INFECTED_2PLUS_ALPHA),
                    palette.NUCLEUS_INFECTED_2PLUS_WIDTH,
                )
                r += palette.NUCLEUS_RING_GAP

            ell = scene.addEllipse(n.x - r, n.y - r, 2 * r, 2 * r, pen)
            ell.setZValue(10)
            self._overlay_items.append(ell)

            if show_numbers:
                label = palette.format_nucleus_label(n.id, ama_cnt)
                txt = scene.addSimpleText(label, font_num)
                label_color = (
                    palette.LABEL_INFECTED_COLOR
                    if ama_cnt > 0
                    else palette.LABEL_UNINFECTED_COLOR
                )
                txt.setBrush(QBrush(QColor(*label_color)))
                br = txt.boundingRect()
                txt.setPos(n.x - br.width() / 2.0, n.y - br.height() / 2.0)
                txt.setZValue(15)
                self._overlay_items.append(txt)

        # 3. Parasites
        tripo_idx = 0
        for p in result.parasites:
            if p.kind == "amastigote":
                pen = QPen(
                    QColor(*palette.AMASTIGOTE_COLOR), palette.AMASTIGOTE_WIDTH
                )
                rad = palette.AMASTIGOTE_RADIUS
                dot = scene.addEllipse(p.x - rad, p.y - rad, 2 * rad, 2 * rad, pen)
                dot.setZValue(20)
                self._overlay_items.append(dot)
                cr = palette.AMASTIGOTE_CENTER_RADIUS
                center = scene.addEllipse(
                    p.x - cr,
                    p.y - cr,
                    2 * cr,
                    2 * cr,
                    QPen(Qt.NoPen),
                    QBrush(QColor(*palette.AMASTIGOTE_CENTER_COLOR)),
                )
                center.setZValue(21)
                self._overlay_items.append(center)
            elif p.kind == "trypomastigote":
                tripo_idx += 1
                pen = QPen(
                    QColor(*palette.TRYPOMASTIGOTE_COLOR),
                    palette.TRYPOMASTIGOTE_WIDTH,
                )
                s = palette.TRYPOMASTIGOTE_ARM
                l1 = scene.addLine(p.x - s, p.y - s, p.x + s, p.y + s, pen)
                l2 = scene.addLine(p.x - s, p.y + s, p.x + s, p.y - s, pen)
                l1.setZValue(20)
                l2.setZValue(20)
                self._overlay_items.extend([l1, l2])
                if show_numbers:
                    t = scene.addSimpleText(f"T{tripo_idx}", font_num)
                    t.setBrush(QBrush(QColor(*palette.TRYPOMASTIGOTE_COLOR)))
                    off_x, off_y = palette.TRYPOMASTIGOTE_LABEL_OFFSET
                    t.setPos(p.x + off_x, p.y + off_y)
                    t.setZValue(22)
                    self._overlay_items.append(t)
            else:  # extracellular
                pen = QPen(
                    QColor(*palette.EXTRACELLULAR_COLOR),
                    palette.EXTRACELLULAR_WIDTH,
                )
                rad = palette.EXTRACELLULAR_RADIUS
                dot = scene.addEllipse(p.x - rad, p.y - rad, 2 * rad, 2 * rad, pen)
                dot.setZValue(20)
                self._overlay_items.append(dot)

            if palette.should_show_uncertain_ring(p):
                pen_u = QPen(
                    QColor(*palette.UNCERTAIN_RING_COLOR, palette.UNCERTAIN_RING_ALPHA),
                    palette.UNCERTAIN_RING_WIDTH,
                    Qt.DashLine,
                )
                ur = palette.UNCERTAIN_RING_RADIUS
                ring = scene.addEllipse(p.x - ur, p.y - ur, 2 * ur, 2 * ur, pen_u)
                ring.setZValue(19)
                self._overlay_items.append(ring)

            if selected_parasite_id is not None and p.id == selected_parasite_id:
                pen_sel = QPen(QColor(80, 240, 255, 255), 2.5)
                sel_ring = scene.addEllipse(p.x - 13, p.y - 13, 26, 26, pen_sel)
                sel_ring.setZValue(25)
                self._overlay_items.append(sel_ring)

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.modifiers() & Qt.ControlModifier:
            pt = self.mapToScene(event.position().toPoint())
            if 0 <= pt.x() < self._img_w and 0 <= pt.y() < self._img_h:
                steps = 1 if event.angleDelta().y() > 0 else -1
                self.ctrl_wheel.emit(pt.x(), pt.y(), steps)
                event.accept()
                return
        factor = 1.18 if event.angleDelta().y() > 0 else 1.0 / 1.18
        self.scale(factor, factor)

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.MiddleButton or (
            event.button() == Qt.LeftButton and event.modifiers() & Qt.ShiftModifier
        ):
            self._panning = True
            self._pan_start = event.position()
            self.setCursor(Qt.ClosedHandCursor)
            event.accept()
            return

        pt = self.mapToScene(event.position().toPoint())
        if 0 <= pt.x() < self._img_w and 0 <= pt.y() < self._img_h:
            if event.button() == Qt.LeftButton:
                self._left_down = True
                self.left_pressed.emit(pt.x(), pt.y())
                self.left_clicked.emit(pt.x(), pt.y())
                event.accept()
                return
            if event.button() == Qt.RightButton:
                self.right_clicked.emit(pt.x(), pt.y())
                event.accept()
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if self._panning:
            delta = event.position() - self._pan_start
            self._pan_start = event.position()
            self.horizontalScrollBar().setValue(self.horizontalScrollBar().value() - int(delta.x()))
            self.verticalScrollBar().setValue(self.verticalScrollBar().value() - int(delta.y()))
            event.accept()
            return
        pt = self.mapToScene(event.position().toPoint())
        if 0 <= pt.x() < self._img_w and 0 <= pt.y() < self._img_h:
            if self._left_down:
                self.left_dragged.emit(pt.x(), pt.y())
            self.cursor_moved.emit(pt.x(), pt.y())
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        if self._panning:
            self._panning = False
            self.setCursor(Qt.ArrowCursor)
            event.accept()
            return
        if event.button() == Qt.LeftButton and self._left_down:
            self._left_down = False
            pt = self.mapToScene(event.position().toPoint())
            cx = float(np.clip(pt.x(), 0, max(0, self._img_w - 1)))
            cy = float(np.clip(pt.y(), 0, max(0, self._img_h - 1)))
            self.left_released.emit(cx, cy)
            event.accept()
            return
        super().mouseReleaseEvent(event)


class CruziMainWindow(QMainWindow):
    """Main desktop window for batch auto-counting & fast human infection verification."""

    def __init__(
        self,
        initial_dir: Optional[Path] = None,
        settings: Optional[QSettings] = None,
        autosave_dir: Optional[Path] = None,
    ):
        super().__init__()
        self.setWindowTitle("Cruzi Counter — T. cruzi Infection Analyzer")
        self.resize(1460, 900)

        self.config = DetectionConfig()
        self.session: Optional[SessionData] = None
        self.current_index: int = -1
        self._ch1_cache: Optional[np.ndarray] = None
        self._ch2_cache: Optional[np.ndarray] = None
        self._ch4_cache: Optional[np.ndarray] = None
        self._undo_stack: list[tuple[list[NucleusDetection], list[ParasiteDetection], list[NucleusDetection], bool]] = []
        self._worker: Optional[QThread] = None
        self._progress_dialog: Optional[QProgressDialog] = None
        self._relink_parasite_id: Optional[int] = None
        self._relink_drag_active: bool = False
        self._add_nuc_origin: Optional[tuple[float, float]] = None
        self._move_target: Optional[tuple[str, int, float, float]] = None  # (kind: "parasite"|"nucleus", id, orig_x, orig_y)
        self._move_dragged: bool = False
        self._last_cursor: Optional[tuple[float, float]] = None
        self._session_path: Optional[Path] = None
        self._dirty: bool = False
        self._autosave_dir: Optional[Path] = Path(autosave_dir) if autosave_dir else None
        self._last_undo_tag: Optional[tuple] = None
        self._settings = settings if settings is not None else QSettings("CruziCounter", "CruziCounter")
        self._theme: str = str(self._settings.value("theme", "dark"))
        if self._theme not in ("dark", "light"):
            self._theme = "dark"

        # Auto-save session every 10 minutes (600,000 ms) so manual verification is never lost
        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(10 * 60 * 1000)
        self._autosave_timer.timeout.connect(self._on_autosave)
        self._autosave_timer.start()

        self._build_ui()
        self._sync_config_to_widgets()
        self._apply_theme(self._theme)

        if initial_dir and initial_dir.exists():
            self._start_batch_folder(initial_dir)

    def _apply_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        self._settings.setValue("theme", self._theme)

        if self._theme == "dark":
            self.setStyleSheet(
                """
                QMainWindow, QWidget { background-color: #1b1e24; color: #e4e8ef; font-size: 12px; }
                QToolBar { background-color: #232830; border-bottom: 1px solid #323946; spacing: 6px; padding: 4px; }
                QToolButton { background-color: transparent; color: #e4e8ef; padding: 4px 8px; border-radius: 4px; }
                QToolButton:hover { background-color: #323946; }
                QPushButton { background-color: #2c3442; color: #e4e8ef; border: 1px solid #3f4b5e; border-radius: 4px; padding: 5px 10px; }
                QPushButton:hover { background-color: #394456; }
                QPushButton:checked { background-color: #1f6feb; color: #ffffff; border-color: #58a6ff; font-weight: bold; }
                QGroupBox { border: 1px solid #323946; border-radius: 5px; margin-top: 8px; padding-top: 10px; font-weight: bold; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9db4d0; }
                QListWidget { background-color: #14171c; color: #e4e8ef; border: 1px solid #323946; }
                QListWidget::item:selected { background-color: #1f6feb; color: #ffffff; }
                QSpinBox, QDoubleSpinBox, QComboBox { background-color: #14171c; color: #e4e8ef; border: 1px solid #3f4b5e; padding: 3px; border-radius: 3px; }
                QTabWidget::pane { border: 1px solid #323946; }
                QTabBar::tab { background-color: #232830; color: #c9d1d9; padding: 6px 12px; border: 1px solid #323946; }
                QTabBar::tab:selected { background-color: #1b1e24; color: #ffffff; font-weight: bold; }
                QStatusBar { background-color: #232830; color: #e4e8ef; border-top: 1px solid #323946; }
                """
            )
            self.canvas.setBackgroundBrush(QBrush(QColor(18, 20, 24)))
            self.lbl_queue.setStyleSheet("font-weight: bold; color: #9db4d0;")
            self.lbl_hint.setStyleSheet("color: #8b949e; font-size: 11px;")
            self.lbl_legend.setStyleSheet("color: #9da7b3; font-size: 11px; padding: 6px;")
            self.lbl_pct.setStyleSheet("font-size: 15px; font-weight: bold; color: #ff7b72;")
            self.act_theme.setText("Light Mode")
        else:
            self.setStyleSheet(
                """
                QMainWindow, QWidget { background-color: #f4f6f9; color: #1f2328; font-size: 12px; }
                QToolBar { background-color: #ffffff; border-bottom: 1px solid #d0d7de; spacing: 6px; padding: 4px; }
                QToolButton { background-color: transparent; color: #1f2328; padding: 4px 8px; border-radius: 4px; }
                QToolButton:hover { background-color: #eaeef2; }
                QPushButton { background-color: #ffffff; color: #1f2328; border: 1px solid #c5cdd6; border-radius: 4px; padding: 5px 10px; }
                QPushButton:hover { background-color: #eaeef2; }
                QPushButton:checked { background-color: #0969da; color: #ffffff; border-color: #0550ae; font-weight: bold; }
                QGroupBox { border: 1px solid #d0d7de; border-radius: 5px; margin-top: 8px; padding-top: 10px; font-weight: bold; background-color: #ffffff; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #0969da; }
                QListWidget { background-color: #ffffff; color: #1f2328; border: 1px solid #d0d7de; }
                QListWidget::item:selected { background-color: #0969da; color: #ffffff; }
                QSpinBox, QDoubleSpinBox, QComboBox { background-color: #ffffff; color: #1f2328; border: 1px solid #c5cdd6; padding: 3px; border-radius: 3px; }
                QTabWidget::pane { border: 1px solid #d0d7de; background-color: #f4f6f9; }
                QTabBar::tab { background-color: #eaeef2; color: #57606a; padding: 6px 12px; border: 1px solid #d0d7de; }
                QTabBar::tab:selected { background-color: #ffffff; color: #1f2328; font-weight: bold; }
                QStatusBar { background-color: #ffffff; color: #1f2328; border-top: 1px solid #d0d7de; }
                """
            )
            self.canvas.setBackgroundBrush(QBrush(QColor(36, 40, 48)))
            self.lbl_queue.setStyleSheet("font-weight: bold; color: #0969da;")
            self.lbl_hint.setStyleSheet("color: #57606a; font-size: 11px;")
            self.lbl_legend.setStyleSheet("color: #424a53; font-size: 11px; padding: 6px;")
            self.lbl_pct.setStyleSheet("font-size: 15px; font-weight: bold; color: #cf222e;")
            self.act_theme.setText("Dark Mode")

    def _on_toggle_theme(self) -> None:
        self._apply_theme("light" if self._theme == "dark" else "dark")

    def _build_ui(self) -> None:
        # --- Top Toolbar ---
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        act_open = QAction("Open Folder & Auto-Count", self)
        act_open.triggered.connect(self._on_open_folder)
        tb.addAction(act_open)

        act_load_sess = QAction("Load Session", self)
        act_load_sess.triggered.connect(self._on_load_session)
        tb.addAction(act_load_sess)

        act_save_sess = QAction("Save Session", self)
        act_save_sess.setShortcut(QKeySequence("Ctrl+S"))
        act_save_sess.triggered.connect(self._on_save_session)
        tb.addAction(act_save_sess)

        tb.addSeparator()

        act_export = QAction("Export Excel (.xlsx)", self)
        act_export.setShortcut(QKeySequence("Ctrl+E"))
        act_export.triggered.connect(self._on_export_excel)
        tb.addAction(act_export)

        tb.addSeparator()

        act_undo = QAction("Undo", self)
        act_undo.setShortcut(QKeySequence("Ctrl+Z"))
        act_undo.triggered.connect(self._on_undo)
        tb.addAction(act_undo)

        act_fit = QAction("Fit View (F)", self)
        act_fit.setShortcut(QKeySequence("F"))
        act_fit.triggered.connect(lambda: self.canvas.fit_to_window())
        tb.addAction(act_fit)

        act_prev = QAction("← Prev", self)
        act_prev.setShortcut(QKeySequence("Left"))
        act_prev.triggered.connect(lambda: self._step_image(-1))
        tb.addAction(act_prev)

        act_next = QAction("Next →", self)
        act_next.setShortcut(QKeySequence("Right"))
        act_next.triggered.connect(lambda: self._step_image(1))
        tb.addAction(act_next)

        act_mark = QAction("Mark Reviewed & Next (Space)", self)
        act_mark.setShortcut(QKeySequence("Space"))
        act_mark.triggered.connect(self._on_mark_reviewed_and_next)
        tb.addAction(act_mark)

        tb.addSeparator()
        self.act_theme = QAction("Light Mode", self)
        self.act_theme.triggered.connect(self._on_toggle_theme)
        tb.addAction(self.act_theme)

        # Keyboard shortcuts for canceling selection and trackpad-friendly nucleus resizing
        act_cancel = QAction("Cancel Selection", self)
        act_cancel.setShortcut(QKeySequence("Escape"))
        act_cancel.triggered.connect(self._cancel_interactive_state)
        self.addAction(act_cancel)

        act_shrink = QAction("Shrink Nucleus Radius", self)
        act_shrink.setShortcut(QKeySequence("["))
        act_shrink.triggered.connect(lambda: self._on_resize_hovered_nucleus(-3.0))
        self.addAction(act_shrink)

        act_grow = QAction("Grow Nucleus Radius", self)
        act_grow.setShortcut(QKeySequence("]"))
        act_grow.triggered.connect(lambda: self._on_resize_hovered_nucleus(3.0))
        self.addAction(act_grow)

        # --- Main Splitter (Left queue | Center canvas | Right stats & config) ---
        splitter = QSplitter(Qt.Horizontal, self)
        self.setCentralWidget(splitter)

        # Left Panel: Image Queue
        left_w = QWidget()
        left_lay = QVBoxLayout(left_w)
        left_lay.setContentsMargins(6, 6, 6, 6)
        self.lbl_queue = QLabel("Images (0 / 0 reviewed)")
        self.lbl_queue.setStyleSheet("font-weight: bold; color: #9db4d0;")
        left_lay.addWidget(self.lbl_queue)

        self.list_images = QListWidget()
        self.list_images.currentRowChanged.connect(self._on_select_image)
        left_lay.addWidget(self.list_images)
        splitter.addWidget(left_w)

        # Center Panel: Tools bar + Canvas + Channel Controls
        center_w = QWidget()
        center_lay = QVBoxLayout(center_w)
        center_lay.setContentsMargins(4, 4, 4, 4)

        # Interactive tool mode bar
        tool_bar = QHBoxLayout()
        self.tool_group = QButtonGroup(self)
        self.tool_group.setExclusive(True)
        tools = [
            ("verify", "Verify / Move (V)", "V"),
            ("relink", "Re-link (L)", "L"),
            ("add_ama", "+ Ama (A)", "A"),
            ("add_tripo", "+ Tripo (T)", "T"),
            ("add_nuc", "+ Nucleus (N)", "N"),
            ("delete", "Delete (X)", "X"),
        ]
        self.tool_buttons: dict[str, QPushButton] = {}
        for mode_id, label, shortcut in tools:
            btn = QPushButton(label)
            btn.setCheckable(True)
            btn.setShortcut(QKeySequence(shortcut))
            btn.clicked.connect(self._cancel_interactive_state)
            self.tool_group.addButton(btn)
            self.tool_buttons[mode_id] = btn
            tool_bar.addWidget(btn)
        self.tool_buttons["verify"].setChecked(True)
        tool_bar.addStretch()

        self.lbl_hint = QLabel("Ctrl+Scroll or [/]: Resize Nucleus | Shift+Drag: Pan | Scroll: Zoom | Right-Click: Delete")
        self.lbl_hint.setStyleSheet("color: #8b949e; font-size: 11px;")
        tool_bar.addWidget(self.lbl_hint)
        center_lay.addLayout(tool_bar)

        self.canvas = ImageCanvasView(self)
        self.canvas.left_clicked.connect(self._on_canvas_left_click)
        self.canvas.left_pressed.connect(self._on_canvas_left_press)
        self.canvas.left_dragged.connect(self._on_canvas_left_drag)
        self.canvas.left_released.connect(self._on_canvas_left_release)
        self.canvas.right_clicked.connect(self._on_canvas_right_click)
        self.canvas.cursor_moved.connect(self._on_cursor_moved)
        self.canvas.ctrl_wheel.connect(self._on_ctrl_wheel)
        center_lay.addWidget(self.canvas, stretch=1)

        # Bottom channel & display controls
        disp_bar = QHBoxLayout()
        self.cmb_channel = QComboBox()
        self.cmb_channel.addItems(["Merged (CH4)", "Nuclei (CH1)", "Parasites (CH2)"])
        self.cmb_channel.currentIndexChanged.connect(self._refresh_display_image)
        disp_bar.addWidget(QLabel("View:"))
        disp_bar.addWidget(self.cmb_channel)

        disp_bar.addWidget(QLabel("CH1 Gain:"))
        self.sld_ch1 = QSlider(Qt.Horizontal)
        self.sld_ch1.setRange(50, 350)
        self.sld_ch1.setValue(100)
        self.sld_ch1.setFixedWidth(100)
        self.sld_ch1.valueChanged.connect(self._refresh_display_image)
        disp_bar.addWidget(self.sld_ch1)

        disp_bar.addWidget(QLabel("CH2 Gain:"))
        self.sld_ch2 = QSlider(Qt.Horizontal)
        self.sld_ch2.setRange(50, 350)
        self.sld_ch2.setValue(100)
        self.sld_ch2.setFixedWidth(100)
        self.sld_ch2.valueChanged.connect(self._refresh_display_image)
        disp_bar.addWidget(self.sld_ch2)

        self.chk_overlay = QCheckBox("Overlays")
        self.chk_overlay.setChecked(True)
        self.chk_overlay.stateChanged.connect(self._refresh_overlays)
        disp_bar.addWidget(self.chk_overlay)

        self.chk_links = QCheckBox("Links")
        self.chk_links.setChecked(True)
        self.chk_links.stateChanged.connect(self._refresh_overlays)
        disp_bar.addWidget(self.chk_links)

        self.chk_numbers = QCheckBox("IDs")
        self.chk_numbers.setChecked(True)
        self.chk_numbers.stateChanged.connect(self._refresh_overlays)
        disp_bar.addWidget(self.chk_numbers)

        disp_bar.addStretch()
        center_lay.addLayout(disp_bar)
        splitter.addWidget(center_w)

        # Right Panel: Tabs (Stats + Parameters)
        right_tabs = QTabWidget()

        # Tab 1: Live Counts & Legend
        stats_tab = QWidget()
        stats_lay = QVBoxLayout(stats_tab)

        grp_par = QGroupBox("Parasites (Ana Template)")
        f_par = QFormLayout(grp_par)
        self.lbl_amas = QLabel("0")
        self.lbl_tripos = QLabel("0")
        self.lbl_extra = QLabel("0")
        self.lbl_par_tot = QLabel("0")
        self.lbl_uncertain = QLabel("0")
        f_par.addRow("Nº amas (red):", self.lbl_amas)
        f_par.addRow("Nº tripos (yellow X):", self.lbl_tripos)
        f_par.addRow("Extracellular (orange):", self.lbl_extra)
        f_par.addRow("Total (amas+tripos):", self.lbl_par_tot)
        f_par.addRow("Uncertain (dashed white):", self.lbl_uncertain)
        stats_lay.addWidget(grp_par)

        grp_cel = QGroupBox("Cells (Ana Template)")
        f_cel = QFormLayout(grp_cel)
        self.lbl_uninf = QLabel("0")
        self.lbl_1ama = QLabel("0")
        self.lbl_2ama = QLabel("0")
        self.lbl_cel_tot = QLabel("0")
        self.lbl_pct = QLabel("0.0%")
        self.lbl_pct.setStyleSheet("font-size: 15px; font-weight: bold; color: #ff7b72;")
        self.lbl_load = QLabel("0.00")
        f_cel.addRow("Uninfected:", self.lbl_uninf)
        f_cel.addRow("With 1 ama:", self.lbl_1ama)
        f_cel.addRow("With 2 or more ama:", self.lbl_2ama)
        f_cel.addRow("Total Cells:", self.lbl_cel_tot)
        f_cel.addRow("% Infected:", self.lbl_pct)
        f_cel.addRow("Amas / Inf. Cell:", self.lbl_load)
        stats_lay.addWidget(grp_cel)

        self.chk_reviewed = QCheckBox("Image Verified / Reviewed")
        self.chk_reviewed.stateChanged.connect(self._on_toggle_reviewed)
        stats_lay.addWidget(self.chk_reviewed)

        btn_reassoc = QPushButton("Re-link Amastigotes to Nearest Cells")
        btn_reassoc.clicked.connect(self._on_relink_current)
        stats_lay.addWidget(btn_reassoc)

        btn_redetect = QPushButton("Re-run Auto-Detect on Current Image")
        btn_redetect.clicked.connect(self._on_redetect_current)
        stats_lay.addWidget(btn_redetect)

        self.lbl_legend = QLabel(
            "<b>Quick Verification Guide:</b><br>"
            "• <b>Red ring</b>: Cell with 1 amastigote<br>"
            "• <b>Magenta ring</b>: Cell with 2+ amastigotes<br>"
            "• <b>Blue ring</b>: Uninfected cell<br>"
            "• <b>Red dot</b>: Amastigote (infected)<br>"
            "• <b>Yellow X</b>: Trypomastigote (flagellated)<br>"
            "• <b>Orange dot</b>: Extracellular / border cell<br>"
            "• <b>Dashed white ring</b>: Borderline — check!<br><br>"
            "• <b>Verify / Move (V)</b>: Click parasite to cycle <i>Ama → Tripo → Extra</i>; <b>drag</b> any parasite or nucleus to move it.<br>"
            "• <b>Re-link (L)</b>: Click-drag (or click then click) parasite → target nucleus.<br>"
            "• <b>Resize Nucleus</b>: Hover + <i>Ctrl+Scroll</i> or <i>[</i> / <i>]</i>; or drag in <b>+ Nucleus (N)</b>."
        )
        self.lbl_legend.setWordWrap(True)
        self.lbl_legend.setStyleSheet("color: #9da7b3; font-size: 11px; padding: 6px;")
        stats_lay.addWidget(self.lbl_legend)
        stats_lay.addStretch()
        right_tabs.addTab(stats_tab, "Counts")

        # Tab 2: Tunable CV Parameters
        param_scroll = QScrollArea()
        param_scroll.setWidgetResizable(True)
        param_w = QWidget()
        param_lay = QVBoxLayout(param_w)

        grp_nuc_p = QGroupBox("Nuclei (CH1)")
        fn = QFormLayout(grp_nuc_p)
        self.sp_nuc_snr = QDoubleSpinBox()
        self.sp_nuc_snr.setRange(1.0, 15.0)
        self.sp_nuc_snr.setSingleStep(0.2)
        self.sp_nuc_min_area = QSpinBox()
        self.sp_nuc_min_area.setRange(50, 5000)
        self.sp_nuc_min_area.setSingleStep(50)
        self.sp_nuc_split_dist = QSpinBox()
        self.sp_nuc_split_dist.setRange(8, 60)
        self.chk_border = QCheckBox("Exclude border-touching nuclei")
        fn.addRow("SNR threshold:", self.sp_nuc_snr)
        fn.addRow("Min area (px):", self.sp_nuc_min_area)
        fn.addRow("Split min dist (px):", self.sp_nuc_split_dist)
        fn.addRow(self.chk_border)
        param_lay.addWidget(grp_nuc_p)

        grp_par_p = QGroupBox("Parasites & Flagella (CH2)")
        fp = QFormLayout(grp_par_p)
        self.sp_par_core = QDoubleSpinBox()
        self.sp_par_core.setRange(5.0, 120.0)
        self.sp_par_peak = QDoubleSpinBox()
        self.sp_par_peak.setRange(8.0, 180.0)
        self.sp_par_split = QSpinBox()
        self.sp_par_split.setRange(3, 25)
        self.sp_flag_tail = QDoubleSpinBox()
        self.sp_flag_tail.setRange(10.0, 60.0)
        self.sp_flag_aspect = QDoubleSpinBox()
        self.sp_flag_aspect.setRange(1.2, 6.0)
        self.sp_flag_aspect.setSingleStep(0.1)
        fp.addRow("Core min intensity:", self.sp_par_core)
        fp.addRow("Min peak intensity:", self.sp_par_peak)
        fp.addRow("Cluster split dist (px):", self.sp_par_split)
        fp.addRow("Flagellum tail len (px):", self.sp_flag_tail)
        fp.addRow("Flagellum aspect ratio:", self.sp_flag_aspect)
        param_lay.addWidget(grp_par_p)

        grp_assoc_p = QGroupBox("Cell-Parasite Association")
        fa = QFormLayout(grp_assoc_p)
        self.sp_cyto_dist = QDoubleSpinBox()
        self.sp_cyto_dist.setRange(10.0, 300.0)
        self.sp_cyto_dist.setSingleStep(5.0)
        self.chk_near_nuc = QCheckBox("Require near nucleus")
        fa.addRow("Max cytoplasm dist (px):", self.sp_cyto_dist)
        fa.addRow(self.chk_near_nuc)
        param_lay.addWidget(grp_assoc_p)

        btn_apply_cur = QPushButton("Apply Parameters to Current Image")
        btn_apply_cur.clicked.connect(self._on_redetect_current)
        param_lay.addWidget(btn_apply_cur)

        cfg_btns = QHBoxLayout()
        btn_save_cfg = QPushButton("Save Config")
        btn_save_cfg.clicked.connect(self._on_save_config)
        btn_load_cfg = QPushButton("Load Config")
        btn_load_cfg.clicked.connect(self._on_load_config)
        cfg_btns.addWidget(btn_save_cfg)
        cfg_btns.addWidget(btn_load_cfg)
        param_lay.addLayout(cfg_btns)

        param_lay.addStretch()
        param_scroll.setWidget(param_w)
        right_tabs.addTab(param_scroll, "Parameters")

        splitter.addWidget(right_tabs)
        splitter.setSizes([250, 900, 310])

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("Open a folder of CH1/CH2/CH4 TIFF images to begin.")

    def _active_tool(self) -> str:
        for mode_id, btn in self.tool_buttons.items():
            if btn.isChecked():
                return mode_id
        return "verify"

    def _sync_config_to_widgets(self) -> None:
        c = self.config
        self.sp_nuc_snr.setValue(c.nuclei_snr_threshold)
        self.sp_nuc_min_area.setValue(c.nuclei_min_area)
        self.sp_nuc_split_dist.setValue(c.nuclei_split_min_distance)
        self.chk_border.setChecked(c.exclude_border_nuclei)
        self.sp_par_core.setValue(c.parasite_core_min_intensity)
        self.sp_par_peak.setValue(c.parasite_min_peak_intensity)
        self.sp_par_split.setValue(c.parasite_split_min_distance)
        self.sp_flag_tail.setValue(c.flagellum_max_tail_length)
        self.sp_flag_aspect.setValue(c.flagellum_max_aspect_ratio)
        self.sp_cyto_dist.setValue(c.max_cytoplasm_distance_px)
        self.chk_near_nuc.setChecked(c.require_near_nucleus_for_infection)

    def _widgets_to_config(self) -> DetectionConfig:
        c = copy.deepcopy(self._active_config())
        c.nuclei_snr_threshold = float(self.sp_nuc_snr.value())
        c.nuclei_min_area = int(self.sp_nuc_min_area.value())
        c.nuclei_split_min_distance = int(self.sp_nuc_split_dist.value())
        c.exclude_border_nuclei = bool(self.chk_border.isChecked())
        c.parasite_core_min_intensity = float(self.sp_par_core.value())
        c.parasite_min_peak_intensity = float(self.sp_par_peak.value())
        c.parasite_split_min_distance = int(self.sp_par_split.value())
        c.flagellum_max_tail_length = float(self.sp_flag_tail.value())
        c.flagellum_max_aspect_ratio = float(self.sp_flag_aspect.value())
        c.max_cytoplasm_distance_px = float(self.sp_cyto_dist.value())
        c.require_near_nucleus_for_infection = bool(self.chk_near_nuc.isChecked())
        return c

    def _apply_widget_config(self) -> DetectionConfig:
        c = self._widgets_to_config()
        self.config = c
        if self.session:
            self.session.config = c
        return c

    def _current_result(self) -> Optional[ImageAnalysisResult]:
        if not self.session or not (0 <= self.current_index < len(self.session.results)):
            return None
        return self.session.results[self.current_index]

    def _on_open_folder(self) -> None:
        if not self._confirm_discard_or_save_dirty():
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Microscopy Data Folder")
        if folder:
            self._start_batch_folder(Path(folder))

    def _worker_is_active(self) -> bool:
        return self._worker is not None and not self._worker.isFinished()

    def _on_worker_finished(self) -> None:
        worker = self.sender()
        if worker is self._worker:
            self._worker = None
        if isinstance(worker, QThread):
            worker.deleteLater()

    def _close_progress_dialog(self) -> None:
        dlg = self._progress_dialog
        self._progress_dialog = None
        if dlg is not None:
            try:
                dlg.close()
            except RuntimeError:
                pass

    def _handle_batch_finished(self, session: SessionData, folder: Path) -> None:
        self._load_session_object(session)
        if session.cancelled:
            msg = (
                f"Batch cancelled — partial session: analyzed "
                f"{len(session.results)} images"
            )
            if session.errors:
                msg += f", {len(session.errors)} failed"
            msg += ". Results marked partial."
        elif session.errors:
            msg = (
                f"Batch finished with errors: analyzed {len(session.results)} images, "
                f"{len(session.errors)} failed. Results are partial."
            )
        else:
            msg = f"Auto-counted {len(session.results)} images from {folder}."
        self.status_bar.showMessage(msg)

    def _start_batch_folder(self, folder: Path) -> None:
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before starting another.",
            )
            self.status_bar.showMessage("A background task is already running.")
            return
        cfg = self._widgets_to_config()
        dlg = QProgressDialog("Discovering and auto-counting images...", "Cancel", 0, 100, self)
        dlg.setWindowTitle("Batch Auto-Count")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.show()
        self._progress_dialog = dlg

        worker = BatchWorker(folder, cfg)
        self._worker = worker

        def _on_prog(i: int, n: int, sid: str) -> None:
            if worker is not self._worker:
                return
            active_dlg = self._progress_dialog
            if active_dlg is None:
                return
            try:
                active_dlg.setMaximum(n)
                active_dlg.setValue(i)
                active_dlg.setLabelText(f"Analyzing [{i}/{n}]: {sid}")
            except RuntimeError:
                pass

        def _on_done(session: SessionData) -> None:
            if worker is not self._worker:
                return
            self._close_progress_dialog()
            self._handle_batch_finished(session, folder)

        def _on_fail(msg: str) -> None:
            if worker is not self._worker:
                return
            self._close_progress_dialog()
            QMessageBox.critical(self, "Batch Error", msg)

        dlg.canceled.connect(worker.cancel)
        worker.progress.connect(_on_prog)
        worker.finished_session.connect(_on_done)
        worker.failed.connect(_on_fail)
        worker.finished.connect(self._on_worker_finished)
        worker.start()

    def _load_session_object(
        self, session: SessionData, session_path: Optional[Path] = None, dirty: bool = True
    ) -> None:
        self.session = session
        self._session_path = session_path
        self._dirty = dirty
        self.config = session.config
        self.current_index = -1
        self._undo_stack.clear()
        self._last_undo_tag = None
        self._ch1_cache = None
        self._ch2_cache = None
        self._ch4_cache = None
        self._cancel_interactive_state()
        self.canvas.clear_image()
        self._sync_config_to_widgets()
        self._populate_image_list()
        self._refresh_stats_panel()
        if session.results:
            self.list_images.setCurrentRow(0)

    def _format_list_row(self, r: ImageAnalysisResult) -> str:
        mark = "✓" if r.reviewed else "○"
        return (
            f"{mark} {r.condition} / {r.field_label}  "
            f"[C:{r.stats.n_cells_total} A:{r.stats.n_amas} T:{r.stats.n_tripos} {r.stats.pct_infected:.0f}%]"
        )

    def _populate_image_list(self) -> None:
        self.list_images.blockSignals(True)
        self.list_images.clear()
        if self.session:
            for r in self.session.results:
                self.list_images.addItem(QListWidgetItem(self._format_list_row(r)))
        self.list_images.blockSignals(False)
        self._update_queue_header()

    def _update_queue_header(self) -> None:
        if not self.session:
            self.lbl_queue.setText("Images (0 / 0 reviewed)")
            return
        total = len(self.session.results)
        done = sum(1 for r in self.session.results if r.reviewed)
        self.lbl_queue.setText(f"Images ({done} / {total} reviewed)")

    def _update_current_list_item(self) -> None:
        res = self._current_result()
        if res is None:
            return
        item = self.list_images.item(self.current_index)
        if item is not None:
            item.setText(self._format_list_row(res))
        self._update_queue_header()

    def _restore_image_list_row(self, row: int) -> None:
        self.list_images.blockSignals(True)
        self.list_images.setCurrentRow(row if row >= 0 else -1)
        self.list_images.blockSignals(False)

    def _on_select_image(self, row: int) -> None:
        if not self.session or not (0 <= row < len(self.session.results)):
            return
        res = self.session.results[row]
        try:
            ch1 = load_rgb_image(res.ch1_path)
            ch2 = load_rgb_image(res.ch2_path)
            if res.ch4_path and res.ch4_path.exists():
                ch4 = load_rgb_image(res.ch4_path)
            else:
                ch4 = make_merged_rgb(ch1, ch2)
        except Exception as exc:
            self._restore_image_list_row(self.current_index)
            QMessageBox.warning(self, "Image Load Error", str(exc))
            return

        self.current_index = row
        self._undo_stack.clear()
        self._last_undo_tag = None
        self._cancel_interactive_state()
        self._ch1_cache = ch1
        self._ch2_cache = ch2
        self._ch4_cache = ch4
        self._refresh_display_image(fit=True)
        self._refresh_overlays()
        self._refresh_stats_panel()
        self.status_bar.showMessage(f"Viewing: {res.sample_id} ({res.condition} / {res.field_label})")

    def _refresh_display_image(self, fit: bool = False) -> None:
        if self._ch1_cache is None or self._ch2_cache is None:
            return
        g1 = self.sld_ch1.value() / 100.0
        g2 = self.sld_ch2.value() / 100.0
        mode = self.cmb_channel.currentIndex()

        if mode == 1:  # CH1
            img = np.clip(self._ch1_cache.astype(np.float32) * g1, 0, 255).astype(np.uint8)
        elif mode == 2:  # CH2
            img = np.clip(self._ch2_cache.astype(np.float32) * g2, 0, 255).astype(np.uint8)
        else:  # Merged
            if abs(g1 - 1.0) < 0.01 and abs(g2 - 1.0) < 0.01 and self._ch4_cache is not None:
                img = self._ch4_cache
            else:
                c1 = np.clip(self._ch1_cache.astype(np.float32) * g1, 0, 255)
                c2 = np.clip(self._ch2_cache.astype(np.float32) * g2, 0, 255)
                img = np.maximum(c1, c2).astype(np.uint8)

        self.canvas.set_base_image(img, fit=bool(fit))

    def _refresh_overlays(self) -> None:
        res = self._current_result()
        if res is None:
            self.canvas.clear_overlays()
            return
        res.ensure_nuclei_labels(self._active_config())
        self.canvas.draw_detections(
            res,
            show_overlays=self.chk_overlay.isChecked(),
            show_links=self.chk_links.isChecked(),
            show_numbers=self.chk_numbers.isChecked(),
            selected_parasite_id=self._relink_parasite_id,
        )

    def _refresh_stats_panel(self) -> None:
        res = self._current_result()
        if res is None:
            self.lbl_amas.setText("0")
            self.lbl_tripos.setText("0")
            self.lbl_extra.setText("0")
            self.lbl_par_tot.setText("0")
            self.lbl_uncertain.setText("0")
            self.lbl_uninf.setText("0")
            self.lbl_1ama.setText("0")
            self.lbl_2ama.setText("0")
            self.lbl_cel_tot.setText("0")
            self.lbl_pct.setText("0.0%")
            self.lbl_load.setText("0.00")
            self.chk_reviewed.blockSignals(True)
            self.chk_reviewed.setChecked(False)
            self.chk_reviewed.blockSignals(False)
            return
        s = res.stats
        self.lbl_amas.setText(str(s.n_amas))
        self.lbl_tripos.setText(str(s.n_tripos))
        self.lbl_extra.setText(str(s.n_extracellular))
        self.lbl_par_tot.setText(str(s.n_total_parasites))
        n_unc = sum(1 for p in res.parasites if p.uncertain and not p.manual)
        self.lbl_uncertain.setText(str(n_unc))

        self.lbl_uninf.setText(str(s.n_cells_uninfected))
        self.lbl_1ama.setText(str(s.n_cells_1_ama))
        self.lbl_2ama.setText(str(s.n_cells_2plus_ama))
        self.lbl_cel_tot.setText(str(s.n_cells_total))
        self.lbl_pct.setText(f"{s.pct_infected:.1f}%")
        self.lbl_load.setText(f"{s.amas_per_infected_cell:.2f}")

        self.chk_reviewed.blockSignals(True)
        self.chk_reviewed.setChecked(res.reviewed)
        self.chk_reviewed.blockSignals(False)
        self._update_current_list_item()

    def _push_undo(self, tag: Optional[tuple] = None) -> None:
        res = self._current_result()
        if res is None:
            return
        if tag is not None and tag == self._last_undo_tag:
            self._dirty = True
            return
        self._last_undo_tag = tag
        self._dirty = True
        self._undo_stack.append(
            (
                copy.deepcopy(res.nuclei),
                copy.deepcopy(res.parasites),
                copy.deepcopy(res.border_nuclei),
                res.reviewed,
            )
        )
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)

    def _on_undo(self) -> None:
        res = self._current_result()
        if res is None or not self._undo_stack:
            return
        res.nuclei, res.parasites, res.border_nuclei, res.reviewed = self._undo_stack.pop()
        self._last_undo_tag = None
        res.invalidate_nuclei_labels()
        res.recompute_stats_only(self._active_config())
        self._dirty = True
        self._refresh_overlays()
        self._refresh_stats_panel()

    def _find_nearest_parasite(
        self, res: ImageAnalysisResult, x: float, y: float, max_dist: float = 20.0
    ) -> Optional[ParasiteDetection]:
        best = None
        best_d = max_dist
        for p in res.parasites:
            d = float(np.hypot(p.x - x, p.y - y))
            if d < best_d:
                best_d = d
                best = p
        return best

    def _cancel_interactive_state(self) -> None:
        self._relink_parasite_id = None
        self._relink_drag_active = False
        self._add_nuc_origin = None
        self._move_target = None
        self._move_dragged = False
        self.canvas.clear_preview()
        self._refresh_overlays()

    def _find_nearest_nucleus(
        self, res: ImageAnalysisResult, x: float, y: float, max_dist: float = 32.0
    ) -> Optional[NucleusDetection]:
        best = None
        best_d = float("inf")
        for n in res.nuclei:
            d = float(np.hypot(n.x - x, n.y - y))
            limit = max(max_dist, n.equiv_radius + 8.0)
            if d < limit and d < best_d:
                best_d = d
                best = n
        return best

    def resize_nucleus(self, nucleus_id: int, delta_radius: float) -> bool:
        """Grow or shrink a nucleus radius directly and update its area."""
        res = self._current_result()
        if res is None:
            return False
        nuc = next((n for n in res.nuclei if n.id == nucleus_id), None)
        if nuc is None:
            return False
        new_r = float(np.clip(nuc.equiv_radius + delta_radius, 8.0, 140.0))
        if abs(new_r - nuc.equiv_radius) < 1e-3:
            return False
        self._push_undo(tag=("resize", nucleus_id))
        nuc.resize_radius(round(new_r, 2))
        nuc.manual = True
        res.invalidate_nuclei_labels()
        res.recompute_association(self._active_config())
        self._refresh_overlays()
        self._refresh_stats_panel()
        self.status_bar.showMessage(
            f"Nucleus #{nuc.id} radius set to {nuc.equiv_radius:.1f} px"
        )
        return True

    def relink_parasite_to_nucleus(self, parasite_id: int, nucleus_id: int) -> bool:
        """Directly assign a parasite to a specific host nucleus (locks as manual)."""
        res = self._current_result()
        if res is None:
            return False
        par = next((p for p in res.parasites if p.id == parasite_id), None)
        nuc = next((n for n in res.nuclei if n.id == nucleus_id), None)
        if par is None or nuc is None:
            return False
        self._push_undo()
        par.kind = "amastigote"
        par.assigned_cell_id = nuc.id
        par.distance_to_nucleus = distance_to_nucleus_border(par.x, par.y, nuc)
        par.manual = True
        par.uncertain = False
        res.recompute_stats_only()
        self._refresh_overlays()
        self._refresh_stats_panel()
        self.status_bar.showMessage(
            f"Linked parasite #{par.id} → cell #{nuc.id}"
        )
        return True

    def _on_ctrl_wheel(self, x: float, y: float, steps: int) -> None:
        res = self._current_result()
        if res is None:
            return
        nuc = self._find_nearest_nucleus(res, x, y, max_dist=32.0)
        if nuc is not None:
            self.resize_nucleus(nuc.id, steps * 3.0)

    def _on_resize_hovered_nucleus(self, delta: float) -> None:
        res = self._current_result()
        if res is None or self._last_cursor is None:
            return
        nuc = self._find_nearest_nucleus(res, self._last_cursor[0], self._last_cursor[1], max_dist=32.0)
        if nuc is not None:
            self.resize_nucleus(nuc.id, delta)

    def move_item(self, item_kind: str, item_id: int, new_x: float, new_y: float) -> bool:
        """Move a parasite or nucleus to new image coordinates."""
        res = self._current_result()
        if res is None:
            return False
        cfg = self._active_config()

        if item_kind == "parasite":
            par = next((p for p in res.parasites if p.id == item_id), None)
            if par is None:
                return False
            self._push_undo()
            par.x = round(float(new_x), 2)
            par.y = round(float(new_y), 2)
            if par.kind == "amastigote" and par.manual and par.assigned_cell_id is not None:
                nuc = next((n for n in res.nuclei if n.id == par.assigned_cell_id), None)
                if nuc is not None:
                    par.distance_to_nucleus = max(
                        0.0, float(np.hypot(par.x - nuc.x, par.y - nuc.y)) - nuc.equiv_radius
                    )
                res.recompute_stats_only()
            else:
                res.recompute_association(cfg)
            self._refresh_overlays()
            self._refresh_stats_panel()
            self.status_bar.showMessage(f"Moved parasite #{par.id} to ({par.x:.0f}, {par.y:.0f})")
            return True

        if item_kind == "nucleus":
            nuc = next((n for n in res.nuclei if n.id == item_id), None)
            if nuc is None:
                return False
            self._push_undo()
            nuc.move_to(round(float(new_x), 2), round(float(new_y), 2))
            nuc.manual = True
            res.invalidate_nuclei_labels()
            res.recompute_association(cfg)
            self._refresh_overlays()
            self._refresh_stats_panel()
            self.status_bar.showMessage(f"Moved nucleus #{nuc.id} to ({nuc.x:.0f}, {nuc.y:.0f})")
            return True

        return False

    def _cycle_parasite_kind(self, res: ImageAnalysisResult, p: ParasiteDetection, cfg: DetectionConfig) -> None:
        self._push_undo()
        cycle = {
            "amastigote": "trypomastigote",
            "trypomastigote": "extracellular",
            "extracellular": "amastigote",
        }
        p.kind = cycle[p.kind]
        p.manual = True
        p.uncertain = False
        if p.kind == "amastigote":
            p.assigned_cell_id = None
            res.recompute_association(cfg)
        else:
            p.assigned_cell_id = None
            res.recompute_stats_only()
        self._refresh_overlays()
        self._refresh_stats_panel()

    def _on_canvas_left_press(self, x: float, y: float) -> None:
        res = self._current_result()
        if res is None:
            return
        mode = self._active_tool()

        if mode == "verify":
            # Grab nearest parasite first (within 20px), else nearest nucleus for left-click drag-to-move
            self._move_dragged = False
            p = self._find_nearest_parasite(res, x, y, max_dist=22.0)
            if p is not None:
                self._move_target = ("parasite", p.id, p.x, p.y)
                return
            n = self._find_nearest_nucleus(res, x, y, max_dist=32.0)
            if n is not None:
                self._move_target = ("nucleus", n.id, n.x, n.y)
                return
            self._move_target = None
            return

        if mode == "add_nuc":
            self._add_nuc_origin = (x, y)
            self.canvas.set_preview_circle(x, y, 23.0)
            return

        if mode == "relink":
            if self._relink_parasite_id is None:
                p = self._find_nearest_parasite(res, x, y, max_dist=24.0)
                if p is not None:
                    self._relink_parasite_id = p.id
                    self._relink_drag_active = True
                    self._refresh_overlays()
                    self.canvas.set_preview_line(p.x, p.y, x, y)
                    self.status_bar.showMessage(
                        f"Selected parasite #{p.id} — drag or click target nucleus (Esc to cancel)"
                    )
            else:
                # Second click: assign to clicked nucleus (or switch selection if another parasite clicked)
                nuc = self._find_nearest_nucleus(res, x, y, max_dist=36.0)
                if nuc is not None:
                    pid = self._relink_parasite_id
                    self._relink_parasite_id = None
                    self._relink_drag_active = False
                    self.canvas.clear_preview()
                    self.relink_parasite_to_nucleus(pid, nuc.id)
                else:
                    p = self._find_nearest_parasite(res, x, y, max_dist=24.0)
                    if p is not None:
                        self._relink_parasite_id = p.id
                        self._relink_drag_active = True
                        self._refresh_overlays()
                        self.canvas.set_preview_line(p.x, p.y, x, y)
                    else:
                        self._cancel_interactive_state()

    def _on_canvas_left_drag(self, x: float, y: float) -> None:
        res = self._current_result()
        if res is None:
            return
        mode = self._active_tool()

        if mode == "verify" and self._move_target is not None:
            kind, item_id, ox, oy = self._move_target
            if float(np.hypot(x - ox, y - oy)) >= 5.0:
                self._move_dragged = True
            if self._move_dragged:
                if kind == "nucleus":
                    nuc = next((n for n in res.nuclei if n.id == item_id), None)
                    r = nuc.equiv_radius if nuc is not None else 23.0
                    self.canvas.set_preview_circle(x, y, max(12.0, r))
                else:
                    self.canvas.set_preview_circle(x, y, 8.0)
                self.status_bar.showMessage(f"Moving {kind} #{item_id} → ({x:.0f}, {y:.0f})")
        elif mode == "add_nuc" and self._add_nuc_origin is not None:
            ox, oy = self._add_nuc_origin
            r = float(np.clip(np.hypot(x - ox, y - oy), 8.0, 140.0))
            self.canvas.set_preview_circle(ox, oy, r)
            self.status_bar.showMessage(f"New nucleus radius: {r:.1f} px")
        elif mode == "relink" and self._relink_parasite_id is not None:
            par = next((p for p in res.parasites if p.id == self._relink_parasite_id), None)
            if par is not None:
                self.canvas.set_preview_line(par.x, par.y, x, y)

    def _on_canvas_left_release(self, x: float, y: float) -> None:
        res = self._current_result()
        if res is None:
            self._cancel_interactive_state()
            return
        mode = self._active_tool()
        cfg = self._active_config()

        if mode == "verify" and self._move_target is not None:
            kind, item_id, _, _ = self._move_target
            dragged = self._move_dragged
            self._move_target = None
            self._move_dragged = False
            self.canvas.clear_preview()
            if dragged:
                self.move_item(kind, item_id, x, y)
            elif kind == "parasite":
                par = next((p for p in res.parasites if p.id == item_id), None)
                if par is not None:
                    self._cycle_parasite_kind(res, par, cfg)
            return

        if mode == "add_nuc" and self._add_nuc_origin is not None:
            ox, oy = self._add_nuc_origin
            self._add_nuc_origin = None
            self.canvas.clear_preview()
            drag_r = float(np.hypot(x - ox, y - oy))
            radius = float(np.clip(drag_r, 8.0, 140.0)) if drag_r >= 6.0 else 23.0
            self._push_undo()
            new_id = max((n.id for n in res.nuclei), default=0) + 1
            res.nuclei.append(
                NucleusDetection(
                    id=new_id,
                    x=ox,
                    y=oy,
                    area=int(round(np.pi * radius * radius)),
                    equiv_radius=round(radius, 2),
                    solidity=0.95,
                    mean_intensity=60.0,
                    manual=True,
                )
            )
            res.invalidate_nuclei_labels()
            res.recompute_association(cfg)
            self._refresh_overlays()
            self._refresh_stats_panel()
            return

        if mode == "relink" and self._relink_drag_active and self._relink_parasite_id is not None:
            self._relink_drag_active = False
            par = next((p for p in res.parasites if p.id == self._relink_parasite_id), None)
            if par is not None and float(np.hypot(x - par.x, y - par.y)) >= 10.0:
                nuc = self._find_nearest_nucleus(res, x, y, max_dist=36.0)
                if nuc is not None:
                    pid = self._relink_parasite_id
                    self._relink_parasite_id = None
                    self.canvas.clear_preview()
                    self.relink_parasite_to_nucleus(pid, nuc.id)

    def _on_canvas_left_click(self, x: float, y: float) -> None:
        res = self._current_result()
        if res is None:
            return
        mode = self._active_tool()
        if mode in ("verify", "add_nuc", "relink"):
            # Handled via press/drag/release for smooth click-to-flip, drag-to-move, radius & link drawing
            return
        cfg = self._active_config()

        if mode == "add_ama":
            self._push_undo()
            new_id = max((p.id for p in res.parasites), default=0) + 1
            res.parasites.append(
                ParasiteDetection(
                    id=new_id,
                    x=x,
                    y=y,
                    kind="amastigote",
                    core_area=40,
                    peak_intensity=100.0,
                    tail_length=8.0,
                    aspect_ratio=1.1,
                    solidity=0.95,
                    manual=True,
                )
            )
            res.recompute_association(cfg)

        elif mode == "add_tripo":
            self._push_undo()
            new_id = max((p.id for p in res.parasites), default=0) + 1
            res.parasites.append(
                ParasiteDetection(
                    id=new_id,
                    x=x,
                    y=y,
                    kind="trypomastigote",
                    core_area=40,
                    peak_intensity=100.0,
                    tail_length=35.0,
                    aspect_ratio=3.5,
                    solidity=0.70,
                    manual=True,
                )
            )
            res.recompute_stats_only()

        elif mode == "delete":
            self._delete_nearest(res, x, y, cfg)
            return

        self._refresh_overlays()
        self._refresh_stats_panel()

    def _on_canvas_right_click(self, x: float, y: float) -> None:
        res = self._current_result()
        if res is None:
            return
        self._delete_nearest(res, x, y, self._active_config())

    def _delete_nearest(
        self, res: ImageAnalysisResult, x: float, y: float, cfg: DetectionConfig
    ) -> None:
        p = self._find_nearest_parasite(res, x, y, max_dist=18.0)
        if p is not None:
            self._push_undo()
            res.parasites = [item for item in res.parasites if item.id != p.id]
            res.recompute_stats_only()
            self._refresh_overlays()
            self._refresh_stats_panel()
            return

        n = self._find_nearest_nucleus(res, x, y, max_dist=32.0)
        if n is not None:
            self._push_undo()
            res.nuclei = [item for item in res.nuclei if item.id != n.id]
            res.invalidate_nuclei_labels()
            for item in res.parasites:
                if item.assigned_cell_id == n.id:
                    item.assigned_cell_id = None
            res.recompute_association(cfg)
            self._refresh_overlays()
            self._refresh_stats_panel()

    def _on_cursor_moved(self, x: float, y: float) -> None:
        self._last_cursor = (x, y)
        res = self._current_result()
        if res is None:
            return
        if self._active_tool() == "relink" and self._relink_parasite_id is not None and not self._relink_drag_active:
            par = next((p for p in res.parasites if p.id == self._relink_parasite_id), None)
            if par is not None:
                self.canvas.set_preview_line(par.x, par.y, x, y)
        self.status_bar.showMessage(
            f"{res.sample_id}  |  x={x:.0f}, y={y:.0f}  |  "
            f"Cells={res.stats.n_cells_total}, Inf={res.stats.n_cells_infected} ({res.stats.pct_infected:.1f}%), "
            f"Amas={res.stats.n_amas}, Tripos={res.stats.n_tripos}"
        )

    def _on_toggle_reviewed(self) -> None:
        res = self._current_result()
        if res is None:
            return
        res.reviewed = self.chk_reviewed.isChecked()
        self._dirty = True
        self._update_current_list_item()

    def _on_mark_reviewed_and_next(self) -> None:
        res = self._current_result()
        if res is None:
            return
        res.reviewed = True
        self._dirty = True
        self._refresh_stats_panel()
        self._step_image(1)

    def _step_image(self, delta: int) -> None:
        if not self.session or not self.session.results:
            return
        nxt = max(0, min(len(self.session.results) - 1, self.current_index + delta))
        if nxt != self.current_index:
            self.list_images.setCurrentRow(nxt)

    def _on_relink_current(self) -> None:
        res = self._current_result()
        if res is None:
            return
        cfg = self._active_config()
        prior = (
            copy.deepcopy(res.nuclei),
            copy.deepcopy(res.parasites),
            copy.deepcopy(res.border_nuclei),
            res.reviewed,
        )
        before = [
            (p.id, p.kind, p.assigned_cell_id, p.distance_to_nucleus, p.manual)
            for p in res.parasites
        ]
        for p in res.parasites:
            if p.kind == "amastigote" and not p.manual:
                p.assigned_cell_id = None
        res.recompute_association(cfg)
        after = [
            (p.id, p.kind, p.assigned_cell_id, p.distance_to_nucleus, p.manual)
            for p in res.parasites
        ]
        if after == before:
            return
        self._undo_stack.append(prior)
        if len(self._undo_stack) > 40:
            self._undo_stack.pop(0)
        self._last_undo_tag = None
        self._dirty = True
        self._refresh_overlays()
        self._refresh_stats_panel()

    def _on_redetect_current(self) -> None:
        res = self._current_result()
        if res is None:
            return
        cfg = self._widgets_to_config()
        img_set = ImageSet(
            sample_id=res.sample_id,
            condition=res.condition,
            field_label=res.field_label,
            field_number=res.field_number,
            timepoint=res.timepoint,
            ch1_path=res.ch1_path,
            ch2_path=res.ch2_path,
            ch4_path=res.ch4_path,
        )
        try:
            fresh = analyze_image_set(img_set, cfg)
        except Exception as exc:
            QMessageBox.critical(self, "Re-detect Error", str(exc))
            return
        self._apply_widget_config()
        self._push_undo()
        res.nuclei = fresh.nuclei
        res.parasites = fresh.parasites
        res.stats = fresh.stats
        res.border_nuclei = fresh.border_nuclei
        res.reviewed = False
        res.nuclei_labels = fresh.nuclei_labels
        res.image_width = fresh.image_width
        res.image_height = fresh.image_height
        res.r_mem_px = fresh.r_mem_px
        res.reference_info = fresh.reference_info
        res.border_eval_state = fresh.border_eval_state
        res.membrane_unknown = fresh.membrane_unknown
        res.border_warning = fresh.border_warning
        self._refresh_overlays()
        self._refresh_stats_panel()
        self.status_bar.showMessage(f"Re-detected {res.sample_id} with updated parameters.")

    def _active_config(self) -> DetectionConfig:
        return self.session.config if self.session else self.config

    def _get_autosave_path(self) -> Path:
        if self._session_path is not None:
            return self._session_path.with_name(
                f"{self._session_path.stem}.autosave.json"
            )
        if self._autosave_dir is not None:
            return self._autosave_dir / "cruzi_autosave.json"
        app_data = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        base = Path(app_data) if app_data else Path.home() / ".cruzi_counter"
        return base / "cruzi_autosave.json"

    def _on_autosave(self) -> Optional[Path]:
        if not self.session or not self.session.results or not self._dirty:
            return None
        target = self._get_autosave_path()
        try:
            self.session.config = self._active_config()
            target.parent.mkdir(parents=True, exist_ok=True)
            self.session.save(target)
            self._dirty = False
            ts = datetime.now().strftime("%H:%M")
            self.status_bar.showMessage(f"Auto-saved at {ts} → {target.name}")
            return target
        except Exception as exc:
            self.status_bar.showMessage(f"Auto-save failed: {exc}")
            return None

    def _save_session_dialog(self) -> bool:
        if not self.session:
            return True
        default_name = str(self._session_path) if self._session_path else "cruzi_session.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Verification Session", default_name, "JSON Files (*.json)"
        )
        if not path:
            return False
        candidate = Path(path)
        try:
            self.session.config = self._active_config()
            self.session.save(candidate)
        except Exception as exc:
            QMessageBox.critical(self, "Save Session Error", str(exc))
            return False
        self._session_path = candidate
        self._dirty = False
        self.status_bar.showMessage(f"Saved session to {self._session_path}")
        return True

    def _confirm_discard_or_save_dirty(self) -> bool:
        if not self._dirty:
            return True
        answer = QMessageBox.warning(
            self,
            "Unsaved Changes",
            "The current session has unsaved changes. Save before continuing?",
            QMessageBox.Save | QMessageBox.Discard | QMessageBox.Cancel,
            QMessageBox.Save,
        )
        if answer == QMessageBox.Cancel:
            return False
        if answer == QMessageBox.Save:
            return self._save_session_dialog()
        return True

    def _on_save_session(self) -> None:
        self._save_session_dialog()

    def _on_load_session(self) -> None:
        if not self._confirm_discard_or_save_dirty():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Verification Session", "", "JSON Files (*.json)"
        )
        if path:
            try:
                p = Path(path)
                sess = SessionData.load(p)
                self._load_session_object(sess, session_path=p, dirty=False)
                self.status_bar.showMessage(f"Loaded session ({len(sess.results)} images) from {p}")
            except Exception as exc:
                QMessageBox.critical(self, "Load Session Error", str(exc))

    def closeEvent(self, event) -> None:
        worker = self._worker
        if worker is not None and not worker.isFinished():
            if isinstance(worker, BatchWorker):
                worker.cancel()
            if not worker.wait(5000):
                event.ignore()
                self.status_bar.showMessage(
                    "Waiting for background task to finish before closing..."
                )
                return
        self._autosave_timer.stop()
        self._close_progress_dialog()
        # Silently flush an auto-save if there are unsaved edits so progress is never lost on exit
        if self.session and self.session.results and self._dirty:
            self._on_autosave()
        super().closeEvent(event)

    def _on_save_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Detection Config", "cruzi_config.json", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            self._widgets_to_config().save(path)
        except Exception as exc:
            QMessageBox.critical(self, "Save Config Error", str(exc))
            return
        self.status_bar.showMessage(f"Saved config to {path}")

    def _on_load_config(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Detection Config", "", "JSON Files (*.json)"
        )
        if path:
            try:
                self.config = DetectionConfig.load(path)
                self._sync_config_to_widgets()
                self.status_bar.showMessage(f"Loaded config from {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Load Config Error", str(exc))

    def _on_export_excel(self) -> None:
        if not self.session or not self.session.results:
            QMessageBox.information(self, "Export Excel", "Load or analyze a folder first.")
            return
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before starting another.",
            )
            self.status_bar.showMessage("A background task is already running.")
            return
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Results to Excel", "cruzi_results.xlsx", "Excel Files (*.xlsx)"
        )
        if not path:
            return
        ans = QMessageBox.question(
            self,
            "Embed Images?",
            "Embed side-by-side Original + Annotated images inside the Excel sheets\n"
            "(matching ejemplo_contar_ana.xlsx)?\n\n"
            "Click Yes for full visual report, or No for fast lightweight tables only.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        embed = ans == QMessageBox.Yes

        dlg = QProgressDialog("Generating Excel workbook...", None, 0, 0, self)
        dlg.setWindowTitle("Exporting Excel")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.show()
        self._progress_dialog = dlg

        snapshot = copy.deepcopy(self.session.results)
        worker = ExcelExportWorker(snapshot, Path(path), embed_images=embed)
        self._worker = worker

        def _done(out_path: str) -> None:
            if worker is not self._worker:
                return
            self._close_progress_dialog()
            QMessageBox.information(self, "Export Complete", f"Saved Excel workbook to:\n{out_path}")

        def _fail(msg: str) -> None:
            if worker is not self._worker:
                return
            self._close_progress_dialog()
            QMessageBox.critical(self, "Export Error", msg)

        worker.finished_export.connect(_done)
        worker.failed.connect(_fail)
        worker.finished.connect(self._on_worker_finished)
        worker.start()


def main() -> None:
    app = QApplication(sys.argv)
    initial_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    win = CruziMainWindow(initial_dir=initial_dir)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
