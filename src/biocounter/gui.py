"""Desktop GUI for batch auto-counting, human review, and session export."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
import sys
from typing import Optional

from PySide6.QtCore import (
    QSettings,
    QStandardPaths,
    Qt,
    QThread,
    QTimer,
    Signal,
)
from PySide6.QtGui import QAction, QBrush, QColor, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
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
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from .core.config import ConfigValues, load_config_file, save_config_file
from .profiles.tcruzi.config import CONFIG_SCHEMA, DEFAULT_CONFIG
from .pipeline import detect_image_stages, run_batch
from .profiles.tcruzi.profile import TCRUZI_PROFILE
from .review.api import ReviewedField, SessionData, export_to_excel
from .review.storage import load_session, save_session
from .review_editor import ReviewEditor


class BatchWorker(QThread):
    """Runs CPU traditional-CV detection over a folder in a background thread."""

    progress = Signal(int, int, str)
    finished_session = Signal(object)
    failed = Signal(str)

    def __init__(self, root_dir: Path, config: ConfigValues):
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
    """Exports Excel workbooks (including optional overlay images) off the UI thread."""

    finished_export = Signal(str)
    failed = Signal(str)

    def __init__(
        self,
        results: list[ReviewedField],
        output_path: Path,
        embed_images: bool,
        config: Optional[ConfigValues] = None,
    ):
        super().__init__()
        self.results = results
        self.output_path = output_path
        self.embed_images = embed_images
        self.config = copy.deepcopy(config) if config is not None else None

    def run(self) -> None:
        try:
            for result in self.results:
                state = result.review_state
                if state is not None and state.pending_edits:
                    state.recalculate(
                        result.result, result.applied_config or self.config
                    )
            out = export_to_excel(
                self.results,
                self.output_path,
                embed_images=self.embed_images,
                profile=TCRUZI_PROFILE,
            )
            self.finished_export.emit(str(out))
        except Exception as exc:
            self.failed.emit(str(exc))


class BiocounterMainWindow(QMainWindow):
    """Batch analysis workspace hosting the shared ReviewEditor."""

    def __init__(
        self,
        initial_dir: Optional[Path] = None,
        settings: Optional[QSettings] = None,
        autosave_dir: Optional[Path] = None,
    ):
        super().__init__()
        self.setWindowTitle("Biocounter — T. cruzi Infection Analyzer")
        self.resize(1460, 900)

        self.config = DEFAULT_CONFIG
        self.session: Optional[SessionData] = None
        self._worker: Optional[QThread] = None
        self._progress_dialog: Optional[QProgressDialog] = None
        self._session_path: Optional[Path] = None
        self._dirty: bool = False
        self._autosave_dir: Optional[Path] = Path(autosave_dir) if autosave_dir else None
        self._settings = settings if settings is not None else QSettings("Biocounter", "Biocounter")
        self._theme: str = str(self._settings.value("theme", "dark"))
        if self._theme not in ("dark", "light"):
            self._theme = "dark"
        self._revision = 0
        self._autosaved_revision = -1

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(10 * 60 * 1000)
        self._autosave_timer.timeout.connect(self._on_autosave)
        self._autosave_timer.start()

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)
        self._build_ui()
        self._sync_config_to_widgets()
        self._apply_theme(self._theme)

        if initial_dir and initial_dir.exists():
            self._start_batch_folder(initial_dir)

    # ------------------------------------------------------------------ shell properties

    @property
    def current_index(self) -> int:
        return self.editor.current_index

    def current_result(self) -> Optional[ReviewedField]:
        return self.editor.current_result()

    # ------------------------------------------------------------------ ui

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
            self.editor.canvas.setBackgroundBrush(QBrush(QColor(18, 20, 24)))
            self.lbl_queue.setStyleSheet("font-weight: bold; color: #9db4d0;")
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
            self.editor.canvas.setBackgroundBrush(QBrush(QColor(36, 40, 48)))
            self.lbl_queue.setStyleSheet("font-weight: bold; color: #0969da;")
            self.lbl_pct.setStyleSheet("font-size: 15px; font-weight: bold; color: #cf222e;")
            self.act_theme.setText("Dark Mode")

    def _on_toggle_theme(self) -> None:
        self._apply_theme("light" if self._theme == "dark" else "dark")

    def _build_ui(self) -> None:
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        self.addToolBar(tb)

        act_open = QAction("Open Folder & Auto-Count", self)
        act_open.triggered.connect(self._on_open_folder)
        tb.addAction(act_open)

        act_load = QAction("Load Session", self)
        act_load.triggered.connect(self._on_load_session)
        tb.addAction(act_load)

        act_save = QAction("Save Session", self)
        act_save.setShortcut(QKeySequence("Ctrl+S"))
        act_save.triggered.connect(self._on_save_session)
        tb.addAction(act_save)

        tb.addSeparator()

        act_export = QAction("Export Excel (.xlsx)", self)
        act_export.setShortcut(QKeySequence("Ctrl+E"))
        act_export.triggered.connect(self._on_export_excel)
        tb.addAction(act_export)

        tb.addSeparator()

        act_prev = QAction("← Prev", self)
        act_prev.setShortcut(QKeySequence("Left"))
        act_prev.triggered.connect(lambda: self._step_image(-1))
        tb.addAction(act_prev)

        act_next = QAction("Next →", self)
        act_next.setShortcut(QKeySequence("Right"))
        act_next.triggered.connect(lambda: self._step_image(1))
        tb.addAction(act_next)

        act_mark = QAction("Mark Reviewed & Next", self)
        act_mark.setShortcut(QKeySequence("Ctrl+Return"))
        act_mark.triggered.connect(self._on_mark_reviewed_and_next)
        tb.addAction(act_mark)

        act_mark_enter = QAction("Mark Reviewed & Next (Keypad Enter)", self)
        act_mark_enter.setShortcut(QKeySequence("Ctrl+Enter"))
        act_mark_enter.triggered.connect(self._on_mark_reviewed_and_next)
        self.addAction(act_mark_enter)

        tb.addSeparator()
        self.act_theme = QAction("Light Mode", self)
        self.act_theme.triggered.connect(self._on_toggle_theme)
        tb.addAction(self.act_theme)

        splitter = QSplitter(Qt.Horizontal, self)
        self.setCentralWidget(splitter)

        # Left panel: single field queue.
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

        # Center: the shared review editor (canvas, tools, inspector, radial menu).
        center_w = QWidget()
        center_lay = QVBoxLayout(center_w)
        center_lay.setContentsMargins(4, 4, 4, 4)
        self.editor = ReviewEditor(
            self.status_bar,
            center_w,
            parameter_config=self._widgets_to_config,
        )
        self.editor.config = self.config
        self.editor.field_edited.connect(self._on_field_edited)
        center_lay.addWidget(self.editor)
        splitter.addWidget(center_w)

        # Right panel: summary counts and detection parameters.
        right_tabs = QTabWidget()

        stats_tab = QWidget()
        stats_lay = QVBoxLayout(stats_tab)

        grp_par = QGroupBox("Parasites (Counts)")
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

        grp_cel = QGroupBox("Cells (Counts)")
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

        self.chk_reviewed = QCheckBox("Image Reviewed")
        self.chk_reviewed.stateChanged.connect(self._on_toggle_reviewed)
        stats_lay.addWidget(self.chk_reviewed)

        self.btn_mark_reviewed_next = QPushButton("Mark Reviewed & Next (Ctrl+Enter)")
        self.btn_mark_reviewed_next.clicked.connect(self._on_mark_reviewed_and_next)
        stats_lay.addWidget(self.btn_mark_reviewed_next)

        btn_reassoc = QPushButton("Re-link Amastigotes to Nearest Cells")
        btn_reassoc.clicked.connect(self._on_relink_current)
        stats_lay.addWidget(btn_reassoc)

        btn_redetect = QPushButton("Re-run Auto-Detect on Current Image")
        btn_redetect.clicked.connect(self._on_redetect_current)
        stats_lay.addWidget(btn_redetect)

        stats_lay.addStretch()
        right_tabs.addTab(stats_tab, "Counts")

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
        btn_apply_cur.clicked.connect(self._on_apply_parameters_current)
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

        self.status_bar.showMessage("Open a folder of CH1/CH2/CH4 TIFF images to begin.")

    # ------------------------------------------------------------------ configuration

    def _active_config(self) -> ConfigValues:
        return self.session.config if self.session else self.config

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

    def _widgets_to_config(self) -> ConfigValues:
        base = self._active_config()
        return base.with_values(
            {
                "nuclei_snr_threshold": float(self.sp_nuc_snr.value()),
                "nuclei_min_area": int(self.sp_nuc_min_area.value()),
                "nuclei_split_min_distance": int(self.sp_nuc_split_dist.value()),
                "exclude_border_nuclei": bool(self.chk_border.isChecked()),
                "parasite_core_min_intensity": float(self.sp_par_core.value()),
                "parasite_min_peak_intensity": float(self.sp_par_peak.value()),
                "parasite_split_min_distance": int(self.sp_par_split.value()),
                "flagellum_max_tail_length": float(self.sp_flag_tail.value()),
                "flagellum_max_aspect_ratio": float(self.sp_flag_aspect.value()),
                "max_cytoplasm_distance_px": float(self.sp_cyto_dist.value()),
                "require_near_nucleus_for_infection": bool(
                    self.chk_near_nuc.isChecked()
                ),
            }
        )

    def _apply_widget_config(self) -> ConfigValues:
        c = self._widgets_to_config()
        self.config = c
        if self.session:
            self.session.config = c
        self.editor.config = c
        return c

    # ------------------------------------------------------------------ state / queue

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._revision += 1

    def _on_field_edited(self) -> None:
        self._mark_dirty()
        self._refresh_stats_panel()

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

    def _on_open_folder(self) -> None:
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before starting another.",
            )
            self.status_bar.showMessage("A background task is already running.")
            return
        if not self._confirm_discard_or_save_dirty():
            return
        folder = QFileDialog.getExistingDirectory(self, "Select Microscopy Data Folder")
        if folder:
            self._start_batch_folder(Path(folder))

    def _load_session_object(
        self, session: SessionData, session_path: Optional[Path] = None, dirty: bool = True
    ) -> None:
        self.session = session
        self._session_path = session_path
        self._dirty = bool(dirty)
        self._revision += 1
        self._autosaved_revision = -1
        self.config = session.config
        for res in session.results:
            if res.result.applied_config is None:
                res.result.applied_config = copy.deepcopy(session.config)
        self.editor.config = session.config
        self.editor.load_session(session)
        self._sync_config_to_widgets()
        self._populate_image_list()
        self._refresh_stats_panel()
        if session.results:
            self.list_images.setCurrentRow(0)

    def _format_list_row(self, result: ReviewedField) -> str:
        mark = "✓" if result.reviewed else "○"
        return (
            f"{mark} {result.condition} / {result.field_label}  "
            f"[C:{result.stats.n_cells_total} A:{result.stats.n_amas} "
            f"T:{result.stats.n_tripos} {result.stats.pct_infected:.0f}%]"
        )

    def _format_list_tooltip(self, result: ReviewedField) -> str:
        lines = [
            f"{result.sample_id} ({result.condition} / {result.field_label})",
            (
                f"Cells: {result.stats.n_cells_total} | "
                f"Amas: {result.stats.n_amas} | Tripos: {result.stats.n_tripos} | "
                f"Infected: {result.stats.pct_infected:.1f}%"
            ),
        ]
        state = result.review_state
        if state is not None:
            if state.pending_edits:
                lines.append(f"{state.pending_edits} pending review edit(s)")
            if state.excluded_hosts:
                lines.append(f"Excluded hosts: {len(state.excluded_hosts)}")
            if state.discarded_targets:
                lines.append(f"Discarded targets: {len(state.discarded_targets)}")
        lines.append(f"Reviewed: {'yes' if result.reviewed else 'no'}")
        return "\n".join(lines)

    def _populate_image_list(self) -> None:
        self.list_images.blockSignals(True)
        self.list_images.clear()
        if self.session:
            for result in self.session.results:
                item = QListWidgetItem(self._format_list_row(result))
                item.setToolTip(self._format_list_tooltip(result))
                self.list_images.addItem(item)
        self.list_images.blockSignals(False)
        self._update_queue_header()

    def _update_queue_header(self) -> None:
        if not self.session:
            self.lbl_queue.setText("Images (0 / 0 reviewed)")
            return
        total = len(self.session.results)
        done = sum(1 for result in self.session.results if result.reviewed)
        self.lbl_queue.setText(f"Images ({done} / {total} reviewed)")

    def _update_current_list_item(self) -> None:
        result = self.current_result()
        if result is None:
            return
        item = self.list_images.item(self.current_index)
        if item is not None:
            item.setText(self._format_list_row(result))
            item.setToolTip(self._format_list_tooltip(result))
        self._update_queue_header()

    def _restore_image_list_row(self, row: int) -> None:
        self.list_images.blockSignals(True)
        self.list_images.setCurrentRow(row if row >= 0 else -1)
        self.list_images.blockSignals(False)

    def _on_select_image(self, row: int) -> None:
        if not self.session or not (0 <= row < len(self.session.results)):
            return
        try:
            self.editor.select_field(row, fit=True)
        except Exception as exc:
            self._restore_image_list_row(self.editor.current_index)
            QMessageBox.warning(self, "Image Load Error", str(exc))
            return
        result = self.current_result()
        self._refresh_stats_panel()
        if result is not None:
            self.status_bar.showMessage(
                f"Viewing: {result.sample_id} ({result.condition} / {result.field_label})"
            )

    def _refresh_stats_panel(self) -> None:
        result = self.current_result()
        if result is None:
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
        s = result.stats
        self.lbl_amas.setText(str(s.n_amas))
        self.lbl_tripos.setText(str(s.n_tripos))
        self.lbl_extra.setText(str(s.n_extracellular))
        self.lbl_par_tot.setText(str(s.n_total_parasites))
        n_unc = sum(1 for p in result.parasites if p.uncertain and not p.manual)
        self.lbl_uncertain.setText(str(n_unc))

        self.lbl_uninf.setText(str(s.n_cells_uninfected))
        self.lbl_1ama.setText(str(s.n_cells_1_ama))
        self.lbl_2ama.setText(str(s.n_cells_2plus_ama))
        self.lbl_cel_tot.setText(str(s.n_cells_total))
        self.lbl_pct.setText(f"{s.pct_infected:.1f}%")
        self.lbl_load.setText(f"{s.amas_per_infected_cell:.2f}")

        self.chk_reviewed.blockSignals(True)
        self.chk_reviewed.setChecked(result.reviewed)
        self.chk_reviewed.blockSignals(False)
        self._update_current_list_item()

    # ------------------------------------------------------------------ review state actions

    def _resolve_pending_for_review(self) -> bool:
        result = self.current_result()
        if result is None:
            return False
        state = result.review_state
        if state is None or not state.pending_edits:
            return True
        if not self.editor.recalculate(automatic=False):
            QMessageBox.critical(
                self,
                "Review Error",
                "Pending review edits could not be resolved; the image was not marked reviewed.",
            )
            self._refresh_stats_panel()
            return False
        return True

    def _on_toggle_reviewed(self) -> None:
        result = self.current_result()
        if result is None:
            return
        checked = self.chk_reviewed.isChecked()
        if checked and not result.reviewed:
            if not self._resolve_pending_for_review():
                return
            result = self.current_result()
            if result is None:
                return
        if result.reviewed == checked:
            return
        result.reviewed = checked
        self._mark_dirty()
        self._refresh_stats_panel()

    def _on_mark_reviewed_and_next(self) -> None:
        result = self.current_result()
        if result is None:
            return
        if not self._resolve_pending_for_review():
            return
        result = self.current_result()
        if result is None:
            return
        if not result.reviewed:
            result.reviewed = True
            self._mark_dirty()
            self._refresh_stats_panel()
        self._step_image(1)

    def _step_image(self, delta: int) -> None:
        if not self.session or not self.session.results:
            return
        current = self.current_index
        nxt = max(0, min(len(self.session.results) - 1, current + delta))
        if nxt != current:
            self.list_images.setCurrentRow(nxt)

    def _on_relink_current(self) -> None:
        result = self.current_result()
        if result is None:
            return
        self.editor.relink_current()

    def _on_apply_parameters_current(self) -> None:
        self._recompute_current_image(force_ch1=False, force_ch2=False)

    def _on_redetect_current(self) -> None:
        self._recompute_current_image(force_ch1=True, force_ch2=True)

    def _recompute_current_image(
        self,
        *,
        force_ch1: bool,
        force_ch2: bool,
    ) -> None:
        result = self.current_result()
        if result is None:
            return
        if self.editor.is_interaction_blocked():
            self.status_bar.showMessage(
                "Finish or cancel the current canvas gesture/menu before re-detecting"
            )
            return
        old_cfg = result.applied_config or self._active_config()
        new_cfg = self._widgets_to_config()
        stage_changes = CONFIG_SCHEMA.changed_stages(old_cfg, new_cfg)
        ch1_changed = stage_changes["host_detection"]
        ch2_changed = (
            stage_changes["target_detection"]
            or stage_changes["target_classification"]
        )
        assoc_changed = stage_changes["association"]
        run_ch1 = force_ch1 or ch1_changed
        run_ch2 = force_ch2 or ch2_changed

        stages = None
        if run_ch1 or run_ch2:
            try:
                stages = detect_image_stages(
                    result.image_set,
                    new_cfg,
                    run_ch1=run_ch1,
                    run_ch2=run_ch2,
                    expected_shape=result._image_shape(),
                )
            except Exception as exc:
                QMessageBox.critical(self, "Re-detect Error", str(exc))
                return

        prev_window_cfg = self.config
        prev_session_cfg = self.session.config if self.session else None
        prev_editor_cfg = self.editor.config

        def rollback_configs() -> None:
            self.config = prev_window_cfg
            if self.session is not None and prev_session_cfg is not None:
                self.session.config = prev_session_cfg
            self.editor.config = prev_editor_cfg

        self._apply_widget_config()
        try:
            applied = self.editor.apply_redetection(
                fresh_nuclei=stages.nuclei if stages is not None else None,
                fresh_border_nuclei=stages.border_nuclei if stages is not None else None,
                fresh_nuclei_labels=stages.nuclei_labels if stages is not None else None,
                fresh_parasites=stages.parasites if stages is not None else None,
                image_shape=stages.image_shape if stages is not None else None,
                prefix="Re-detected",
            )
        except Exception as exc:
            rollback_configs()
            QMessageBox.critical(self, "Re-detect Error", str(exc))
            return
        if not applied:
            rollback_configs()
            return

        if ch1_changed or ch2_changed or assoc_changed:
            self._mark_dirty()
        self._refresh_stats_panel()
        ran = [
            name
            for name, flag in (("CH1", run_ch1), ("CH2", run_ch2), ("association", True))
            if flag
        ]
        if not run_ch1 and not run_ch2 and not assoc_changed:
            self.status_bar.showMessage(
                f"Parameters unchanged; recalculated association for {result.sample_id} (locks & edits preserved)."
            )
        else:
            self.status_bar.showMessage(
                f"Updated {' + '.join(ran)} for {result.sample_id} (locks & edits preserved)."
            )
    # ------------------------------------------------------------------ persistence

    def _get_autosave_path(self) -> Path:
        if self._session_path is not None:
            return self._session_path.with_name(f"{self._session_path.stem}.autosave.json")
        if self._autosave_dir is not None:
            return self._autosave_dir / "biocounter_autosave.json"
        app_data = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        base = Path(app_data) if app_data else Path.home() / ".biocounter"
        return base / "biocounter_autosave.json"

    def _on_autosave(self) -> Optional[Path]:
        if not self.session or not self.session.results or not self._dirty:
            return None
        target = self._get_autosave_path()
        if self._autosaved_revision == self._revision and target.exists():
            return None
        try:
            self.session.config = self._active_config()
            target.parent.mkdir(parents=True, exist_ok=True)
            save_session(self.session, target, TCRUZI_PROFILE)
            self._autosaved_revision = self._revision
            ts = datetime.now().strftime("%H:%M")
            self.status_bar.showMessage(f"Auto-saved at {ts} → {target.name}")
            return target
        except Exception as exc:
            self.status_bar.showMessage(f"Auto-save failed: {exc}")
            return None

    def _save_session_dialog(self) -> bool:
        if not self.session:
            return True
        default_name = str(self._session_path) if self._session_path else "biocounter_session.json"
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Verification Session", default_name, "JSON Files (*.json)"
        )
        if not path:
            return False
        candidate = Path(path)
        try:
            self.session.config = self._active_config()
            save_session(self.session, candidate, TCRUZI_PROFILE)
        except Exception as exc:
            QMessageBox.critical(self, "Save Session Error", str(exc))
            return False
        self._session_path = candidate
        self._dirty = False
        self._autosaved_revision = self._revision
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
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before starting another.",
            )
            self.status_bar.showMessage("A background task is already running.")
            return
        if not self._confirm_discard_or_save_dirty():
            return
        path, _ = QFileDialog.getOpenFileName(
            self, "Load Verification Session", "", "JSON Files (*.json)"
        )
        if path:
            try:
                p = Path(path)
                sess = load_session(p, TCRUZI_PROFILE)
                self._load_session_object(sess, session_path=p, dirty=False)
                self.status_bar.showMessage(f"Loaded session ({len(sess.results)} images) from {p}")
            except Exception as exc:
                QMessageBox.critical(self, "Load Session Error", str(exc))

    def _has_current_autosave(self) -> bool:
        return self._autosaved_revision == self._revision and self._get_autosave_path().exists()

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
        if self._dirty and self.session and self.session.results:
            if not self._has_current_autosave():
                saved = self._on_autosave()
                if saved is None and not self._confirm_discard_or_save_dirty():
                    event.ignore()
                    return
        self._autosave_timer.stop()
        self._close_progress_dialog()
        self.editor.stop()
        super().closeEvent(event)

    # ------------------------------------------------------------------ config files / export

    def _on_save_config(self) -> None:
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Detection Config", "biocounter_config.json", "JSON Files (*.json)"
        )
        if not path:
            return
        try:
            save_config_file(self._widgets_to_config(), path)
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
                self.config = load_config_file(path, CONFIG_SCHEMA)
                self._sync_config_to_widgets()
                if self.session is None:
                    self.editor.config = self.config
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
            self, "Export Results to Excel", "biocounter_results.xlsx", "Excel Files (*.xlsx)"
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
        snapshot = copy.deepcopy(self.session.results)

        dlg = QProgressDialog("Generating Excel workbook...", None, 0, 0, self)
        dlg.setWindowTitle("Exporting Excel")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.show()
        self._progress_dialog = dlg

        worker = ExcelExportWorker(
            snapshot, Path(path), embed_images=embed, config=self._active_config()
        )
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
    win = BiocounterMainWindow(initial_dir=initial_dir)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
