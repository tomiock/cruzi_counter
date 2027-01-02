"""Desktop GUI for batch auto-counting, human review, and session export."""

from __future__ import annotations

import copy
from datetime import datetime
from pathlib import Path
import sys
from typing import Any, Callable, Iterable, Optional

from PySide6.QtCore import (
    QSettings,
    QStandardPaths,
    Qt,
    QThread,
    QTimer,
)
from PySide6.QtGui import QAction, QBrush, QColor, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMenu,
    QMessageBox,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QStyle,
    QTabWidget,
    QToolBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from ..core.api import (
    ConfigFieldSpec,
    ConfigValues,
    ImageSet,
    detect_image_stages,
    load_config_file,
    save_config_file,
)
from ..review.api import (
    ReviewedField,
    ReviewProfile,
    SessionData,
    UiStatRow,
    load_session,
    save_session,
)
from .editor import ReviewEditor
from .controls_dialog import ControlsDialog
from .keymap import (
    bindings,
    load_bindings,
    save_bindings,
    sequences,
    set_bindings,
    with_key,
)
from .workers import BatchWorker, ExcelExportWorker


class _ElidedLabel(QLabel):
    """Single-line field name label that keeps its suffix visible."""

    def __init__(self, text: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._full_text = text
        self.setMinimumWidth(0)
        self.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Preferred)
        self.setText(text)

    def refresh_text(self) -> None:
        width = self.width()
        if width > 0:
            self.setText(
                self.fontMetrics().elidedText(
                    self._full_text, Qt.ElideMiddle, width
                )
            )
        else:
            self.setText(self._full_text)

    def resizeEvent(self, event: Any) -> None:
        super().resizeEvent(event)
        self.refresh_text()


class BiocounterMainWindow(QMainWindow):
    """Batch analysis workspace hosting the shared ReviewEditor."""

    def __init__(
        self,
        initial_dir: Optional[Path] = None,
        settings: Optional[QSettings] = None,
        autosave_dir: Optional[Path] = None,
        *,
        profile: ReviewProfile,
        discover_fn: Callable[[Path], Iterable[ImageSet]],
    ) -> None:
        super().__init__()
        self._profile = profile
        self._ui = profile.ui
        self._discover_fn = discover_fn
        self._branding = dict(self._ui.branding)

        self.setWindowTitle(self._branding.get("window_title", "Biocounter"))
        self.resize(1460, 900)

        self.config = ConfigValues.defaults(self._profile.config_schema)
        self.session: Optional[SessionData] = None
        self._worker: Optional[QThread] = None
        self._progress_dialog: Optional[QProgressDialog] = None
        self._session_path: Optional[Path] = None
        self._dirty: bool = False
        self._autosave_dir: Optional[Path] = (
            Path(autosave_dir) if autosave_dir else None
        )
        org = self._branding.get("settings_organization", "Biocounter")
        app = self._branding.get("settings_application", "Biocounter")
        self._settings = settings if settings is not None else QSettings(org, app)
        self._theme: str = str(self._settings.value("theme", "dark"))
        if self._theme not in ("dark", "light"):
            self._theme = "dark"
        self._revision = 0
        self._autosaved_revision = -1

        self._param_widgets: dict[str, QWidget] = {}
        self._param_specs: dict[str, ConfigFieldSpec] = {}
        self._stats_labels: dict[str, QLabel] = {}

        self._autosave_timer = QTimer(self)
        self._autosave_timer.setInterval(10 * 60 * 1000)
        self._autosave_timer.timeout.connect(self._on_autosave)
        self._autosave_timer.start()

        self.status_bar = QStatusBar(self)
        self.setStatusBar(self.status_bar)

        load_bindings(self._settings)
        self._build_ui()
        self._apply_keys()
        self._apply_theme(self._theme)
        self._sync_config_to_widgets()
        self._refresh_stats_panel()

        if initial_dir is not None and Path(initial_dir).is_dir():
            QTimer.singleShot(
                100, lambda: self._start_batch_folder(Path(initial_dir))
            )

    @property
    def current_index(self) -> int:
        return self.editor.current_index

    def current_result(self) -> Optional[ReviewedField]:
        return self.editor.current_result()

    # ------------------------------------------------------------------ theme

    def _apply_theme(self, theme: str) -> None:
        self._theme = "light" if theme == "light" else "dark"
        self._settings.setValue("theme", self._theme)
        if self._theme == "dark":
            self.setStyleSheet(
                """
                QMainWindow, QWidget { background-color: #1c1f26; color: #e2e8f0; font-size: 12px; }
                QToolBar { background-color: #252a34; border-bottom: 1px solid #353c4a; spacing: 6px; padding: 4px; }
                QToolButton { background-color: transparent; color: #e2e8f0; padding: 4px 8px; border-radius: 4px; }
                QToolButton:hover { background-color: #343b49; }
                QPushButton { background-color: #2d3442; color: #e2e8f0; border: 1px solid #444d5e; border-radius: 4px; padding: 5px 10px; }
                QPushButton:hover { background-color: #394254; }
                QPushButton:checked { background-color: #2f6feb; color: #ffffff; border-color: #4c86f9; }
                QGroupBox { border: 1px solid #353c4a; border-radius: 5px; margin-top: 8px; padding-top: 10px; font-weight: bold; }
                QGroupBox::title { subcontrol-origin: margin; left: 8px; padding: 0 4px; color: #9db4d0; }
                QListWidget { background-color: #161920; color: #e2e8f0; border: 1px solid #353c4a; }
                QListWidget::item:selected { background-color: #2f6feb; color: #ffffff; }
                QSpinBox, QDoubleSpinBox, QComboBox { background-color: #161920; color: #e2e8f0; border: 1px solid #444d5e; padding: 3px; border-radius: 3px; }
                QTabWidget::pane { border: 1px solid #353c4a; background-color: #1c1f26; }
                QTabBar::tab { background-color: #252a34; color: #9db4d0; padding: 6px 12px; border: 1px solid #353c4a; }
                QTabBar::tab:selected { background-color: #1c1f26; color: #ffffff; font-weight: bold; }
                QStatusBar { background-color: #252a34; color: #e2e8f0; border-top: 1px solid #353c4a; }
                """
            )
            self.editor.canvas.setBackgroundBrush(QBrush(QColor(18, 20, 24)))
            self.lbl_queue.setStyleSheet("font-weight: bold; color: #9db4d0;")
            self.lbl_stats_banner.setStyleSheet(
                "font-size: 13px; font-weight: bold; color: #ff7b72;"
            )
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
                QPushButton:checked { background-color: #0969da; color: #ffffff; border-color: #0550ae; }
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
            self.lbl_stats_banner.setStyleSheet(
                "font-size: 13px; font-weight: bold; color: #cf222e;"
            )
            self.act_theme.setText("Dark Mode")

    def _on_toggle_theme(self) -> None:
        self._apply_theme("light" if self._theme == "dark" else "dark")

    # ------------------------------------------------------------------ keys

    def _apply_keys(self) -> None:
        for action, action_id in self._key_actions:
            action.setShortcuts(sequences(action_id))
        for action, tip, action_id in (
            (self.act_save, "Save session", "save"),
            (self.act_save_as, "Save session as\u2026", "save_as"),
            (self.act_previous, "Previous photo", "previous_photo"),
            (self.act_next, "Next photo", "next_photo"),
            (self.act_mark_reviewed, "Mark reviewed and go to next", "mark_reviewed"),
        ):
            action.setToolTip(with_key(tip, action_id))

    def _on_edit_controls(self) -> None:
        dialog = ControlsDialog(
            list(self._ui.classes), bindings(), self
        )
        if dialog.exec() != QDialog.Accepted:
            return
        set_bindings(dialog.bindings)
        save_bindings(self._settings)
        self._apply_keys()
        self.editor.apply_keys()

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        # Top bar: the photo queue. File and settings commands live in menus;
        # how the image is viewed is in the editor's own row.
        tb = QToolBar("Main", self)
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(tb)

        def menu_button(text: str) -> QMenu:
            menu = QMenu(self)
            button = QToolButton(self)
            button.setText(text)
            button.setMenu(menu)
            button.setPopupMode(QToolButton.InstantPopup)
            button.setStyleSheet("QToolButton::menu-indicator { image: none; }")
            tb.addWidget(button)
            return menu

        def spacer() -> None:
            widget = QWidget(self)
            widget.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            widget.setStyleSheet("background: transparent;")
            tb.addWidget(widget)

        act_open = QAction("Open folder\u2026", self)
        act_open.triggered.connect(self._on_open_folder)
        act_load = QAction("Load session\u2026", self)
        act_load.triggered.connect(self._on_load_session)

        self.act_save = QAction(
            self.style().standardIcon(QStyle.SP_DialogSaveButton),
            "Save",
            self,
        )
        self.act_save.setEnabled(False)
        self.act_save.triggered.connect(self._on_save_session)

        self.act_save_as = QAction("Save as\u2026", self)
        self.act_save_as.setEnabled(False)
        self.act_save_as.triggered.connect(self._on_save_session_as)

        act_export = QAction("Export Excel (.xlsx)\u2026", self)
        act_export.triggered.connect(self._on_export_excel)

        # Menu entries are not on screen, so the window has to own their shortcuts.
        self.addActions([self.act_save_as, act_export])

        file_menu = menu_button("File \u25be")
        file_menu.addActions([act_open, act_load])
        file_menu.addSeparator()
        file_menu.addActions([self.act_save, self.act_save_as])
        file_menu.addSeparator()
        file_menu.addAction(act_export)
        tb.addAction(self.act_save)
        spacer()

        self.act_previous = QAction("\u2190", self)
        self.act_previous.triggered.connect(lambda: self._step_image(-1))
        tb.addAction(self.act_previous)

        self.act_mark_reviewed = QAction("\u2713 Reviewed && next", self)
        self.act_mark_reviewed.triggered.connect(self._on_mark_reviewed_and_next)
        tb.addAction(self.act_mark_reviewed)
        tb.widgetForAction(self.act_mark_reviewed).setStyleSheet(
            "QToolButton { background-color: #238636; border: 1px solid #2ea043;"
            " color: white; font-weight: bold; }"
        )

        self.act_next = QAction("\u2192", self)
        self.act_next.triggered.connect(lambda: self._step_image(1))
        tb.addAction(self.act_next)

        self.act_exclude_photo = QAction("Exclude photo", self)
        self.act_exclude_photo.setEnabled(False)
        self.act_exclude_photo.triggered.connect(self._on_toggle_exclude_current)
        tb.addAction(self.act_exclude_photo)
        spacer()

        self._key_actions = (
            (self.act_save, "save"),
            (self.act_save_as, "save_as"),
            (act_export, "export"),
            (self.act_previous, "previous_photo"),
            (self.act_next, "next_photo"),
            (self.act_mark_reviewed, "mark_reviewed"),
        )

        settings_menu = menu_button("Settings \u25be")
        act_controls = QAction("Controls\u2026", self)
        act_controls.triggered.connect(self._on_edit_controls)
        self.act_theme = QAction("Light Mode", self)
        self.act_theme.triggered.connect(self._on_toggle_theme)
        settings_menu.addActions([act_controls, self.act_theme])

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
        self.list_images.setContextMenuPolicy(Qt.CustomContextMenu)
        self.list_images.customContextMenuRequested.connect(
            self._on_image_list_context_menu
        )
        left_lay.addWidget(self.list_images)
        splitter.addWidget(left_w)

        # Center: the shared review editor.
        center_w = QWidget()
        center_lay = QVBoxLayout(center_w)
        center_lay.setContentsMargins(4, 4, 4, 4)
        self.editor = ReviewEditor(
            self.status_bar,
            center_w,
            profile=self._profile,
            parameter_config=self._widgets_to_config,
        )
        self.editor.config = self.config
        self.editor.field_edited.connect(self._on_field_edited)
        settings_menu.addSeparator()
        settings_menu.addActions([self.editor.act_recalculate, self.editor.act_auto])
        center_lay.addWidget(self.editor)
        splitter.addWidget(center_w)

        # Right panel: summary counts and schema-driven detection parameters.
        right_tabs = QTabWidget()

        stats_tab = QWidget()
        stats_lay = QVBoxLayout(stats_tab)

        sb = dict(self._ui.sidebar_labels)
        self.lbl_stats_banner = QLabel("—")
        self.lbl_stats_banner.setWordWrap(True)
        self.lbl_stats_banner.setStyleSheet(
            "font-size: 13px; font-weight: bold; color: #ff7b72;"
        )
        stats_lay.addWidget(self.lbl_stats_banner)
        self.btn_restore_excluded = QPushButton("Restore photo")
        self.btn_restore_excluded.clicked.connect(self._on_toggle_exclude_current)
        self.btn_restore_excluded.setVisible(False)
        stats_lay.addWidget(self.btn_restore_excluded)
        self._stat_rows: list[tuple[UiStatRow, QLabel]] = []
        group_forms: dict[str, QFormLayout] = {}
        for spec in self._ui.stats_rows:
            group_name = spec.group or sb.get("counts_group", "Counts")
            form = group_forms.get(group_name)
            if form is None:
                group_box = QGroupBox(group_name)
                form = QFormLayout(group_box)
                group_forms[group_name] = form
                stats_lay.addWidget(group_box)
            label = QLabel(spec.format_template.format(0))
            if spec.style:
                label.setStyleSheet(spec.style)
            form.addRow(spec.label, label)
            setattr(self, spec.attr, label)
            self._stats_labels[spec.attr] = label
            self._stat_rows.append((spec, label))
        if self._stat_rows:
            self._stats_form = next(iter(group_forms.values()))
        else:
            grp_stats = QGroupBox(sb.get("counts_group", "Counts"))
            self._stats_form = QFormLayout(grp_stats)
            stats_lay.addWidget(grp_stats)

        self.chk_reviewed = QCheckBox(sb.get("reviewed", "Image Reviewed"))
        self.chk_reviewed.stateChanged.connect(self._on_toggle_reviewed)
        stats_lay.addWidget(self.chk_reviewed)


        btn_reassoc = QPushButton("Re-link Targets to Nearest Hosts")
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
        self._build_parameter_groups(param_lay)

        btn_apply_cfg = QPushButton("Apply Parameters & Re-detect Current Image")
        btn_apply_cfg.clicked.connect(lambda: self._redetect_current())
        param_lay.addWidget(btn_apply_cfg)

        btn_save_cfg = QPushButton("Save Config...")
        btn_save_cfg.clicked.connect(self._on_save_config)
        param_lay.addWidget(btn_save_cfg)

        btn_load_cfg = QPushButton("Load Config...")
        btn_load_cfg.clicked.connect(self._on_load_config)
        param_lay.addWidget(btn_load_cfg)

        param_lay.addStretch()
        param_scroll.setWidget(param_w)
        right_tabs.addTab(param_scroll, "Parameters")

        splitter.addWidget(right_tabs)
        splitter.setSizes([250, 910, 300])

    def _build_parameter_groups(self, parent_layout: QVBoxLayout) -> None:
        schema = self._profile.config_schema
        groups = getattr(schema, "groups", ())
        grouped_keys: set[str] = set()
        for group in groups:
            box = QGroupBox(group.label)
            form = QFormLayout(box)
            for field_spec in schema.fields_by_ui_group.get(group.id, ()):
                grouped_keys.add(field_spec.key)
                self._add_param_row(form, field_spec)
            parent_layout.addWidget(box)

        ungrouped = [
            spec
            for spec in getattr(schema, "fields", ())
            if spec.key not in grouped_keys
        ]
        if ungrouped:
            box = QGroupBox("Parameters")
            form = QFormLayout(box)
            for field_spec in ungrouped:
                self._add_param_row(form, field_spec)
            parent_layout.addWidget(box)

    def _add_param_row(self, form: QFormLayout, spec: ConfigFieldSpec) -> None:
        self._param_specs[spec.key] = spec
        value = spec.default
        if isinstance(value, bool):
            widget = QCheckBox(spec.label)
            widget.setChecked(value)
            if spec.help:
                widget.setToolTip(spec.help)
            form.addRow(widget)
        elif isinstance(value, int):
            widget = QSpinBox()
            lo = int(spec.min) if spec.min is not None else -1000000
            hi = int(spec.max) if spec.max is not None else 1000000
            widget.setRange(lo, hi)
            if spec.step is not None:
                widget.setSingleStep(int(spec.step))
            widget.setValue(value)
            if spec.help:
                widget.setToolTip(spec.help)
            form.addRow(f"{spec.label}:", widget)
        elif isinstance(value, float):
            widget = QDoubleSpinBox()
            lo = float(spec.min) if spec.min is not None else -1e9
            hi = float(spec.max) if spec.max is not None else 1e9
            widget.setRange(lo, hi)
            if spec.step is not None:
                widget.setSingleStep(float(spec.step))
            widget.setValue(value)
            if spec.help:
                widget.setToolTip(spec.help)
            form.addRow(f"{spec.label}:", widget)
        elif spec.choices:
            widget = QComboBox()
            for choice in spec.choices:
                widget.addItem(str(choice), choice)
            idx = widget.findData(value)
            if idx >= 0:
                widget.setCurrentIndex(idx)
            form.addRow(f"{spec.label}:", widget)
        else:
            return
        self._param_widgets[spec.key] = widget
        for attr, key in self._ui.parameter_widget_names.items():
            if key == spec.key:
                setattr(self, attr, widget)

    # ------------------------------------------------------------------ config

    def _active_config(self) -> ConfigValues:
        if self.session is not None:
            return self.session.config
        return self.config

    def _sync_config_to_widgets(self) -> None:
        cfg = self._active_config()
        values = cfg.to_dict()
        for key, widget in self._param_widgets.items():
            if key not in values:
                continue
            val = values[key]
            if isinstance(widget, QCheckBox):
                widget.setChecked(bool(val))
            elif isinstance(widget, QSpinBox):
                widget.setValue(int(val))
            elif isinstance(widget, QDoubleSpinBox):
                widget.setValue(float(val))
            elif isinstance(widget, QComboBox):
                idx = widget.findData(val)
                if idx >= 0:
                    widget.setCurrentIndex(idx)

    def _widgets_to_config(self) -> ConfigValues:
        base = self._active_config()
        updates: dict[str, Any] = {}
        for key, widget in self._param_widgets.items():
            if isinstance(widget, QCheckBox):
                updates[key] = bool(widget.isChecked())
            elif isinstance(widget, QSpinBox):
                updates[key] = int(widget.value())
            elif isinstance(widget, QDoubleSpinBox):
                updates[key] = float(widget.value())
            elif isinstance(widget, QComboBox):
                updates[key] = widget.currentData()
        return base.with_values(updates) if updates else base

    def _apply_widget_config(self) -> ConfigValues:
        cfg = self._widgets_to_config()
        self.config = cfg
        if self.session is not None:
            self.session.config = cfg
        self.editor.config = cfg
        return cfg

    # ------------------------------------------------------------------ state / queue

    def _mark_dirty(self) -> None:
        self._dirty = True
        self._revision += 1
        self._update_save_ui()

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
        dlg = QProgressDialog(
            "Discovering and auto-counting images...", "Cancel", 0, 100, self
        )
        dlg.setWindowTitle("Batch Auto-Count")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.setMinimumDuration(0)
        dlg.show()
        self._progress_dialog = dlg

        worker = BatchWorker(
            folder,
            cfg,
            profile=self._profile,
            discover_fn=self._discover_fn,
        )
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
        folder = QFileDialog.getExistingDirectory(
            self, "Select Microscopy Data Folder"
        )
        if folder:
            self._start_batch_folder(Path(folder))

    def _load_session_object(
        self,
        session: SessionData,
        session_path: Optional[Path] = None,
        dirty: bool = True,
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
            first_included = next(
                (idx for idx, res in enumerate(session.results) if not res.excluded),
                0,
            )
            self.list_images.setCurrentRow(first_included)
        self._update_save_ui()

    def _format_list_row(self, result: ReviewedField) -> str:
        formatter = self._ui.format_list_row
        if callable(formatter):
            return str(formatter(result))
        mark = "\u2713" if getattr(result, "reviewed", False) else "\u25cb"
        return f"{mark} {result.condition} / {result.field_label}"

    def _format_list_tooltip(self, result: ReviewedField) -> str:
        formatter = self._ui.format_list_tooltip
        if callable(formatter):
            return str(formatter(result))
        return f"{result.sample_id} ({result.condition} / {result.field_label})"

    @staticmethod
    def _make_eye_pixmap(excluded: bool) -> QPixmap:
        pixmap = QPixmap(16, 16)
        pixmap.fill(Qt.transparent)
        painter = QPainter(pixmap)
        painter.setRenderHint(QPainter.Antialiasing)
        color = QColor("#d98b8b") if excluded else QColor("#9db4d0")
        painter.setPen(QPen(color, 1.8))
        painter.drawArc(2, 4, 12, 8, 0, 180 * 16)
        painter.drawArc(2, 4, 12, 8, 180 * 16, 180 * 16)
        if excluded:
            painter.drawLine(3, 13, 13, 3)
        else:
            painter.setBrush(QBrush(color))
            painter.drawEllipse(6, 6, 4, 4)
        painter.end()
        return pixmap

    def _apply_list_item_style(
        self, item: QListWidgetItem, result: ReviewedField
    ) -> None:
        excluded = bool(getattr(result, "excluded", False))
        text = self._format_list_row(result)
        if excluded and "(excluded)" not in text:
            text = f"{text} (excluded)"
        item.setText(text)
        item.setToolTip(self._format_list_tooltip(result))
        item.setData(Qt.UserRole + 1, excluded)
        font = item.font()
        font.setStrikeOut(excluded)
        item.setFont(font)
        if excluded:
            item.setForeground(QBrush(QColor("#808080")))
        else:
            item.setForeground(QBrush())
        row_w = QWidget()
        row_w.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        row_lay = QHBoxLayout(row_w)
        row_lay.setContentsMargins(4, 0, 4, 0)
        row_lay.setSpacing(4)
        name = _ElidedLabel(text)
        name.setObjectName("field_name_label")
        name.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        name_font = name.font()
        name_font.setStrikeOut(excluded)
        name.setFont(name_font)
        name.refresh_text()
        if excluded:
            name.setStyleSheet("color: #808080;")
        row_lay.addWidget(name, 1)
        eye = QLabel()
        eye.setObjectName("field_eye_icon")
        eye.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        eye.setPixmap(self._make_eye_pixmap(excluded))
        eye_label = "Photo excluded" if excluded else "Photo included"
        eye.setAccessibleName(eye_label)
        eye.setToolTip(eye_label)
        row_lay.addWidget(eye)
        self.list_images.setItemWidget(item, row_w)

    def _populate_image_list(self) -> None:
        self.list_images.blockSignals(True)
        self.list_images.clear()
        if self.session:
            for result in self.session.results:
                item = QListWidgetItem()
                self.list_images.addItem(item)
                self._apply_list_item_style(item, result)
        self.list_images.blockSignals(False)
        self._update_queue_header()

    def _update_queue_header(self) -> None:
        if not self.session:
            self.lbl_queue.setText("Images (0 / 0 reviewed)")
            return
        included = [r for r in self.session.results if not r.excluded]
        done = sum(1 for r in included if r.reviewed)
        excluded_count = len(self.session.results) - len(included)
        text = f"Images ({done} / {len(included)} reviewed)"
        if excluded_count > 0:
            text += f" \u00b7 {excluded_count} excluded"
        self.lbl_queue.setText(text)

    def _update_current_list_item(self) -> None:
        result = self.current_result()
        if result is None:
            return
        item = self.list_images.item(self.current_index)
        if item is not None:
            self._apply_list_item_style(item, result)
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

    def _stat_row_value(self, result: ReviewedField, spec: UiStatRow) -> Any:
        if spec.source == "uncertain_targets":
            targets = getattr(result, "targets", None)
            if targets is None:
                targets = getattr(result, "parasites", ())
            return sum(
                1
                for target in targets
                if getattr(target, "uncertain", False)
                and not getattr(target, "manual", False)
            )
        stats = getattr(result, "stats", None)
        values = getattr(stats, "values", None)
        if isinstance(values, dict) and spec.count_id in values:
            return values[spec.count_id]
        return getattr(stats, spec.count_id, 0)

    def _refresh_stats_panel(self) -> None:
        result = self.current_result()
        if result is None:
            self.lbl_stats_banner.setText("No field loaded")
            for spec, label in self._stat_rows:
                label.setText(spec.format_template.format(0))
            if not self._stat_rows:
                for label in self._stats_labels.values():
                    label.setText("0")
            self.chk_reviewed.blockSignals(True)
            self.chk_reviewed.setChecked(False)
            self.chk_reviewed.blockSignals(False)
            self.chk_reviewed.setEnabled(False)
            self.act_exclude_photo.setEnabled(False)
            self.act_exclude_photo.setText("Exclude photo")
            self.btn_restore_excluded.setVisible(False)
            return

        formatter = getattr(
            getattr(getattr(self._ui, "overlay", None), "labels", None),
            "format_hud",
            None,
        )
        if callable(formatter):
            try:
                self.lbl_stats_banner.setText(str(formatter(result.stats)))
            except Exception:
                self.lbl_stats_banner.setText("")
        else:
            self.lbl_stats_banner.setText(result.sample_id)

        if self._stat_rows:
            for spec, label in self._stat_rows:
                value = self._stat_row_value(result, spec)
                if value is None:
                    value = 0
                label.setText(spec.format_template.format(value))
        else:
            values = getattr(result.stats, "values", None)
            if isinstance(values, dict):
                for key, val in values.items():
                    label = self._stats_labels.get(key)
                    if label is None:
                        label = QLabel()
                        self._stats_labels[key] = label
                        self._stats_form.addRow(f"{key}:", label)
                    label.setText(
                        f"{val:.2f}" if isinstance(val, float) else str(val)
                    )

        excluded = bool(getattr(result, "excluded", False))
        if excluded:
            banner = self.lbl_stats_banner.text()
            if "Photo excluded" not in banner:
                self.lbl_stats_banner.setText(
                    f"Photo excluded \u2014 {banner}" if banner else "Photo excluded"
                )
        self.act_exclude_photo.setEnabled(True)
        self.act_exclude_photo.setText(
            "Restore photo" if excluded else "Exclude photo"
        )
        self.btn_restore_excluded.setVisible(excluded)
        self.chk_reviewed.setEnabled(not excluded)
        self.chk_reviewed.blockSignals(True)
        self.chk_reviewed.setChecked(bool(result.reviewed))
        self.chk_reviewed.blockSignals(False)
        self._update_current_list_item()

    def _find_next_included(self, start: int, delta: int) -> int:
        if not self.session or not self.session.results or delta == 0:
            return -1
        step = 1 if delta > 0 else -1
        idx = start + step
        while 0 <= idx < len(self.session.results):
            if not self.session.results[idx].excluded:
                return idx
            idx += step
        return -1

    @staticmethod
    def _field_has_review_edits(result: ReviewedField) -> bool:
        state = getattr(result, "review_state", None)
        if state is None:
            return False
        return not state.is_empty() or getattr(state, "pending_edits", 0) > 0

    def _confirm_exclude_field(self, result: ReviewedField) -> bool:
        msg = QMessageBox(self)
        msg.setIcon(QMessageBox.Question)
        msg.setWindowTitle("Exclude photo")
        msg.setText(
            f"Photo {result.sample_id} has review edits.\n"
            "Exclude it from counts and export? Its edits are kept for restore."
        )
        btn_exclude = msg.addButton("Exclude", QMessageBox.AcceptRole)
        msg.addButton("Cancel", QMessageBox.RejectRole)
        msg.exec()
        return msg.clickedButton() is btn_exclude

    def _set_field_excluded(self, row: int, excluded: bool) -> None:
        if not self.session or not (0 <= row < len(self.session.results)):
            return
        result = self.session.results[row]
        excluded = bool(excluded)
        if bool(result.excluded) == excluded:
            return
        if excluded and self._field_has_review_edits(result):
            if not self._confirm_exclude_field(result):
                return
        result.excluded = excluded
        self._mark_dirty()
        item = self.list_images.item(row)
        if item is not None:
            self._apply_list_item_style(item, result)
        self._update_queue_header()
        if row == self.current_index:
            self.editor.refresh_field_exclusion()
            self._refresh_stats_panel()
            if excluded:
                next_row = self._find_next_included(row, 1)
                if next_row < 0:
                    next_row = self._find_next_included(row, -1)
                if next_row >= 0:
                    self.list_images.setCurrentRow(next_row)

    def _on_toggle_exclude_current(self) -> None:
        result = self.current_result()
        if result is None:
            return
        self._set_field_excluded(self.current_index, not result.excluded)

    def _on_image_list_context_menu(self, pos: Any) -> None:
        item = self.list_images.itemAt(pos)
        if item is None or not self.session:
            return
        row = self.list_images.row(item)
        if not (0 <= row < len(self.session.results)):
            return
        self.list_images.setCurrentRow(row)
        result = self.session.results[row]
        menu = QMenu(self)
        label = "Restore photo" if result.excluded else "Exclude photo"
        act = menu.addAction(label)
        act.triggered.connect(
            lambda _checked=False, r=row, exc=not result.excluded: self._set_field_excluded(
                r, exc
            )
        )
        menu.exec(self.list_images.viewport().mapToGlobal(pos))

    def _step_image(self, delta: int) -> None:
        if not self.session or not self.session.results:
            return
        row = self._find_next_included(self.current_index, delta)
        if row >= 0 and row != self.current_index:
            self.list_images.setCurrentRow(row)

    def _on_toggle_reviewed(self) -> None:
        result = self.current_result()
        if result is None or result.excluded:
            return
        result.reviewed = self.chk_reviewed.isChecked()
        self._mark_dirty()
        self._update_current_list_item()

    def _on_mark_reviewed_and_next(self) -> None:
        result = self.current_result()
        if result is None:
            return
        if result.excluded:
            self.status_bar.showMessage(
                "Photo excluded; restore it to mark it reviewed."
            )
            return
        result.reviewed = True
        self.chk_reviewed.blockSignals(True)
        self.chk_reviewed.setChecked(True)
        self.chk_reviewed.blockSignals(False)
        self._mark_dirty()
        self._update_current_list_item()
        self._step_image(1)

    def _on_relink_current(self) -> None:
        self.editor.relink_current()
        self._refresh_stats_panel()

    def _on_redetect_current(self) -> None:
        self._redetect_current(force_hosts=True, force_targets=True)

    def _redetect_current(
        self, *, force_hosts: bool = False, force_targets: bool = False
    ) -> None:
        result = self.current_result()
        if result is None:
            return
        if result.excluded:
            self.status_bar.showMessage("Photo excluded; restore it to edit.")
            return
        if self.editor.is_interaction_blocked():
            return
        old_cfg = result.applied_config or self._active_config()
        new_cfg = self._widgets_to_config()
        stage_changes = self._profile.config_schema.changed_stages(old_cfg, new_cfg)
        host_changed = bool(stage_changes.get("host_detection", False))
        target_changed = bool(
            stage_changes.get("target_detection", False)
            or stage_changes.get("target_classification", False)
        )
        assoc_changed = bool(stage_changes.get("association", False))
        run_hosts = force_hosts or host_changed
        run_targets = force_targets or target_changed

        stages = None
        if run_hosts or run_targets:
            selected: Optional[list[str]] = None
            if not (run_hosts and run_targets):
                ids = [
                    spec.id
                    for spec in self._profile.stages
                    if (run_hosts and "host" in spec.id)
                    or (run_targets and "target" in spec.id)
                ]
                selected = ids or None
            try:
                stages = detect_image_stages(
                    result.image_set,
                    self._profile,
                    new_cfg,
                    stages=selected,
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
                fresh_nuclei=stages.hosts if stages is not None and run_hosts else None,
                fresh_border_nuclei=(
                    stages.border_hosts if stages is not None and run_hosts else None
                ),
                fresh_nuclei_labels=(
                    stages.host_labels if stages is not None and run_hosts else None
                ),
                fresh_parasites=(
                    stages.targets if stages is not None and run_targets else None
                ),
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

        if host_changed or target_changed or assoc_changed:
            self._mark_dirty()
        self._refresh_stats_panel()
        ran = [
            name
            for name, flag in (("hosts", run_hosts), ("targets", run_targets), ("association", True))
            if flag
        ]
        if not run_hosts and not run_targets and not assoc_changed:
            self.status_bar.showMessage(
                f"Parameters unchanged; recalculated association for {result.sample_id} (locks & edits preserved)."
            )
        else:
            self.status_bar.showMessage(
                f"Updated {' + '.join(ran)} for {result.sample_id} (locks & edits preserved)."
            )

    # ------------------------------------------------------------------ persistence

    def _update_save_ui(self) -> None:
        has_session = self.session is not None
        if hasattr(self, "act_save"):
            self.act_save.setEnabled(has_session)
            if has_session and self._dirty:
                self.act_save.setText("Save *")
            else:
                self.act_save.setText("Save")
        if hasattr(self, "act_save_as"):
            self.act_save_as.setEnabled(has_session)
        base_title = self._branding.get("window_title", "Biocounter")
        if has_session and self._session_path is not None:
            title = f"{base_title} - {self._session_path.name}"
        else:
            title = base_title
        if has_session and self._dirty:
            title = f"* {title}"
        self.setWindowTitle(title)

    def _autosave_path_for(self, session_path: Optional[Path]) -> Path:
        if session_path is not None:
            return session_path.with_name(f"{session_path.stem}.autosave.json")
        autosave_name = self._branding.get(
            "autosave_file", "biocounter_autosave.json"
        )
        if self._autosave_dir is not None:
            return self._autosave_dir / autosave_name
        app_data = QStandardPaths.writableLocation(QStandardPaths.AppDataLocation)
        base = Path(app_data) if app_data else Path.home() / ".biocounter"
        return base / autosave_name

    def _get_autosave_path(self) -> Path:
        return self._autosave_path_for(self._session_path)

    @staticmethod
    def _remove_sidecar(path: Optional[Path]) -> None:
        if path is None:
            return
        try:
            if path.exists():
                path.unlink()
        except OSError:
            pass

    def _on_autosave(self) -> Optional[Path]:
        if not self.session or not self.session.results or not self._dirty:
            return None
        target = self._get_autosave_path()
        if self._autosaved_revision == self._revision and target.exists():
            return None
        try:
            self.session.config = self._active_config()
            self.session.display_settings = self.editor.display_settings_dict()
            self.session.field_views = self.editor.field_views_dict()
            target.parent.mkdir(parents=True, exist_ok=True)
            save_session(self.session, target, self._profile)
            self._autosaved_revision = self._revision
            ts = datetime.now().strftime("%H:%M")
            self.status_bar.showMessage(f"Auto-saved at {ts} \u2192 {target.name}")
            return target
        except Exception as exc:
            self.status_bar.showMessage(f"Auto-save failed: {exc}")
            return None

    def _save_session_to(
        self,
        candidate: Path,
        *,
        previous_autosave: Optional[Path] = None,
    ) -> bool:
        if not self.session:
            return False
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before saving.",
            )
            self.status_bar.showMessage("Cannot save while a background task is running.")
            return False
        try:
            self.session.config = self._active_config()
            self.session.display_settings = self.editor.display_settings_dict()
            self.session.field_views = self.editor.field_views_dict()
            save_session(self.session, candidate, self._profile)
        except Exception as exc:
            QMessageBox.critical(
                self,
                "Save Session Error",
                f"Could not save session to:\n{candidate}\n\n{exc}",
            )
            return False
        unnamed_autosave = self._autosave_path_for(None)
        new_autosave = self._autosave_path_for(candidate)
        self._session_path = candidate
        self._dirty = False
        self._autosaved_revision = self._revision
        self._autosave_timer.start()
        self._remove_sidecar(new_autosave)
        if previous_autosave is not None and previous_autosave != new_autosave:
            self._remove_sidecar(previous_autosave)
        if unnamed_autosave != new_autosave:
            self._remove_sidecar(unnamed_autosave)
        self._update_save_ui()
        ts = datetime.now().strftime("%H:%M")
        self.status_bar.showMessage(f"Session saved: {self._session_path} \u00b7 {ts}")
        return True

    def _save_session_dialog(self) -> bool:
        if not self.session:
            return True
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before saving.",
            )
            self.status_bar.showMessage("Cannot save while a background task is running.")
            return False
        session_name = self._branding.get(
            "session_file", "biocounter_session.json"
        )
        if self._session_path is not None:
            default_name = str(self._session_path)
        elif self.session.root_dir:
            default_name = str(Path(self.session.root_dir) / session_name)
        else:
            default_name = session_name
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Verification Session", default_name, "JSON Files (*.json)"
        )
        if not path:
            return False
        previous_autosave = self._get_autosave_path()
        return self._save_session_to(
            Path(path),
            previous_autosave=previous_autosave,
        )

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
            if self._session_path is not None:
                return self._save_session_to(self._session_path)
            return self._save_session_dialog()
        return True

    def _on_save_session(self) -> None:
        if not self.session:
            return
        if self._session_path is not None:
            self._save_session_to(self._session_path)
        else:
            self._save_session_dialog()

    def _on_save_session_as(self) -> None:
        if not self.session:
            return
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
                sess = load_session(p, self._profile)
                self._load_session_object(sess, session_path=p, dirty=False)
                self.status_bar.showMessage(
                    f"Loaded session ({len(sess.results)} images) from {p}"
                )
            except Exception as exc:
                QMessageBox.critical(self, "Load Session Error", str(exc))

    def _has_current_autosave(self) -> bool:
        return (
            self._autosaved_revision == self._revision
            and self._get_autosave_path().exists()
        )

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
        config_name = self._branding.get("config_file", "biocounter_config.json")
        path, _ = QFileDialog.getSaveFileName(
            self, "Save Detection Config", config_name, "JSON Files (*.json)"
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
                self.config = load_config_file(path, self._profile.config_schema)
                self._sync_config_to_widgets()
                if self.session is None:
                    self.editor.config = self.config
                self.status_bar.showMessage(f"Loaded config from {path}")
            except Exception as exc:
                QMessageBox.critical(self, "Load Config Error", str(exc))

    def _on_export_excel(self) -> None:
        if not self.session or not self.session.results:
            QMessageBox.information(
                self, "Export Excel", "Load or analyze a folder first."
            )
            return
        if self._worker_is_active():
            QMessageBox.information(
                self,
                "Task in Progress",
                "A batch or export is already running. Wait for it to finish before starting another.",
            )
            self.status_bar.showMessage("A background task is already running.")
            return
        included = [r for r in self.session.results if not r.excluded]
        if not included:
            QMessageBox.information(
                self, "Export Excel", "No included photos to export"
            )
            return
        excel_name = self._branding.get("excel_file", "biocounter_results.xlsx")
        path, _ = QFileDialog.getSaveFileName(
            self, "Export Results to Excel", excel_name, "Excel Files (*.xlsx)"
        )
        if not path:
            return
        ans = QMessageBox.question(
            self,
            "Embed Images?",
            "Embed side-by-side Original + Annotated images inside the Excel sheets?\n\n"
            "Click Yes for full visual report, or No for fast lightweight tables only.",
            QMessageBox.Yes | QMessageBox.No,
            QMessageBox.Yes,
        )
        embed = ans == QMessageBox.Yes
        snapshot = copy.deepcopy(included)

        dlg = QProgressDialog("Generating Excel workbook...", None, 0, 0, self)
        dlg.setWindowTitle("Exporting Excel")
        dlg.setWindowModality(Qt.WindowModal)
        dlg.show()
        self._progress_dialog = dlg

        worker = ExcelExportWorker(
            snapshot,
            Path(path),
            embed_images=embed,
            config=self._active_config(),
            profile=self._profile,
        )
        self._worker = worker

        def _done(out_path: str) -> None:
            if worker is not self._worker:
                return
            self._close_progress_dialog()
            QMessageBox.information(
                self, "Export Complete", f"Saved Excel workbook to:\n{out_path}"
            )

        def _fail(msg: str) -> None:
            if worker is not self._worker:
                return
            self._close_progress_dialog()
            QMessageBox.critical(self, "Export Error", msg)

        worker.finished_export.connect(_done)
        worker.failed.connect(_fail)
        worker.finished.connect(self._on_worker_finished)
        worker.start()


def run_gui(
    profile: ReviewProfile,
    discover_fn: Callable[[Path], Iterable[ImageSet]],
    argv: Optional[list[str]] = None,
) -> int:
    """Launch the Biocounter Qt desktop application for the given profile."""
    args = list(sys.argv if argv is None else argv)
    app = QApplication(args)
    initial_dir = Path(args[1]) if len(args) > 1 else None
    win = BiocounterMainWindow(
        initial_dir=initial_dir,
        profile=profile,
        discover_fn=discover_fn,
    )
    win.show()
    return int(app.exec())
