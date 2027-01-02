"""Embedded radial contour review editor.

The editor owns the canvas, review toolbar, display gains, inspector and the
per-field review edit commands.  Workspace loading/saving, the image queue,
autosave, export, workers and detection parameters belong to the surrounding
application window.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional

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

from ..core.api import (
    ConfigValues,
    HostObject,
    apply_channel_color,
    format_channel_tooltip,
    detect_image_stages,
    load_rgb_image,
    make_merged_rgb,
    field_view_key,
)
from ..review.api import (
    ReviewedField,
    ReviewProfile,
    ReviewService,
    ReviewState,
    SessionData,
    UiToolLabel,
    review_nuclei,
)
from .channels import (
    channel_scopes,
    default_channel_scope,
    display_channel_scopes,
    scope_allows_action,
    scope_allows_kind,
    scope_is_combined,
    scope_is_host,
    scope_role,
    scope_with_role,
)
from .keymap import KEYS, mnemonic, sequences, shortcut_for, with_key
from .canvas import ContourCanvas
from .display import ChannelDisplaySettings, IlluminationCache, apply_display_pipeline
from .display_popover import ChannelDisplayButton, ChannelDisplayPopover

# Shortcut commands that act on the whole lasso group instead of the selection.
_GROUP_KEY_COMMANDS = frozenset(
    {"assign", "unassign", "exclude", "discard", "lock", "delete"}
)
_STATIC_BATCH_COMMANDS = frozenset(
    {
        "assign",
        "unassign",
        "exclude",
        "lock",
        "lock_geometry",
        "discard",
        "delete",
    }
)

AUTO_RECALC_RETRY_MS = 250



def _tool_pair(entry: Any, fallback: str) -> tuple[str, str]:
    if isinstance(entry, UiToolLabel):
        return entry.label, entry.hint
    if isinstance(entry, tuple) and len(entry) >= 2:
        return str(entry[0]), str(entry[1])
    return fallback, ""


def _apply_gain(image: np.ndarray, gain: float) -> np.ndarray:
    if abs(gain - 1.0) < 0.01:
        return image
    return np.clip(image.astype(np.float32) * gain, 0, 255).astype(np.uint8)


class ReviewEditor(QWidget):
    """Embedded radial contour and review editor for one session."""

    field_edited = Signal()

    @property
    def config(self) -> ConfigValues:
        service_config = self._service.config
        if service_config is not None:
            return service_config
        return ConfigValues.defaults(self._profile.config_schema)

    @config.setter
    def config(self, value: ConfigValues) -> None:
        self._service.set_config(value)

    def _detect_stages(
        self,
        image_set: Any,
        config: ConfigValues,
        *,
        host_stages: bool,
        target_stages: bool,
        expected_shape: Optional[tuple[int, int]],
    ) -> Any:
        stages: Optional[list[str]] = None
        if not (host_stages and target_stages):
            selected = [
                spec.id
                for spec in self._profile.stages
                if (host_stages and "host" in spec.id)
                or (target_stages and "target" in spec.id)
            ]
            stages = selected or None
        return detect_image_stages(
            image_set,
            self._profile,
            config,
            stages=stages,
            expected_shape=expected_shape,
        )

    def __init__(
        self,
        status: QStatusBar,
        parent: Optional[QWidget] = None,
        *,
        profile: ReviewProfile,
        parameter_config: Optional[Callable[[], ConfigValues]] = None,
    ) -> None:
        super().__init__(parent)
        self.status = status
        self._profile = profile
        self._ui = profile.ui
        self._service = ReviewService(
            profile,
            ConfigValues.defaults(profile.config_schema),
            detector=self._detect_stages,
        )
        self._parameter_config = parameter_config
        self.results: list[ReviewedField] = []
        self._channels: dict[str, np.ndarray] = {}
        # Per field index: (labels, config, reasons); stale once either changes.
        self._host_review: dict[int, tuple[Any, ConfigValues, dict[int, str]]] = {}
        self.current_index = -1
        self._auto_enabled = True
        self._tool = "review"
        self._scope = default_channel_scope(self._ui)
        self._switching_field = False
        self._last_selection_key: Optional[
            tuple[str, tuple[tuple[str, int], ...]]
        ] = None
        self._stopped = False
        self._field_excluded = False
        self._display_settings: dict[str, ChannelDisplaySettings] = {}
        self._illum_cache = IlluminationCache()
        self._display_buttons: dict[str, ChannelDisplayButton] = {}
        self._display_popovers: dict[str, ChannelDisplayPopover] = {}
        self._display_overlay: Optional[QWidget] = None
        self._field_views: dict[str, dict[str, float]] = {}
        self._session_field_views: dict[str, dict[str, float]] = {}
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

    def _ordered_channel_specs(self) -> tuple[Any, ...]:
        return tuple(sorted(self._profile.channels, key=lambda spec: spec.order))

    def _channel_labels(self) -> dict[str, str]:
        labels = dict(self._ui.channel_labels)
        if labels:
            return labels
        fallback: dict[str, str] = {}
        for spec in self._ordered_channel_specs():
            role = getattr(spec, "role", None)
            scope = scope_with_role(role, self._ui) if role else ""
            if not scope:
                scope = spec.id
            fallback[scope] = spec.label or spec.id
        combined = scope_with_role("combined", self._ui)
        if combined:
            fallback[combined] = "Combined"
        return fallback

    def _channel_keys(self) -> tuple[tuple[str, str], ...]:
        scopes = list(channel_scopes(self._ui))
        if not scopes:
            for spec in self._ordered_channel_specs():
                role = getattr(spec, "role", None)
                scope = scope_with_role(role, self._ui) if role else ""
                scope = scope or spec.id
                if scope and scope not in scopes:
                    scopes.append(scope)
            combined = scope_with_role("combined", self._ui)
            if combined and combined not in scopes:
                scopes.append(combined)
        return tuple(
            (KEYS.get(f"view_{i}", str(i)), scope) for i, scope in enumerate(scopes, 1)
        )

    def _host_scope(self) -> str:
        return scope_with_role("host", self._ui)

    def _target_scope(self) -> str:
        return scope_with_role("target", self._ui)

    def _combined_scope(self) -> str:
        return scope_with_role("combined", self._ui)

    def _spec_for_role(self, role: str) -> Any:
        for spec in self._ordered_channel_specs():
            if getattr(spec, "role", None) == role:
                return spec
        return None

    def _spec_for_scope(self, scope: str) -> Any:
        role = scope_role(scope, self._ui)
        if role in ("host", "target"):
            return self._spec_for_role(role)
        return None

    def _channel_color_for_scope(
        self, scope: str
    ) -> Optional[tuple[int, int, int]]:
        spec = self._spec_for_scope(scope)
        return getattr(spec, "color", None) if spec is not None else None

    def _channel_tooltips(self) -> dict[str, str]:
        tips = dict(self._ui.channel_tooltips)
        labels = self._channel_labels()
        for _, scope in self._channel_keys():
            if scope in tips:
                continue
            spec = self._spec_for_scope(scope)
            if spec is not None:
                tips[scope] = format_channel_tooltip(
                    labels.get(scope, scope), spec
                )
            elif scope_is_combined(scope, self._ui):
                tips[scope] = (
                    f"{labels.get(scope, 'Combined')} "
                    f"({labels.get(self._host_scope(), 'host')} + "
                    f"{labels.get(self._target_scope(), 'target')})"
                )
            else:
                tips[scope] = labels.get(scope, scope)
        return tips

    def _channel_switch_hint(self) -> str:
        keys = [key for key, _ in self._channel_keys()]
        if len(keys) > 1:
            return f"{', '.join(keys[:-1])} or {keys[-1]}"
        return keys[0] if keys else ""

    def _format_stats_summary(self, stats: Any) -> str:
        formatter = getattr(
            getattr(getattr(self._ui, "overlay", None), "labels", None),
            "format_hud",
            None,
        )
        if callable(formatter):
            try:
                return str(formatter(stats))
            except Exception:
                pass
        values = getattr(stats, "values", None)
        if isinstance(values, dict) and values:
            return " | ".join(f"{k}: {v}" for k, v in values.items())
        return ""

    def _is_batch_command(self, command: str) -> bool:
        return command in _STATIC_BATCH_COMMANDS or command.startswith("reclassify_")

    def _build_ui(self) -> None:
        self.act_fit = QAction("Fit view", self)
        self.act_fit.setObjectName("review_action_fit")
        self.act_fit.setShortcutContext(Qt.WindowShortcut)

        self.act_fit_actual = QAction("Actual size 1:1", self)
        self.act_fit_actual.setObjectName("review_action_one_to_one")
        self.act_fit_actual.setShortcutContext(Qt.WindowShortcut)

        self.act_review = QAction("Review mode", self)
        self.act_review.setObjectName("review_action_review")
        self.act_review.setShortcutContext(Qt.WindowShortcut)

        self.act_contour = QAction("Contours", self)
        self.act_contour.setObjectName("review_action_contour")
        self.act_contour.setShortcutContext(Qt.WindowShortcut)

        self.act_recalculate = QAction("Recalculate", self)
        self.act_recalculate.setObjectName("review_action_recalculate")
        self.act_recalculate.setShortcutContext(Qt.WindowShortcut)

        self.act_undo = QAction("Undo", self)
        self.act_undo.setObjectName("review_action_undo")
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

        ch_labels = self._channel_labels()
        ch_tooltips = self._channel_tooltips()
        display_bar = QHBoxLayout()
        display_bar.setContentsMargins(4, 3, 4, 3)
        display_bar.setSpacing(6)
        display_bar.addWidget(QLabel("View:", self))
        self.cmb_channel = QComboBox(self)
        self.cmb_channel.setObjectName("review_channel")
        for scope in display_channel_scopes(self._ui):
            label = ch_labels.get(scope, scope)
            self.cmb_channel.addItem(label)
            row = self.cmb_channel.count() - 1
            self.cmb_channel.setItemData(row, scope, Qt.UserRole)
            self.cmb_channel.setItemData(
                row, ch_tooltips.get(scope, label), Qt.ToolTipRole
            )
        display_bar.addWidget(self.cmb_channel)
        display_bar.addStretch(1)
        root.addLayout(display_bar)

        review_bar = QHBoxLayout()
        review_bar.setContentsMargins(4, 0, 4, 3)
        review_bar.setSpacing(6)

        # Texts and tooltips that name a key are set by apply_keys().
        self.btn_recalculate = self._make_button("Recalculate", "review_recalculate")
        self.btn_undo = self._make_button("Undo", "review_undo")
        self.btn_auto = self._make_button(
            "Auto recalculate",
            "review_auto",
            checkable=True,
            checked=True,
            tooltip=(
                "Auto recalculate after every edit; waits for gestures, "
                "menus/modals, and inactive fields"
            ),
        )
        review_bar.addWidget(self.btn_recalculate)
        review_bar.addWidget(self.btn_undo)
        review_bar.addWidget(self.btn_auto)
        review_bar.addStretch(1)

        self.btn_links = self._make_button(
            "Links", "review_links", checkable=True, checked=True
        )
        self.btn_mask = self._make_button(
            "Segmented border",
            "review_mask",
            checkable=True,
            checked=False,
            tooltip="Show or hide exact segmented host border",
        )
        self.btn_fit = self._make_button("Fit", "review_fit")
        self.btn_one_to_one = self._make_button("1:1", "review_one_to_one")
        self.btn_inspector = self._make_button(
            "Inspector",
            "review_inspector_toggle",
            checkable=True,
            checked=False,
            tooltip="Show or hide the review inspector panel",
        )
        for btn in (
            self.btn_links,
            self.btn_mask,
            self.btn_fit,
            self.btn_one_to_one,
            self.btn_inspector,
        ):
            review_bar.addWidget(btn)
        self.act_links = QAction(self)
        self.act_links.setObjectName("review_action_links")
        self.act_links.setShortcutContext(Qt.WindowShortcut)
        self.act_links.triggered.connect(
            lambda: self.btn_links.toggle() if self.btn_links.isEnabled() else None
        )
        self.addAction(self.act_links)
        self.act_mask = QAction(self)
        self.act_mask.setObjectName("review_action_mask")
        self.act_mask.triggered.connect(
            lambda: self.btn_mask.toggle() if self.btn_mask.isEnabled() else None
        )
        self.addAction(self.act_mask)
        root.addLayout(review_bar)

        self.lbl_tool_target = QLabel(self)
        self.lbl_tool_target.setObjectName("review_tool_target")
        self.lbl_tool_target.setTextFormat(Qt.PlainText)
        self.lbl_tool_target.setContentsMargins(6, 2, 6, 2)
        self.lbl_tool_target.setSizePolicy(QSizePolicy.Ignored, QSizePolicy.Fixed)
        self.lbl_tool_target.setStyleSheet("font-size: 11px; color: #9db4d0;")
        root.addWidget(self.lbl_tool_target)
        self.lbl_lasso_count = QLabel("", self)
        self.lbl_lasso_count.setObjectName("review_lasso_count")
        self.lbl_lasso_count.setTextFormat(Qt.PlainText)
        self.lbl_lasso_count.setStyleSheet("padding: 3px 8px;")
        self.lbl_lasso_count.setVisible(False)
        root.addWidget(self.lbl_lasso_count)

        splitter = QSplitter(Qt.Horizontal, self)
        self.canvas = ContourCanvas(splitter, ui_metadata=self._ui)
        self.canvas.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)
        splitter.addWidget(self.canvas)

        self.inspector = self._build_inspector()
        splitter.addWidget(self.inspector)
        splitter.setStretchFactor(0, 4)
        splitter.setStretchFactor(1, 1)
        root.addWidget(splitter, 1)

        self.hint_label = QLabel(self.canvas.viewport())
        self.hint_label.setObjectName("review_hint")
        self.hint_label.setTextFormat(Qt.RichText)
        self.hint_label.setAlignment(Qt.AlignHCenter | Qt.AlignVCenter)
        self.hint_label.setTextInteractionFlags(Qt.NoTextInteraction)
        self.hint_label.setFocusPolicy(Qt.NoFocus)
        self.hint_label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        if self._ui.hint_details:
            self.hint_label.setToolTip(self._ui.hint_details)
        self.hint_label.setStyleSheet(
            "QLabel#review_hint {"
            " background-color: rgba(0, 0, 0, 150); color: #f0f3f8;"
            " border-radius: 4px; padding: 3px 9px;"
            "}"
        )
        self.canvas.viewport().installEventFilter(self)
        self.hint_label.installEventFilter(self)
        self.inspector.hide()
        self._build_display_controls()
        self._reposition_hint()
        self._reposition_display_overlay()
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

    def _channel_id_for_role(self, role: str) -> str:
        spec = self._spec_for_role(role)
        return str(spec.id) if spec is not None else ""

    def _build_display_controls(self) -> None:
        viewport = self.canvas.viewport()
        overlay = QWidget(viewport)
        overlay.setObjectName("review_display_overlay")
        layout = QHBoxLayout(overlay)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)

        ch_labels = self._channel_labels()
        key_by_scope = {scope: key for key, scope in self._channel_keys()}

        role_scopes = (
            ("host", self._host_scope()),
            ("target", self._target_scope()),
        )
        for idx, (role, scope) in enumerate(role_scopes):
            if not scope:
                continue
            ch_id = self._channel_id_for_role(role) or scope
            key_label = key_by_scope.get(scope, str(idx + 1))
            display_label = ch_labels.get(scope, scope)
            btn = ChannelDisplayButton(ch_id, key_label, display_label, overlay)
            popover = ChannelDisplayPopover(ch_id, display_label, btn, self)
            popover.settingsChanged.connect(
                lambda settings, cid=ch_id: self._on_display_settings_changed(
                    cid, settings
                )
            )
            popover.openRequested.connect(
                lambda pin, cid=ch_id: self.show_display_popover(cid, pin=pin)
            )
            layout.addWidget(btn)
            self._display_buttons[ch_id] = btn
            self._display_popovers[ch_id] = popover
            self._display_settings[ch_id] = ChannelDisplaySettings()

        overlay.adjustSize()
        overlay.installEventFilter(self)
        overlay.show()
        self._display_overlay = overlay

    def _reposition_display_overlay(self) -> None:
        overlay = getattr(self, "_display_overlay", None)
        viewport = getattr(getattr(self, "canvas", None), "viewport", lambda: None)()
        if overlay is None or viewport is None or viewport.width() <= 0:
            return
        overlay.adjustSize()
        overlay.move(8, max(0, viewport.height() - overlay.height() - 8))
        for pop in self._display_popovers.values():
            if pop.isVisible():
                pop.position_near_button()

    def display_settings_dict(self) -> dict[str, dict[str, float]]:
        return {
            cid: settings.to_dict()
            for cid, settings in self._display_settings.items()
        }

    def get_display_settings(self, channel_id: str) -> ChannelDisplaySettings:
        return self._display_settings.get(channel_id, ChannelDisplaySettings())

    def set_display_settings(
        self, channel_id: str, settings: ChannelDisplaySettings
    ) -> None:
        self._display_settings[channel_id] = settings
        pop = self._display_popovers.get(channel_id)
        if pop is not None:
            pop.set_settings(settings, emit=False)
        btn = self._display_buttons.get(channel_id)
        if btn is not None:
            btn.set_modified(not settings.is_neutral())
        self._update_canvas_image(fit=False)

    def show_display_popover(self, channel_id: str, *, pin: bool = False) -> None:
        pop = self._display_popovers.get(channel_id)
        if pop is not None:
            for cid, other in self._display_popovers.items():
                if cid != channel_id and other.isVisible():
                    other.hide_popover(unpin=True)
            pop.show_popover(pin=pin)

    def hide_display_popover(self, channel_id: Optional[str] = None) -> None:
        if channel_id is not None:
            pop = self._display_popovers.get(channel_id)
            if pop is not None:
                pop.hide_popover(unpin=True)
            return
        for pop in self._display_popovers.values():
            pop.hide_popover(unpin=True)

    def _on_display_settings_changed(
        self, channel_id: str, settings: ChannelDisplaySettings
    ) -> None:
        self._display_settings[channel_id] = settings
        self._update_canvas_image(fit=False)

    def eventFilter(self, watched, event) -> bool:
        label = getattr(self, "hint_label", None)
        overlay = getattr(self, "_display_overlay", None)
        if label is not None:
            if watched is label.parentWidget() and event.type() in (
                QEvent.Resize,
                QEvent.Show,
            ):
                self._reposition_hint()
                self._reposition_display_overlay()
            elif watched is label and event.type() == QEvent.Move:
                # QGraphicsView scrolls its viewport's children with the image.
                self._anchor_hint(label)
        if overlay is not None and watched is overlay and event.type() == QEvent.Move:
            self._reposition_display_overlay()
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

        self.lbl_provenance = QLabel(self._ui.provenance_text, panel)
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
            "Auto recalc runs after every edit and waits for gestures, "
            "open menus/modals, and inactive fields.",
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
        self.cmb_channel.currentIndexChanged.connect(self._on_channel_index_changed)

        self._channel_actions: list[QAction] = []
        for _key, channel in self._channel_keys():
            action = QAction(self)
            action.setShortcutContext(Qt.WindowShortcut)
            action.triggered.connect(
                lambda _checked=False, value=channel: self._select_channel_scope(value)
            )
            self.addAction(action)
            self._channel_actions.append(action)

        shortcuts: list[tuple[str, str]] = [
            (f"add_target_{i}", f"tool:add_{class_id}")
            for i, class_id in enumerate(self._ui.classes, 1)
            if f"add_target_{i}" in KEYS
        ]
        shortcuts.extend(
            [
                ("assign", "tool:assign"),
                ("unassign", "unassign"),
                ("exclude", "exclude"),
                ("discard", "discard"),
                ("lock", "lock"),
                ("delete", "delete"),
                ("split_cluster", "split_cluster"),
                ("merge_clusters", "merge_clusters"),
            ]
        )
        self._key_actions: list[tuple[QAction, str]] = [
            (self.act_fit, "fit"),
            (self.act_fit_actual, "one_to_one"),
            (self.act_review, "review"),
            (self.act_contour, "nuclei"),
            (self.act_recalculate, "recalculate"),
            (self.act_undo, "undo"),
            (self.act_links, "links"),
        ]
        for action_id, command in shortcuts:
            action = QAction(self)
            self._key_actions.append((action, action_id))
            action.setShortcutContext(Qt.WindowShortcut)
            action.triggered.connect(
                lambda _checked=False, cmd=command: self._dispatch(cmd)
            )
            self.addAction(action)
        self.apply_keys()

    def apply_keys(self) -> None:
        """Show and bind the current keys of :mod:`.keymap`."""
        for action, action_id in self._key_actions:
            action.setShortcuts(sequences(action_id))
        ch_labels = self._channel_labels()
        channel_tips = []
        for i, (action, (key, channel)) in enumerate(
            zip(self._channel_actions, self._channel_keys()), 1
        ):
            label = ch_labels.get(channel, channel)
            rebindable = f"view_{i}" in KEYS
            action.setShortcuts(
                sequences(f"view_{i}") if rebindable else [QKeySequence(key)]
            )
            action.setText(f"{label} ({key})" if key else label)
            channel_tips.append(f"{key} · {label}" if key else label)
        self.cmb_channel.setToolTip(" | ".join(channel_tips))

        self.act_fit.setText(mnemonic("Fit view", "fit"))
        self.act_recalculate.setText(mnemonic("Recalculate", "recalculate"))
        self.btn_recalculate.setText(mnemonic("Recalculate", "recalculate"))
        self.btn_links.setText(mnemonic("Links", "links"))
        self.btn_fit.setText(mnemonic("Fit", "fit"))
        self.btn_undo.setText(with_key("Undo", "undo"))
        for button, tip, action_id in (
            (
                self.btn_recalculate,
                "Recalculate associations/statistics for the current field",
                "recalculate",
            ),
            (self.btn_undo, "Undoes the last change in this field", "undo"),
            (self.btn_links, "Show or hide association links", "links"),
            (self.btn_fit, "Fit view", "fit"),
            (self.btn_one_to_one, "Actual size 1:1", "one_to_one"),
        ):
            button.setToolTip(with_key(tip, action_id))
        self.hint_label.setText(
            self._ui.hint_text.format_map({a: k or "—" for a, k in KEYS.items()})
        )
        self._reposition_hint()
        self._sync_selection_label(force=True)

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
            self._schedule_auto(0)

    # -------------------------------------------------------------- loading

    def _field_config(self, result: ReviewedField) -> ConfigValues:
        """Return the config that currently governs one field."""
        if result.applied_config is not None:
            return result.applied_config
        return self.config

    def _lasso_config(self, result: ReviewedField) -> ConfigValues:
        """Return the live Parameters panel config for lasso actions."""
        if self._parameter_config is not None:
            return self._parameter_config()
        return self._field_config(result)

    def _state_for(self, result: ReviewedField) -> ReviewState:
        """Return the field's review state, creating it only for a real edit."""
        return self._service.state_for(result)

    def _pending(self, result: ReviewedField) -> int:
        return self._service.pending(result)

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
            self.results = list(session.results)
            self._channels = {}
            self._host_review = {}
            self._illum_cache.clear()
            self._service.reset_undo()
            self._service.set_config(session.config)
            raw_display = getattr(session, "display_settings", None) or {}
            for ch_id in self._display_buttons:
                parsed = ChannelDisplaySettings.from_dict(raw_display.get(ch_id))
                self._display_settings[ch_id] = parsed
                pop = self._display_popovers.get(ch_id)
                if pop is not None:
                    pop.set_settings(parsed, emit=False)
                btn = self._display_buttons.get(ch_id)
                if btn is not None:
                    btn.set_modified(not parsed.is_neutral())
            raw_views = getattr(session, "field_views", None) or {}
            self._session_field_views = {
                str(k): dict(v)
                for k, v in raw_views.items()
                if isinstance(v, dict)
            }
            self._field_views.clear()
            self.current_index = -1
            self._field_excluded = False
            self._update_inspector()
        finally:
            self._switching_field = False

    def current_result(self) -> Optional[ReviewedField]:
        if 0 <= self.current_index < len(self.results):
            return self.results[self.current_index]
        return None

    def select_field(self, index: int, *, fit: bool = True) -> bool:
        if not (0 <= index < len(self.results)):
            return False

        self._auto_timer.stop()
        self._switching_field = True
        try:
            try:
                self.canvas.cancel_gesture()
            except Exception:
                pass
            self._save_field_view()
            result = self.results[index]
            channels = self._load_channels(result)
            self._channels = channels
            self._illum_cache.clear()
            self.current_index = index
            self._field_excluded = bool(getattr(result, "excluded", False))
            if self._field_excluded:
                self._set_tool("review")
            new_key = self._current_field_key()
            has_saved_view = (
                new_key in self._field_views
                or new_key in self._session_field_views
            )
            self._update_canvas_image(fit=(False if has_saved_view else fit))
            if has_saved_view:
                self._apply_field_view()
            self._refresh_overlays()
            self._update_inspector()
            self.canvas.setFocus(Qt.OtherFocusReason)
            return True
        finally:
            self._switching_field = False

    def _current_field_key(self) -> str:
        result = self.current_result()
        if result is None:
            return ""
        key = field_view_key(result)
        if not key:
            key = f"field::{self.current_index}"
        return key

    def _save_field_view(self) -> None:
        key = self._current_field_key()
        if not key:
            return
        view = self.canvas.view_state()
        if view is not None:
            self._field_views[key] = dict(view)

    def _apply_field_view(self) -> None:
        key = self._current_field_key()
        if not key:
            return
        view = self._field_views.get(key)
        if view is None:
            view = self._session_field_views.get(key)
        if view is None or not self.canvas.apply_view_state(view):
            self.canvas.fit_to_window()

    def field_views_dict(self) -> dict[str, dict[str, float]]:
        """Return merged per-field canvas view states including current field."""
        self._save_field_view()
        merged: dict[str, dict[str, float]] = {
            k: dict(v) for k, v in self._session_field_views.items()
        }
        for k, v in self._field_views.items():
            merged[k] = dict(v)
        return merged
    def refresh_field_exclusion(self) -> None:
        """Sync editor read-only state after toggling result.excluded."""
        result = self.current_result()
        excluded = bool(result is not None and getattr(result, "excluded", False))
        self._field_excluded = excluded
        if excluded:
            self._auto_timer.stop()
            try:
                self.canvas.cancel_gesture()
            except Exception:
                pass
            self._set_tool("review")
            self.status.showMessage("Photo excluded; restore it to edit.")
        elif (
            result is not None
            and self._auto_enabled
            and self._pending(result) > 0
        ):
            self._schedule_auto(0)

    def _load_channels(self, result: ReviewedField) -> dict[str, np.ndarray]:
        img_set = result.image_set
        loaded: dict[str, np.ndarray] = {}
        host_scope = self._host_scope()
        target_scope = self._target_scope()
        combined_scope = self._combined_scope()
        for spec in self._ordered_channel_specs():
            role = getattr(spec, "role", None)
            scope = scope_with_role(role, self._ui) if role else ""
            scope = scope or spec.id
            if scope == combined_scope:
                continue
            path = img_set.channels.get(spec.id)
            if path is None:
                path = getattr(img_set, f"{spec.id}_path", None)
            if path:
                loaded[scope] = load_rgb_image(path)
        if combined_scope and host_scope in loaded and target_scope in loaded:
            loaded[combined_scope] = make_merged_rgb(
                apply_channel_color(
                    loaded[host_scope], self._channel_color_for_scope(host_scope)
                ),
                apply_channel_color(
                    loaded[target_scope], self._channel_color_for_scope(target_scope)
                ),
            )
        return loaded

    def _on_channel_index_changed(self, index: int) -> None:
        scope = self.cmb_channel.itemData(index)
        if isinstance(scope, str) and scope:
            self._on_channel_changed(scope)

    def _select_channel_scope(self, scope: str) -> None:
        for index in range(self.cmb_channel.count()):
            if self.cmb_channel.itemData(index) == scope:
                if self.cmb_channel.currentIndex() == index:
                    self._on_channel_changed(scope)
                else:
                    self.cmb_channel.setCurrentIndex(index)
                return
        self._on_channel_changed(scope)

    def _on_channel_changed(self, channel: str) -> None:
        self._scope = channel
        self.canvas.set_scope(channel)
        armed = self.canvas.armed_command
        if not scope_allows_action(channel, self._tool, self._ui) or (
            armed is not None
            and not scope_allows_action(channel, armed, self._ui)
        ):
            self._set_tool("review")
        self.btn_links.setEnabled(scope_is_combined(channel, self._ui))
        self.btn_mask.setEnabled(scope_allows_kind(channel, "nucleus", self._ui))
        self._update_canvas_image(fit=False)
        self._sync_selection_label(force=True)

    def _update_canvas_image(self, *, fit: bool = False) -> None:
        if not self._channels:
            return
        ch = self._scope
        host_scope = self._host_scope()
        target_scope = self._target_scope()
        host_id = self._channel_id_for_role("host")
        target_id = self._channel_id_for_role("target")
        s1 = self.get_display_settings(host_id)
        s2 = self.get_display_settings(target_id)
        if scope_is_combined(ch, self._ui):
            combined_scope = self._combined_scope()
            if (
                s1.is_neutral()
                and s2.is_neutral()
                and combined_scope in self._channels
            ):
                rgb = self._channels[combined_scope]
            else:
                c1 = apply_channel_color(
                    apply_display_pipeline(
                        self._channels[host_scope],
                        s1,
                        illum_cache=self._illum_cache,
                        cache_key=(self.current_index, host_id),
                    ),
                    self._channel_color_for_scope(host_scope),
                )
                c2 = apply_channel_color(
                    apply_display_pipeline(
                        self._channels[target_scope],
                        s2,
                        illum_cache=self._illum_cache,
                        cache_key=(self.current_index, target_id),
                    ),
                    self._channel_color_for_scope(target_scope),
                )
                rgb = np.maximum(c1, c2).astype(np.uint8)
        elif scope_is_host(ch, self._ui):
            rgb = apply_channel_color(
                apply_display_pipeline(
                    self._channels[host_scope],
                    s1,
                    illum_cache=self._illum_cache,
                    cache_key=(self.current_index, host_id),
                ),
                self._channel_color_for_scope(host_scope),
            )
        else:
            source = self._channels.get(ch)
            if source is None:
                source = self._channels[target_scope]
            rgb = apply_channel_color(
                apply_display_pipeline(
                    source,
                    s2,
                    illum_cache=self._illum_cache,
                    cache_key=(self.current_index, target_id),
                ),
                self._channel_color_for_scope(ch),
            )
        self.canvas.set_base_image(rgb, fit=fit)

    def _refresh_overlays(self) -> None:
        result = self.current_result()
        if result is None:
            self.canvas.clear_image()
            return
        labels = result.ensure_nuclei_labels(self._field_config(result))
        index = self.current_index
        host_scope = self._host_scope()
        config = self._field_config(result)
        self.canvas.nucleus_area_limits = (
            getattr(config, "nuclei_min_area", 0),
            getattr(config, "nuclei_max_area", math.inf),
        )
        review = self._host_review.get(index)
        if (
            labels is not None
            and host_scope in self._channels
            and (review is None or review[0] is not labels or review[1] != config)
        ):
            review = self._host_review[index] = (
                labels,
                config,
                review_nuclei(
                    self._channels[host_scope],
                    labels,
                    policy=self._profile.review_policy,
                    config=config,
                ),
            )
        reasons = review[2] if review else {}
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
                state.excluded_hosts,
                state.discarded_hosts,
                state.discarded_targets,
                state.territories,
                redraw=False,
                locked_nuclei=state.locked_hosts,
                locked_parasites=state.locked_targets,
                geometry_locked_nuclei=state.geometry_locked_hosts,
                created_nuclei=state.created_hosts,
                created_parasites=state.created_targets,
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
        if tool not in self._ui.tool_labels:
            return
        if self._field_excluded and tool != "review":
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        selection = self.canvas.selection
        message = None
        if not scope_allows_action(self._scope, tool, self._ui):
            ch_labels = self._channel_labels()
            hint = ", ".join(
                f"{key} {ch_labels.get(ch, ch)}" for key, ch in self._channel_keys()
            )
            message = f"Switch to a compatible channel: {hint}."
        elif tool == "draw_territory":
            if selection is None or selection[0] != "nucleus" or selection[1] < 0:
                message = "Select an interior host to draw or edit its estimated territory."
            else:
                result = self.current_result()
                state = result.review_state if result is not None else None
                if state is not None and selection[1] in state.discarded_hosts:
                    message = "Restore the discarded host before editing its territory."
                elif (
                    result is not None
                    and state is not None
                    and state.is_geometry_locked(selection, result)
                ):
                    message = "Unlock the host before editing its territory."
        elif tool in {"move_target", "assign"}:
            if selection is None or selection[0] != "parasite":
                message = "Select a target first."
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
        self._save_field_view()
        self.canvas.setFocus(Qt.OtherFocusReason)
        self.status.showMessage(with_key("Fit view", "fit"))

    def one_to_one(self) -> None:
        viewport_center = self.canvas.viewport().rect().center()
        scene_center = self.canvas.mapToScene(viewport_center)
        self.canvas.resetTransform()
        self.canvas.centerOn(scene_center)
        self._save_field_view()
        self.canvas.setFocus(Qt.OtherFocusReason)
        self.status.showMessage(with_key("Actual size 1:1", "one_to_one"))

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
                f"Auto recalc OFF — use {KEYS['recalculate']}/Recalc for deterministic manual comparison"
            )
        else:
            self.status.showMessage("Auto recalc ON — after every edit")
            result = self.current_result()
            if result is not None and self._pending(result) > 0:
                self._schedule_auto(0)

    # --------------------------------------------------------------- edits

    def _dispatch(self, command: str, payload: Any = None) -> None:
        if self._field_excluded and command != "tool:review":
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        group_command = command.removeprefix("tool:")
        if (
            group_command in _GROUP_KEY_COMMANDS
            and payload is None
            and self.canvas.lasso_selection
            and not self.canvas.annotations_hidden
        ):
            if not self.canvas.run_group_command(group_command):
                self.status.showMessage("Action unavailable for a group selection.")
            return
        if command.startswith("tool:"):
            self._set_tool(command.removeprefix("tool:"))
            return
        result = self.current_result()
        if result is None:
            return
        if self.canvas.annotations_hidden:
            self.status.showMessage(
                f"Press {KEYS['marks']} to show the marks again before editing."
            )
            return
        if self.canvas.has_gesture and payload is None:
            self.status.showMessage("Finish or cancel the current gesture first.")
            return
        if command in ("split_cluster", "merge_clusters"):
            if not scope_allows_action(self._scope, command, self._ui):
                self.status.showMessage(
                    f"Action unavailable in this channel. Use {self._channel_switch_hint()} to switch."
                )
                return
            # A lasso around parasites often catches a nucleus too; it is not part
            # of the cluster.
            lasso = tuple(
                item
                for item in getattr(self.canvas, "lasso_selection", ())
                if item[0] != "nucleus"
            )
            if lasso:
                self._run_transaction(result, command, lasso, payload)
            elif self.canvas.selection is not None:
                self._run_transaction(result, command, (self.canvas.selection,), payload)
            else:
                self._run_transaction(result, command, (), payload)
            return
        selection = self.canvas.selection
        expected = "nucleus" if scope_is_host(self._scope, self._ui) else "parasite"
        if not scope_allows_action(self._scope, command, self._ui) or (
            not scope_is_combined(self._scope, self._ui)
            and selection is not None
            and selection[0] != expected
        ):
            self.status.showMessage(
                f"Action unavailable in this channel. Use {self._channel_switch_hint()} to switch."
            )
            return
        if command == "lock" and scope_is_host(self._scope, self._ui):
            command = "lock_geometry"
        self._run_transaction(result, command, (selection,), payload)

    @staticmethod
    def _batch_toggled(
        command: str,
        target: tuple[str, int],
        state: Optional[ReviewState],
        result: ReviewedField,
    ) -> bool:
        if state is None:
            return False
        kind, object_id = target
        if command == "lock":
            return state.is_locked(target, result)
        if command == "lock_geometry":
            return kind == "nucleus" and object_id in state.geometry_locked_hosts
        if command == "discard":
            if kind == "nucleus":
                return object_id in state.discarded_hosts
            return object_id in state.discarded_targets
        return kind == "nucleus" and object_id in state.excluded_hosts

    def _dispatch_batch(
        self, command: str, targets: tuple[tuple[str, int], ...], payload: Any = None
    ) -> None:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        if not self._is_batch_command(command) and command not in {
            "recalculate_selection",
            "redetect_area",
            "split_cluster",
            "merge_clusters",
        }:
            self.status.showMessage("Action unavailable for a group selection.")
            return
        result = self.current_result()
        if result is None:
            return
        if self.canvas.annotations_hidden:
            self.status.showMessage(
                f"Press {KEYS['marks']} to show the marks again before editing."
            )
            return
        if self.canvas.has_gesture and payload is None:
            self.status.showMessage("Finish or cancel the current gesture first.")
            return
        if command == "recalculate_selection":
            target_ids = {oid for kind, oid in targets if kind == "parasite"}
            if target_ids:
                config = self._lasso_config(result)
                outcome = self._service.recalculate_selection(
                    result, target_ids, config=config
                )
                self._handle_recompute_outcome(
                    result,
                    outcome,
                    prefix="Recalculated selection in",
                    automatic=False,
                )
            return
        if command == "redetect_area":
            self._redetect_area(payload)
            return
        if not targets:
            self.status.showMessage("Select a group of marks first.")
            return
        if command == "lock" and scope_is_host(self._scope, self._ui):
            command = "lock_geometry"
        expected = "nucleus" if scope_is_host(self._scope, self._ui) else "parasite"
        if not scope_allows_action(self._scope, command, self._ui) or (
            not scope_is_combined(self._scope, self._ui)
            and any(kind != expected for kind, _ in targets)
        ):
            self.status.showMessage(
                f"Action unavailable in this channel. Use {self._channel_switch_hint()} to switch."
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

    def _finish_edit(self, result: ReviewedField, outcome: Any) -> None:
        if outcome.changed:
            recalculated = self._recalculate_after_edit(result)
            self._refresh_overlays()
            self._update_inspector()
            self.field_edited.emit()
            message = outcome.message or recalculated
            if message:
                self.status.showMessage(message)
            return
        if outcome.rolled_back:
            self._refresh_overlays()
            self._update_inspector()
        if outcome.error:
            self.status.showMessage(outcome.error)
            return
        if outcome.message:
            self.status.showMessage(outcome.message)
        self._sync_selection_label()

    def _run_transaction(
        self,
        result: ReviewedField,
        command: str,
        selections: tuple[tuple[str, int] | None, ...],
        payload: Any,
    ) -> None:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        outcome = self._service.apply_transaction(
            result, command, selections, payload
        )
        self._finish_edit(result, outcome)

    def _on_geometry_committed(self, host_id: int, contour: Any) -> None:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        if not scope_allows_action(self._scope, "edit", self._ui):
            return
        result = self.current_result()
        if result is None:
            return
        outcome = self._service.commit_contour(
            result, int(host_id), contour, scope=self._scope
        )
        self._finish_edit(result, outcome)

    def _on_territory_geometry_committed(
        self, host_id: int, contour: Any
    ) -> None:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        if self.canvas.selection != ("nucleus", int(host_id)):
            return
        if not scope_allows_action(self._scope, "draw_territory", self._ui):
            return
        self._dispatch("draw_territory", contour)

    # ------------------------------------------------------------- timer

    def _schedule_auto(self, delay_ms: int) -> None:
        if self._field_excluded:
            return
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

    def _recalculate_after_edit(self, result: ReviewedField) -> Optional[str]:
        """Re-associate before the edit is drawn; return the status text, if any."""
        if self._field_excluded or not self._auto_enabled:
            return None
        outcome = self._service.recalculate(
            result,
            automatic=True,
            blocked=self.is_interaction_blocked(),
            auto_enabled=True,
            undo_on_change=False,
        )
        if outcome.ran:
            self._auto_timer.stop()
            return self._recalc_status(result, "Auto-recalculated")
        if outcome.blocked:
            self._auto_timer.start(AUTO_RECALC_RETRY_MS)
        return outcome.error

    def _recalc_status(self, result: ReviewedField, prefix: str) -> str:
        summary = self._format_stats_summary(result.stats)
        head = f"{prefix} {result.sample_id}"
        return f"{head}: {summary}" if summary else head

    def _on_auto_timeout(self) -> None:
        if self._field_excluded:
            return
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

    def _handle_recompute_outcome(
        self,
        result: ReviewedField,
        outcome: Any,
        *,
        prefix: str,
        automatic: bool = False,
    ) -> bool:
        if outcome.ran:
            self._auto_timer.stop()
            self._refresh_overlays()
            self._update_inspector()
            self.status.showMessage(self._recalc_status(result, prefix))
            if outcome.reschedule_auto:
                self._schedule_auto(0)
            if outcome.changed:
                self.field_edited.emit()
            return True
        if outcome.blocked and automatic:
            self._auto_timer.start(AUTO_RECALC_RETRY_MS)
            return False
        if outcome.error:
            if not outcome.blocked:
                self._auto_timer.stop()
            if outcome.rolled_back:
                self._refresh_overlays()
                self._update_inspector()
            self.status.showMessage(outcome.error)
            if outcome.reschedule_auto:
                self._schedule_auto(0)
        return False

    def recalculate(
        self,
        automatic: bool = False,
        *,
        from_canvas: bool = False,
    ) -> bool:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return False
        result = self.current_result()
        if result is None:
            return False
        prefix = "Auto-recalculated" if automatic else "Recalculated"
        outcome = self._service.recalculate(
            result,
            automatic=automatic,
            blocked=self.is_interaction_blocked(),
            auto_enabled=self._auto_enabled,
            from_canvas=from_canvas,
            undo_on_change=False,
            blocked_action="recalculating",
        )
        return self._handle_recompute_outcome(
            result, outcome, prefix=prefix, automatic=automatic
        )

    def relink_current(self) -> bool:
        """Recompute automatic links while preserving manual links, undoable."""
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return False
        result = self.current_result()
        if result is None:
            return False
        outcome = self._service.relink(
            result, blocked=self.is_interaction_blocked()
        )
        return self._handle_recompute_outcome(result, outcome, prefix="Re-linked")

    def _redetect_area(self, points: tuple[tuple[float, float], ...]) -> None:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return
        result = self.current_result()
        if result is None:
            return
        outcome = self._service.redetect_area(
            result,
            points,
            scope=self._scope,
            blocked=self.is_interaction_blocked(),
            config=self._lasso_config(result),
        )
        self._handle_recompute_outcome(
            result, outcome, prefix="Re-detected area in", automatic=False
        )

    def apply_redetection(
        self,
        *,
        fresh_nuclei: Optional[list[HostObject]] = None,
        fresh_border_nuclei: Optional[list[HostObject]] = None,
        fresh_nuclei_labels: Optional[np.ndarray] = None,
        fresh_parasites: Optional[list[Any]] = None,
        image_shape: Optional[tuple[int, int]] = None,
        prefix: str = "Re-detected",
    ) -> bool:
        """Merge fresh host/target detections and recalculate while preserving locks/edits."""
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return False
        result = self.current_result()
        if result is None:
            return False
        try:
            outcome = self._service.apply_redetection(
                result,
                fresh_nuclei=fresh_nuclei,
                fresh_border_nuclei=fresh_border_nuclei,
                fresh_nuclei_labels=fresh_nuclei_labels,
                fresh_parasites=fresh_parasites,
                image_shape=image_shape,
                blocked=self.is_interaction_blocked(),
            )
        except Exception as exc:
            self._refresh_overlays()
            self._update_inspector()
            self.status.showMessage(f"Recalculation failed: {exc}")
            raise
        return self._handle_recompute_outcome(
            result, outcome, prefix=prefix, automatic=False
        )

    def undo(self, *, from_canvas: bool = False) -> bool:
        if self._field_excluded:
            self.status.showMessage("Photo excluded; restore it to edit.")
            return False
        result = self.current_result()
        if result is None:
            return False
        index = self.current_index
        if not self._service.can_undo(result):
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

        if not self._service.undo(result, blocked=False, from_canvas=from_canvas):
            self.status.showMessage("Nothing to undo on this field")
            return False
        self._refresh_overlays()
        self._update_inspector()
        self.status.showMessage(
            f"Undo restored geometry and associated state for {result.sample_id}"
        )
        if self._auto_enabled and self._pending(result) > 0:
            self._schedule_auto(0)
        self.field_edited.emit()
        return True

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

        summary = self._format_stats_summary(result.stats)
        self.lbl_stats.setText(
            f"Last calculated statistics:\n{summary}"
            if summary
            else "Last calculated statistics: unavailable"
        )
        self._sync_selection_label(force=True)

    def _sync_selection_label(self, force: bool = False) -> None:
        selection = self.canvas.selection
        lasso = tuple(self.canvas.lasso_selection or ())
        count = len(lasso)
        lasso_count = f"{count} mark{'s' if count != 1 else ''}" if lasso else ""
        self.lbl_lasso_count.setText(lasso_count)
        self.lbl_lasso_count.setVisible(bool(lasso))
        group_summary = ""
        group_hint = ""
        if lasso:
            group_summary = f"group: {lasso_count}"
            group_hint = f"Right-click group actions · {KEYS['cancel']} clears"
        result = self.current_result()
        if selection is None or result is None or lasso:
            text = f"{lasso_count}\n{group_hint}" if lasso else "No selection"
        else:
            kind, target = selection
            label = (
                self._ui.host_label if kind == "nucleus" else self._ui.target_label
            )
            text = f"{label} #{target}"
            state = result.review_state
            flags = (
                ["locked"]
                if state is not None and state.is_locked(selection, result)
                else []
            )
            if (
                state is not None
                and not flags
                and kind == "nucleus"
                and target in state.geometry_locked_hosts
            ):
                flags.append("contour locked")
            if kind == "nucleus":
                host = next(
                    (
                        n
                        for n in (*result.nuclei, *result.border_nuclei)
                        if n.id == target
                    ),
                    None,
                )
                if host is not None:
                    if state is not None:
                        flags += (
                            ["discarded"] if target in state.discarded_hosts else []
                        )
                        flags += (
                            ["manually excluded"]
                            if target in state.excluded_hosts
                            else []
                        )
                        flags += (
                            ["estimated territory"]
                            if target in state.territories
                            else []
                        )
                    flags += ["outside border"] if host.border_state == "out" else []
                    origin = (
                        "manual contour"
                        if host.contour_xy is not None
                        else f"{self._host_scope()} detection"
                    )
                    text = (
                        f"{self._ui.host_label} #{target} · {origin} · "
                        f"{host.area} px²"
                    )
                    if not host.manual:
                        review = self._host_review.get(self.current_index)
                        reason = review[2].get(target) if review else None
                        if reason:
                            flags.append(f"Review {self._host_scope()}: {reason}")
            else:
                obj = next(
                    (p for p in result.parasites if p.id == target), None
                )
                if obj is not None:
                    if state is not None:
                        flags += (
                            ["discarded"]
                            if target in state.discarded_targets
                            else []
                        )
                    if obj.count_state in ("excluded_manual", "excluded_border"):
                        flags += ["excluded from count"]
                    elif obj.count_state == "unassigned_manual":
                        flags += ["unassigned · counted as free"]
                    owner = (
                        f"{self._ui.host_ref} #{obj.assigned_cell_id}"
                        if obj.assigned_cell_id is not None
                        else "unowned"
                    )
                    control_key = (
                        self._ui.target_control_key(obj)
                        if self._ui.target_control_key is not None
                        else str(getattr(obj, "class_id", None) or getattr(obj, "kind", ""))
                    )
                    class_style = self._ui.classes.get(control_key)
                    kind_label = class_style.label if class_style is not None else control_key
                    text = (
                        f"{self._ui.target_label} #{target} · {kind_label} · {owner}"
                    )
            if flags:
                text += "\n" + " · ".join(flags)
        key = (text, lasso)
        if force or key != self._last_selection_key:
            self._last_selection_key = key
            self.lbl_selection.setText(text)
            armed = self.canvas.armed_command
            if armed is not None:
                tool, hint = _tool_pair(self._ui.armed_labels.get(armed), armed)
            else:
                tool, hint = _tool_pair(self._ui.tool_labels.get(self._tool), self._tool)
            key_text = shortcut_for(armed or self._tool, self._ui.classes)
            if key_text:
                tool = f"{tool} ({key_text})"
            if group_hint:
                hint = group_hint
            target_text = (
                group_summary if lasso else text.replace("\n", " · ")
            )
            ch_labels = self._channel_labels()
            tool_target = (
                f"{ch_labels.get(self._scope, self._scope)} · {tool} · {target_text}"
                + (f"  |  {hint}" if hint else "")
            )
            self.lbl_tool_target.setText(tool_target)
            details = self._ui.hint_details
            self.lbl_tool_target.setToolTip(
                f"{tool_target}\n\n{details}" if details else tool_target
            )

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
        try:
            self.hide_display_popover()
            self.removeEventFilter(self.canvas)
            self.canvas.viewport().removeEventFilter(self.canvas)
            self.canvas.viewport().removeEventFilter(self)
            self.hint_label.removeEventFilter(self)
            self.hint_label.removeEventFilter(self.hint_label)
            if self._display_overlay is not None:
                self._display_overlay.removeEventFilter(self)
        except Exception:
            pass

    def closeEvent(self, event) -> None:
        self.stop()
        super().closeEvent(event)
