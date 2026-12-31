"""Composite channel display icon buttons and hover/pin enhancement popovers."""

from __future__ import annotations

import math
from typing import Optional

from PySide6.QtCore import QEvent, QPoint, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPen
from PySide6.QtWidgets import (
    QApplication,
    QDoubleSpinBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .display import (
    BLACK_POINT_MAX,
    BLACK_POINT_MIN,
    GAIN_MAX,
    GAIN_MIN,
    GAMMA_MAX,
    GAMMA_MIN,
    ILLUM_MAX,
    ILLUM_MIN,
    SHARPEN_MAX,
    SHARPEN_MIN,
    ChannelDisplaySettings,
)

HOVER_OPEN_DELAY_MS = 300
HOVER_CLOSE_DELAY_MS = 180


class ChannelDisplayButton(QToolButton):
    """Composite icon button: key digit + image glyph + gear + modified dot."""

    hoverEntered = Signal()
    hoverLeft = Signal()

    def __init__(
        self,
        channel_id: str,
        key_label: str,
        display_label: str,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.channel_id = channel_id
        self._key_label = key_label
        self._display_label = display_label
        self._modified = False
        self._pinned = False
        self.setObjectName(f"review_display_btn_{channel_id}")
        self.setAccessibleName(f"{display_label} display settings")
        self.setToolTip(
            f"{key_label}: {display_label} display adjustments "
            "(hover to preview, click to pin; display-only)"
        )
        self.setCheckable(True)
        self.setChecked(False)
        self.setFixedSize(48, 28)
        self.setFocusPolicy(Qt.NoFocus)
        self.setMouseTracking(True)
        self.setCursor(Qt.PointingHandCursor)

    @property
    def is_modified(self) -> bool:
        return self._modified

    def set_modified(self, modified: bool) -> None:
        flag = bool(modified)
        if flag != self._modified:
            self._modified = flag
            self.update()

    def set_pinned(self, pinned: bool) -> None:
        self._pinned = bool(pinned)
        self.setChecked(self._pinned)
        self.update()

    def enterEvent(self, event: QEvent) -> None:  # type: ignore[override]
        super().enterEvent(event)
        self.hoverEntered.emit()

    def leaveEvent(self, event: QEvent) -> None:  # type: ignore[override]
        super().leaveEvent(event)
        self.hoverLeft.emit()

    def paintEvent(self, event: QEvent) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        rect = QRectF(self.rect()).adjusted(1.0, 1.0, -1.0, -1.0)

        if self._pinned:
            bg = QColor(42, 72, 108, 235)
            border = QColor(110, 180, 255, 240)
        elif self.underMouse():
            bg = QColor(48, 52, 60, 230)
            border = QColor(180, 190, 205, 220)
        else:
            bg = QColor(28, 31, 37, 210)
            border = QColor(125, 132, 145, 190)

        painter.setBrush(bg)
        painter.setPen(QPen(border, 1.2))
        painter.drawRoundedRect(rect, 6.0, 6.0)

        fg = QColor(235, 238, 245)
        painter.setPen(fg)
        font = painter.font()
        font.setBold(True)
        font.setPointSize(9)
        painter.setFont(font)
        painter.drawText(QRectF(4.0, 2.0, 12.0, 24.0), Qt.AlignCenter, self._key_label)

        # Small image frame glyph
        img_rect = QRectF(17.0, 8.0, 13.0, 12.0)
        painter.setPen(QPen(fg, 1.1))
        painter.setBrush(Qt.NoBrush)
        painter.drawRect(img_rect)
        painter.drawLine(
            img_rect.left() + 2.0,
            img_rect.bottom() - 2.0,
            img_rect.left() + 5.5,
            img_rect.top() + 5.5,
        )
        painter.drawLine(
            img_rect.left() + 5.5,
            img_rect.top() + 5.5,
            img_rect.left() + 8.5,
            img_rect.bottom() - 3.5,
        )
        painter.drawLine(
            img_rect.left() + 8.5,
            img_rect.bottom() - 3.5,
            img_rect.right() - 2.0,
            img_rect.bottom() - 2.0,
        )

        # Small gear glyph
        cx, cy = 37.5, 14.0
        painter.setPen(QPen(fg, 1.2))
        painter.setBrush(Qt.NoBrush)
        painter.drawEllipse(QRectF(cx - 2.6, cy - 2.6, 5.2, 5.2))
        for deg in (0, 45, 90, 135, 180, 225, 270, 315):
            rad = math.radians(deg)
            x1 = cx + math.cos(rad) * 3.1
            y1 = cy + math.sin(rad) * 3.1
            x2 = cx + math.cos(rad) * 4.8
            y2 = cy + math.sin(rad) * 4.8
            painter.drawLine(x1, y1, x2, y2)

        # Subtle modified indicator dot
        if self._modified:
            painter.setBrush(QColor(255, 179, 64))
            painter.setPen(QPen(QColor(30, 30, 30, 220), 0.8))
            painter.drawEllipse(QRectF(rect.right() - 8.0, rect.top() + 2.0, 6.0, 6.0))

        painter.end()


class ChannelDisplayPopover(QFrame):
    """Non-modal popover with 5 visual enhancement controls + Reset."""

    settingsChanged = Signal(object)
    openRequested = Signal(bool)
    closed = Signal()

    def __init__(
        self,
        channel_id: str,
        display_label: str,
        button: ChannelDisplayButton,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.channel_id = channel_id
        self._button = button
        self._pinned = False
        self._syncing = False
        self._settings = ChannelDisplaySettings()
        self._filter_installed = False

        self.setObjectName(f"review_display_popover_{channel_id}")
        self.setAccessibleName(f"{display_label} display controls")
        self.setFrameShape(QFrame.StyledPanel)
        self.setAttribute(Qt.WA_StyledBackground, True)
        self.setStyleSheet(
            "QFrame#" + self.objectName() + " {"
            "  background-color: #20242c;"
            "  border: 1px solid #596273;"
            "  border-radius: 6px;"
            "}"
            "QLabel { color: #e4e7ee; font-size: 11px; }"
        )
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.StrongFocus)

        self._hover_open_timer = QTimer(self)
        self._hover_open_timer.setSingleShot(True)
        self._hover_open_timer.setInterval(HOVER_OPEN_DELAY_MS)
        self._hover_open_timer.timeout.connect(self._on_hover_open_timeout)

        self._hover_close_timer = QTimer(self)
        self._hover_close_timer.setSingleShot(True)
        self._hover_close_timer.setInterval(HOVER_CLOSE_DELAY_MS)
        self._hover_close_timer.timeout.connect(self._on_hover_close_timeout)

        self._sliders: dict[str, QSlider] = {}
        self._spins: dict[str, QDoubleSpinBox] = {}
        self._scales: dict[str, float] = {}

        self._build_ui(display_label)
        self._button.hoverEntered.connect(self._on_button_enter)
        self._button.hoverLeft.connect(self._on_button_leave)
        self._button.clicked.connect(self._on_button_clicked)
        self.hide()

    @property
    def pinned(self) -> bool:
        return self._pinned

    def _build_ui(self, display_label: str) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(10, 8, 10, 8)
        root.setSpacing(6)

        header = QHBoxLayout()
        header.setContentsMargins(0, 0, 0, 0)
        title = QLabel(f"{display_label} Display", self)
        title.setStyleSheet("color: #f0f2f7; font-weight: bold; font-size: 11px;")
        header.addWidget(title)
        header.addStretch(1)
        self.btn_reset = QPushButton("Reset", self)
        self.btn_reset.setObjectName(f"review_display_reset_{self.channel_id}")
        self.btn_reset.setFocusPolicy(Qt.NoFocus)
        self.btn_reset.clicked.connect(self.reset)
        header.addWidget(self.btn_reset)
        root.addLayout(header)

        grid = QGridLayout()
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(4)

        specs = (
            ("illumination", "Illumination", ILLUM_MIN * 100.0, ILLUM_MAX * 100.0, 0.0, 1.0, 0, "%", 1.0),
            ("black_point", "Black point", BLACK_POINT_MIN, BLACK_POINT_MAX, 0.0, 1.0, 0, "", 1.0),
            ("gain", "Gain", GAIN_MIN * 100.0, GAIN_MAX * 100.0, 100.0, 1.0, 0, "%", 1.0),
            ("gamma", "Gamma", GAMMA_MIN, GAMMA_MAX, 1.0, 0.05, 2, "", 100.0),
            ("sharpen", "Sharpening", SHARPEN_MIN * 100.0, SHARPEN_MAX * 100.0, 0.0, 1.0, 0, "%", 1.0),
        )
        for row, (key, label, low, high, default, step, decimals, suffix, slider_scale) in enumerate(specs):
            lbl = QLabel(label, self)
            slider = QSlider(Qt.Horizontal, self)
            slider.setObjectName(f"review_display_slider_{self.channel_id}_{key}")
            slider.setRange(int(round(low * slider_scale)), int(round(high * slider_scale)))
            slider.setValue(int(round(default * slider_scale)))
            slider.setMinimumWidth(120)

            spin = QDoubleSpinBox(self)
            spin.setObjectName(f"review_display_spin_{self.channel_id}_{key}")
            spin.setRange(low, high)
            spin.setSingleStep(step)
            spin.setDecimals(decimals)
            spin.setValue(default)
            if suffix:
                spin.setSuffix(suffix)
            spin.setMinimumWidth(68)

            slider.valueChanged.connect(
                lambda val, k=key, s=slider_scale, sp=spin: self._on_slider_changed(k, val, s, sp)
            )
            spin.valueChanged.connect(
                lambda val, k=key, s=slider_scale, sl=slider: self._on_spin_changed(k, val, s, sl)
            )

            self._sliders[key] = slider
            self._spins[key] = spin
            self._scales[key] = slider_scale
            grid.addWidget(lbl, row, 0)
            grid.addWidget(slider, row, 1)
            grid.addWidget(spin, row, 2)

        root.addLayout(grid)
        self.adjustSize()

    def settings(self) -> ChannelDisplaySettings:
        return self._settings

    def set_settings(
        self, settings: ChannelDisplaySettings, *, emit: bool = False
    ) -> None:
        self._settings = settings
        self._syncing = True
        try:
            values = {
                "illumination": settings.illumination * 100.0,
                "black_point": settings.black_point,
                "gain": settings.gain * 100.0,
                "gamma": settings.gamma,
                "sharpen": settings.sharpen * 100.0,
            }
            for key, ui_val in values.items():
                self._spins[key].setValue(ui_val)
                self._sliders[key].setValue(int(round(ui_val * self._scales[key])))
        finally:
            self._syncing = False
        self._button.set_modified(not settings.is_neutral())
        if emit:
            self.settingsChanged.emit(settings)

    def reset(self) -> None:
        self.set_settings(ChannelDisplaySettings(), emit=True)

    def _read_settings_from_controls(self) -> ChannelDisplaySettings:
        return ChannelDisplaySettings(
            gain=self._spins["gain"].value() / 100.0,
            black_point=self._spins["black_point"].value(),
            gamma=self._spins["gamma"].value(),
            sharpen=self._spins["sharpen"].value() / 100.0,
            illumination=self._spins["illumination"].value() / 100.0,
        )

    def _on_slider_changed(
        self, key: str, value: int, scale: float, spin: QDoubleSpinBox
    ) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            spin.setValue(value / scale)
        finally:
            self._syncing = False
        self._emit_current()

    def _on_spin_changed(
        self, key: str, value: float, scale: float, slider: QSlider
    ) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            slider.setValue(int(round(value * scale)))
        finally:
            self._syncing = False
        self._emit_current()

    def _emit_current(self) -> None:
        self._settings = self._read_settings_from_controls()
        self._button.set_modified(not self._settings.is_neutral())
        self.settingsChanged.emit(self._settings)

    def position_near_button(self) -> None:
        parent = self.parentWidget()
        if parent is None:
            return
        self.adjustSize()
        btn_pos = self._button.mapTo(parent, QPoint(0, 0))
        x = max(6, min(btn_pos.x(), max(6, parent.width() - self.width() - 6)))
        y = max(6, btn_pos.y() - self.height() - 6)
        self.move(x, y)

    def show_popover(self, *, pin: bool = False) -> None:
        self._hover_open_timer.stop()
        self._hover_close_timer.stop()
        if pin:
            self._pinned = True
            self._button.set_pinned(True)
        self.position_near_button()
        self.show()
        self.raise_()
        self._install_app_filter()

    def hide_popover(self, *, unpin: bool = True) -> None:
        self._hover_open_timer.stop()
        self._hover_close_timer.stop()
        if unpin:
            self._pinned = False
            self._button.set_pinned(False)
        was_visible = self.isVisible()
        self.hide()
        self._remove_app_filter()
        if was_visible:
            self.closed.emit()

    def toggle_pin(self) -> None:
        self._on_button_clicked()

    def _on_button_clicked(self) -> None:
        if self._pinned and self.isVisible():
            self.hide_popover(unpin=True)
        else:
            self.openRequested.emit(True)

    def _on_button_enter(self) -> None:
        self._hover_close_timer.stop()
        if not self.isVisible():
            self._hover_open_timer.start()

    def _on_button_leave(self) -> None:
        self._hover_open_timer.stop()
        if not self._pinned and self.isVisible():
            self._hover_close_timer.start()

    def _on_hover_open_timeout(self) -> None:
        if not self.isVisible():
            self.openRequested.emit(False)

    def _on_hover_close_timeout(self) -> None:
        if self._pinned:
            return
        if self.underMouse() or self._button.underMouse():
            return
        self.hide_popover(unpin=False)

    def enterEvent(self, event: QEvent) -> None:  # type: ignore[override]
        super().enterEvent(event)
        self._hover_close_timer.stop()

    def leaveEvent(self, event: QEvent) -> None:  # type: ignore[override]
        super().leaveEvent(event)
        if not self._pinned and self.isVisible():
            self._hover_close_timer.start()

    def keyPressEvent(self, event: QKeyEvent) -> None:  # type: ignore[override]
        if event.key() == Qt.Key_Escape:
            self.hide_popover(unpin=True)
            event.accept()
            return
        super().keyPressEvent(event)

    def _install_app_filter(self) -> None:
        if self._filter_installed:
            return
        app = QApplication.instance()
        if app is not None:
            app.installEventFilter(self)
            self._filter_installed = True

    def _remove_app_filter(self) -> None:
        if not self._filter_installed:
            return
        app = QApplication.instance()
        if app is not None:
            app.removeEventFilter(self)
        self._filter_installed = False

    def _contains_global(self, widget: QWidget, global_pos: QPoint) -> bool:
        local = widget.mapFromGlobal(global_pos)
        return widget.rect().contains(local)

    def eventFilter(self, obj: object, event: QEvent) -> bool:  # type: ignore[override]
        if self.isVisible():
            etype = event.type()
            if etype == QEvent.KeyPress and isinstance(event, QKeyEvent):
                if event.key() == Qt.Key_Escape:
                    self.hide_popover(unpin=True)
                    return True
            elif etype == QEvent.MouseButtonPress and isinstance(event, QMouseEvent):
                gpos = event.globalPosition().toPoint()
                if not self._contains_global(self, gpos) and not self._contains_global(
                    self._button, gpos
                ):
                    self.hide_popover(unpin=True)
        return super().eventFilter(obj, event)  # type: ignore[arg-type]

    def closeEvent(self, event: QEvent) -> None:  # type: ignore[override]
        self._remove_app_filter()
        super().closeEvent(event)  # type: ignore[arg-type]
