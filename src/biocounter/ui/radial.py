"""Circular radial action menu for field review.

    RadialMenu(parent, anchor, actions, dismiss, *, ui_metadata, center_label=..., targets=(), hint='')

``actions``/``targets`` are ``(object_name, label, callback)`` tuples; menu is a child of ``parent`` (canvas viewport), disc centred on ``anchor`` (parent coords), clamped inside ``parent.rect()``. Destructive actions and selection-recalculate/area-redetect actions go to an outer orbit below the disc; target classes stay adjacent at ring top. Targets are explicit overlap pills above the disc, first = proposed; ``dismiss`` runs once before closing without an action and before any action/target callback so canvas clears menu state first. Plain round QPushButton stylesheet buttons with SVG icons; labels tooltip/accessibility only; NoFocus + WA_ShowWithoutActivating keeps canvas focus. Ring buttons expose ``iconKind`` and lock ``lockState`` ("locked"/"unlocked"); centre/hint QLabels ``review_radial_center`` / ``review_radial_hint``. Mouse hover uses one in-window label ``review_radial_hover_label`` (native QToolTips are swallowed) and ``hover_at(parent_pos)`` / ``activate_at(parent_pos)`` mirror it for forwarded parent-coordinate gestures.
"""

from __future__ import annotations

import html
import math
from typing import Callable, Iterable, Mapping, Sequence

from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, QSize, Qt
from PySide6.QtGui import (
    QColor, QCursor, QFont, QFontMetrics, QIcon, QPainter, QPainterPath, QPen, QPixmap,
)
from PySide6.QtSvg import QSvgRenderer
from PySide6.QtWidgets import QLabel, QPushButton, QToolTip, QWidget

from ..review.api import UiMetadata, UiRadialSpec
from .keymap import shortcut_for

Action = tuple[str, str, Callable[[], None]]

_RING_BTN_D, _MIN_RING_R, _DISC_PAD = 42.0, 88.0, 6.0
_DELETE_GAP, _MARGIN, _TARGET_H, _TARGET_GAP = 9.0, 4.0, 25.0, 8.0
_SECTOR_GAP_DEG = 3.0
_DOT_GLYPH = '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2.2" fill="{c}" stroke="none"/>'

_STYLE = """
#review_radial_menu QPushButton[role="ring"] { background: rgba(27,40,53,238); border: 1px solid rgba(96,136,162,228); border-radius: {R}px; padding: 0px; }
#review_radial_menu QPushButton[role="ring"]:hover, #review_radial_menu QPushButton[role="ring"][menuHover="true"] { background: rgba(42,68,88,248); border: 1px solid rgb(112,236,255); }
#review_radial_menu QPushButton[role="ring"]:pressed { background: rgba(64,106,134,252); border: 1px solid rgb(112,236,255); }
#review_radial_menu QPushButton[role="ring"][danger="true"] { background: rgba(46,26,30,236); border: 1px solid rgba(188,96,96,230); }
#review_radial_menu QPushButton[role="ring"][danger="true"]:hover, #review_radial_menu QPushButton[role="ring"][danger="true"][menuHover="true"] { background: rgba(72,36,42,246); border: 1px solid rgb(255,158,146); }
#review_radial_menu QPushButton[role="ring"][shape="sector"], #review_radial_menu QPushButton[role="ring"][shape="sector"]:hover, #review_radial_menu QPushButton[role="ring"][shape="sector"]:pressed { background: transparent; border: none; }
#review_radial_menu QPushButton[role="target"] { background: rgba(26,38,50,246); color: #eaf7ff; border: 1px solid rgba(96,136,162,230); border-radius: 12px; padding: 0px 8px; font-size: 11px; }
#review_radial_menu QPushButton[role="target"]:hover, #review_radial_menu QPushButton[role="target"][menuHover="true"] { background: rgba(40,58,74,252); border: 1px solid rgb(112,226,246); }
#review_radial_menu QPushButton[role="target"][proposed="true"] { background: rgba(56,46,30,248); color: #ffde96; border: 1px solid rgb(216,166,74); font-weight: 700; }
#review_radial_menu QPushButton[role="target"][proposed="true"]:hover, #review_radial_menu QPushButton[role="target"][proposed="true"][menuHover="true"] { background: rgba(74,60,38,252); border: 1px solid rgb(255,232,168); }
#review_radial_center { color: #ffffff; font-weight: 700; font-size: 12px; background: transparent; }
#review_radial_hint { color: rgba(178,204,220,238); font-size: 9px; background: transparent; }
#review_radial_hover_label { background: rgba(14,20,28,248); color: #eaf7ff; border: 1px solid rgba(120,186,218,220); border-radius: 4px; padding: 2px 6px; font-size: 11px; }
"""



def _icon_spec(name: str, label: str, radial: UiRadialSpec | None = None) -> tuple[str, str | None]:
    """Map a stable action identifier to (glyph_kind, optional_badge)."""
    command = name.removeprefix("review_radial_")
    if command in ("delete", "delete_territory"):
        return (command, None)
    if command == "lock":
        unlock = label.strip().lower().startswith("unlock")
        return ("lock_closed" if unlock else "lock_open", None)
    exact = {
        "draw_territory": ("territory", None),
        "contour": ("contour", None),
        "fit": ("fit", None),
        "exclude": ("exclude", None),
        "discard": ("discard", None),
        "move_parasite": ("move", None),
        "assign": ("assign", None),
        "unassign": ("unassign", None),
        "next_target": ("next_target", None),
        "recalculate_selection": ("recalculate", None),
        "redetect_area": ("redetect", None),
        "draw_nucleus": ("nucleus", "add"),
    }
    if command in exact:
        return exact[command]
    badge = None
    if command.startswith("reclassify_"):
        badge, command = "swap", command.removeprefix("reclassify_")
    elif command.startswith("add_"):
        badge, command = "add", command.removeprefix("add_")
    glyphs = radial.glyphs if radial is not None else {}
    if command in glyphs or command == "nucleus":
        return (command, badge)
    return ("dot", None)


def _make_icon(
    kind: str,
    badge: str | None,
    danger: bool = False,
    *,
    radial: UiRadialSpec | None = None,
) -> QIcon:
    color = "#f8b4ae" if danger else "#d6ebf8"
    glyphs = radial.glyphs if radial is not None else {}
    badges = radial.badges if radial is not None else {}
    body = glyphs.get(kind, glyphs.get("dot", _DOT_GLYPH)).replace("{c}", color)
    if badge and badge in badges:
        body += badges[badge]
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
        f'stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round">'
        f"{body}</svg>"
    )
    pixmap = QPixmap(48, 48)
    pixmap.fill(Qt.transparent)
    painter = QPainter(pixmap)
    QSvgRenderer(svg.encode("utf-8")).render(painter, QRectF(0, 0, 48, 48))
    painter.end()
    return QIcon(pixmap)


def _target_widths(labels: Sequence[str], max_total: float) -> list[float]:
    widths = []
    for index, label in enumerate(labels):
        font = QFont()
        font.setPixelSize(11)
        font.setBold(index == 0)
        widths.append(max(64.0, float(QFontMetrics(font).horizontalAdvance(label) + (40 if index == 0 else 28))))
    total = sum(widths) + _TARGET_GAP * (max(0, len(widths) - 1))
    if widths and max_total > 0 and total > max_total:
        widths = [max(44.0, w * max_total / total) for w in widths]
    return widths


_DELETE_ACTIONS = {"review_radial_delete", "review_radial_delete_territory"}
_OUTER_ACTIONS = _DELETE_ACTIONS | {
    "review_radial_recalculate_selection",
    "review_radial_redetect_area",
    "review_radial_split_cluster",
    "review_radial_merge_clusters",
}
def _ring_slot(name: str, ring_slots: Mapping[str, int]) -> int:
    command = name.removeprefix("review_radial_")
    if command.startswith(("add_", "reclassify_")):
        command = command.removeprefix("add_").removeprefix("reclassify_")
    return ring_slots[command]


def _hover_markup(button: QPushButton, class_ids: Iterable[str]) -> str:
    text = str(button.property("label") or button.toolTip() or button.accessibleName() or "")
    if not text:
        return ""
    name = button.objectName()
    prefix = "review_radial_"
    key = shortcut_for(name.removeprefix(prefix), class_ids) if name.startswith(prefix) else None
    if key is None:
        return html.escape(text)
    index = text.lower().find(key.lower())
    if index < 0:
        return f"{html.escape(text)} (<u>{html.escape(key)}</u>)"
    end = index + len(key)
    return (f"{html.escape(text[:index])}<u>{html.escape(text[index:end])}</u>"
            f"{html.escape(text[end:])}")


def _angle_delta(angle: float, target: float) -> float:
    return (angle - target + math.pi) % (2.0 * math.pi) - math.pi


def _sector_path(center: QPointF, r_in: float, r_out: float, angle: float,
                 half: float, steps: int = 12) -> QPainterPath:
    path = QPainterPath()
    start, end = angle - half, angle + half
    for index in range(steps + 1):
        arc = start + (end - start) * index / steps
        point = QPointF(center.x() + r_out * math.cos(arc), center.y() + r_out * math.sin(arc))
        if index == 0:
            path.moveTo(point)
        else:
            path.lineTo(point)
    for index in range(steps, -1, -1):
        arc = start + (end - start) * index / steps
        path.lineTo(center.x() + r_in * math.cos(arc), center.y() + r_in * math.sin(arc))
    path.closeSubpath()
    return path


class _RingButton(QPushButton):
    """Ring QPushButton whose clickable region and painting match its shape.

    ``sector`` is ``(menu_center, r_in, r_out, bisector_angle, half_angle)`` in
    RadialMenu coordinates for ordinary actions; ``None`` makes a circular
    destructive Delete button around the widget rect centre.
    """

    def __init__(self, parent: QWidget, *,
                 sector: tuple[QPointF, float, float, float, float] | None = None) -> None:
        super().__init__(parent)
        self._sector = sector
        self.setMouseTracking(True)

    @property
    def sector(self) -> tuple[QPointF, float, float, float, float] | None:
        return self._sector

    def contains_menu(self, point: QPointF) -> bool:
        if self._sector is None:
            radius = min(self.width(), self.height()) / 2.0
            dx = point.x() - (self.x() + self.width() / 2.0)
            dy = point.y() - (self.y() + self.height() / 2.0)
            return dx * dx + dy * dy <= radius * radius
        center, r_in, r_out, angle, half = self._sector
        dx, dy = point.x() - center.x(), point.y() - center.y()
        distance = math.hypot(dx, dy)
        if distance < r_in or distance > r_out:
            return False
        return abs(_angle_delta(math.atan2(dy, dx), angle)) <= half

    def hitButton(self, pos: QPoint) -> bool:
        if not self.rect().contains(pos):
            return False
        return self.contains_menu(QPointF(self.mapToParent(pos)))

    def paintEvent(self, event) -> None:
        if self._sector is None:
            super().paintEvent(event)
            return
        icon = self.icon()
        if icon.isNull():
            return
        painter = QPainter(self)
        size = self.iconSize()
        rect = QRect(int((self.width() - size.width()) / 2),
                     int((self.height() - size.height()) / 2), size.width(), size.height())
        icon.paint(painter, rect, Qt.AlignCenter,
                   QIcon.Normal if self.isEnabled() else QIcon.Disabled,
                   QIcon.On if self.isDown() else QIcon.Off)


class RadialMenu(QWidget):
    """Circular radial popup; see module docstring for the constructor contract."""

    def __init__(self, parent: QWidget, anchor: QPoint, actions: Sequence[Action],
                 dismiss: Callable[[], None], *, ui_metadata: UiMetadata,
                 center_label: str, targets: Sequence[Action] = (), hint: str = "") -> None:
        super().__init__(parent)
        self.setObjectName("review_radial_menu")
        for attribute, value in (
            (Qt.WA_TranslucentBackground, True), (Qt.WA_NoSystemBackground, True),
            (Qt.WA_ShowWithoutActivating, True),
        ):
            self.setAttribute(attribute, value)
        self.setFocusPolicy(Qt.NoFocus)
        self._ui_metadata = ui_metadata
        self._radial = ui_metadata.radial
        self._slots = max(1, int(self._radial.slots))
        self._sector_half = math.radians(180.0 / self._slots - _SECTOR_GAP_DEG / 2.0)
        self._dismiss_callback, self._dismissed = dismiss, False
        self._center_text, self._hint_text = str(center_label), str(hint or "")
        self.buttons: dict[str, QPushButton] = {}
        self.target_buttons: list[QPushButton] = []
        self.center_label_widget: QLabel | None = None
        self.hint_widget: QLabel | None = None
        self._owned_buttons: list[QPushButton] = []
        self._hovered: QPushButton | None = None
        self._hover_label: QLabel | None = None
        self._sector_buttons: list[_RingButton] = []
        self._native_pressed: QPushButton | None = None
        self.setMouseTracking(True)

        ring, outer = [], []
        for action in actions:
            if action[0] in _OUTER_ACTIONS:
                outer.append(action)
            else:
                ring.append((_ring_slot(action[0], self._radial.ring_slots), action))
        self._ring_slots = ring
        self._outer_actions, self._targets = outer, list(targets or ())
        self._build(anchor)
        self._build_hover_label()
        QToolTip.hideText()

    def dismiss(self) -> None:
        """Close once and notify the owner (idempotent)."""
        if self._dismissed:
            return
        self._dismissed = True
        pressed, self._native_pressed = self._native_pressed, None
        if pressed is not None:
            pressed.setDown(False)
        self.hide()
        callback, self._dismiss_callback = self._dismiss_callback, lambda: None
        callback()

    def hover_at(self, parent_pos: QPoint) -> None:
        """Preview the button under a forwarded parent-coordinate point, or clear it."""
        if self._dismissed or not self.isVisible():
            self._set_hover(None)
            return
        self._set_hover(self._button_at(parent_pos))

    def activate_at(self, parent_pos: QPoint) -> bool:
        """Dispatch the button under a forwarded parent-coordinate point once."""
        if self._dismissed or not self.isVisible():
            return False
        button = self._button_at(parent_pos)
        if button is None:
            return False
        button.click()
        return self._dismissed

    def _button_at(self, parent_pos: QPoint) -> QPushButton | None:
        local = self.mapFromParent(parent_pos)
        if not self.rect().contains(local):
            return None
        return self._button_local(local)

    def _button_local(self, local: QPoint) -> QPushButton | None:
        if not self.rect().contains(local):
            return None
        point = QPointF(local)
        # Later-owned buttons paint above earlier ones (outer danger buttons
        # above ring slots), so hit-test in reverse to keep overlaps reachable.
        for button in reversed(self._owned_buttons):
            if not button.isVisible() or not button.isEnabled():
                continue
            if isinstance(button, _RingButton):
                if button.contains_menu(point):
                    return button
            elif button.geometry().contains(local):
                return button
        return None

    def _build_hover_label(self) -> None:
        parent = self.parentWidget() or self
        label = QLabel(parent)
        label.setObjectName("review_radial_hover_label")
        label.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        label.setAttribute(Qt.WA_ShowWithoutActivating, True)
        label.setFocusPolicy(Qt.NoFocus)
        label.setAlignment(Qt.AlignCenter)
        label.setTextFormat(Qt.RichText)
        label.setStyleSheet(
            "#review_radial_hover_label { background: rgba(14,20,28,248); "
            "color: #eaf7ff; border: 1px solid rgba(120,186,218,220); "
            "border-radius: 4px; padding: 2px 6px; font-size: 11px; }"
        )
        label.hide()
        self._hover_label = label
        self.destroyed.connect(label.deleteLater)

    @staticmethod
    def _set_preview(button: QPushButton, active: bool) -> None:
        value = "true" if active else "false"
        if button.property("menuHover") == value:
            return
        button.setProperty("menuHover", value)
        button.style().unpolish(button)
        button.style().polish(button)
        button.update()

    def _set_hover(self, button: QPushButton | None) -> None:
        if button is not None and (self._dismissed or not self.isVisible()):
            button = None
        if button is self._hovered:
            return
        previous, self._hovered = self._hovered, button
        if previous is not None:
            self._set_preview(previous, False)
        if button is None:
            self._hide_hover_label()
        else:
            self._set_preview(button, True)
            self._show_hover_label(button)
        self.update()

    def _show_hover_label(self, button: QPushButton) -> None:
        label = self._hover_label
        container = label.parentWidget() if label is not None else None
        if label is None or container is None:
            return
        text = _hover_markup(button, self._ui_metadata.classes)
        if not text:
            self._hide_hover_label()
            return
        label.setText(text)
        label.ensurePolished()
        hint = label.sizeHint()
        width = max(1, min(int(hint.width()) + 16, max(1, container.width() - 8)))
        height = max(1, int(hint.height()) + 6)
        label.resize(width, height)
        origin = self.mapTo(container, QPoint(0, 0)) if container is not self else QPoint(0, 0)
        x = origin.x() + (self.width() - width) // 2
        y = origin.y() - height - 6
        max_x = max(4, container.width() - width - 4)
        max_y = max(4, container.height() - height - 4)
        label.move(max(4, min(max_x, x)), max(4, min(max_y, y)))
        label.show()
        label.raise_()

    def _hide_hover_label(self) -> None:
        if self._hover_label is not None:
            self._hover_label.hide()

    def _dispose_hover_label(self) -> None:
        label, self._hover_label = self._hover_label, None
        if label is not None:
            label.hide()
            label.setParent(None)
            label.deleteLater()

    def _layout(self, chooser: bool, target_w: list[float], scale: float) -> dict:
        btn_r = max(14.0, (_RING_BTN_D / 2.0) * scale)
        btn_d = 2.0 * btn_r
        fixed = not chooser
        ring_r = _MIN_RING_R * scale
        if fixed:  # fixed eight-slot compass ring: radius independent of action count
            ring_r = max(ring_r, (btn_d + 10.0 * scale) / (2.0 * math.sin(math.pi / self._slots)))
        disc_r = ring_r + btn_r + _DISC_PAD * scale
        center_r = min(27.0, max(18.0, 26.0 * scale))
        if chooser:
            # The overlap chooser has two stacked targets, not an empty action ring.
            disc_r = max(91.0 * scale, max(target_w, default=0.0) / 2.0 + 18.0)
            center_r = 15.0 * scale
        delete_r = disc_r + _DELETE_GAP * scale + btn_r

        ring_pos = [(ring_r * math.cos(math.radians(-90.0 + i * 360.0 / self._slots)),
                     ring_r * math.sin(math.radians(-90.0 + i * 360.0 / self._slots)))
                    for i in range(self._slots)] if fixed else []

        min_x, max_x = -disc_r, disc_r
        # Reserve the chooser pill row and delete orbit even if no button is there.
        min_y = -disc_r - 8.0 - _TARGET_H if fixed else -disc_r
        max_y = delete_r + btn_r if fixed else disc_r
        target_pos = []
        if chooser:
            target_pos = [
                (-width / 2.0, -18.0 + i * (_TARGET_H + 4.0))
                for i, width in enumerate(target_w)
            ]
        elif target_w:
            gaps = _TARGET_GAP * (len(target_w) - 1)
            room = 2.0 * disc_r - gaps
            width_sum = sum(target_w)
            if width_sum > room:
                target_w = [width * room / width_sum for width in target_w]
            row_w = sum(target_w) + gaps
            left = -row_w / 2.0
            for width in target_w:
                target_pos.append((left, min_y))
                left += width + _TARGET_GAP
        delete_centers = []
        outer_count = len(self._outer_actions)
        if outer_count:
            spacing = btn_d + 6.0 * scale
            # One outer action keeps the historical exact centre; multiple
            # split side-by-side around it without touching ring buttons.
            start = -(outer_count - 1) * spacing / 2.0
            delete_centers = [(start + i * spacing, delete_r) for i in range(outer_count)]
            half_span = abs(start) + btn_r
            min_x = min(min_x, -half_span)
            max_x = max(max_x, half_span)
        min_x, max_x, min_y, max_y = min_x - _MARGIN, max_x + _MARGIN, min_y - _MARGIN, max_y + _MARGIN
        return {
            "w": max(1, int(math.ceil(max_x - min_x))), "h": max(1, int(math.ceil(max_y - min_y))),
            "ox": -min_x, "oy": -min_y, "btn_r": btn_r, "btn_d": btn_d, "ring_r": ring_r,
            "disc_r": disc_r, "center_r": center_r, "ring_pos": ring_pos,
            "delete_r": delete_r, "delete_centers": delete_centers,
            "target_pos": target_pos, "target_w": target_w,
        }

    def _build(self, anchor: QPoint) -> None:
        parent = self.parentWidget()
        parent_w = float(parent.width()) if parent is not None else 0.0
        parent_h = float(parent.height()) if parent is not None else 0.0
        target_w = _target_widths([label for _n, label, _cb in self._targets], max(0.0, parent_w - 16.0))
        chooser = not (self._ring_slots or self._outer_actions)
        scale, geo = 1.0, {}
        for _attempt in range(4):
            geo = self._layout(chooser, target_w, scale)
            if parent_w <= 0 or parent_h <= 0 or (geo["w"] <= parent_w and geo["h"] <= parent_h):
                break
            factor = min(parent_w / geo["w"], parent_h / geo["h"])
            if factor >= 0.999:
                break
            scale = max(0.45, scale * factor * 0.96)

        ox, oy, btn_r, btn_d = float(geo["ox"]), float(geo["oy"]), float(geo["btn_r"]), float(geo["btn_d"])
        self._btn_d, self._ox, self._oy = btn_d, ox, oy
        self._disc_r, self._ring_r, self._center_r = float(geo["disc_r"]), float(geo["ring_r"]), float(geo["center_r"])
        self._center_y = oy - self._disc_r * 0.60 if chooser else oy
        self.resize(int(geo["w"]), int(geo["h"]))
        self.setStyleSheet(_STYLE.replace("{R}", str(max(1, int(round(btn_d / 2.0))))))

        disc_center = QPointF(ox, oy)
        r_in, r_out = self._ring_r - btn_r, self._ring_r + btn_r
        for slot, action in self._ring_slots:
            pos = geo["ring_pos"][slot]
            angle = math.radians(-90.0 + slot * 360.0 / self._slots)
            button = self._ring_button(
                *action, danger=False, sector=(disc_center, r_in, r_out, angle, self._sector_half)
            )
            button.move(int(round(ox + pos[0] - btn_r)), int(round(oy + pos[1] - btn_r)))
            self.buttons.setdefault(action[0], button)
            self._sector_buttons.append(button)
        for action, (dcx, dcy) in zip(self._outer_actions, geo["delete_centers"]):
            button = self._ring_button(
                *action, danger=action[0] in _DELETE_ACTIONS
            )
            button.move(int(round(ox + dcx - btn_r)), int(round(oy + dcy - btn_r)))
            self.buttons.setdefault(action[0], button)
        for index, (action, pos) in enumerate(zip(self._targets, geo["target_pos"])):
            button = self._target_button(*action, proposed=index == 0)
            button.setFixedSize(int(round(geo["target_w"][index])), int(round(_TARGET_H)))
            button.move(int(round(ox + pos[0])), int(round(oy + pos[1])))
            self.target_buttons.append(button)

        center_size = max(38, int(round(self._center_r * 2.0 - 4.0)))
        center = QLabel(self._center_text, self)
        center.setObjectName("review_radial_center")
        center.setAlignment(Qt.AlignCenter)
        center.setFocusPolicy(Qt.NoFocus)
        center.setAttribute(Qt.WA_TransparentForMouseEvents, True)
        center.setAccessibleName(self._center_text)
        center.setGeometry(int(round(ox - center_size / 2.0)), int(round(self._center_y - center_size / 2.0)),
                           center_size, center_size)
        center.show()
        self.center_label_widget = center

        if self._hint_text:
            clear_r = max(20.0, self._ring_r - btn_r - 4.0)
            hint_w = max(44, int(round(min(2.0 * clear_r - 14.0, 136.0))))
            hint_h = max(20, int(round(min(36.0, self._ring_r - btn_r - 24.0))))
            hint = QLabel(self._hint_text, self)
            hint.setObjectName("review_radial_hint")
            hint.setAlignment(Qt.AlignCenter)
            hint.setWordWrap(True)
            hint.setFocusPolicy(Qt.NoFocus)
            hint.setAttribute(Qt.WA_TransparentForMouseEvents, True)
            hint_y = oy + 42.0 if chooser else oy + self._center_r - 1.0
            hint.setGeometry(int(round(ox - hint_w / 2.0)), int(round(hint_y)),
                             hint_w, hint_h)
            hint.show()
            self.hint_widget = hint

        self.setAccessibleName(f"Radial menu {self._center_text}")
        self.setAccessibleDescription(self._hint_text or f"{len(self.buttons)} actions")
        if parent is not None:
            x = int(anchor.x()) - int(round(ox))
            y = int(anchor.y()) - int(round(oy))
            min_y = min(36, max(0, parent.height() - self.height()))
            self.move(max(0, min(max(0, parent.width() - self.width()), x)),
                      max(min_y, min(parent.height() - self.height(), y)))

    def _ring_button(self, name: str, label: str, callback: Callable[[], None], *, danger: bool,
                     sector: tuple[QPointF, float, float, float, float] | None = None) -> QPushButton:
        kind, badge = _icon_spec(name, label, self._radial)
        button = _RingButton(self, sector=sector)
        button.setObjectName(name)
        for key, value in (
            ("role", "ring"), ("danger", "true" if danger else "false"),
            ("label", label), ("iconKind", kind),
        ):
            button.setProperty(key, value)
        if badge:
            button.setProperty("iconBadge", badge)
        if sector is not None:
            button.setProperty("shape", "sector")
        if kind in ("lock_open", "lock_closed"):
            button.setProperty("lockState", "unlocked" if kind == "lock_open" else "locked")
        button.setAccessibleName(label)
        button.setToolTip(label)
        button.setIcon(_make_icon(kind, badge, danger or kind == "delete", radial=self._radial))
        button.setIconSize(QSize(24, 24))
        button.setFixedSize(int(round(self._btn_d)), int(round(self._btn_d)))
        button.setFocusPolicy(Qt.NoFocus)
        button.setCursor(Qt.PointingHandCursor)
        button.installEventFilter(self)
        button.clicked.connect(lambda _checked=False: self._trigger(callback))
        button.pressed.connect(self.update)
        button.released.connect(self.update)
        self._owned_buttons.append(button)
        return button

    def _target_button(self, name: str, label: str, callback: Callable[[], None], *, proposed: bool) -> QPushButton:
        button = QPushButton(label, self)
        button.setObjectName(name)
        for key, value in (("role", "target"), ("label", label)):
            button.setProperty(key, value)
        button.setProperty("proposed", bool(proposed))
        button.setAccessibleName(label)
        button.setAccessibleDescription(f"Proposed option: {label}" if proposed else f"Option: {label}")
        button.setToolTip(f"Proposed · {label}" if proposed else label)
        button.setFocusPolicy(Qt.NoFocus)
        button.setCursor(Qt.PointingHandCursor)
        button.installEventFilter(self)
        button.clicked.connect(lambda _checked=False: self._trigger(callback))
        self._owned_buttons.append(button)
        return button

    def _trigger(self, callback: Callable[[], None]) -> None:
        if self._dismissed:
            return
        self.dismiss()
        callback()

    @staticmethod
    def _pointer_on(button: QPushButton, local: QPoint | None = None) -> bool:
        if not isinstance(button, _RingButton):
            return True
        if local is None:
            local = button.mapFromGlobal(QCursor.pos())
        return button.contains_menu(QPointF(button.mapToParent(local)))

    def eventFilter(self, obj, event) -> bool:
        if obj in self._owned_buttons:
            etype = event.type()
            if etype == QEvent.ToolTip:
                return True
            if isinstance(obj, _RingButton) and etype in (QEvent.Enter, QEvent.MouseMove):
                if etype == QEvent.MouseMove:
                    self._set_hover(
                        self._button_local(obj.mapToParent(event.position().toPoint()))
                    )
                else:
                    parent = self.parentWidget()
                    if parent is not None:
                        self._set_hover(
                            self._button_at(parent.mapFromGlobal(QCursor.pos()))
                        )
                    else:
                        self._set_hover(obj if self._pointer_on(obj) else None)
            elif etype == QEvent.Enter:
                self._set_hover(obj if self._pointer_on(obj) else None)
            elif etype == QEvent.Leave and self._hovered is obj:
                self._set_hover(None)
        return super().eventFilter(obj, event)

    def keyPressEvent(self, event) -> None:
        if event.key() != Qt.Key_Escape:
            super().keyPressEvent(event)
            return
        self.dismiss()
        event.accept()

    def contextMenuEvent(self, event) -> None:
        self.dismiss()
        event.accept()

    def mousePressEvent(self, event) -> None:
        if event.button() == Qt.LeftButton and not self._dismissed:
            button = self._button_local(event.position().toPoint())
            if button is not None:
                self._native_pressed = button
                button.setDown(True)
                self._set_hover(button)
                self.update()
                event.accept()
                return
        self.dismiss()
        event.accept()

    def mouseReleaseEvent(self, event) -> None:
        button, self._native_pressed = self._native_pressed, None
        if button is not None:
            button.setDown(False)
        if (
            button is not None
            and not self._dismissed
            and event.button() == Qt.LeftButton
            and self._button_local(event.position().toPoint()) is button
        ):
            button.click()
        self.update()
        event.accept()

    def mouseMoveEvent(self, event) -> None:
        if not self._dismissed:
            self._set_hover(self._button_local(event.position().toPoint()))
        event.accept()

    def hideEvent(self, event) -> None:
        pressed, self._native_pressed = self._native_pressed, None
        if pressed is not None:
            pressed.setDown(False)
        self._set_hover(None)
        self._dispose_hover_label()
        super().hideEvent(event)

    def paintEvent(self, event) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.Antialiasing, True)
        center = QPointF(self._ox, self._oy)
        painter.setPen(QPen(QColor(120, 186, 218, 205), 1.4))
        painter.setBrush(QColor(14, 20, 28, 232))
        painter.drawEllipse(center, self._disc_r, self._disc_r)
        for button in self._sector_buttons:
            sector = button.sector
            if button.isHidden() or sector is None:
                continue
            sector_center, r_in, r_out, angle, half = sector
            danger = button.property("danger") == "true"
            if button.isDown():
                fill, border = (72, 36, 42, 246), (255, 158, 146)
            elif self._hovered is button or button.property("menuHover") == "true":
                fill, border = ((72, 36, 42, 246), (255, 158, 146)) if danger else (
                    (42, 68, 88, 248), (112, 236, 255))
            else:
                fill, border = ((46, 26, 30, 236), (188, 96, 96, 230)) if danger else (
                    (27, 40, 53, 238), (96, 136, 162, 228))
            painter.setPen(QPen(QColor(*border), 1.0))
            painter.setBrush(QColor(*fill))
            painter.drawPath(_sector_path(sector_center, r_in, r_out, angle, half))
        painter.setPen(QPen(QColor(80, 240, 255, 235), 1.6))
        painter.setBrush(QColor(12, 22, 32, 248))
        painter.drawEllipse(QPointF(self._ox, self._center_y), self._center_r, self._center_r)
