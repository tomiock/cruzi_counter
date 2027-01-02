"""Zoomable review canvas with contour editing, overlays and radial actions."""

from __future__ import annotations

import ctypes
import math
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, QRect, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QCursor,
    QFont,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QPixmap,
    QPolygonF,
    QRegion,
)
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsPathItem,
    QGraphicsPixmapItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsView,
    QWidget,
)

from ..core.api import (
    build_cluster_contour_polygon,
    compact_polygon,
    point_in_polygon,
    segments_intersect,
    signed_polygon_area,
)
from ..review.api import UiMetadata
from .channels import (
    channel_scopes,
    default_channel_scope,
    scope_allows_action,
    scope_allows_kind,
    scope_is_combined,
    scope_is_host,
)
from .keymap import action_for, is_key
from .radial import RadialMenu, _make_icon

_DRAG_THRESHOLD_PX = 4.0
_HANDLE_RADIUS_PX = 5.0
_HANDLE_HIT_PX = 9.0
_EDGE_HIT_IMAGE_PX = 9.0
_CONTOUR_HALO_IMAGE_PX = 5.0
_PARASITE_HALO_IMAGE_PX = 4.0
_DEFAULT_LINK_ALPHA = 110
_SELECTED_LINK_COLOR = (255, 220, 0)
_SELECTED_LINK_COLOR = (255, 220, 0)
_SELECTED_LINK_WIDTH = 1.6
# Mark outlines keep a constant on-screen width so zooming never covers a mark.
_PARASITE_MAX_WIDTH = 1.6
_DEFAULT_NUCLEUS_UNINFECTED_ALPHA = 200
_DEFAULT_NUCLEUS_INFECTED_ALPHA = 240
_DEFAULT_UNCERTAIN_RING_ALPHA = 230
_CLOSE_HIT_PX = 10.0
_V_HOLD_MS = 150
_V_CIRCLE_RADIUS_PX = 72.0
_MERGE_PX = 8.0
_LEFT_SHIFT_SCAN = 0x2A
_RIGHT_SHIFT_SCAN = 0x36
_EDGE_MIDDLE_MIN = 0.25
_EDGE_MIDDLE_MAX = 0.75

_ARMED_COMMANDS = ("exclude", "discard", "lock", "unassign", "delete")
_MIN_ZOOM = 1.0 / 64.0
_MAX_ZOOM = 64.0
# One-gesture nucleus: polygon sides, radius limits (image px) and the pointer
# travel (view px) below which a press is a click that takes the typical size.
_NUCLEUS_SIDES = 10
_NUCLEUS_AREA_PER_R2 = _NUCLEUS_SIDES / 2 * math.sin(math.tau / _NUCLEUS_SIDES)
_NUCLEUS_MIN_RADIUS = 8.0
_NUCLEUS_MAX_RADIUS = 140.0
_NUCLEUS_CLICK_PX = 6.0
_NUCLEUS_DEFAULT_RADIUS = 23.0

def _circle_contour(cx: float, cy: float, radius: float) -> list[tuple[float, float]]:
    r = max(float(radius), 1.0)
    return [
        (cx + r * math.cos(2.0 * math.pi * i / 48.0), cy + r * math.sin(2.0 * math.pi * i / 48.0))
        for i in range(48)
    ]


def _label_mask(
    labels: np.ndarray,
    nucleus_id: int,
    center: Optional[tuple[float, float]] = None,
    radius: float = 0.0,
) -> Optional[tuple[np.ndarray, int, int]]:
    """Return a binary label mask and its (x0, y0) crop offset.

    Cropping around the known centroid keeps per-nucleus extraction cheap on
    dense fields; an uncertain/invalid crop falls back to the full frame so the
    contour never silently degrades.
    """
    labels = np.asarray(labels)
    if labels.ndim != 2:
        return None
    h, w = labels.shape[:2]
    if center is not None and w > 0 and h > 0:
        cx, cy = float(center[0]), float(center[1])
        pad = int(math.ceil(max(float(radius), 1.0) * 2.5 + 8.0))
        x0 = max(0, int(math.floor(cx)) - pad)
        y0 = max(0, int(math.floor(cy)) - pad)
        x1 = min(w, int(math.ceil(cx)) + pad + 1)
        y1 = min(h, int(math.ceil(cy)) + pad + 1)
        if x1 > x0 and y1 > y0:
            sub = labels[y0:y1, x0:x1]
            mask = (sub == int(nucleus_id)).astype(np.uint8)
            if mask.any():
                cut = (
                    (x0 > 0 and bool(mask[:, 0].any()))
                    or (y0 > 0 and bool(mask[0, :].any()))
                    or (x1 < w and bool(mask[:, -1].any()))
                    or (y1 < h and bool(mask[-1, :].any()))
                )
                if not cut:
                    return mask, x0, y0
    mask = (labels == int(nucleus_id)).astype(np.uint8)
    if not mask.any():
        return None
    return mask, 0, 0


def _contour_from_labels(
    labels: np.ndarray,
    nucleus_id: int,
    center: Optional[tuple[float, float]] = None,
    radius: float = 0.0,
) -> Optional[list[tuple[float, float]]]:
    """Compact view/edit polygon (<=14 vertices) staged from the exact label mask."""
    crop = _label_mask(labels, nucleus_id, center, radius)
    if crop is None:
        return None
    mask, x0, y0 = crop
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    compact = compact_polygon(c)
    if compact is None:
        return None
    arr = np.asarray(compact, dtype=np.float64).reshape(-1, 2)
    if len(arr) < 3:
        return None
    pts = [(float(x) + x0, float(y) + y0) for x, y in arr]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    return pts if len(pts) >= 3 else None


def _raw_contour_from_labels(
    labels: np.ndarray,
    nucleus_id: int,
    center: Optional[tuple[float, float]] = None,
    radius: float = 0.0,
) -> Optional[list[tuple[float, float]]]:
    """Unsimplified raster boundary for separate exact-fidelity display."""
    crop = _label_mask(labels, nucleus_id, center, radius)
    if crop is None:
        return None
    mask, x0, y0 = crop
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    pts = [(float(p[0][0]) + x0, float(p[0][1]) + y0) for p in c]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    return pts if len(pts) >= 3 else None


def _contour_from_crop_mask(
    mask: np.ndarray,
    x0: int,
    y0: int,
    *,
    compact: bool,
) -> Optional[list[tuple[float, float]]]:
    """Recover the outer contour of an archived cropped binary mask."""
    contours, _ = cv2.findContours(
        np.asarray(mask, dtype=np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE
    )
    if not contours:
        return None
    c = max(contours, key=cv2.contourArea)
    if compact:
        compact_pts = compact_polygon(c)
        if compact_pts is None:
            return None
        arr = np.asarray(compact_pts, dtype=np.float64).reshape(-1, 2)
        if len(arr) < 3:
            return None
        pts = [(float(x) + x0, float(y) + y0) for x, y in arr]
    else:
        pts = [(float(p[0][0]) + x0, float(p[0][1]) + y0) for p in c]
    if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
        pts = pts[:-1]
    return pts if len(pts) >= 3 else None


def _archived_discarded_contour(
    result, nucleus_id: int, *, compact: bool
) -> Optional[list[tuple[float, float]]]:
    state = result.review_state
    if state is None:
        return None
    crop = state.discarded_nucleus_mask(int(nucleus_id))
    if crop is None:
        return None
    mask, x0, y0 = crop
    return _contour_from_crop_mask(mask, x0, y0, compact=compact)


def _all_nuclei(result) -> list:
    """Live nuclei plus border blockers/revived border nuclei, deduplicated by id."""
    seen: set[int] = set()
    out: list = []
    for group in (
        getattr(result, "nuclei", None) or (),
        getattr(result, "border_nuclei", None) or (),
    ):
        for nucleus in group:
            try:
                nid = int(nucleus.id)
            except (TypeError, ValueError, AttributeError):
                continue
            if nid in seen:
                continue
            seen.add(nid)
            out.append(nucleus)
    return out


def _is_border_out(nucleus) -> bool:
    """Mirror effective_border_state without mutating the result."""
    state = getattr(nucleus, "border_state", None)
    if state in ("in", "out"):
        return state == "out"
    try:
        nid = int(getattr(nucleus, "id", 0))
    except (TypeError, ValueError):
        nid = 0
    return nid < 0 or bool(getattr(nucleus, "touches_border", False))


def _id_set(values) -> set[int]:
    out: set[int] = set()
    for value in values or ():
        if hasattr(value, "id"):
            value = value.id
        try:
            out.add(int(value))
        except (TypeError, ValueError):
            continue
    return out


def _normalize_territories(territories) -> dict[int, list[tuple[float, float]]]:
    if territories is None:
        return {}
    out: dict[int, list[tuple[float, float]]] = {}
    items = territories.items() if hasattr(territories, "items") else territories
    for entry in items:
        try:
            key, raw_pts = entry
            nid = int(key)
        except (TypeError, ValueError):
            continue
        pts: list[tuple[float, float]] = []
        for point in raw_pts or ():
            try:
                if hasattr(point, "x") and callable(point.x):
                    x, y = float(point.x()), float(point.y())
                else:
                    x, y = float(point[0]), float(point[1])
            except (TypeError, ValueError, IndexError):
                pts = []
                break
            if math.isfinite(x) and math.isfinite(y):
                pts.append((x, y))
        if len(pts) >= 2 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
            pts = pts[:-1]
        if len(pts) >= 3:
            out[nid] = pts
    return out


def _pen_key(pen: QPen) -> tuple:
    style = pen.style()
    return (
        pen.color().rgba(),
        pen.widthF(),
        style,
        pen.isCosmetic(),
        tuple(pen.dashPattern()) if style == Qt.CustomDashLine else (),
    )


def _screen_pen(pen: QPen) -> QPen:
    """Keep overlay strokes one width on screen, so zoom never thickens them."""
    pen.setCosmetic(True)
    return pen


class _ReusingScene:
    """Scene stand-in for one overlay redraw.

    A shape identical to one already on screen keeps its item, so Qt repaints
    only what changed.  Callers restyle whatever they get back; brush and
    tooltip are reset here because only some callers set them.
    """

    def __init__(
        self, scene: QGraphicsScene, previous: dict[tuple, list[QGraphicsItem]]
    ) -> None:
        self._scene = scene
        self._previous = previous
        self._current: dict[tuple, list[QGraphicsItem]] = {}

    def _item(self, key: tuple, create: Callable[[], QGraphicsItem]) -> QGraphicsItem:
        bucket = self._previous.get(key)
        if bucket:
            item = bucket.pop()
            item.setToolTip("")
        else:
            item = create()
        self._current.setdefault(key, []).append(item)
        return item

    def addPolygon(self, points, pen: QPen):
        pen = _screen_pen(pen)
        key = ("polygon", np.asarray(points, dtype=np.float64).tobytes(), _pen_key(pen))
        item = self._item(
            key,
            lambda: self._scene.addPolygon(
                QPolygonF([QPointF(float(x), float(y)) for x, y in points]), pen
            ),
        )
        item.setBrush(QBrush(Qt.NoBrush))
        return item

    def addLine(self, x1: float, y1: float, x2: float, y2: float, pen: QPen):
        pen = _screen_pen(pen)
        return self._item(
            ("line", x1, y1, x2, y2, _pen_key(pen)),
            lambda: self._scene.addLine(x1, y1, x2, y2, pen),
        )

    def addEllipse(
        self,
        x: float,
        y: float,
        w: float,
        h: float,
        pen: QPen,
        brush: Optional[QBrush] = None,
    ):
        pen = _screen_pen(pen)
        fill = QBrush(Qt.NoBrush) if brush is None else brush
        return self._item(
            ("ellipse", x, y, w, h, _pen_key(pen), fill.style(), fill.color().rgba()),
            lambda: self._scene.addEllipse(x, y, w, h, pen, fill),
        )

    def addSimpleText(self, text: str, font: QFont):
        return self._item(
            ("text", text, font.key()),
            lambda: self._scene.addSimpleText(text, font),
        )

    def commit(self) -> dict[tuple, list[QGraphicsItem]]:
        """Remove the items no longer drawn and return the ones that are."""
        for bucket in self._previous.values():
            for item in bucket:
                self._scene.removeItem(item)
        return self._current


@dataclass
class _GrowState:
    """A nucleus being sized from its center."""

    center: tuple[float, float]
    origin_view_pos: QPointF
    radius: float = 0.0
    dragged: bool = False


@dataclass
class _DragState:
    nucleus_id: int
    vertex_index: int
    origin_xy: tuple[float, float]
    origin_view_pos: QPointF
    origin_vertex_view: QPointF
    active: bool = False
    kind: str = "nucleus"


class ContourCanvas(QGraphicsView):
    """Zoomable, pannable review canvas with compact contour selection, editing and radial actions.

    Review hits use the exact segmented raster label for interiors (with a small
    screen-pixel halo at visible contours); a parasite within 9 view pixels wins,
    and Shift bypasses parasites to deliberately target nuclei under overlays.
    Assign clicks already target nuclei only after the source parasite is captured.
    """

    geometry_committed = Signal(int, object)
    territory_geometry_committed = Signal(int, object)
    recalculate_requested = Signal()
    undo_requested = Signal()
    contour_mode_requested = Signal()
    gesture_finished = Signal()
    selection_changed = Signal()
    mode_changed = Signal()
    command_requested = Signal(str, object)
    batch_command_requested = Signal(str, object, object)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        *,
        ui_metadata: UiMetadata,
    ) -> None:
        super().__init__(parent)
        self._ui_metadata = ui_metadata
        self._overlay_style = ui_metadata.overlay.style
        self._overlay_labels = ui_metadata.overlay.labels
        cp = ui_metadata.canvas_palette
        self._select_color = QColor(*cp.select)
        self._lasso_color = QColor(*cp.lasso)
        self._group_highlight_color = QColor(*cp.group_highlight)
        self._discarded_color = QColor(*cp.discarded)
        self._excluded_color = QColor(*cp.excluded)
        self._border_out_color = QColor(*cp.border_out)
        self._territory_color = QColor(*cp.territory)
        self._territory_repair_color = QColor(*cp.territory_repair)
        self._raw_contour_color = QColor(*cp.raw_contour)
        self._review_color = QColor(*cp.review)
        self._review_label_color = QColor(*cp.review_label)
        self._class_keys = tuple(ui_metadata.classes.keys())
        self._primary_class = self._class_keys[0] if self._class_keys else ""
        manual_assign = tuple(ui_metadata.manual_assign_classes)
        self._assignable_classes = frozenset(
            manual_assign
            or ((self._primary_class,) if self._primary_class else ())
        )
        self._hit_radii = {k: float(v.hit_radius) for k, v in ui_metadata.classes.items()}
        self._default_hit_radius = max(self._hit_radii.values(), default=8.0)
        self._uncertain_hit_radius = float(ui_metadata.uncertain_hit_radius)
        self._group_kind_text = {
            k: (v.label.lower() if v.label else k) for k, v in ui_metadata.classes.items()
        }
        self._add_tools = tuple(f"add_{k}" for k in self._class_keys)
        self._add_tool_kind = {f"add_{k}": k for k in self._class_keys}
        self._tools = (
            "review",
            "edit",
            "draw_territory",
            *self._add_tools,
            "move_parasite",
            "assign",
        )
        self.setObjectName("review_canvas")
        self.setScene(QGraphicsScene(self))
        self.setRenderHints(QPainter.Antialiasing | QPainter.SmoothPixmapTransform)
        self.setBackgroundBrush(QBrush(QColor(18, 20, 24)))
        self.setMouseTracking(True)
        self._pixmap_item: Optional[QGraphicsPixmapItem] = None
        self._overlay_items: list[QGraphicsItem] = []
        self._overlay_pool: dict[tuple, list[QGraphicsItem]] = {}
        # (labels array, {(id, x, y, radius): outline}); labels are replaced,
        # never edited in place, so outlines live as long as the array does.
        self._label_contours: tuple[Optional[np.ndarray], dict] = (None, {})
        self._preview_items: list[QGraphicsItem] = []
        self._panning = False
        self._pan_start = QPointF()
        self._img_w = 0
        self._img_h = 0
        self.setFocusPolicy(Qt.StrongFocus)
        self.viewport().setMouseTracking(True)
        # NoAnchor keeps the camera explicit: wheel re-centers around the cursor,
        # resize never drifts, and hidden scrollbars stay programmatically pannable.
        self.setTransformationAnchor(QGraphicsView.NoAnchor)
        self.setResizeAnchor(QGraphicsView.NoAnchor)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarAlwaysOff)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarAlwaysOff)

        self._result = None
        self._result_sample_id = None
        self._show_overlays = False
        self._show_links = True
        self._show_numbers = True
        self._contours: dict[int, list[tuple[float, float]]] = {}
        self._display_contours: dict[int, list[tuple[float, float]]] = {}
        self._raw_contours: dict[int, list[tuple[float, float]]] = {}
        self._ghost_nuclei: set[int] = set()
        self._parasite_by_id: dict[int, object] = {}
        self._show_exact_boundary = False
        self._nucleus_review: dict[int, str] = {}

        self._selection: Optional[tuple[str, int]] = None
        self._selection_id: Optional[int] = None
        self._selected_parasite_id: Optional[int] = None
        self._selected_vertex = -1
        self._tool = "review"
        self._contour_mode = False
        self._armed_command: Optional[str] = None
        self._overlays_hidden = False
        self._scope = default_channel_scope(ui_metadata)
        self._drag: Optional[_DragState] = None
        self._pan_button = None
        self._space_down = False
        self._last_view_pos = QPointF(-1e9, -1e9)
        self._radial: Optional[RadialMenu] = None
        self._radial_targets: list[tuple[str, int]] = []
        self._radial_target: Optional[tuple[str, int]] = None
        self._radial_last_click: Optional[QPointF] = None
        self._radial_view_pos: Optional[QPointF] = None
        self._radial_click_pos: Optional[QPointF] = None
        # Scene point under the right press that opened the radial; survives
        # chooser, target cycling and zoom so adds never use the release point.
        self._radial_origin_scene: Optional[QPointF] = None
        self._radial_mark_start: Optional[QPointF] = None
        self._radial_mark_moved = False
        self._radial_group = False
        self._lasso_points: Optional[list[QPointF]] = None
        self._lasso_start_view: Optional[QPointF] = None
        self._lasso_moved = False
        self._lasso_selection: tuple[tuple[str, int], ...] = ()
        self._lasso_polygon: tuple[tuple[float, float], ...] = ()
        self._lasso_path_item: Optional[QGraphicsPathItem] = None
        self._lasso_highlight_items: list[QGraphicsItem] = []
        self._lasso_host_targets: tuple[tuple[str, int], ...] = ()
        self._shift_left_down = False
        self._shift_right_down = False
        self._shift_unknown_down = False
        self._preview_poly: Optional[QGraphicsPolygonItem] = None
        self._handle_items: list[QGraphicsItem] = []
        self._watched_window: Optional[QWidget] = None

        self._draft_points: list[tuple[float, float]] = []
        self._draft_tool: Optional[str] = None
        self._grow: Optional[_GrowState] = None
        # Profile area limits (px) a drawn nucleus must respect.
        self.nucleus_area_limits: tuple[float, float] = (0.0, math.inf)
        self._assign_parasite_id: Optional[int] = None

        self._excluded_nuclei: set[int] = set()
        self._discarded_nuclei: set[int] = set()
        self._discarded_parasites: set[int] = set()
        self._created_nuclei: set[int] = set()
        self._created_parasites: set[int] = set()
        self._territories: dict[int, list[tuple[float, float]]] = {}
        self._territories_needing_repair: set[int] = set()
        self._locked_nuclei: set[int] = set()
        self._locked_parasites: set[int] = set()
        self._geometry_locked_nuclei: set[int] = set()
        self._cursor_shape = None
        self._cursor_action_icon: Optional[tuple[str, Optional[str], bool]] = None

        # V tap toggles markup; hold clears it only inside the pointer circle.
        self._v_down = False
        self._v_hold_active = False
        self._v_pointer_view: Optional[QPointF] = None
        self._v_prev_rect: Optional[QRect] = None
        self._v_timer = QTimer(self)
        self._v_timer.setSingleShot(True)
        self._v_timer.setTimerType(Qt.PreciseTimer)
        self._v_timer.setInterval(_V_HOLD_MS)
        self._v_timer.timeout.connect(self._begin_v_hold)
        self._merge_cursor: Optional[QCursor] = None
        self._magnifier_cursor: Optional[QCursor] = None
        self._mode_cursors: dict[tuple[str, Optional[str], bool], QCursor] = {}

    def fit_to_window(self) -> None:
        if self._pixmap_item is not None:
            self.fitInView(self._pixmap_item, Qt.KeepAspectRatio)

    def view_state(self) -> Optional[dict[str, float]]:
        """Return current absolute zoom scale and normalized pan center."""
        if self._img_w <= 0 or self._img_h <= 0:
            return None
        scale = float(self.transform().m11())
        if not math.isfinite(scale) or scale <= 0.0:
            return None
        scale = min(_MAX_ZOOM, max(_MIN_ZOOM, scale))
        center = self._scene_view_center()
        return {
            "zoom": scale,
            "cx": float(center.x()) / float(self._img_w),
            "cy": float(center.y()) / float(self._img_h),
        }

    def apply_view_state(self, view: Optional[dict[str, float]]) -> bool:
        """Apply a saved zoom and normalized pan center, clamped to padded rect."""
        if not isinstance(view, dict) or self._img_w <= 0 or self._img_h <= 0:
            return False
        zoom_raw = view.get("zoom")
        cx_raw = view.get("cx")
        cy_raw = view.get("cy")
        if not (
            isinstance(zoom_raw, (int, float))
            and not isinstance(zoom_raw, bool)
            and isinstance(cx_raw, (int, float))
            and not isinstance(cx_raw, bool)
            and isinstance(cy_raw, (int, float))
            and not isinstance(cy_raw, bool)
        ):
            return False
        zoom = float(zoom_raw)
        cx = float(cx_raw)
        cy = float(cy_raw)
        if not (math.isfinite(zoom) and math.isfinite(cx) and math.isfinite(cy)) or zoom <= 0.0:
            return False
        zoom = min(_MAX_ZOOM, max(_MIN_ZOOM, zoom))
        rect = self._padded_scene_rect()
        if self.sceneRect() != rect:
            self.setSceneRect(rect)
        sx = min(rect.right(), max(rect.left(), cx * float(self._img_w)))
        sy = min(rect.bottom(), max(rect.top(), cy * float(self._img_h)))
        self.resetTransform()
        self.scale(zoom, zoom)
        self.centerOn(QPointF(sx, sy))
        return True

    def clear_image(self) -> None:
        if self._lasso_points is not None:
            self._lasso_points = None
            self._lasso_start_view = None
            self._lasso_moved = False
        self._clear_lasso_group()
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
        self._overlay_pool = {}
        self._clear_lasso_highlights()

    def clear_preview(self) -> None:
        for item in self._preview_items:
            self.scene().removeItem(item)
        self._preview_items.clear()

    def set_preview_circle(self, cx: float, cy: float, radius: float) -> None:
        self.clear_preview()
        pen = QPen(QColor(80, 230, 255, 230), 2.0, Qt.DashLine)
        ell = self.scene().addEllipse(
            cx - radius, cy - radius, 2 * radius, 2 * radius, pen
        )
        ell.setZValue(30)
        self._preview_items.append(ell)

    def set_preview_line(self, x1: float, y1: float, x2: float, y2: float) -> None:
        self.clear_preview()
        pen = QPen(QColor(80, 240, 255, 235), 2.2, Qt.DashLine)
        line = self.scene().addLine(x1, y1, x2, y2, pen)
        line.setZValue(30)
        self._preview_items.append(line)

    # ----- public contract -------------------------------------------------

    @property
    def selection(self) -> Optional[tuple[str, int]]:
        return self._selection

    @property
    def selected_nucleus_id(self) -> Optional[int]:
        return self._selection_id

    @property
    def selected_parasite_id(self) -> Optional[int]:
        return self._selected_parasite_id

    @property
    def armed_command(self) -> Optional[str]:
        return self._armed_command

    @property
    def cursor_action_icon(self) -> Optional[tuple[str, Optional[str], bool]]:
        """Currently drawn (glyph, badge, danger) beside the pointer, if any."""
        return self._cursor_action_icon

    @property
    def has_gesture(self) -> bool:
        return (
            self._drag is not None
            or self._panning
            or self._radial is not None
            or bool(self._draft_points)
            or self._grow is not None
            or self._v_hold_active
            or self._lasso_points is not None
            or bool(self._lasso_host_targets)
        )

    @property
    def lasso_selection(self) -> tuple[tuple[str, int], ...]:
        """Completed ephemeral group selection; empty when idle."""
        return self._lasso_selection

    @property
    def lasso_polygon(self) -> tuple[tuple[float, float], ...]:
        """Completed immutable scene-space lasso polygon; empty when idle."""
        return self._lasso_polygon

    @property
    def scope(self) -> str:
        return self._scope

    @property
    def annotations_hidden(self) -> bool:
        """True when V tap left markup off and the hold lens is not active."""
        return bool(self._overlays_hidden and not self._v_hold_active)

    @property
    def v_hold_active(self) -> bool:
        return bool(self._v_hold_active)

    def _scope_allows(self, kind: str) -> bool:
        return scope_allows_kind(self._scope, kind, self._ui_metadata)

    def _is_nucleus_geometry_locked(self, nid: int) -> bool:
        nid = int(nid)
        return nid in self._geometry_locked_nuclei or nid in self._locked_nuclei

    def _is_parasite_locked(self, pid: int) -> bool:
        pid = int(pid)
        if pid in self._locked_parasites:
            return True
        parasite = self._parasite_by_id.get(pid)
        if parasite is None:
            return False
        return getattr(parasite, "assigned_cell_id", None) in self._locked_nuclei

    def _is_assignable_kind(self, kind: Optional[str]) -> bool:
        return kind is not None and kind in self._assignable_classes

    def _armed_target_applicable(
        self, command: str, target: Optional[tuple[str, int]]
    ) -> bool:
        """Whether an armed review command can act on the hit target."""
        if target is None:
            return False
        kind, raw_id = target
        oid = int(raw_id)
        if command == "exclude":
            return (
                kind == "nucleus"
                and oid not in self._discarded_nuclei
                and oid not in self._locked_nuclei
            )
        if command == "discard":
            if kind == "nucleus":
                if oid in self._discarded_nuclei:
                    return True
                if self._is_nucleus_geometry_locked(oid):
                    return False
                parasites = self._result.parasites if self._result is not None else ()
                return not any(
                    getattr(parasite, "assigned_cell_id", None) == oid
                    and int(parasite.id) in self._locked_parasites
                    for parasite in parasites
                )
            if kind == "parasite" and oid in self._discarded_parasites:
                return True
            return kind == "parasite" and not self._is_parasite_locked(oid)
        if command == "lock":
            if kind == "nucleus":
                return oid not in self._discarded_nuclei
            if kind != "parasite" or oid in self._discarded_parasites:
                return False
            parasite = self._parasite_by_id.get(oid)
            if parasite is None:
                return False
            host_id = getattr(parasite, "assigned_cell_id", None)
            return host_id not in self._locked_nuclei
        if command == "unassign":
            if kind != "parasite":
                return False
            parasite = self._parasite_by_id.get(oid)
            return (
                parasite is not None
                and getattr(parasite, "kind", None) == self._primary_class
                and oid not in self._discarded_parasites
                and not self._is_parasite_locked(oid)
            )
        if command == "delete":
            if kind == "nucleus":
                if oid not in self._created_nuclei or self._is_nucleus_geometry_locked(oid):
                    return False
                parasites = self._result.parasites if self._result is not None else ()
                return not any(
                    getattr(parasite, "assigned_cell_id", None) == oid
                    for parasite in parasites
                )
            return (
                kind == "parasite"
                and oid in self._created_parasites
                and not self._is_parasite_locked(oid)
            )
        return False

    def set_scope(self, scope: str) -> None:
        if scope not in channel_scopes(self._ui_metadata):
            raise ValueError(f"Unknown canvas scope: {scope!r}")
        if scope == self._scope:
            return
        self.cancel_gesture()
        self._scope = scope
        cleared_armed = False
        if self._armed_command is not None and not self._armed_command_allowed(
            self._armed_command, scope
        ):
            self._armed_command = None
            cleared_armed = True
        if self._selection is not None and not self._scope_allows(self._selection[0]):
            self._set_selection(None)
        lasso_changed = False
        if (self._lasso_selection or self._lasso_polygon) and not self._lasso_group_valid():
            lasso_changed = self._clear_lasso_group(emit=False)
        if self._assign_parasite_id is not None and not self._scope_allows("parasite"):
            self._assign_parasite_id = None
        self._selected_vertex = -1
        self.clear_preview()
        self._clear_handles()
        if self._result is not None and self._show_overlays:
            self._render_overlay()
        if cleared_armed:
            self.mode_changed.emit()
        if lasso_changed:
            self.selection_changed.emit()
        self._update_cursor()

    def _armed_command_allowed(self, command: str, scope: str) -> bool:
        if command not in _ARMED_COMMANDS:
            return False
        if command == "unassign":
            return scope_is_combined(scope, self._ui_metadata)
        if command == "exclude":
            return scope_allows_action(scope, "exclude", self._ui_metadata)
        return True

    def _clear_armed_command(self, *, emit: bool = True) -> bool:
        if self._armed_command is None:
            return False
        self._armed_command = None
        if emit:
            self.mode_changed.emit()
        return True

    def arm_command(
        self,
        command: str,
        target: Optional[tuple[str, int]] = None,
    ) -> bool:
        """Keep a review command active for subsequent left-clicks."""
        if command not in _ARMED_COMMANDS:
            raise ValueError(f"Unknown armed command: {command!r}")
        if not self._armed_command_allowed(command, self._scope):
            return False
        if self._tool != "review":
            self.command_requested.emit("tool:review", None)
            if self._tool != "review":
                self.set_tool("review")
        if target is not None and target != self._selection:
            self._set_selection(target)
        changed = self._armed_command != command
        self._armed_command = command
        if changed:
            self.mode_changed.emit()
        self._update_cursor()
        return True

    def set_contour_mode(self, enabled: bool) -> None:
        self.set_tool("edit" if bool(enabled) else "review")

    def set_tool(self, tool: str) -> None:
        if tool not in self._tools:
            raise ValueError(f"Unknown canvas tool: {tool!r}")
        had_armed = self._armed_command is not None
        if had_armed:
            self._armed_command = None
        if tool == self._tool:
            if tool == "assign" and self._assign_parasite_id is None:
                if self._selection is not None and self._selection[0] == "parasite":
                    self._assign_parasite_id = self._selection[1]
            if had_armed:
                self.mode_changed.emit()
                self._update_cursor()
            return
        if self.has_gesture:
            self.cancel_gesture()
        self._clear_lasso_group()
        self._tool = tool
        self._contour_mode = tool == "edit"
        self._selected_vertex = -1
        if tool == "assign":
            self._assign_parasite_id = (
                self._selection[1]
                if self._selection is not None and self._selection[0] == "parasite"
                else None
            )
        else:
            self._assign_parasite_id = None
        self._clear_preview()
        self.mode_changed.emit()
        self._update_cursor()
        self._render_overlay()

    def set_review_marks(
        self,
        excluded_nuclei=(),
        discarded_nuclei=(),
        discarded_parasites=(),
        territories=None,
        redraw: bool = True,
        *,
        locked_nuclei=(),
        locked_parasites=(),
        geometry_locked_nuclei=(),
        created_nuclei=(),
        created_parasites=(),
        territories_needing_repair=(),
    ) -> None:
        self._excluded_nuclei = _id_set(excluded_nuclei)
        self._territories_needing_repair = _id_set(territories_needing_repair)
        self._discarded_nuclei = _id_set(discarded_nuclei)
        self._discarded_parasites = _id_set(discarded_parasites)
        self._created_nuclei = _id_set(created_nuclei)
        self._created_parasites = _id_set(created_parasites)
        self._territories = _normalize_territories(territories)
        self._locked_nuclei = _id_set(locked_nuclei)
        self._locked_parasites = _id_set(locked_parasites)
        self._geometry_locked_nuclei = _id_set(geometry_locked_nuclei)
        # Hosts that immediately follow with draw_detections can pass redraw=False
        # (either call order) to render once instead of twice.
        if redraw and self._result is not None:
            self._render_overlay()
        self._update_cursor()

    @property
    def show_exact_boundary(self) -> bool:
        return self._show_exact_boundary

    def set_show_exact_boundary(self, enabled: bool) -> None:
        """Intentional raw-raster outline overlay; compact contours stay the default."""
        enabled = bool(enabled)
        if enabled == self._show_exact_boundary:
            return
        self._show_exact_boundary = enabled
        if self._result is not None:
            self._render_overlay()

    def set_nucleus_review(
        self, reasons: dict[int, str], *, redraw: bool = True
    ) -> None:
        """Flag detections as 'review' for display only (never excludes/mutates)."""
        normalized: dict[int, str] = {}
        for key, reason in (reasons or {}).items():
            try:
                nid = int(key)
            except (TypeError, ValueError):
                continue
            normalized[nid] = "" if reason is None else str(reason).strip()
        self._nucleus_review = normalized
        if redraw and self._result is not None:
            self._render_overlay()

    def cancel_gesture(self) -> None:
        had = self.has_gesture
        redraw = False
        self._cancel_v_gesture()
        if self._drag is not None:
            self._drag = None
            redraw = True
        if self._draft_points or self._draft_tool is not None:
            self._draft_points = []
            self._draft_tool = None
            redraw = True
        if self._grow is not None:
            self._grow = None
            redraw = True
        if redraw:
            self._clear_preview()
            self._render_overlay()
        if self._panning:
            self._panning = False
            self._pan_button = None
        if self._lasso_points is not None:
            self._lasso_points = None
            self._lasso_start_view = None
            self._lasso_moved = False
            if not self._lasso_polygon:
                self._remove_lasso_path()
        self._lasso_host_targets = ()
        if self._radial is not None:
            self._destroy_radial()
            self._radial_click_pos = None
        if not self._panning:
            self._update_cursor()
        if had:
            self.gesture_finished.emit()

    # ----- overlay drawing -------------------------------------------------

    def draw_detections(
        self,
        result,
        show_overlays: bool = True,
        show_links: bool = True,
        show_numbers: bool = True,
        selected_parasite_id: Optional[int] = None,
        redraw: bool = True,
    ) -> None:
        if self.has_gesture:
            self.cancel_gesture()
        sample_id = getattr(result, "sample_id", None)
        result_changed = result is not self._result or (
            sample_id is not None and sample_id != self._result_sample_id
        )
        lasso_changed = False
        self._result = result
        self._result_sample_id = sample_id
        self._show_overlays = bool(show_overlays)
        self._show_links = bool(show_links)
        self._show_numbers = bool(show_numbers)

        self._contours = {}
        self._display_contours = {}
        self._raw_contours = {}
        self._ghost_nuclei = set()
        self._parasite_by_id = {int(p.id): p for p in result.parasites}
        labels = getattr(result, "nuclei_labels", None)
        state = getattr(result, "review_state", None)
        archived_runs = getattr(state, "discarded_host_runs", None) or {}
        cached_labels, outlines = self._label_contours
        if cached_labels is not labels:
            outlines = {}
            self._label_contours = (labels, outlines)
        for n in _all_nuclei(result):
            nid = int(n.id)
            pts = None
            if getattr(n, "contour_xy", None) is not None and len(n.contour_xy) >= 3:
                pts = [(float(x), float(y)) for x, y in n.contour_xy]
            elif labels is not None:
                center = (float(n.x), float(n.y))
                radius = float(getattr(n, "equiv_radius", 0.0))
                key = (nid, *center, radius)
                if key not in outlines:
                    outlines[key] = _contour_from_labels(labels, nid, center, radius)
                cached = outlines[key]
                pts = None if cached is None else list(cached)
            if pts is None:
                pts = _archived_discarded_contour(result, nid, compact=True)
                if pts is not None:
                    self._ghost_nuclei.add(nid)
            if pts is not None and nid in archived_runs:
                self._ghost_nuclei.add(nid)
            actual = pts is not None
            if not actual:
                if nid < 0:
                    # Border blockers without a label mask stay visible for review
                    # but get no hit/edit affordance (host supports negative ids
                    # only when an actual contour exists).
                    self._display_contours[nid] = _circle_contour(
                        float(n.x),
                        float(n.y),
                        max(
                            self._overlay_style.nucleus_min_radius,
                            float(getattr(n, "equiv_radius", 0.0)),
                        ),
                    )
                    continue
                pts = _circle_contour(
                    float(n.x),
                    float(n.y),
                    max(self._overlay_style.nucleus_min_radius, float(getattr(n, "equiv_radius", 0.0))),
                )
            if len(pts) >= 3 and math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1]) < 1e-6:
                pts = pts[:-1]
            if actual:
                self._contours[nid] = pts
            self._display_contours[nid] = pts

        previous = self._selection
        selection_changed = False
        if result_changed:
            self._selection = None
            self._assign_parasite_id = None
            selection_changed = previous is not None

        if selected_parasite_id is not None:
            try:
                pid = int(selected_parasite_id)
            except (TypeError, ValueError):
                pid = None
            if pid is not None and pid in self._parasite_by_id:
                if self._selection != ("parasite", pid):
                    self._selection = ("parasite", pid)
                    selection_changed = True

        if self._selection is not None:
            kind, oid = self._selection
            valid = self._scope_allows(kind) and (
                (kind == "nucleus" and oid in self._contours)
                or (kind == "parasite" and oid in self._parasite_by_id)
            )
            if not valid:
                self._selection = None
                selection_changed = True

        if self._selection is None:
            self._selection_id = None
            self._selected_parasite_id = None
        elif self._selection[0] == "nucleus":
            self._selection_id = self._selection[1]
            self._selected_parasite_id = None
        else:
            self._selection_id = None
            self._selected_parasite_id = self._selection[1]

        if result_changed:
            lasso_changed = self._clear_lasso_group(emit=False)
        elif (self._lasso_selection or self._lasso_polygon) and not self._lasso_group_valid():
            lasso_changed = self._clear_lasso_group(emit=False)

        if self._assign_parasite_id not in self._parasite_by_id:
            self._assign_parasite_id = None
        if (
            self._tool == "assign"
            and self._assign_parasite_id is None
            and self._selection is not None
            and self._selection[0] == "parasite"
        ):
            self._assign_parasite_id = self._selection[1]

        self._selected_vertex = -1
        self.clear_preview()
        self._clear_handles()
        if redraw:
            self._render_overlay()
        if selection_changed or lasso_changed:
            self.selection_changed.emit()
        self._update_cursor()

    def _render_overlay(self) -> None:
        scene = _ReusingScene(self.scene(), self._overlay_pool)
        self._overlay_items = []
        self._clear_lasso_highlights()
        self._draw_overlay(scene)
        self._overlay_pool = scene.commit()

    def _draw_overlay(self, scene: _ReusingScene) -> None:
        self._clear_handles()
        result = self._result
        if result is None or not self._show_overlays:
            return

        nuclei = _all_nuclei(result)
        nuc_map = {int(n.id): n for n in nuclei}
        labels = getattr(result, "nuclei_labels", None)
        sel = self._selection
        sel_nid = sel[1] if sel is not None and sel[0] == "nucleus" else None
        sel_pid = sel[1] if sel is not None and sel[0] == "parasite" else None
        discarded_nuclei = self._discarded_nuclei
        discarded_parasites = self._discarded_parasites

        # Estimated infection territories: visibly distinct dashed violet regions
        # and their own label, never merged into the nucleus count label.
        font_terr = QFont("Sans", 8)
        font_terr.setItalic(True)
        sel_territory_nid = self._selected_editable_territory()
        for nid in sorted(self._territories) if self._scope_allows("nucleus") else ():
            if nid in discarded_nuclei:
                continue
            pts = self._territories[nid]
            if len(pts) < 3:
                continue
            needs_repair = nid in self._territories_needing_repair
            color = self._territory_repair_color if needs_repair else self._territory_color
            territory_fill = QColor(color.red(), color.green(), color.blue(), 28)
            terr = scene.addPolygon(pts, QPen(color, 1.8, Qt.DashLine))
            terr.setBrush(QBrush(territory_fill))
            terr.setZValue(8)
            if needs_repair:
                terr.setToolTip("Estimated territory needs repair; edit or delete it.")
            self._overlay_items.append(terr)
            if sel_territory_nid == nid:
                sel_poly = scene.addPolygon(pts, QPen(self._select_color, 2.2))
                sel_poly.setZValue(18)
                self._overlay_items.append(sel_poly)
            label = "Estimated territory · needs repair" if needs_repair else "Estimated territory"
            txt = scene.addSimpleText(label, font_terr)
            txt.setBrush(QBrush(color))
            br = txt.boundingRect()
            min_x = min(p[0] for p in pts)
            min_y = min(p[1] for p in pts)
            ty = min_y - br.height() - 3.0
            if ty < 0.0:
                ty = min_y + 3.0
            txt.setPos(min_x, ty)
            txt.setZValue(16)
            self._overlay_items.append(txt)

        picks = {(kind, int(raw_id)) for kind, raw_id in self._lasso_selection}
        if self._selection is not None:
            picks.add((self._selection[0], int(self._selection[1])))
        font_num = QFont("Sans", 9, QFont.Bold)

        if self._scope_allows("parasite"):
            state = getattr(result, "review_state", None)
            contour_fn = getattr(state, "cluster_contour_groups", None)
            cluster_groups = contour_fn(result) if contour_fn is not None else ()
            if cluster_groups:
                style = self._overlay_style
                cluster_pen = QPen(
                    QColor(*style.cluster_contour_color, style.cluster_contour_alpha),
                    style.cluster_contour_width,
                )
                cluster_fill = QBrush(
                    QColor(*style.cluster_contour_color, style.cluster_fill_alpha)
                )
                highlight_pen = QPen(self._select_color, 2.5, Qt.DashLine)
                for group in cluster_groups:
                    if len(group) < 2:
                        continue
                    poly_pts = build_cluster_contour_polygon(
                        group,
                        radius_px=style.cluster_contour_radius_px,
                    )
                    if poly_pts is None:
                        continue
                    item = scene.addPolygon(poly_pts, cluster_pen)
                    item.setBrush(cluster_fill)
                    item.setZValue(3)
                    item.setAcceptedMouseButtons(Qt.NoButton)
                    item.setFlag(QGraphicsItem.ItemIsSelectable, False)
                    item.setFlag(QGraphicsItem.ItemIsFocusable, False)
                    self._overlay_items.append(item)
                    if any(("parasite", int(p.id)) in picks for p in group):
                        hl_item = scene.addPolygon(poly_pts, highlight_pen)
                        hl_item.setBrush(QBrush(Qt.NoBrush))
                        hl_item.setZValue(4)
                        hl_item.setAcceptedMouseButtons(Qt.NoButton)
                        hl_item.setFlag(QGraphicsItem.ItemIsSelectable, False)
                        hl_item.setFlag(QGraphicsItem.ItemIsFocusable, False)
                        self._overlay_items.append(hl_item)

        if (
            self._show_links
            and self._scope_allows("parasite")
            and self._scope_allows("nucleus")
        ):
            style = self._overlay_style
            pen_link = QPen(QColor(*style.link_color, _DEFAULT_LINK_ALPHA), style.link_width)
            pen_link_selected = QPen(QColor(*_SELECTED_LINK_COLOR), 1.6)
            pen_link_subdued = QPen(QColor(135, 145, 155, 90), style.link_width)
            pen_link_border = QPen(self._border_out_color, style.link_width, Qt.DashLine)
            state = getattr(result, "review_state", None)
            anchor_fn = getattr(state, "cluster_link_anchors", None)
            if anchor_fn is not None:
                for anchor in anchor_fn(result):
                    n = nuc_map.get(anchor.host_id)
                    if n is None:
                        continue
                    nid = int(n.id)
                    if ("nucleus", nid) in picks or any(
                        ("parasite", int(m)) in picks for m in anchor.member_ids
                    ):
                        line_pen = pen_link_selected
                    elif nid in discarded_nuclei or nid in self._excluded_nuclei:
                        line_pen = pen_link_subdued
                    elif _is_border_out(n):
                        line_pen = pen_link_border
                    else:
                        line_pen = pen_link
                    line = scene.addLine(
                        anchor.start_x, anchor.start_y, anchor.end_x, anchor.end_y, line_pen
                    )
                    line.setZValue(5)
                    line.setAcceptedMouseButtons(Qt.NoButton)
                    line.setFlag(QGraphicsItem.ItemIsSelectable, False)
                    line.setFlag(QGraphicsItem.ItemIsFocusable, False)
                    self._overlay_items.append(line)
            else:
                for p in result.parasites:
                    visual = style.class_visuals.get(style.visual_key_for(p))
                    if visual is not None and visual.draw_link and p.assigned_cell_id in nuc_map:
                        n = nuc_map[p.assigned_cell_id]
                        nid = int(n.id)
                        if int(p.id) in discarded_parasites or nid in discarded_nuclei or nid in self._excluded_nuclei:
                            line_pen = pen_link_subdued
                        elif _is_border_out(n):
                            line_pen = pen_link_border
                        else:
                            line_pen = pen_link
                        line = scene.addLine(p.x, p.y, n.x, n.y, line_pen)
                        line.setZValue(5)
                        line.setAcceptedMouseButtons(Qt.NoButton)
                        line.setFlag(QGraphicsItem.ItemIsSelectable, False)
                        line.setFlag(QGraphicsItem.ItemIsFocusable, False)
                        self._overlay_items.append(line)

        font_num = QFont("Sans", 9, QFont.Bold)
        for n in nuclei if self._scope_allows("nucleus") else ():
            nid = int(n.id)
            pts = self._display_contours.get(nid) or self._contours.get(nid)
            if not pts:
                continue
            is_discarded = nid in discarded_nuclei
            is_excluded = nid in self._excluded_nuclei
            is_border_out = _is_border_out(n)
            ama_cnt = result.stats.per_host_counts.get(n.id, 0)
            style = self._overlay_style
            if ama_cnt == 0:
                color = QColor(*style.nucleus_uninfected_color, _DEFAULT_NUCLEUS_UNINFECTED_ALPHA)
                width = style.nucleus_uninfected_width
            else:
                color = QColor(*style.nucleus_infected_color, _DEFAULT_NUCLEUS_INFECTED_ALPHA)
                width = style.nucleus_infected_width
            pen_style = Qt.SolidLine
            if is_border_out:
                color = QColor(self._border_out_color)
                width = max(float(width), 1.6)
                pen_style = Qt.DashDotLine
            if is_discarded:
                color = QColor(self._discarded_color)
                width = 1.2
                pen_style = Qt.DashLine
            elif is_excluded:
                color = QColor(self._excluded_color)
                width = 1.8
                pen_style = Qt.DashLine

            outline = scene.addPolygon(pts, QPen(color, width, pen_style))
            outline.setBrush(QBrush(Qt.NoBrush))
            outline.setZValue(10)
            self._overlay_items.append(outline)

            is_review = nid in self._nucleus_review
            review_reason = self._nucleus_review.get(nid, "")
            if is_review:
                review_tip = (
                    f"Review nucleus #{nid}: {review_reason}"
                    if review_reason
                    else f"Review nucleus #{nid}"
                )
                review_item = scene.addPolygon(
                    pts, QPen(self._review_color, 1.3, Qt.DashLine)
                )
                review_item.setBrush(QBrush(Qt.NoBrush))
                review_item.setZValue(11)
                review_item.setToolTip(review_tip)
                self._overlay_items.append(review_item)

            if sel_nid == nid:
                sel_item = scene.addPolygon(pts, QPen(self._select_color, 2.5))
                sel_item.setBrush(QBrush(Qt.NoBrush))
                sel_item.setZValue(12)
                self._overlay_items.append(sel_item)

            # Raw unsimplified raster boundary is opt-in (M / host toggle); the
            # compact <=14 vertex polygon stays the default visible/edit contour.
            if (
                self._show_exact_boundary
                and getattr(n, "contour_xy", None) is None
                and (labels is not None or nid in self._ghost_nuclei)
            ):
                raw_pts = self._raw_contours.get(nid)
                if raw_pts is None:
                    raw_pts = []
                    if labels is not None:
                        raw_pts = (
                            _raw_contour_from_labels(
                                labels,
                                nid,
                                (float(n.x), float(n.y)),
                                float(getattr(n, "equiv_radius", 0.0)),
                            )
                            or []
                        )
                    if not raw_pts:
                        raw_pts = (
                            _archived_discarded_contour(result, nid, compact=False) or []
                        )
                    self._raw_contours[nid] = raw_pts
                if len(raw_pts) >= 3:
                    raw_item = scene.addPolygon(
                        raw_pts, QPen(QColor(self._raw_contour_color), 1.0)
                    )
                    raw_item.setBrush(QBrush(Qt.NoBrush))
                    raw_item.setZValue(13)
                    self._overlay_items.append(raw_item)

            if self._show_numbers:
                label = self._overlay_labels.format_nucleus_label(n.id, ama_cnt)
                if is_border_out:
                    label = f"{label} · border"
                if is_discarded:
                    label = f"{label} · discarded"
                    label_color = QColor(self._discarded_color)
                elif is_excluded:
                    label = f"{label} · excluded"
                    label_color = QColor(self._excluded_color)
                elif is_border_out:
                    label_color = QColor(self._border_out_color)
                else:
                    label_color = QColor(
                        *(
                            self._overlay_style.label_infected_color
                            if ama_cnt > 0
                            else self._overlay_style.label_uninfected_color
                        )
                    )
                if is_review:
                    label = f"{label} · review"
                    if not (is_discarded or is_excluded or is_border_out):
                        label_color = QColor(self._review_label_color)
                txt = scene.addSimpleText(label, font_num)
                txt.setBrush(QBrush(label_color))
                br = txt.boundingRect()
                txt.setPos(n.x - br.width() / 2.0, n.y - br.height() / 2.0)
                txt.setZValue(15)
                if is_review:
                    txt.setToolTip(review_tip)
                self._overlay_items.append(txt)

        tripo_idx = 0
        style = self._overlay_style
        class_visuals = style.class_visuals
        for p in result.parasites if self._scope_allows("parasite") else ():
            pid = int(p.id)
            is_discarded = pid in discarded_parasites
            visual = class_visuals.get(style.visual_key_for(p))
            if visual is not None and visual.shape == "circle_dot":
                if is_discarded:
                    pen = QPen(QColor(self._discarded_color), visual.width)
                    center_brush = QBrush(QColor(135, 145, 155, 120))
                else:
                    pen = QPen(QColor(*visual.color), visual.width)
                    center_color = visual.center_color or (255, 255, 255)
                    center_brush = QBrush(QColor(*center_color))
                rad = visual.radius
                dot = scene.addEllipse(p.x - rad, p.y - rad, 2 * rad, 2 * rad, pen)
                dot.setZValue(20)
                self._overlay_items.append(dot)
                cr = visual.center_radius
                center = scene.addEllipse(
                    p.x - cr,
                    p.y - cr,
                    2 * cr,
                    2 * cr,
                    QPen(Qt.NoPen),
                    center_brush,
                )
                center.setZValue(21)
                self._overlay_items.append(center)
            elif visual is not None and visual.shape == "cross":
                tripo_idx += 1
                if is_discarded:
                    pen = QPen(QColor(self._discarded_color), visual.width)
                    label_color = QColor(self._discarded_color)
                else:
                    pen = QPen(QColor(*visual.color), visual.width)
                    label_color = QColor(*visual.color)
                s = visual.arm
                l1 = scene.addLine(p.x - s, p.y - s, p.x + s, p.y + s, pen)
                l2 = scene.addLine(p.x - s, p.y + s, p.x + s, p.y - s, pen)
                l1.setZValue(20)
                l2.setZValue(20)
                self._overlay_items.extend([l1, l2])
                if self._show_numbers and visual.label_template:
                    t = scene.addSimpleText(visual.label_template.format(index=tripo_idx), font_num)
                    t.setBrush(QBrush(label_color))
                    off_x, off_y = visual.label_offset
                    t.setPos(p.x + off_x, p.y + off_y)
                    t.setZValue(22)
                    self._overlay_items.append(t)
            else:
                v_width = visual.width if visual is not None else 2.0
                v_color = visual.color if visual is not None else (255, 165, 0)
                v_rad = visual.radius if visual is not None else 6.0
                if is_discarded:
                    pen = QPen(QColor(self._discarded_color), v_width)
                else:
                    pen = QPen(QColor(*v_color), v_width)
                dot = scene.addEllipse(p.x - v_rad, p.y - v_rad, 2 * v_rad, 2 * v_rad, pen)
                dot.setZValue(20)
                self._overlay_items.append(dot)

            if self._overlay_labels.should_show_uncertain_ring(p):
                if is_discarded:
                    pen_u = QPen(QColor(135, 145, 155, 100), style.uncertain_ring_width, Qt.DashLine)
                else:
                    pen_u = QPen(
                        QColor(*style.uncertain_ring_color, _DEFAULT_UNCERTAIN_RING_ALPHA),
                        style.uncertain_ring_width,
                        Qt.DashLine,
                    )
                ur = style.uncertain_ring_radius
                ring = scene.addEllipse(p.x - ur, p.y - ur, 2 * ur, 2 * ur, pen_u)
                ring.setZValue(19)
                self._overlay_items.append(ring)

            if sel_pid == pid:
                pen_sel = QPen(self._select_color, 2.5)
                sel_ring = scene.addEllipse(p.x - 13, p.y - 13, 26, 26, pen_sel)
                sel_ring.setZValue(25)
                self._overlay_items.append(sel_ring)

        self._rebuild_handles()
        self._render_lasso_highlights()
        self._apply_hidden_state()

    def _clear_handles(self) -> None:
        for item in self._handle_items:
            scene = item.scene()
            if scene is not None:
                scene.removeItem(item)
        self._handle_items.clear()

    def _editing_target(self) -> Optional[tuple[str, int]]:
        """Owner whose polygon vertices are editable right now, if any.

        Nucleus outlines use the Contour edit tool; estimated territories share
        the same vertex machinery through draw_territory once they exist.
        """
        if not (
            self._show_overlays
            and not self._overlays_hidden
            and not self._v_hold_active
            and self._scope_allows("nucleus")
            and self._selection is not None
            and self._selection[0] == "nucleus"
        ):
            return None
        nid = self._selection[1]
        if nid in self._discarded_nuclei or self._is_nucleus_geometry_locked(nid):
            return None
        tool = self._tool
        if tool == "draw_territory":
            if nid in self._territories:
                return ("territory", nid)
            return None
        if tool == "edit" and self._contour_mode and nid in self._contours:
            return ("nucleus", nid)
        return None

    def _selected_editable_nucleus(self) -> Optional[int]:
        target = self._editing_target()
        if target is None or target[0] != "nucleus":
            return None
        return target[1]

    def _selected_editable_territory(self) -> Optional[int]:
        target = self._editing_target()
        if target is None or target[0] != "territory":
            return None
        return target[1]

    def _target_points(
        self, target: tuple[str, int]
    ) -> Optional[list[tuple[float, float]]]:
        kind, nid = target
        if kind == "territory":
            return self._territories.get(nid)
        return self._contours.get(nid)

    def _store_target_points(
        self, kind: str, nid: int, pts: list[tuple[float, float]]
    ) -> None:
        if kind == "territory":
            self._territories[int(nid)] = pts
        else:
            self._contours[int(nid)] = pts

    def _emit_geometry_commit(
        self, kind: str, nid: int, pts: list[tuple[float, float]]
    ) -> None:
        payload = [(float(x), float(y)) for x, y in pts]
        if kind == "territory":
            self.territory_geometry_committed.emit(int(nid), payload)
        else:
            self.geometry_committed.emit(int(nid), payload)

    def _rebuild_handles(self) -> None:
        self._clear_handles()
        target = self._editing_target()
        if target is None:
            self._selected_vertex = -1
            return
        pts = self._target_points(target)
        if pts is None:
            self._selected_vertex = -1
            return
        scene = self.scene()
        for idx, (x, y) in enumerate(pts):
            item = QGraphicsEllipseItem(
                -_HANDLE_RADIUS_PX,
                -_HANDLE_RADIUS_PX,
                2 * _HANDLE_RADIUS_PX,
                2 * _HANDLE_RADIUS_PX,
            )
            item.setFlag(QGraphicsItem.ItemIgnoresTransformations, True)
            is_sel = idx == self._selected_vertex
            item.setPen(QPen(QColor(15, 20, 26, 255), 1.5))
            item.setBrush(QBrush(QColor(80, 240, 255, 255) if is_sel else QColor(250, 250, 250, 240)))
            item.setZValue(60)
            item.setPos(QPointF(x, y))
            scene.addItem(item)
            self._handle_items.append(item)

    def _apply_hidden_state(self) -> None:
        # While the V lens is held, markup stays visible outside the lens even
        # if the tap toggle had hidden it; releasing restores that tap state.
        visible = (not self._overlays_hidden) or self._v_hold_active
        lasso_items = list(self._lasso_highlight_items)
        if self._lasso_path_item is not None:
            lasso_items.append(self._lasso_path_item)
        for item in self._overlay_items + self._preview_items + self._handle_items + lasso_items:
            item.setVisible(visible)

    # ----- V tap/hold and foreground lens ----------------------------------

    def _pointer_view_pos(self) -> QPointF:
        pos = self._last_view_pos
        if pos.x() < -1e8 or not self.viewport().rect().contains(pos.toPoint()):
            return QPointF(self.viewport().mapFromGlobal(QCursor.pos()))
        return QPointF(pos)

    def _lens_update_rect(self, center_view: QPointF) -> QRect:
        r = _V_CIRCLE_RADIUS_PX + 4.0
        return QRectF(center_view.x() - r, center_view.y() - r, 2.0 * r, 2.0 * r).toAlignedRect()

    def _begin_v_hold(self) -> None:
        if not self._v_down or self._v_hold_active:
            return
        self._v_hold_active = True
        pointer = (
            QPointF(self._v_pointer_view)
            if self._v_pointer_view is not None
            else self._pointer_view_pos()
        )
        self._v_pointer_view = pointer
        self._v_prev_rect = self._lens_update_rect(pointer)
        if self._overlays_hidden:
            self._apply_hidden_state()
        self._set_hover_tooltip("")
        self._update_cursor(pointer)
        self.viewport().update(self._v_prev_rect)

    def _end_v_hold(self, *, restore: bool = True) -> None:
        was_active = self._v_hold_active
        self._v_hold_active = False
        self._v_timer.stop()
        if not was_active:
            return
        if self._v_prev_rect is not None:
            self.viewport().update(self._v_prev_rect)
        self._v_prev_rect = None
        self._v_pointer_view = None
        if restore:
            if self._overlays_hidden:
                self._apply_hidden_state()
            self._update_cursor()

    def _cancel_v_gesture(self) -> None:
        self._v_down = False
        self._v_timer.stop()
        self._end_v_hold(restore=True)

    def _update_v_pointer(self, pos: QPointF) -> None:
        if pos == self._v_pointer_view:
            return
        self._v_pointer_view = pos
        if not self._v_hold_active:
            return
        old_rect = self._v_prev_rect
        new_rect = self._lens_update_rect(pos)
        self._v_prev_rect = new_rect
        dirty = QRegion(new_rect)
        if old_rect is not None:
            dirty = dirty.united(QRegion(old_rect))
        self.viewport().update(dirty)

    def drawForeground(self, painter, rect) -> None:
        super().drawForeground(painter, rect)
        if not self._v_hold_active or self._pixmap_item is None:
            return
        pointer = self._v_pointer_view
        if pointer is None:
            pointer = self._last_view_pos
        if pointer.x() < -1e8:
            return
        scale = self.transform().m11()
        if scale <= 0.0:
            return
        scene_pt = self._scene_pos(pointer)
        radius = _V_CIRCLE_RADIUS_PX / scale
        circle_rect = QRectF(
            scene_pt.x() - radius,
            scene_pt.y() - radius,
            2.0 * radius,
            2.0 * radius,
        )
        margin = 3.0 / scale
        if not QRectF(rect).intersects(circle_rect.adjusted(-margin, -margin, margin, margin)):
            return
        pixmap = self._pixmap_item.pixmap()
        if pixmap is None or pixmap.isNull():
            return
        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        clip = QPainterPath()
        clip.addEllipse(circle_rect)
        painter.setClipPath(clip, Qt.IntersectClip)
        painter.setClipRect(QRectF(rect), Qt.IntersectClip)
        # Erase annotations inside the circle by repainting the aligned base
        # pixmap; overlay items were painted before foreground.
        painter.fillRect(circle_rect, self.backgroundBrush())
        painter.setRenderHint(
            QPainter.SmoothPixmapTransform,
            self._pixmap_item.transformationMode() == Qt.SmoothTransformation,
        )
        painter.drawPixmap(self._pixmap_item.pos(), pixmap)
        painter.restore()

        painter.save()
        painter.setRenderHint(QPainter.Antialiasing, True)
        pen = QPen(QColor(255, 255, 255, 255), 2.5)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.setBrush(QBrush(Qt.NoBrush))
        painter.drawEllipse(circle_rect)
        painter.restore()

    def _marker_cursor(self, kind: str) -> QCursor:
        cached = getattr(self, f"_{kind}_cursor")
        if cached is not None:
            return cached
        size = 28
        pix = QPixmap(size, size)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing, True)
        if kind == "merge":
            # Merge adjacent vertices: two converging chevrons, amber.
            painter.setPen(QPen(QColor(15, 20, 26, 235), 3.4, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(4, 8, 12, 14)
            painter.drawLine(4, 20, 12, 14)
            painter.drawLine(24, 8, 16, 14)
            painter.drawLine(24, 20, 16, 14)
            painter.setPen(QPen(QColor(255, 176, 32, 255), 1.9, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(5, 9, 13, 14)
            painter.drawLine(5, 19, 13, 14)
            painter.drawLine(23, 9, 15, 14)
            painter.drawLine(23, 19, 15, 14)
            hotspot = (14, 14)
        else:
            # Magnifier lens cursor for V hold.
            painter.setPen(QPen(QColor(15, 20, 26, 235), 4.0, Qt.SolidLine, Qt.RoundCap))
            painter.setBrush(Qt.NoBrush)
            painter.drawEllipse(QPointF(11.5, 11.5), 7.5, 7.5)
            painter.drawLine(17, 17, 25, 25)
            painter.setPen(QPen(QColor(255, 255, 255, 255), 2.0, Qt.SolidLine, Qt.RoundCap))
            painter.drawEllipse(QPointF(11.5, 11.5), 7.5, 7.5)
            painter.drawLine(17, 17, 25, 25)
            painter.setPen(QPen(QColor(80, 240, 255, 255), 1.6))
            painter.drawLine(8, 11.5, 15, 11.5)
            painter.drawLine(11.5, 8, 11.5, 15)
            hotspot = (11, 11)
        painter.end()
        cursor = QCursor(pix, hotspot[0], hotspot[1])
        setattr(self, f"_{kind}_cursor", cursor)
        return cursor

    # ----- coordinate helpers ---------------------------------------------

    def _scene_pos(self, view_pos: QPointF) -> QPointF:
        inv, ok = self.viewportTransform().inverted()
        return inv.map(view_pos) if ok else QPointF(0.0, 0.0)

    def _to_view(self, x: float, y: float) -> QPointF:
        return self.viewportTransform().map(QPointF(x, y))

    def _scene_in_image(self, p: QPointF) -> bool:
        return 0.0 < self._img_w and 0.0 < self._img_h and (
            0.0 <= p.x() < self._img_w and 0.0 <= p.y() < self._img_h
        )

    def _typical_nucleus_radius(self) -> float:
        radii = [
            math.sqrt(cv2.contourArea(np.float32(pts)) / math.pi)
            for nid, pts in self._display_contours.items()
            if nid not in self._discarded_nuclei and len(pts) >= 3
        ]
        return float(np.median(radii)) if radii else _NUCLEUS_DEFAULT_RADIUS

    def _nucleus_radius_limits(self) -> tuple[float, float]:
        """Radii whose decagon fits the area limits, with 1 px of raster slack."""
        low, high = self.nucleus_area_limits
        return (
            max(_NUCLEUS_MIN_RADIUS, math.sqrt(low / _NUCLEUS_AREA_PER_R2) + 1.0),
            min(_NUCLEUS_MAX_RADIUS, math.sqrt(high / _NUCLEUS_AREA_PER_R2) - 1.0),
        )

    def _nucleus_polygon(
        self, center: tuple[float, float], radius: float
    ) -> list[tuple[float, float]]:
        """Decagon around ``center``, trimmed to the image and other nuclei.

        Empty when no usable free area is left.
        """
        cx, cy = center
        step = math.tau / _NUCLEUS_SIDES
        pts = [
            (cx + radius * math.cos(i * step), cy + radius * math.sin(i * step))
            for i in range(_NUCLEUS_SIDES)
        ]
        x0, y0 = max(0, int(cx - radius)), max(0, int(cy - radius))
        x1 = min(self._img_w, int(cx + radius) + 2)
        y1 = min(self._img_h, int(cy + radius) + 2)
        offset = np.array((x0, y0), dtype=np.float64)

        def local(points) -> list[np.ndarray]:
            return [np.rint(np.asarray(points) - offset).astype(np.int32)]

        mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        cv2.fillPoly(mask, local(pts), 1)
        drawn = cv2.countNonZero(mask)
        for nid, other in self._display_contours.items():
            if nid not in self._discarded_nuclei and len(other) >= 3:
                cv2.fillPoly(mask, local(other), 0)
        if cv2.countNonZero(mask) == drawn and all(
            0.0 <= x <= self._img_w - 1 and 0.0 <= y <= self._img_h - 1
            for x, y in pts
        ):
            return pts
        found, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        try:
            # ValueError: nothing free (empty max) or a degenerate sliver.
            free = compact_polygon(
                max(found, key=cv2.contourArea), max_vertices=_NUCLEUS_SIDES
            )
        except ValueError:
            return []
        return [(float(x) + x0, float(y) + y0) for x, y in free.reshape(-1, 2)]

    def _begin_nucleus(self, view_pos: QPointF) -> None:
        scene_pt = self._scene_pos(view_pos)
        if self._scene_in_image(scene_pt):
            self._grow = _GrowState(
                self._clamp_to_image(scene_pt.x(), scene_pt.y()), QPointF(view_pos)
            )

    def _update_nucleus(self, view_pos: QPointF) -> None:
        grow = self._grow
        if grow is None:
            return
        scene_pt = self._scene_pos(view_pos)
        grow.radius = min(
            self._nucleus_radius_limits()[1],
            math.hypot(scene_pt.x() - grow.center[0], scene_pt.y() - grow.center[1]),
        )
        travel = view_pos - grow.origin_view_pos
        grow.dragged = grow.dragged or (
            math.hypot(travel.x(), travel.y()) >= _NUCLEUS_CLICK_PX
        )
        pts = (
            self._nucleus_polygon(grow.center, grow.radius)
            if grow.radius >= 1.0
            else []
        )
        if pts:
            self._update_preview(pts)
        else:
            self._clear_preview()

    def _finish_nucleus(self, view_pos: QPointF) -> None:
        self._update_nucleus(view_pos)
        grow, self._grow = self._grow, None
        if grow is None:
            return
        self._clear_preview()
        low, high = self._nucleus_radius_limits()
        radius = grow.radius if grow.dragged else self._typical_nucleus_radius()
        radius = min(max(radius, low), high)
        before = set(self._display_contours)
        self.command_requested.emit(
            "draw_nucleus", self._nucleus_polygon(grow.center, radius)
        )
        created = set(self._display_contours) - before
        if created:
            self._set_selection(("nucleus", max(created)))
        self.gesture_finished.emit()

    def _clamp_to_image(self, x: float, y: float) -> tuple[float, float]:
        max_x = max(0.0, float(self._img_w - 1))
        max_y = max(0.0, float(self._img_h - 1))
        return min(max(float(x), 0.0), max_x), min(max(float(y), 0.0), max_y)

    def _valid_polygon(self, pts: list[tuple[float, float]]) -> bool:
        n = len(pts)
        if n < 3:
            return False
        max_x = max(0.0, float(self._img_w - 1))
        max_y = max(0.0, float(self._img_h - 1))
        for x, y in pts:
            if not (math.isfinite(x) and math.isfinite(y)):
                return False
            if x < -1e-9 or y < -1e-9 or x > max_x + 1e-9 or y > max_y + 1e-9:
                return False
        for i in range(n):
            x1, y1 = pts[i]
            x2, y2 = pts[(i + 1) % n]
            if math.hypot(x2 - x1, y2 - y1) < 1e-6:
                return False
        if abs(signed_polygon_area(pts)) < 1e-3:
            return False
        for i in range(n):
            a = pts[i]
            b = pts[(i + 1) % n]
            for j in range(i + 1, n):
                if j == i or j == (i + 1) % n or (i == 0 and j == n - 1):
                    continue
                c = pts[j]
                d = pts[(j + 1) % n]
                if segments_intersect(a, b, c, d):
                    return False
        return True

    def _labels_raster(self) -> Optional[np.ndarray]:
        if self._result is None:
            return None
        labels = getattr(self._result, "nuclei_labels", None)
        if labels is None:
            return None
        arr = np.asarray(labels)
        return arr if arr.ndim == 2 else None

    def _ghost_interior_at(self, x: float, y: float) -> Optional[int]:
        best_id: Optional[int] = None
        best_area = float("inf")
        for nid in sorted(self._ghost_nuclei):
            pts = self._contours.get(nid)
            if pts is None or not point_in_polygon(x, y, pts):
                continue
            area = abs(signed_polygon_area(pts))
            if area < best_area:
                best_area = area
                best_id = nid
        return best_id

    def _nucleus_interior_at(self, view_pos: QPointF) -> Optional[int]:
        """Exact label-raster interior hit; manual polygons are rasterized too."""
        labels = self._labels_raster()
        scene_pt = self._scene_pos(view_pos)
        x, y = scene_pt.x(), scene_pt.y()
        if labels is not None:
            lh, lw = labels.shape[:2]
            if not (0.0 <= x < float(min(self._img_w, lw)) and 0.0 <= y < float(min(self._img_h, lh))):
                return None
            col = int(math.floor(x))
            row = int(math.floor(y))
            lbl = int(labels[row, col])
            if lbl != 0 and lbl in self._contours:
                if lbl in self._discarded_nuclei:
                    ghost = self._ghost_interior_at(x, y)
                    if ghost is not None:
                        return ghost
                return lbl
            if lbl != 0:
                return None
            # Raw labels lose overwritten discarded pixels; archived ghosts
            # remain selectable only where no active label claims the pixel.
            return self._ghost_interior_at(x, y)
        # Fallback for hosts without a label raster: active polygons win over
        # ghosts, then smallest containing polygon.
        best_id: Optional[int] = None
        best_key: Optional[tuple[bool, float, int]] = None
        for nid in sorted(self._contours):
            pts = self._contours[nid]
            if point_in_polygon(x, y, pts):
                key = (nid in self._ghost_nuclei, abs(signed_polygon_area(pts)), nid)
                if best_key is None or key < best_key:
                    best_key = key
                    best_id = nid
        return best_id

    @staticmethod
    def _distance_to_contour(
        pos: QPointF, pts: list[tuple[float, float]]
    ) -> float:
        px, py = pos.x(), pos.y()
        best = float("inf")
        for i, (ax, ay) in enumerate(pts):
            bx, by = pts[(i + 1) % len(pts)]
            dx, dy = bx - ax, by - ay
            denom = dx * dx + dy * dy
            t = ((px - ax) * dx + (py - ay) * dy) / denom if denom else 0.0
            t = max(0.0, min(1.0, t))
            best = min(best, math.hypot(px - (ax + t * dx), py - (ay + t * dy)))
        return best

    def _nucleus_hits_at(
        self, view_pos: QPointF, *, skip_discarded: bool = False
    ) -> list[int]:
        if not (
            self._show_overlays
            and not self._overlays_hidden
            and not self._v_hold_active
            and self._scope_allows("nucleus")
        ) or self._result is None:
            return []
        ordered: list[int] = []
        interior = self._nucleus_interior_at(view_pos)
        if interior is not None and not (
            skip_discarded and interior in self._discarded_nuclei
        ):
            ordered.append(interior)
        halo: list[tuple[bool, float, float, int]] = []
        pos = self._scene_pos(view_pos)
        for nid in sorted(self._contours):
            if nid == interior:
                continue
            if skip_discarded and nid in self._discarded_nuclei:
                continue
            pts = self._contours[nid]
            d = self._distance_to_contour(pos, pts)
            if d <= _CONTOUR_HALO_IMAGE_PX:
                halo.append(
                    (nid in self._ghost_nuclei, d, abs(signed_polygon_area(pts)), nid)
                )
        halo.sort()
        ordered.extend(item[3] for item in halo)
        return ordered

    def _nucleus_at(
        self, view_pos: QPointF, *, skip_discarded: bool = False
    ) -> Optional[int]:
        hits = self._nucleus_hits_at(view_pos, skip_discarded=skip_discarded)
        return hits[0] if hits else None

    def _target_control_key(self, target: Any) -> str:
        cb = self._ui_metadata.target_control_key
        if cb is not None:
            return cb(target)
        return str(getattr(target, "class_id", None) or getattr(target, "kind", ""))

    def _parasite_hits_at(self, view_pos: QPointF) -> list[int]:
        if not (
            self._show_overlays
            and not self._overlays_hidden
            and not self._v_hold_active
            and self._scope_allows("parasite")
        ) or self._result is None:
            return []
        hits: list[tuple[float, int]] = []
        pos = self._scene_pos(view_pos)
        px, py = pos.x(), pos.y()
        for p in self._result.parasites:
            radius = self._hit_radii.get(self._target_control_key(p), self._default_hit_radius)
            if self._overlay_labels.should_show_uncertain_ring(p):
                radius = max(radius, self._uncertain_hit_radius)
            d = math.hypot(px - p.x, py - p.y)
            if d <= radius + _PARASITE_HALO_IMAGE_PX:
                hits.append((d, int(p.id)))
        hits.sort(key=lambda item: (item[0], item[1]))
        return [pid for _, pid in hits]

    def _parasite_at(self, view_pos: QPointF) -> Optional[int]:
        hits = self._parasite_hits_at(view_pos)
        return hits[0] if hits else None

    def _targets_at(
        self,
        view_pos: QPointF,
        *,
        nucleus_only: bool = False,
        skip_discarded: bool = False,
    ) -> list[tuple[str, int]]:
        if not (
            self._show_overlays
            and not self._overlays_hidden
            and not self._v_hold_active
        ):
            return []
        targets: list[tuple[str, int]] = []
        if not nucleus_only:
            targets.extend(("parasite", pid) for pid in self._parasite_hits_at(view_pos))
        targets.extend(
            ("nucleus", nid)
            for nid in self._nucleus_hits_at(view_pos, skip_discarded=skip_discarded)
        )
        return targets

    def _precise_hit(
        self,
        view_pos: QPointF,
        nucleus_only: bool = False,
        *,
        skip_discarded: bool = False,
    ) -> Optional[tuple[str, int]]:
        targets = self._targets_at(
            view_pos,
            nucleus_only=nucleus_only,
            skip_discarded=skip_discarded,
        )
        return targets[0] if targets else None

    def _vertex_at(self, view_pos: QPointF) -> Optional[int]:
        target = self._editing_target()
        if target is None:
            return None
        pts = self._target_points(target)
        if pts is None:
            return None
        best_idx = None
        best_d = _HANDLE_HIT_PX
        for idx, (x, y) in enumerate(pts):
            sp = self._to_view(x, y)
            d = math.hypot(view_pos.x() - sp.x(), view_pos.y() - sp.y())
            if d <= best_d:
                best_d = d
                best_idx = idx
        return best_idx

    def _edge_at(
        self, view_pos: QPointF
    ) -> Optional[tuple[int, tuple[float, float], float]]:
        """Nearest eligible edge midpoint region: returns (edge_idx, point, t)."""
        target = self._editing_target()
        if target is None:
            return None
        pts = self._target_points(target)
        if pts is None:
            return None
        n = len(pts)
        best = None
        best_d = _EDGE_HIT_IMAGE_PX
        pos = self._scene_pos(view_pos)
        px, py = pos.x(), pos.y()
        for i in range(n):
            ax, ay = pts[i]
            bx, by = pts[(i + 1) % n]
            dx, dy = bx - ax, by - ay
            denom = dx * dx + dy * dy
            if denom <= 1e-12:
                continue
            t = ((px - ax) * dx + (py - ay) * dy) / denom
            if t < _EDGE_MIDDLE_MIN or t > _EDGE_MIDDLE_MAX:
                continue
            qx, qy = ax + t * dx, ay + t * dy
            d = math.hypot(px - qx, py - qy)
            if d <= best_d:
                best_d = d
                best = (i, (qx, qy), t)
        return best

    def _insert_vertex_on_edge(
        self, kind: str, nid: int, edge_idx: int, point: tuple[float, float]
    ) -> bool:
        if not self._scope_allows("nucleus") or self._is_nucleus_geometry_locked(nid):
            return False
        source = self._target_points((kind, nid))
        if source is None:
            return False
        pts = list(source)
        if edge_idx < 0 or edge_idx >= len(pts):
            return False
        # Avoid duplicating an endpoint when the pointer is near a corner.
        for existing in pts:
            if math.hypot(existing[0] - point[0], existing[1] - point[1]) < 0.5:
                return False
        insert_at = edge_idx + 1
        pts.insert(insert_at, (float(point[0]), float(point[1])))
        if not self._valid_polygon(pts):
            return False
        self._store_target_points(kind, nid, pts)
        self._selected_vertex = insert_at
        self._render_overlay()
        self._emit_geometry_commit(kind, nid, pts)
        self._update_cursor()
        return True

    def _adjacent_merge_info(
        self, kind: str, nid: int, vertex_index: int, view_pos: QPointF
    ) -> tuple[Optional[int], bool]:
        """Return (adjacent destination idx within merge radius, deletion valid)."""
        pts = self._target_points((kind, nid))
        if pts is None or not (0 <= vertex_index < len(pts)):
            return None, False
        n = len(pts)
        if n <= 3:
            # Check proximity so the UI can refuse and never commit a 2-gon.
            candidates = [((vertex_index - 1) % n), ((vertex_index + 1) % n)]
            for j in candidates:
                vp = self._to_view(*pts[j])
                if math.hypot(view_pos.x() - vp.x(), view_pos.y() - vp.y()) <= _MERGE_PX:
                    return j, False
            return None, False
        best_j: Optional[int] = None
        best_d = _MERGE_PX
        for j in ((vertex_index - 1) % n, (vertex_index + 1) % n):
            vp = self._to_view(*pts[j])
            d = math.hypot(view_pos.x() - vp.x(), view_pos.y() - vp.y())
            if d <= best_d:
                best_d = d
                best_j = j
        if best_j is None:
            return None, False
        candidate = list(pts)
        del candidate[vertex_index]
        valid = len(candidate) >= 3 and self._valid_polygon(candidate)
        return best_j, valid

    def _handle_edit_press(self, pos: QPointF) -> bool:
        """Start dragging a vertex or insert on an edge for the editable target."""
        target = self._editing_target()
        if target is None:
            return False
        kind, nid = target
        idx = self._vertex_at(pos)
        if idx is not None:
            self._selected_vertex = idx
            self._rebuild_handles()
            pts = self._target_points(target)
            if pts is None:
                return False
            origin = pts[idx]
            self._drag = _DragState(
                nucleus_id=int(nid),
                vertex_index=idx,
                origin_xy=(float(origin[0]), float(origin[1])),
                origin_view_pos=QPointF(pos),
                origin_vertex_view=self._to_view(float(origin[0]), float(origin[1])),
                kind=kind,
            )
            self._update_cursor(pos)
            return True
        hit_edge = self._edge_at(pos)
        if hit_edge is not None:
            edge_idx, point, _t = hit_edge
            self._insert_vertex_on_edge(kind, int(nid), edge_idx, point)
            return True
        return False

    # ----- selection / radial ---------------------------------------------

    def _set_selection(
        self, selection: Optional[tuple[str, int]], *, emit: bool = True
    ) -> bool:
        if selection is None:
            new_sel = None
        else:
            kind, oid = selection
            if kind not in ("nucleus", "parasite"):
                raise ValueError(f"Unknown selection kind: {kind!r}")
            new_sel = (kind, int(oid))
        if new_sel == self._selection:
            if new_sel is not None and new_sel[0] == "nucleus" and self._selected_vertex != -1:
                self._selected_vertex = -1
                self._rebuild_handles()
            return False
        self._selection = new_sel
        if new_sel is None:
            self._selection_id = None
            self._selected_parasite_id = None
        elif new_sel[0] == "nucleus":
            self._selection_id = new_sel[1]
            self._selected_parasite_id = None
        else:
            self._selection_id = None
            self._selected_parasite_id = new_sel[1]
        self._selected_vertex = -1
        if self._tool == "assign" and new_sel is not None and new_sel[0] == "parasite":
            self._assign_parasite_id = new_sel[1]
        self._render_overlay()
        if emit:
            self.selection_changed.emit()
        self._update_cursor()
        return True

    def _select_nucleus(self, nid: Optional[int]) -> None:
        self._set_selection(None if nid is None else ("nucleus", int(nid)))

    # ----- lasso group selection -------------------------------------------

    def _shift_any_down(self) -> bool:
        return self._shift_left_down or self._shift_right_down or self._shift_unknown_down

    def _shift_held(self, mods) -> bool:
        return bool(mods & Qt.ShiftModifier) or self._shift_any_down()

    def _shift_right_only(self) -> bool:
        if self._shift_left_down or self._shift_unknown_down:
            return False
        if self._shift_right_down:
            return True
        # A Shift press before canvas focus has modifiers but no key event here.
        if QApplication.platformName() == "windows":
            get_key_state = ctypes.windll.user32.GetKeyState
            return bool(get_key_state(0xA1) & 0x8000) and not (
                get_key_state(0xA0) & 0x8000
            )
        return False

    def _lasso_visible(self) -> bool:
        return (not self._overlays_hidden) or self._v_hold_active

    def _lasso_target_reachable(self, target: tuple[str, int]) -> bool:
        if self._result is None or not self._show_overlays:
            return False
        kind, raw_id = target
        oid = int(raw_id)
        if not self._scope_allows(kind):
            return False
        if kind == "nucleus":
            return oid in self._contours
        if kind == "parasite":
            return oid in self._parasite_by_id
        return False

    def _lasso_group_valid(self) -> bool:
        targets = self._lasso_selection
        if self._lasso_polygon and not targets:
            return True
        return bool(targets) and all(
            self._lasso_target_reachable(target) for target in targets
        )

    def _ensure_lasso_path_item(self) -> QGraphicsPathItem:
        item = self._lasso_path_item
        if item is None or item.scene() is not self.scene():
            item = QGraphicsPathItem()
            pen = QPen(self._lasso_color, 2.0)
            pen.setCosmetic(True)
            item.setPen(pen)
            item.setBrush(QBrush(Qt.NoBrush))
            item.setAcceptedMouseButtons(Qt.NoButton)
            item.setZValue(28)
            self.scene().addItem(item)
            self._lasso_path_item = item
        return item

    def _remove_lasso_path(self) -> None:
        item = self._lasso_path_item
        self._lasso_path_item = None
        if item is not None:
            scene = item.scene()
            if scene is not None:
                scene.removeItem(item)

    def _set_active_lasso_path(self) -> None:
        points = self._lasso_points or []
        item = self._ensure_lasso_path_item()
        path = QPainterPath()
        if points:
            path.moveTo(points[0])
            for point in points[1:]:
                path.lineTo(point)
        item.setPath(path)
        item.setBrush(QBrush(Qt.NoBrush))
        item.setVisible(True)

    def _set_completed_lasso_path(self, points: tuple[tuple[float, float], ...]) -> None:
        item = self._ensure_lasso_path_item()
        path = QPainterPath()
        if points:
            path.moveTo(QPointF(points[0][0], points[0][1]))
            for x, y in points[1:]:
                path.lineTo(QPointF(x, y))
            path.closeSubpath()
        item.setPath(path)
        fill = QColor(self._lasso_color)
        fill.setAlpha(26)
        item.setBrush(QBrush(fill))
        item.setVisible(self._lasso_visible())

    def _clear_lasso_highlights(self) -> None:
        for item in self._lasso_highlight_items:
            scene = item.scene()
            if scene is not None:
                scene.removeItem(item)
        self._lasso_highlight_items.clear()

    def _render_lasso_highlights(self) -> None:
        self._clear_lasso_highlights()
        if not self._lasso_selection or self._result is None:
            return
        scene = self.scene()
        visible = self._lasso_visible()
        for kind, raw_id in self._lasso_selection:
            oid = int(raw_id)
            if kind == "nucleus":
                pts = self._contours.get(oid)
                if pts is None:
                    continue
                poly = QPolygonF([QPointF(x, y) for x, y in pts])
                item = QGraphicsPolygonItem(poly)
                pen = QPen(self._group_highlight_color, 2.2)
                pen.setCosmetic(True)
                item.setPen(pen)
                fill = QColor(self._group_highlight_color)
                fill.setAlpha(34)
                item.setBrush(QBrush(fill))
                item.setZValue(24)
            else:
                parasite = self._parasite_by_id.get(oid)
                if parasite is None:
                    continue
                radius = 14.0
                item = QGraphicsEllipseItem(
                    float(parasite.x) - radius,
                    float(parasite.y) - radius,
                    radius * 2.0,
                    radius * 2.0,
                )
                pen = QPen(self._group_highlight_color, 2.2)
                pen.setCosmetic(True)
                item.setPen(pen)
                item.setBrush(QBrush(Qt.NoBrush))
                item.setZValue(24)
            item.setVisible(visible)
            scene.addItem(item)
            self._lasso_highlight_items.append(item)

    def _clear_lasso_group(self, *, emit: bool = True) -> bool:
        changed = (
            bool(self._lasso_selection)
            or bool(self._lasso_polygon)
            or bool(self._lasso_host_targets)
        )
        self._lasso_selection = ()
        self._lasso_polygon = ()
        self._lasso_host_targets = ()
        self._remove_lasso_path()
        self._clear_lasso_highlights()
        if changed and emit:
            self.selection_changed.emit()
            self._update_cursor()
        return changed

    def _cancel_lasso_gesture(self, *, emit: bool = True) -> bool:
        if self._lasso_points is None:
            return False
        self._lasso_points = None
        self._lasso_start_view = None
        self._lasso_moved = False
        if not self._lasso_polygon:
            self._remove_lasso_path()
        self._set_hover_tooltip("")
        self._update_cursor()
        if emit:
            self.gesture_finished.emit()
        return True

    def _begin_lasso(self, view_pos: QPointF) -> None:
        if self._radial is not None:
            self._destroy_radial()
        selection_changed = self._set_selection(None, emit=False)
        group_changed = self._clear_lasso_group(emit=False)
        scene_pt = self._scene_pos(view_pos)
        self._lasso_points = [scene_pt]
        self._lasso_start_view = QPointF(view_pos)
        self._lasso_moved = False
        self._set_hover_tooltip("")
        self._set_active_lasso_path()
        if selection_changed or group_changed:
            self.selection_changed.emit()
        self._update_cursor(view_pos)

    def _update_lasso(self, view_pos: QPointF) -> None:
        points = self._lasso_points
        start = self._lasso_start_view
        if points is None or start is None:
            return
        if not self._lasso_moved:
            if math.hypot(
                view_pos.x() - start.x(), view_pos.y() - start.y()
            ) < _DRAG_THRESHOLD_PX:
                return
            self._lasso_moved = True
        scene_pt = self._scene_pos(view_pos)
        last = points[-1]
        if math.hypot(scene_pt.x() - last.x(), scene_pt.y() - last.y()) > 1e-6:
            points.append(scene_pt)
            self._set_active_lasso_path()

    def _lasso_targets_in_polygon(
        self, points: list[tuple[float, float]]
    ) -> tuple[tuple[str, int], ...]:
        if self._result is None:
            return ()
        found: set[tuple[str, int]] = set()
        if self._scope_allows("nucleus"):
            nuc_map = {int(n.id): n for n in _all_nuclei(self._result)}
            for raw_id, contour in self._contours.items():
                nid = int(raw_id)
                nucleus = nuc_map.get(nid)
                if nucleus is not None:
                    cx, cy = float(nucleus.x), float(nucleus.y)
                else:
                    if not contour:
                        continue
                    cx = sum(float(x) for x, _ in contour) / len(contour)
                    cy = sum(float(y) for _, y in contour) / len(contour)
                if point_in_polygon(cx, cy, points):
                    found.add(("nucleus", nid))
        if self._scope_allows("parasite"):
            for parasite in self._result.parasites:
                if point_in_polygon(float(parasite.x), float(parasite.y), points):
                    found.add(("parasite", int(parasite.id)))
        return tuple(sorted(found))

    def _select_shift_tap(self, view_pos: QPointF) -> None:
        self._handle_left_press(view_pos, nucleus_only=True)
        if self._drag is not None:
            self._finish_drag(view_pos)

    def _finish_lasso(self, view_pos: QPointF) -> None:
        points = self._lasso_points
        start = self._lasso_start_view
        if points is None or start is None:
            return
        moved = self._lasso_moved or (
            math.hypot(view_pos.x() - start.x(), view_pos.y() - start.y())
            >= _DRAG_THRESHOLD_PX
        )
        self._lasso_points = None
        self._lasso_start_view = None
        self._lasso_moved = False
        if not moved:
            self._remove_lasso_path()
            self._select_shift_tap(view_pos)
            self._update_cursor(view_pos)
            self.gesture_finished.emit()
            return
        scene_pt = self._scene_pos(view_pos)
        last = points[-1]
        if math.hypot(scene_pt.x() - last.x(), scene_pt.y() - last.y()) > 1e-6:
            points.append(scene_pt)
        valid_polygon = len(points) >= 3
        pts: list[tuple[float, float]] = []
        if valid_polygon:
            pts = [(float(point.x()), float(point.y())) for point in points]
            valid_polygon = abs(signed_polygon_area(pts)) >= 1e-3
        if not valid_polygon:
            self._remove_lasso_path()
            self._update_cursor(view_pos)
            self.gesture_finished.emit()
            return
        polygon = tuple(pts)
        targets = self._lasso_targets_in_polygon(pts)
        self._lasso_polygon = polygon
        self._lasso_selection = targets
        self._set_completed_lasso_path(polygon)
        self._set_selection(None, emit=False)
        self._render_lasso_highlights()
        self._apply_hidden_state()
        self.selection_changed.emit()
        self._update_cursor(view_pos)
        self.gesture_finished.emit()

    def _group_editable_parasites(
        self, targets: tuple[tuple[str, int], ...]
    ) -> tuple[tuple[str, int], ...]:
        if not targets or not self._scope_allows("parasite"):
            return ()
        eligible: list[tuple[str, int]] = []
        for kind, raw_id in targets:
            if kind != "parasite":
                continue
            pid = int(raw_id)
            if self._parasite_by_id.get(pid) is None:
                continue
            if pid in self._discarded_parasites:
                continue
            if self._is_parasite_locked(pid):
                continue
            eligible.append(("parasite", pid))
        return tuple(eligible)

    def _group_assign_targets(
        self, targets: tuple[tuple[str, int], ...]
    ) -> tuple[tuple[str, int], ...]:
        if not scope_is_combined(self._scope, self._ui_metadata):
            return ()
        return tuple(
            target
            for target in self._group_editable_parasites(targets)
            if self._is_assignable_kind(
                self._target_control_key(self._parasite_by_id[target[1]])
            )
        )

    def _group_unassign_targets(
        self, targets: tuple[tuple[str, int], ...]
    ) -> tuple[tuple[str, int], ...]:
        return tuple(
            target
            for target in self._group_assign_targets(targets)
            if self._target_control_key(self._parasite_by_id[target[1]])
            == self._primary_class
        )

    def _group_exclude_spec(
        self, targets: tuple[tuple[str, int], ...]
    ) -> Optional[tuple[tuple[tuple[str, int], ...], bool]]:
        if not targets or not self._scope_allows("nucleus"):
            return None
        selected = tuple(
            target
            for target in targets
            if int(target[1]) in self._contours
            and self._armed_target_applicable("exclude", target)
        )
        if not selected:
            return None
        statuses = [int(raw_id) in self._excluded_nuclei for _, raw_id in selected]
        if any(status != statuses[0] for status in statuses):
            return None
        return selected, bool(statuses[0])

    def _group_lock_spec(
        self, targets: tuple[tuple[str, int], ...]
    ) -> Optional[tuple[str, bool]]:
        if not targets:
            return None
        kinds = {kind for kind, _ in targets}
        for kind, raw_id in targets:
            oid = int(raw_id)
            if kind == "nucleus":
                if oid in self._discarded_nuclei:
                    return None
            elif kind == "parasite":
                if oid in self._discarded_parasites:
                    return None
                parasite = self._parasite_by_id.get(oid)
                if parasite is None:
                    return None
                host_id = getattr(parasite, "assigned_cell_id", None)
                if host_id in self._locked_nuclei:
                    return None
            else:
                return None
        if kinds == {"nucleus"} and scope_is_host(self._scope, self._ui_metadata):
            statuses = [
                int(raw_id) in self._geometry_locked_nuclei
                for _, raw_id in targets
            ]
            if any(status != statuses[0] for status in statuses):
                return None
            unlocking = bool(statuses[0])
            return ("Unlock geometry" if unlocking else "Lock geometry", unlocking)
        if kinds == {"nucleus", "parasite"}:
            selected_nuclei = {
                int(raw_id) for kind, raw_id in targets if kind == "nucleus"
            }
            for kind, raw_id in targets:
                if kind != "parasite":
                    continue
                parasite = self._parasite_by_id.get(int(raw_id))
                if parasite is None:
                    return None
                if getattr(parasite, "assigned_cell_id", None) in selected_nuclei:
                    return None
        statuses: list[bool] = []
        for kind, raw_id in targets:
            oid = int(raw_id)
            if kind == "nucleus":
                statuses.append(oid in self._locked_nuclei)
            else:
                statuses.append(self._is_parasite_locked(oid))
        if not statuses or any(status != statuses[0] for status in statuses):
            return None
        unlocking = bool(statuses[0])
        return ("Unlock" if unlocking else "Lock", unlocking)

    def _group_discard_state(
        self, targets: tuple[tuple[str, int], ...]
    ) -> Optional[bool]:
        if not targets:
            return None
        statuses: list[bool] = []
        for target in targets:
            if not self._armed_target_applicable("discard", target):
                return None
            kind, raw_id = target
            oid = int(raw_id)
            if kind == "nucleus":
                statuses.append(oid in self._discarded_nuclei)
            else:
                statuses.append(oid in self._discarded_parasites)
        if not statuses or any(status != statuses[0] for status in statuses):
            return None
        return bool(statuses[0])

    def _group_delete_applicable(self, targets: tuple[tuple[str, int], ...]) -> bool:
        return bool(targets) and all(
            self._armed_target_applicable("delete", target) for target in targets
        )

    def _group_recalculate_applicable(
        self, targets: tuple[tuple[str, int], ...]
    ) -> bool:
        if not targets or not self._scope_allows("parasite"):
            return False
        for kind, raw_id in targets:
            if kind != "parasite":
                continue
            pid = int(raw_id)
            parasite = self._parasite_by_id.get(pid)
            if parasite is None or pid in self._discarded_parasites:
                continue
            if pid in self._created_parasites or getattr(parasite, "manual", False):
                continue
            if self._is_parasite_locked(pid):
                continue
            return True
        return False

    def _group_split_applicable(self, targets: tuple[tuple[str, int], ...]) -> bool:
        if not targets or not self._scope_allows("parasite"):
            return False
        for kind, raw_id in targets:
            if kind != "parasite":
                continue
            pid = int(raw_id)
            parasite = self._parasite_by_id.get(pid)
            if parasite is None or pid in self._discarded_parasites:
                continue
            if self._is_assignable_kind(self._target_control_key(parasite)):
                return True
        return False

    def _target_in_split_family(self, targets: tuple[tuple[str, int], ...]) -> bool:
        if not targets or self._result is None:
            return False
        state = getattr(self._result, "review_state", None)
        finder = getattr(state, "find_split_family", None)
        if finder is None:
            return False
        for kind, raw_id in targets:
            if kind == "parasite" and finder(int(raw_id)) is not None:
                return True
        return False

    def _arm_group_host_pick(
        self, targets: tuple[tuple[str, int], ...]
    ) -> None:
        if not targets:
            return
        self._lasso_host_targets = tuple(targets)
        self._set_hover_tooltip("")
        self._update_cursor()

    def _handle_lasso_host_click(self, view_pos: QPointF) -> None:
        pending = self._lasso_host_targets
        if not pending:
            return
        targets = self._group_assign_targets(pending)
        if not targets:
            self._lasso_host_targets = ()
            self._update_cursor(view_pos)
            return
        if scope_is_combined(self._scope, self._ui_metadata):
            nid = self._nucleus_at(view_pos, skip_discarded=True)
            if nid is not None and int(nid) not in self._locked_nuclei:
                self._lasso_host_targets = ()
                self.batch_command_requested.emit("assign", targets, int(nid))
                self._update_cursor(view_pos)
                return
        # Miss or ineligible host: keep the group and keep asking for a host.
        self._update_cursor(view_pos)

    def _open_group_radial(self, view_pos: QPointF) -> None:
        targets = tuple(self._lasso_selection)
        polygon = self._lasso_polygon
        if not targets and not polygon:
            return
        self._lasso_host_targets = ()
        if self._radial is not None:
            self._destroy_radial()
        self._radial_origin_scene = self._scene_pos(view_pos)
        actions: list[tuple[str, str, Callable[[], None]]] = []

        def emit_group(
            command: str,
            payload: object = None,
            selected: tuple[tuple[str, int], ...] = targets,
        ) -> None:
            if not selected and not self._lasso_polygon:
                return
            self.batch_command_requested.emit(command, selected, payload)

        assign_targets = self._group_assign_targets(targets)
        if assign_targets:
            actions.append(
                (
                    "review_radial_assign",
                    "Assign",
                    lambda: self._arm_group_host_pick(assign_targets),
                )
            )
        unassign_targets = self._group_unassign_targets(targets)
        if unassign_targets:
            actions.append(
                (
                    "review_radial_unassign",
                    "Unassign",
                    lambda: emit_group("unassign", selected=unassign_targets),
                )
            )
        if self._group_split_applicable(targets):
            actions.append(
                (
                    "review_radial_split_cluster",
                    "Split cluster",
                    lambda: emit_group("split_cluster"),
                )
            )
        if self._group_split_applicable(targets) and (
            sum(kind == "parasite" for kind, _ in targets) >= 2
            or self._target_in_split_family(targets)
        ):
            actions.append(
                (
                    "review_radial_merge_clusters",
                    "Join cluster",
                    lambda: emit_group("merge_clusters"),
                )
            )
        parasite_targets = self._group_editable_parasites(targets)
        if parasite_targets:
            kinds = [
                self._target_control_key(self._parasite_by_id[pid])
                for _, pid in parasite_targets
            ]
            for kind_key, text in self._group_kind_text.items():
                if all(kind == kind_key for kind in kinds):
                    continue
                actions.append(
                    (
                        f"review_radial_reclassify_{kind_key}",
                        f"Switch to {text}",
                        lambda key=kind_key: emit_group(
                            f"reclassify_{key}", selected=parasite_targets
                        ),
                    )
                )
        exclude_spec = self._group_exclude_spec(targets)
        if exclude_spec is not None:
            exclude_targets, excluded = exclude_spec
            actions.append(
                (
                    "review_radial_exclude",
                    "Remove exclusion" if excluded else "Exclude",
                    lambda: emit_group("exclude", selected=exclude_targets),
                )
            )
        lock_spec = self._group_lock_spec(targets)
        if lock_spec is not None:
            lock_label, _unlocking = lock_spec
            actions.append(
                (
                    "review_radial_lock",
                    lock_label,
                    lambda: emit_group("lock"),
                )
            )
        discard_state = self._group_discard_state(targets)
        if discard_state is not None:
            actions.append(
                (
                    "review_radial_discard",
                    "Restore" if discard_state else "Discard",
                    lambda: emit_group("discard"),
                )
            )
        if self._group_recalculate_applicable(targets):
            actions.append(
                (
                    "review_radial_recalculate_selection",
                    "Recalculate links",
                    lambda: emit_group("recalculate_selection"),
                )
            )
        if polygon:
            actions.append(
                (
                    "review_radial_redetect_area",
                    "Redetect area",
                    lambda payload=polygon: emit_group("redetect_area", payload),
                )
            )
        if self._group_delete_applicable(targets):
            actions.append(
                (
                    "review_radial_delete",
                    "Delete",
                    lambda: emit_group("delete"),
                )
            )
        count = len(targets)
        if count:
            center = f"{count} mark" if count == 1 else f"{count} marks"
            hint = f"Group · Channel {self._scope}"
        else:
            center = "Area"
            hint = f"Area · Channel {self._scope}"
        self._build_radial_menu(
            view_pos,
            None,
            [],
            actions,
            center_label=center,
            hint=hint,
            target_list=list(targets),
            click_pos=None,
            group=True,
        )
        self._radial_click_pos = QPointF(view_pos)
        self._update_cursor()

    def run_group_command(self, command: str) -> Optional[str]:
        """Apply a keyboard action to the active lasso group, if any.

        Returns a status message when nothing can be applied, or ``None`` after
        arming Assign or emitting the filtered batch command.
        """
        targets = tuple(self._lasso_selection)
        if not targets:
            return None
        if command == "assign":
            chosen = self._group_assign_targets(targets)
            if not chosen:
                return "Select at least one unlocked parasite in Combined to assign."
            if self._radial is not None:
                self._on_radial_dismiss()
            self._arm_group_host_pick(chosen)
            return None
        if command == "unassign":
            selected = self._group_unassign_targets(targets)
            if not selected:
                return "Select at least one unlocked parasite in Combined to unassign."
        elif command == "exclude":
            spec = self._group_exclude_spec(targets)
            if spec is None:
                if not self._scope_allows("nucleus"):
                    return (
                        "Action unavailable in this channel. "
                        "Use 1, 2 or 3 to switch."
                    )
                if not any(kind == "nucleus" for kind, _ in targets):
                    return "Select at least one unlocked nucleus to exclude."
                return "Group action omitted: selected marks are in mixed states."
            selected, _excluded = spec
        elif command == "discard":
            if self._group_discard_state(targets) is None:
                return (
                    "Group action omitted: selected marks cannot be discarded "
                    "or are in mixed states."
                )
            selected = targets
        elif command == "lock":
            if self._group_lock_spec(targets) is None:
                return (
                    "Group action omitted: selected marks cannot be locked "
                    "or are in mixed states."
                )
            selected = targets
        elif command == "delete":
            if not self._group_delete_applicable(targets):
                return "Delete only applies to added marks that are not locked."
            selected = targets
        else:
            return None
        if self._radial is not None:
            self._on_radial_dismiss()
        self.batch_command_requested.emit(command, selected, None)
        return None

    def _destroy_radial(self) -> None:
        menu = self._radial
        self._radial = None
        self._radial_targets = []
        self._radial_target = None
        self._radial_view_pos = None
        self._radial_mark_start = None
        self._radial_mark_moved = False
        self._radial_group = False
        if menu is not None:
            menu.hide()
            menu.setParent(None)
            menu.deleteLater()

    def _build_radial_menu(
        self,
        view_pos: QPointF,
        target: Optional[tuple[str, int]],
        targets_ui: list[tuple[str, str, Callable[[], None]]],
        actions: list[tuple[str, str, Callable[[], None]]],
        *,
        center_label: str,
        hint: str,
        target_list: list[tuple[str, int]],
        click_pos: Optional[QPointF],
        group: bool = False,
    ) -> None:
        anchor = QPoint(int(round(view_pos.x())), int(round(view_pos.y())))
        menu = RadialMenu(
            self.viewport(),
            anchor,
            actions,
            self._on_radial_dismiss,
            ui_metadata=self._ui_metadata,
            center_label=center_label,
            targets=targets_ui,
            hint=hint,
        )
        menu.show()
        menu.raise_()
        self._radial = menu
        self._radial_group = bool(group)
        self._radial_target = target
        self._radial_targets = list(target_list)
        self._radial_view_pos = QPointF(view_pos)
        self._radial_click_pos = click_pos
        if group:
            menu.installEventFilter(self)
        self.setToolTip("")
        self.viewport().setToolTip("")
        self._update_cursor()

    @staticmethod
    def _radial_target_label(target: tuple[str, int]) -> str:
        kind, oid = target
        return f"Nucleus #{oid}" if kind == "nucleus" else f"Parasite #{oid}"

    def _radial_owns_focus(self) -> bool:
        menu = self._radial
        if menu is None:
            return False
        focused = QApplication.focusWidget()
        if focused is None:
            return False
        return focused is menu or menu.isAncestorOf(focused)


    def _open_mixed_chooser(
        self,
        view_pos: QPointF,
        targets: list[tuple[str, int]],
        *,
        for_actions: bool,
    ) -> None:
        if self._radial is not None:
            self._destroy_radial()
        self._radial_origin_scene = self._scene_pos(view_pos)
        ordered = [t for t in targets if t[0] == "parasite"] + [
            t for t in targets if t[0] == "nucleus"
        ]
        choices_targets: list[tuple[str, int]] = []
        seen: set[str] = set()
        for t in ordered:
            if t[0] in seen:
                continue
            seen.add(t[0])
            choices_targets.append(t)
        if not choices_targets:
            return
        targets_ui: list[tuple[str, str, Callable[[], None]]] = []
        for t in choices_targets:
            name = f"review_radial_choose_{t[0]}"
            label = self._radial_target_label(t)

            def callback(t=t) -> None:
                self._on_radial_choose_target(
                    t, ordered, for_actions=for_actions, view_pos=view_pos
                )

            targets_ui.append((name, label, callback))
        click = self._radial_click_pos
        self._build_radial_menu(
            view_pos,
            None,
            targets_ui,
            [],
            center_label="?",
            hint="Overlap · Choose nucleus or parasite",
            target_list=ordered,
            click_pos=click,
        )

    def _on_radial_choose_target(
        self,
        target: tuple[str, int],
        all_targets: list[tuple[str, int]],
        *,
        for_actions: bool,
        view_pos: QPointF,
    ) -> None:
        # RadialMenu already called dismiss() before invoking this callback.
        self._set_selection(target)
        if not for_actions:
            return
        click = self._radial_last_click
        ordered = [target] + [t for t in all_targets if t != target]
        self._open_radial(view_pos, target, ordered, preserve_click=True, chosen_mixed=True)
        if click is not None:
            self._radial_click_pos = QPointF(click)

    def _open_radial(
        self,
        view_pos: QPointF,
        target: Optional[tuple[str, int]],
        targets: Optional[list[tuple[str, int]]] = None,
        *,
        preserve_click: bool = False,
        chosen_mixed: bool = False,
    ) -> None:
        if self._radial is not None:
            self._destroy_radial()
        if not preserve_click:
            self._radial_click_pos = None
            self._radial_last_click = None
        if not preserve_click or self._radial_origin_scene is None:
            self._radial_origin_scene = self._scene_pos(view_pos)
        origin = QPointF(self._radial_origin_scene)

        target_list = list(targets) if targets is not None else []
        if target is not None and target not in target_list:
            target_list.insert(0, target)

        kinds = {t[0] for t in target_list}
        mixed = "nucleus" in kinds and "parasite" in kinds
        if mixed and not chosen_mixed:
            self._open_mixed_chooser(view_pos, target_list, for_actions=True)
            return

        def emit_tool(tool: str) -> None:
            if target != self._selection:
                self._set_selection(target)
            self.command_requested.emit(f"tool:{tool}", None)
            self._update_cursor()

        def draw_nucleus() -> None:
            emit_tool("edit")
            if self._tool == "edit" and not self._draft_points:
                self._begin_nucleus(self._to_view(origin.x(), origin.y()))

        def arm_review_command(command: str) -> None:
            if target != self._selection:
                self._set_selection(target)
            if not self.arm_command(command):
                return
            if target is not None:
                self.command_requested.emit(command, None)
            self._update_cursor()

        def arm_parasite_kind(kind_key: str) -> None:
            if target != self._selection:
                self._set_selection(target)
            # Radial choices stay active: the next click adds a new mark on empty
            # image, or swaps this kind into whatever other kind is under it.
            self.command_requested.emit(f"tool:add_{kind_key}", None)
            if self._tool != f"add_{kind_key}":
                self.set_tool(f"add_{kind_key}")
            if parasite_target:
                if kind_key != parasite_kind:
                    self.command_requested.emit(f"reclassify_{kind_key}", None)
            elif can_add_parasite:
                # Keep the radial's immediate add at the press anchor, then stay
                # armed so subsequent clicks mark more of this kind.
                self.command_requested.emit(f"add_{kind_key}", position)
            self._update_cursor()

        targets_ui: list[tuple[str, str, Callable[[], None]]] = []
        hint = f"Channel {self._scope}"
        inside_image = self._scene_in_image(origin)
        position = (origin.x(), origin.y())
        parasite_target = target is not None and target[0] == "parasite"
        parasite_kind = None

        if target is None:
            center = "+"
            actions = []
            if self._scope_allows("nucleus") and inside_image:
                actions.append(
                    (
                        "review_radial_draw_nucleus",
                        "Draw nucleus here",
                        draw_nucleus,
                    )
                )
            actions.append(("review_radial_fit", "Fit", self.fit_to_window))
        elif target[0] == "nucleus":
            nid = int(target[1])
            full_locked = nid in self._locked_nuclei
            geometry_locked = nid in self._geometry_locked_nuclei
            geometry_locked_effective = full_locked or geometry_locked
            discarded = nid in self._discarded_nuclei
            territory_exists = nid in self._territories
            if scope_is_host(self._scope, self._ui_metadata):
                lock_label = (
                    "Unlock geometry" if geometry_locked else "Lock geometry"
                )
                if full_locked:
                    hint += " · Full lock active"
                if geometry_locked:
                    hint += " · Geometry locked"
            else:
                lock_label = "Unlock" if full_locked else "Lock"
                if full_locked:
                    hint += " · Full lock active"
            center = f"#{nid}"
            exclude_label = "Remove exclusion" if nid in self._excluded_nuclei else "Exclude"
            discard_label = "Restore" if discarded else "Discard"
            # Undo/recalculate remain on the toolbar and keyboard (legacy signals
            # stay available), not duplicated here; this keeps button targets large.
            actions = [
                ("review_radial_contour", "Contour", lambda: emit_tool("edit")),
                ("review_radial_exclude", exclude_label, lambda: arm_review_command("exclude")),
                ("review_radial_discard", discard_label, lambda: arm_review_command("discard")),
                ("review_radial_lock", lock_label, lambda: arm_review_command("lock")),
            ]
            if nid > 0 and not discarded and not geometry_locked_effective:
                territory_label = (
                    "Edit territory" if territory_exists else "Territory"
                )
                actions.insert(
                    1,
                    (
                        "review_radial_draw_territory",
                        territory_label,
                        lambda: emit_tool("draw_territory"),
                    ),
                )
            # Delete is destructive only for marks added in this review; the
            # model also rejects it for detector/imported marks as a backstop.
            if (
                nid in self._created_nuclei
                and nid not in self._locked_nuclei
                and nid not in self._geometry_locked_nuclei
            ):
                actions.append(
                    ("review_radial_delete", "Delete", lambda: arm_review_command("delete"))
                )
            # Territory deletion only removes the estimated region, never the
            # nucleus; it stays available for discarded owners to resolve a
            # suspended/conflicting legacy territory.
            if territory_exists and not geometry_locked_effective:

                def delete_territory() -> None:
                    if target != self._selection:
                        self._set_selection(target)
                    self.command_requested.emit("delete_territory", None)
                    self._update_cursor()

                actions.append(
                    (
                        "review_radial_delete_territory",
                        "Delete territory",
                        delete_territory,
                    )
                )
        else:
            pid = int(target[1])
            own_locked = pid in self._locked_parasites
            locked = self._is_parasite_locked(pid)
            center = f"P#{pid}"
            if locked and not own_locked:
                hint += " · Locked by host nucleus"
            elif locked:
                hint += " · Locked"
            discard_label = "Restore" if pid in self._discarded_parasites else "Discard"
            parasite = self._parasite_by_id.get(pid)
            parasite_kind = self._target_control_key(parasite) if parasite is not None else None
            actions = [
                (
                    "review_radial_move_parasite",
                    "Move",
                    lambda: emit_tool("move_parasite"),
                ),
            ]
            if scope_is_combined(self._scope, self._ui_metadata):
                if self._is_assignable_kind(parasite_kind):
                    actions.append(
                        ("review_radial_assign", "Assign", lambda: emit_tool("assign"))
                    )
                if parasite_kind == self._primary_class and parasite is not None:
                    actions.append(
                        (
                            "review_radial_unassign",
                            "Unassign",
                            lambda: arm_review_command("unassign"),
                        )
                    )
            def emit_single(command: str) -> None:
                if target != self._selection:
                    self._set_selection(target)
                self.command_requested.emit(command, None)
                self._update_cursor()

            if (
                self._scope_allows("parasite")
                and pid not in self._discarded_parasites
                and self._is_assignable_kind(parasite_kind)
            ):
                actions.append(
                    (
                        "review_radial_split_cluster",
                        "Split cluster",
                        lambda: emit_single("split_cluster"),
                    )
                )
            if self._scope_allows("parasite") and self._target_in_split_family((target,)):
                actions.append(
                    (
                        "review_radial_merge_clusters",
                        "Join cluster",
                        lambda: emit_single("merge_clusters"),
                    )
                )
            actions.extend(
                [
                    (
                        "review_radial_lock",
                        "Unlock" if locked else "Lock",
                        lambda: arm_review_command("lock"),
                    ),
                    (
                        "review_radial_discard",
                        discard_label,
                        lambda: arm_review_command("discard"),
                    ),
                ]
            )
            if pid in self._created_parasites and not locked:
                actions.append(
                    ("review_radial_delete", "Delete", lambda: arm_review_command("delete"))
                )

        can_add_parasite = self._scope_allows("parasite") and inside_image and "parasite" not in kinds
        if parasite_target or can_add_parasite:
            for kind_key, text in self._group_kind_text.items():
                if parasite_target:
                    if kind_key != parasite_kind:
                        actions.append(
                            (
                                f"review_radial_reclassify_{kind_key}",
                                f"Switch to {text}",
                                lambda k=kind_key: arm_parasite_kind(k),
                            )
                        )
                else:
                    actions.append(
                        (
                            f"review_radial_add_{kind_key}",
                            f"Add {text} here",
                            lambda k=kind_key: arm_parasite_kind(k),
                        )
                    )

        if target is not None and len(target_list) > 1:
            idx = target_list.index(target)
            next_target = target_list[(idx + 1) % len(target_list)]

            def choose_next() -> None:
                self._on_radial_choose_target(
                    next_target, target_list, for_actions=True, view_pos=view_pos
                )

            targets_ui.append(
                (
                    "review_radial_next_target",
                    f"Switch: {self._radial_target_label(next_target)}",
                    choose_next,
                )
            )

        if target is not None:
            hint = f"Channel {self._scope} · {self._radial_target_label(target)}" + (
                hint[len(f"Channel {self._scope}") :]
            )

        self._build_radial_menu(
            view_pos,
            target,
            targets_ui,
            actions,
            center_label=center,
            hint=hint,
            target_list=target_list,
            click_pos=self._radial_click_pos if preserve_click else None,
        )

    def _cycle_radial_target(self, step: int = 1) -> None:
        targets = list(self._radial_targets)
        if self._radial is None or len(targets) <= 1:
            return
        current = self._radial_target
        idx = targets.index(current) if current in targets else 0
        target = targets[(idx + step) % len(targets)]
        view_pos = (
            QPointF(self._radial_view_pos)
            if self._radial_view_pos is not None
            else QPointF(0.0, 0.0)
        )
        click_pos = (
            QPointF(self._radial_click_pos)
            if self._radial_click_pos is not None
            else None
        )
        # Switching targets only changes selection, highlight and actions; no command.
        self._set_selection(target)
        ordered = [target] + [t for t in targets if t != target]
        self._open_radial(view_pos, target, ordered, preserve_click=True, chosen_mixed=True)
        self._radial_click_pos = click_pos

    def _retarget_radial(self, view_pos: QPointF, *, nucleus_only: bool = False) -> None:
        click_pos = self._radial_click_pos
        if (
            click_pos is not None
            and math.hypot(view_pos.x() - click_pos.x(), view_pos.y() - click_pos.y()) <= 2.0
        ):
            # Second right-click at the opening point closes the popover (toggle).
            self._on_radial_dismiss()
            return
        targets = self._targets_at(view_pos, nucleus_only=nucleus_only)
        kinds = {t[0] for t in targets}
        if "nucleus" in kinds and "parasite" in kinds:
            click = QPointF(click_pos) if click_pos is not None else None
            self._open_mixed_chooser(view_pos, targets, for_actions=True)
            if click is not None:
                self._radial_click_pos = click
            return
        if targets:
            target = self._precise_hit(view_pos, nucleus_only=nucleus_only) or targets[0]
        else:
            target = None
        # A new target opened by right press is confirmed on release.
        self._open_radial(view_pos, target, targets)
        self._radial_click_pos = QPointF(view_pos)

    def _on_radial_dismiss(self) -> None:
        if self._radial is None:
            return
        # RadialMenu calls dismiss() before any button callback; preserve the
        # last right-click anchor so a rebuilt menu keeps its toggle position.
        self._radial_last_click = (
            QPointF(self._radial_click_pos)
            if self._radial_click_pos is not None
            else None
        )
        # _destroy_radial clears self._radial synchronously, so has_gesture is
        # already false before any observer receives gesture_finished.
        self._destroy_radial()
        self._radial_click_pos = None
        self._update_cursor()
        self.gesture_finished.emit()

    def _start_radial_mark(self, pos: QPointF) -> None:
        if self._radial is not None:
            # The viewport forwards this RMB gesture. Don't let Qt hand
            # pointer ownership to a radial child as the menu closes on release.
            self._radial.setAttribute(Qt.WA_TransparentForMouseEvents)
            self._radial_mark_start = pos
            self._radial_mark_moved = False

    def _radial_mark_move(self, pos: QPointF) -> None:
        start = self._radial_mark_start
        if start is None or self._radial is None:
            return
        if not self._radial_mark_moved:
            self._radial_mark_moved = math.hypot(pos.x() - start.x(), pos.y() - start.y()) >= _DRAG_THRESHOLD_PX
        if self._radial_mark_moved:
            self._radial.hover_at(pos.toPoint())

    def _finish_radial_mark(self, pos: QPointF) -> None:
        menu = self._radial
        if menu is None:
            return
        self._radial_mark_move(pos)
        self._radial_mark_start = None
        if self._radial_mark_moved:
            self._radial_mark_moved = False
            if not menu.activate_at(pos.toPoint()):
                self._on_radial_dismiss()
        elif self._radial_target is not None or not self._radial_targets:
            # A stationary right click leaves the menu open for a left click.
            self._set_selection(self._radial_target)
        if self._radial is menu:
            menu.setAttribute(Qt.WA_TransparentForMouseEvents, False)

    # ----- drag / draft preview -------------------------------------------

    def _clear_preview(self) -> None:
        self.clear_preview()
        self._preview_poly = None

    def _update_preview(self, candidate: list[tuple[float, float]]) -> None:
        if self._preview_poly is None:
            poly = QGraphicsPolygonItem()
            pen = QPen(self._select_color, 2.0, Qt.DashLine)
            poly.setPen(pen)
            poly.setBrush(QBrush(Qt.NoBrush))
            poly.setZValue(55)
            self.scene().addItem(poly)
            self._preview_poly = poly
            self._preview_items.append(poly)
        self._preview_poly.setPolygon(QPolygonF([QPointF(x, y) for x, y in candidate]))
        self._preview_poly.setVisible(not self._overlays_hidden or self._v_hold_active)

    def _update_draft_preview(self, cursor_view: Optional[QPointF] = None) -> None:
        self._clear_preview()
        if not self._draft_points or not self._show_overlays:
            return
        pts = list(self._draft_points)
        scene = self.scene()
        path = QPainterPath()
        path.moveTo(pts[0][0], pts[0][1])
        for x, y in pts[1:]:
            path.lineTo(x, y)
        tail = pts[-1]
        if cursor_view is not None:
            scene_pt = self._scene_pos(cursor_view)
            tail = self._clamp_to_image(scene_pt.x(), scene_pt.y())
            path.lineTo(tail[0], tail[1])
        item = QGraphicsPathItem(path)
        item.setPen(QPen(self._select_color, 2.0, Qt.DashLine))
        item.setBrush(QBrush(Qt.NoBrush))
        item.setZValue(55)
        scene.addItem(item)
        self._preview_items.append(item)
        if len(pts) >= 2:
            close_path = QPainterPath()
            close_path.moveTo(tail[0], tail[1])
            close_path.lineTo(pts[0][0], pts[0][1])
            closing = QGraphicsPathItem(close_path)
            closing.setPen(QPen(QColor(80, 240, 255, 130), 1.5, Qt.DashLine))
            closing.setBrush(QBrush(Qt.NoBrush))
            closing.setZValue(54)
            scene.addItem(closing)
            self._preview_items.append(closing)
        r = 3.5
        for idx, (x, y) in enumerate(pts):
            if idx == 0:
                # First vertex is distinct so closing near it is obvious.
                first_dot = scene.addEllipse(
                    x - 5.0,
                    y - 5.0,
                    10.0,
                    10.0,
                    QPen(self._select_color, 1.5),
                    QBrush(QColor(255, 250, 235, 255)),
                )
                first_dot.setZValue(57)
                self._preview_items.append(first_dot)
                continue
            dot = scene.addEllipse(
                x - r,
                y - r,
                2 * r,
                2 * r,
                QPen(QColor(15, 20, 26, 255), 1.0),
                QBrush(self._select_color),
            )
            dot.setZValue(56)
            self._preview_items.append(dot)
        self._apply_hidden_state()

    def _add_draft_vertex(self, view_pos: QPointF) -> bool:
        scene_pt = self._scene_pos(view_pos)
        if not (0.0 <= scene_pt.x() < self._img_w and 0.0 <= scene_pt.y() < self._img_h):
            return False
        x, y = self._clamp_to_image(scene_pt.x(), scene_pt.y())
        if self._draft_points:
            if len(self._draft_points) < 3:
                # Clicking back on the first vertex before 3 points is a
                # mis-click, not a new near-duplicate vertex.
                fv = self._to_view(*self._draft_points[0])
                if math.hypot(view_pos.x() - fv.x(), view_pos.y() - fv.y()) <= _CLOSE_HIT_PX:
                    return False
            lv = self._to_view(*self._draft_points[-1])
            if math.hypot(view_pos.x() - lv.x(), view_pos.y() - lv.y()) <= 2.0:
                return False
        else:
            self._draft_tool = self._tool
        self._draft_points.append((float(x), float(y)))
        self._update_draft_preview(view_pos)
        return True

    def _backstep_draft(self) -> bool:
        """Right-click backstep: pop the last draft vertex, ending on the last one."""
        if not self._draft_points and self._draft_tool is None:
            return False
        if self._draft_points:
            self._draft_points.pop()
        if not self._draft_points:
            self._draft_tool = None
            self._clear_preview()
        else:
            self._update_draft_preview(self._last_view_pos)
        return True

    def _cancel_draft(self) -> bool:
        if not self._draft_points and self._draft_tool is None:
            return False
        self._draft_points = []
        self._draft_tool = None
        self._clear_preview()
        return True

    def _finalize_draft(self) -> bool:
        if not self._draft_points:
            return False
        pts = [(float(x), float(y)) for x, y in self._draft_points]
        if len(pts) < 3 or not self._valid_polygon(pts):
            return False
        self._draft_points = []
        self._draft_tool = None
        self._clear_preview()
        self.command_requested.emit("draw_territory", pts)
        self.gesture_finished.emit()
        return True

    def _update_drag(self, view_pos: QPointF) -> None:
        drag = self._drag
        if drag is None:
            return
        if not drag.active:
            d = math.hypot(
                view_pos.x() - drag.origin_view_pos.x(),
                view_pos.y() - drag.origin_view_pos.y(),
            )
            if d < _DRAG_THRESHOLD_PX:
                return
            drag.active = True
        orig_pts = self._target_points((drag.kind, drag.nucleus_id))
        if orig_pts is None or drag.vertex_index >= len(orig_pts):
            return
        scene_pt = self._scene_pos(view_pos)
        cx, cy = self._clamp_to_image(scene_pt.x(), scene_pt.y())
        candidate = list(orig_pts)
        candidate[drag.vertex_index] = (cx, cy)
        self._update_preview(candidate)
        if 0 <= drag.vertex_index < len(self._handle_items):
            self._handle_items[drag.vertex_index].setPos(QPointF(cx, cy))
        merge_target, merge_valid = self._adjacent_merge_info(
            drag.kind, drag.nucleus_id, drag.vertex_index, view_pos
        )
        for k, item in enumerate(self._handle_items):
            if k == drag.vertex_index:
                brush = QColor(80, 240, 255, 255)
            elif merge_target is not None and merge_valid and k == merge_target:
                brush = QColor(255, 176, 32, 255)
            else:
                brush = QColor(250, 250, 250, 240)
            item.setBrush(QBrush(brush))
        self._update_cursor(view_pos)

    def _finish_drag(self, view_pos: QPointF) -> None:
        drag = self._drag
        self._drag = None
        if drag is None:
            return
        committed = False
        nid = drag.nucleus_id
        kind = drag.kind
        idx = drag.vertex_index
        orig_pts = self._target_points((kind, nid))
        if drag.active and orig_pts is not None and 0 <= idx < len(orig_pts):
            ox, oy = drag.origin_xy
            ox_view = drag.origin_vertex_view
            returned_to_origin = (
                math.hypot(view_pos.x() - drag.origin_view_pos.x(), view_pos.y() - drag.origin_view_pos.y()) <= 0.75
                or math.hypot(view_pos.x() - ox_view.x(), view_pos.y() - ox_view.y()) <= 0.75
            )
            merge_target, merge_valid = self._adjacent_merge_info(kind, nid, idx, view_pos)
            if merge_target is not None and not returned_to_origin:
                # Releasing near an adjacent vertex is a merge: drop the dragged
                # vertex, keep the destination coordinate; invalid deletion reverts.
                if merge_valid:
                    candidate = list(orig_pts)
                    del candidate[idx]
                    self._store_target_points(kind, nid, candidate)
                    self._selected_vertex = -1
                    committed = True
            else:
                scene_pt = self._scene_pos(view_pos)
                cx, cy = self._clamp_to_image(scene_pt.x(), scene_pt.y())
                if returned_to_origin or math.hypot(cx - ox, cy - oy) < 1e-6:
                    cx, cy = ox, oy
                orig = list(orig_pts)
                candidate = list(orig_pts)
                candidate[idx] = (cx, cy)
                if candidate != orig and self._valid_polygon(candidate):
                    self._store_target_points(kind, nid, candidate)
                    committed = True
        self._clear_preview()
        self._render_overlay()
        self._update_cursor(view_pos)
        if committed:
            committed_pts = self._target_points((kind, nid)) or []
            self._emit_geometry_commit(kind, nid, committed_pts)
        self.gesture_finished.emit()

    def _cancel_drag_on_right(self) -> None:
        if self._drag is None:
            return
        self._drag = None
        self._clear_preview()
        self._render_overlay()
        self._update_cursor()
        self.gesture_finished.emit()

    # ----- editing shortcuts ----------------------------------------------

    def _add_vertex_on_edge(self) -> None:
        target = self._editing_target()
        if self.has_gesture or target is None:
            return
        kind, nid = target
        hit = self._edge_at(self._last_view_pos)
        if hit is None:
            return
        edge_idx, point, _t = hit
        self._insert_vertex_on_edge(kind, int(nid), edge_idx, point)

    def _remove_selected_vertex(self) -> None:
        target = self._editing_target()
        if self.has_gesture or target is None:
            return
        kind, nid = target
        pts = self._target_points(target)
        if pts is None:
            return
        idx = self._selected_vertex
        if idx < 0:
            # No vertex explicitly selected: fall back to the pointed one.
            pointed = self._vertex_at(self._last_view_pos)
            idx = -1 if pointed is None else pointed
        if idx < 0 or idx >= len(pts) or len(pts) <= 3:
            return
        candidate = list(pts)
        del candidate[idx]
        if not self._valid_polygon(candidate):
            return
        self._store_target_points(kind, nid, candidate)
        self._selected_vertex = -1
        self._render_overlay()
        self._emit_geometry_commit(kind, nid, candidate)
        self._update_cursor()

    # ----- navigation / events --------------------------------------------

    def _image_center(self) -> QPointF:
        return QPointF(self._img_w / 2.0, self._img_h / 2.0)

    def _viewport_center(self) -> QPointF:
        rect = self.viewport().rect()
        return QPointF(rect.width() / 2.0, rect.height() / 2.0)

    def _scene_view_center(self) -> QPointF:
        return self._scene_pos(self._viewport_center())

    def _padded_scene_rect(self) -> QRectF:
        w, h = float(self._img_w), float(self._img_h)
        vp = self.viewport()
        pad = max(float(vp.width()), float(vp.height()), 1.0) / (2.0 * _MIN_ZOOM) + max(w, h)
        return QRectF(-pad, -pad, w + 2.0 * pad, h + 2.0 * pad)

    def _apply_scene_padding(self, keep_center: Optional[QPointF] = None) -> None:
        if self._img_w <= 0 or self._img_h <= 0:
            return
        rect = self._padded_scene_rect()
        center = self._scene_view_center() if keep_center is None else keep_center
        if self.sceneRect() != rect:
            self.setSceneRect(rect)
        self.centerOn(center)

    def set_base_image(self, rgb: np.ndarray, fit: bool = False) -> None:
        h, w = int(rgb.shape[0]), int(rgb.shape[1])
        same_dims = self._img_w == w and self._img_h == h and self._img_w > 0
        prev_center = self._scene_view_center() if (same_dims and not fit) else None
        self._img_w, self._img_h = w, h
        rgb_c = np.ascontiguousarray(rgb)
        qimg = QImage(rgb_c.data, w, h, 3 * w, QImage.Format_RGB888).copy()
        pix = QPixmap.fromImage(qimg)
        if self._pixmap_item is None:
            self._pixmap_item = self.scene().addPixmap(pix)
            self._pixmap_item.setZValue(0)
        else:
            self._pixmap_item.setPixmap(pix)
        self.setSceneRect(0, 0, w, h)
        if fit:
            self.fit_to_window()
        if fit:
            self._apply_scene_padding(keep_center=self._image_center())
        elif same_dims and prev_center is not None:
            # Same-size channel swap: keep the zoomed/offset camera intact.
            self._apply_scene_padding(keep_center=prev_center)
        else:
            self._apply_scene_padding(keep_center=self._image_center())

    def _draft_near_first(self, view_pos: QPointF) -> bool:
        if len(self._draft_points) < 3:
            return False
        fx, fy = self._draft_points[0]
        fv = self._to_view(fx, fy)
        return math.hypot(view_pos.x() - fv.x(), view_pos.y() - fv.y()) <= _CLOSE_HIT_PX

    def _draft_close_ready(self, view_pos: QPointF) -> bool:
        return self._draft_near_first(view_pos) and self._valid_polygon(self._draft_points)

    def _mode_cursor_spec(
        self, view_pos: QPointF, *, nucleus_only: bool = False
    ) -> Optional[tuple[str, str, Optional[str], bool]]:
        """Return (base_shape, glyph, badge, danger) for persistent modes."""
        if self._armed_command is not None:
            command = self._armed_command
            target = self._precise_hit(view_pos, nucleus_only=nucleus_only)
            if command == "exclude":
                if (
                    target is not None
                    and self._armed_target_applicable(command, target)
                    and target[0] == "nucleus"
                    and target[1] in self._excluded_nuclei
                ):
                    return ("arrow", "nucleus", "add", False)
                return ("arrow", "exclude", None, False)
            if command == "discard":
                discarded = False
                if target is not None:
                    if target[0] == "nucleus":
                        discarded = target[1] in self._discarded_nuclei
                    else:
                        discarded = target[1] in self._discarded_parasites
                return ("arrow", "restore" if discarded else "discard", None, False)
            if command == "lock":
                locked = False
                if target is not None:
                    if target[0] == "nucleus":
                        locked = target[1] in (
                            self._geometry_locked_nuclei
                            if scope_is_host(self._scope, self._ui_metadata)
                            else self._locked_nuclei
                        )
                    elif target[0] == "parasite":
                        parasite = self._parasite_by_id.get(target[1])
                        host_locked = (
                            parasite is not None
                            and getattr(parasite, "assigned_cell_id", None)
                            in self._locked_nuclei
                        )
                        locked = (
                            target[1] in self._locked_parasites and not host_locked
                        )
                return ("arrow", "lock_open" if locked else "lock_closed", None, False)
            if command == "unassign":
                return ("arrow", "unassign", None, False)
            if command == "delete":
                applicable = target is not None and self._armed_target_applicable(
                    command, target
                )
                return ("arrow", "delete", None, applicable)
        tool = self._tool
        if tool in self._add_tools:
            if not self._scope_allows("parasite"):
                return None
            kind = self._add_tool_kind[tool]
            pid = self._parasite_at(view_pos)
            if pid is not None:
                parasite = self._parasite_by_id.get(pid)
                badge = None if parasite is not None and self._target_control_key(parasite) == kind else "swap"
                return ("cross", kind, badge, False)
            scene_pt = self._scene_pos(view_pos)
            if not self._scene_in_image(scene_pt):
                return ("arrow", kind, None, False)
            return ("cross", kind, "add", False)
        if tool == "draw_territory":
            if not self._scope_allows("nucleus"):
                return None
            if self._vertex_at(view_pos) is not None:
                return ("hand", "territory", None, False)
            if self._edge_at(view_pos) is not None:
                return ("plus", "territory", None, False)
            owner = (
                self._selection[1]
                if self._selection is not None and self._selection[0] == "nucleus"
                else None
            )
            if owner is None or owner not in self._contours:
                return ("arrow", "territory", None, False)
            if owner in self._territories:
                return ("arrow", "territory", None, False)
            return ("cross", "territory", "add", False)
        if tool == "move_parasite":
            return ("arrow", "move", None, False)
        if tool == "assign":
            badge = "add" if self._assign_parasite_id is None else None
            return ("cross", "assign", badge, False)
        if tool == "edit":
            if not self._scope_allows("nucleus"):
                return None
            if self._vertex_at(view_pos) is not None:
                return ("hand", "contour", None, False)
            if self._edge_at(view_pos) is not None:
                return ("plus", "contour", None, False)
            if self._nucleus_at(view_pos, skip_discarded=True) is not None:
                return ("arrow", "contour", None, False)
            scene_pt = self._scene_pos(view_pos)
            in_image = (
                0.0 <= scene_pt.x() < self._img_w
                and 0.0 <= scene_pt.y() < self._img_h
            )
            return ("cross" if in_image else "arrow", "contour", "add" if in_image else None, False)
        return None

    def _mode_cursor(
        self,
        base: str,
        glyph: str,
        badge: Optional[str],
        danger: bool,
    ) -> QCursor:
        self._cursor_action_icon = (glyph, badge, danger)
        key = (base, glyph, badge, danger)
        cached = self._mode_cursors.get(key)
        if cached is not None:
            return cached
        size = 52
        pix = QPixmap(size, size)
        pix.fill(Qt.transparent)
        painter = QPainter(pix)
        painter.setRenderHint(QPainter.Antialiasing, True)
        dark = QPen(QColor(12, 16, 22, 245), 2.6, Qt.SolidLine, Qt.RoundCap, Qt.RoundJoin)
        light = QColor(248, 250, 255)
        if base == "cross":
            for x1, y1, x2, y2 in ((12, 2, 12, 20), (2, 12, 20, 12)):
                painter.setPen(QPen(dark))
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            for x1, y1, x2, y2 in ((12, 2, 12, 20), (2, 12, 20, 12)):
                painter.setPen(QPen(light, 1.3, Qt.SolidLine, Qt.RoundCap))
                painter.drawLine(QPointF(x1, y1), QPointF(x2, y2))
            hotspot = (12, 12)
        elif base == "plus":
            painter.setPen(dark)
            painter.drawLine(QPointF(13, 3), QPointF(13, 23))
            painter.drawLine(QPointF(3, 13), QPointF(23, 13))
            painter.setPen(QPen(QColor(80, 240, 255, 255), 1.8, Qt.SolidLine, Qt.RoundCap))
            painter.drawLine(QPointF(13, 4), QPointF(13, 22))
            painter.drawLine(QPointF(4, 13), QPointF(22, 13))
            hotspot = (13, 13)
        elif base == "hand":
            painter.setPen(dark)
            painter.setBrush(light)
            painter.drawRoundedRect(QRectF(6, 15, 18, 13), 5.0, 5.0)
            for rect in (
                QRectF(8, 4, 3.6, 14),
                QRectF(12, 2, 3.6, 16),
                QRectF(16, 4, 3.6, 14),
                QRectF(20, 7, 3.6, 11),
            ):
                painter.drawRoundedRect(rect, 1.8, 1.8)
            painter.save()
            painter.translate(8.5, 19.0)
            painter.rotate(-32.0)
            painter.drawRoundedRect(QRectF(-2.2, -7, 4.4, 14), 2.0, 2.0)
            painter.restore()
            hotspot = (12, 15)
        else:
            poly = QPolygonF(
                [
                    QPointF(2, 2),
                    QPointF(2, 25),
                    QPointF(8, 19.5),
                    QPointF(12, 29),
                    QPointF(16, 27),
                    QPointF(12, 18),
                    QPointF(20, 18),
                ]
            )
            painter.setPen(dark)
            painter.setBrush(light)
            painter.drawPolygon(poly)
            hotspot = (2, 2)
        # Action glyph sits on a dark coin beside the pointer so it stays legible
        # on bright and dark microscopy backgrounds.
        painter.setPen(QPen(QColor(225, 240, 250, 220), 1.2))
        painter.setBrush(QColor(12, 18, 25, 245))
        painter.drawEllipse(QPointF(35, 31), 14, 14)
        icon_pix = _make_icon(glyph, badge, danger, radial=self._ui_metadata.radial).pixmap(24, 24)
        painter.drawPixmap(24, 19, icon_pix)
        painter.end()
        cursor = QCursor(pix, hotspot[0], hotspot[1])
        self._mode_cursors[key] = cursor
        return cursor

    def _context_cursor_shape(self, view_pos: QPointF):
        if self._v_hold_active:
            return self._marker_cursor("magnifier")
        if self._panning:
            return Qt.ClosedHandCursor
        if self._space_down:
            return Qt.OpenHandCursor
        if self._drag is not None:
            if self._drag.active and self._drag.nucleus_id is not None:
                merge_target, valid = self._adjacent_merge_info(
                    self._drag.kind,
                    self._drag.nucleus_id,
                    self._drag.vertex_index,
                    view_pos,
                )
                if merge_target is not None and valid:
                    return self._marker_cursor("merge")
            return Qt.ClosedHandCursor if self._drag.active else Qt.OpenHandCursor
        if self._lasso_points is not None:
            return Qt.CrossCursor
        if self._radial is not None:
            return Qt.ArrowCursor
        if self._lasso_host_targets:
            return Qt.CrossCursor
        if self._overlays_hidden:
            return Qt.ArrowCursor
        if self._draft_points:
            return Qt.PointingHandCursor if self._draft_close_ready(view_pos) else Qt.CrossCursor
        shift = self._shift_held(QApplication.keyboardModifiers())
        mode = self._mode_cursor_spec(view_pos, nucleus_only=shift)
        if mode is not None:
            return self._mode_cursor(*mode)
        return Qt.ArrowCursor

    def _set_cursor_shape(self, shape) -> None:
        if self._cursor_shape != shape:
            self._cursor_shape = shape
            self.viewport().setCursor(shape)

    def _update_cursor(self, view_pos: Optional[QPointF] = None) -> None:
        pos = self._last_view_pos if view_pos is None else view_pos
        self._cursor_action_icon = None
        self._set_cursor_shape(self._context_cursor_shape(pos))

    def zoom_1to1(self) -> None:
        center = self._scene_view_center()
        self.resetTransform()
        self.centerOn(center)

    def wheelEvent(self, event) -> None:
        delta = event.angleDelta().y()
        if delta == 0:
            delta = event.pixelDelta().y()
        if delta == 0 or self._img_w <= 0 or self._drag is not None or self._panning:
            event.accept()
            return
        pos = QPointF(event.position())
        self._last_view_pos = pos
        old_scale = self.transform().m11()
        if old_scale <= 0.0:
            event.accept()
            return
        factor = 1.18 if delta > 0 else 1.0 / 1.18
        new_scale = min(_MAX_ZOOM, max(_MIN_ZOOM, old_scale * factor))
        if abs(new_scale - old_scale) <= 1e-12:
            event.accept()
            return
        # Capture the scene point under the cursor, then scale about it explicitly:
        # the anchor stays fixed even on axes where the image fits the viewport.
        anchor_scene = self._scene_pos(pos)
        rect = self._padded_scene_rect()
        if self.sceneRect() != rect:
            self.setSceneRect(rect)
        eff = new_scale / old_scale
        self.scale(eff, eff)
        center = self._viewport_center()
        target_center = QPointF(
            anchor_scene.x() - (pos.x() - center.x()) / new_scale,
            anchor_scene.y() - (pos.y() - center.y()) / new_scale,
        )
        self.centerOn(target_center)
        if self._draft_points:
            self._update_draft_preview(pos)
        self._update_nucleus(pos)
        self._update_cursor(pos)
        event.accept()

    def contextMenuEvent(self, event) -> None:
        event.accept()

    def mousePressEvent(self, event) -> None:
        pos = QPointF(event.position())
        self._last_view_pos = pos
        btn = event.button()
        shift = self._shift_held(event.modifiers())

        if self._v_hold_active:
            # The lens hold owns the pointer for its whole duration.
            event.accept()
            return

        if self._grow is not None:
            # The pointer belongs to the nucleus being sized.
            if btn == Qt.RightButton:
                self.cancel_gesture()
            event.accept()
            return

        if self._lasso_points is not None:
            if btn == Qt.RightButton:
                self._cancel_lasso_gesture()
            event.accept()
            return

        if self._radial is not None:
            if btn == Qt.RightButton:
                # Right-click retargets an open radial (second click at the same
                # point toggles it closed) without mutating anything.
                if self._radial_group:
                    click = self._radial_click_pos
                    if (
                        click is not None
                        and math.hypot(pos.x() - click.x(), pos.y() - click.y()) <= 2.0
                    ):
                        self._on_radial_dismiss()
                    else:
                        self._open_group_radial(pos)
                    self._start_radial_mark(pos)
                else:
                    self._retarget_radial(pos, nucleus_only=shift)
                    self._start_radial_mark(pos)
            else:
                # Click outside the radial on the canvas dismisses without mutation.
                was_group = self._radial_group
                self._on_radial_dismiss()
                if was_group:
                    self._clear_lasso_group()
            event.accept()
            return

        if btn == Qt.MiddleButton or (btn == Qt.LeftButton and self._space_down):
            if self._drag is not None:
                self._drag = None
                self._clear_preview()
                self._render_overlay()
            self._panning = True
            self._pan_button = btn
            self._pan_start = pos
            self._update_cursor(pos)
            event.accept()
            return

        if btn == Qt.RightButton:
            if self._panning:
                self._cancel_pan()
                event.accept()
                return
            if self._drag is not None:
                self._cancel_drag_on_right()
                event.accept()
                return
            if self._draft_points or self._draft_tool is not None:
                self._backstep_draft()
                self._update_cursor(pos)
                if not self._draft_points and self._draft_tool is None:
                    self.gesture_finished.emit()
                event.accept()
                return
            if event.buttons() & (Qt.LeftButton | Qt.MiddleButton):
                event.accept()
                return
            if not self._show_overlays or self._overlays_hidden or self._v_hold_active:
                event.accept()
                return
            if self._lasso_selection or self._lasso_polygon:
                # Right-click anywhere while a completed group exists opens the
                # group actions instead of targeting whatever lies under it.
                self._open_group_radial(pos)
                self._start_radial_mark(pos)
                event.accept()
                return
            targets = self._targets_at(pos, nucleus_only=shift)
            kinds = {t[0] for t in targets}
            if "nucleus" in kinds and "parasite" in kinds:
                # Ambiguous mixed overlap: ask for an explicit class before any
                # selection or destructive action.
                self._open_mixed_chooser(pos, targets, for_actions=True)
                self._radial_click_pos = QPointF(pos)
                self._start_radial_mark(pos)
                event.accept()
                return
            if targets:
                target = self._precise_hit(pos, nucleus_only=shift) or targets[0]
            else:
                target = None
            self._open_radial(pos, target, targets)
            self._radial_click_pos = QPointF(pos)
            self._start_radial_mark(pos)
            event.accept()
            return

        if btn == Qt.LeftButton:
            if self._panning:
                event.accept()
                return
            if self._lasso_host_targets:
                self._handle_lasso_host_click(pos)
                event.accept()
                return
            if self._should_start_lasso(shift):
                self._begin_lasso(pos)
                event.accept()
                return
            self._handle_left_press(pos, nucleus_only=shift)
            event.accept()
            return

        event.accept()

    def _cancel_pan(self) -> None:
        if not self._panning:
            return
        self._panning = False
        self._pan_button = None
        self._update_cursor()
        if not self._draft_points and self._radial is None:
            self.gesture_finished.emit()

    def _should_start_lasso(self, shift: bool) -> bool:
        return bool(
            shift
            and not self._shift_right_only()
            and self._show_overlays
            and not self._overlays_hidden
            and not self._v_hold_active
            and not self._draft_points
            and self._draft_tool is None
            and self._drag is None
            and not self._panning
            and self._radial is None
        )

    def _handle_left_press(self, pos: QPointF, nucleus_only: bool = False) -> None:
        self._clear_lasso_group()
        if not self._show_overlays or self._overlays_hidden or self._v_hold_active:
            return
        if self._draft_points or self._draft_tool is not None:
            # An active draft owns every click, regardless of what lies under it.
            if self._draft_near_first(pos):
                self._finalize_draft()
            else:
                self._add_draft_vertex(pos)
            self._update_cursor(pos)
            return
        if self._armed_command is not None:
            # A radial review action stays armed until another mode, Escape or
            # the same action is chosen again.  Each left click applies it to
            # the object under the pointer without dropping the mode.
            target = self._precise_hit(pos, nucleus_only=nucleus_only)
            if self._armed_target_applicable(self._armed_command, target):
                self._set_selection(target)
                self.command_requested.emit(self._armed_command, None)
            self._update_cursor(pos)
            return
        tool = self._tool
        if tool == "draw_territory":
            if not self._scope_allows("nucleus"):
                return
            owner = (
                self._selection[1]
                if self._selection is not None and self._selection[0] == "nucleus"
                else None
            )
            if owner is None or owner not in self._contours:
                hit_nid = self._nucleus_at(pos, skip_discarded=True)
                if hit_nid is not None:
                    self._set_selection(("nucleus", int(hit_nid)))
                self._update_cursor(pos)
                return
            if owner in self._territories:
                # Existing territory: share the vertex/edge editing machinery
                # and never start a replacement draft over it.
                if self._editing_target() is not None and self._handle_edit_press(pos):
                    return
                hit_nid = self._nucleus_at(pos, skip_discarded=True)
                if hit_nid is not None and int(hit_nid) != int(owner):
                    self._set_selection(("nucleus", int(hit_nid)))
                self._update_cursor(pos)
                return
            self._add_draft_vertex(pos)
            self._update_cursor(pos)
            return
        if tool in self._add_tools:
            if not self._scope_allows("parasite"):
                return
            pid = self._parasite_at(pos)
            if pid is not None:
                # Add tools double as sticky reclassify cursors: hovering another
                # parasite promises a swap; clicking an existing same-kind mark
                # is a no-op rather than stacking a duplicate on top of it.
                parasite = self._parasite_by_id.get(pid)
                current_kind = self._target_control_key(parasite) if parasite is not None else None
                wanted_kind = self._add_tool_kind[tool]
                if current_kind != wanted_kind:
                    self._set_selection(("parasite", pid))
                    self.command_requested.emit(f"reclassify_{wanted_kind}", None)
                self._update_cursor(pos)
                return
            scene_pt = self._scene_pos(pos)
            if not self._scene_in_image(scene_pt):
                self._update_cursor(pos)
                return
            self.command_requested.emit(tool, (float(scene_pt.x()), float(scene_pt.y())))
            self._update_cursor(pos)
            return
        if tool == "move_parasite":
            if not self._scope_allows("parasite"):
                return
            if (
                self._selection is None
                or self._selection[0] != "parasite"
                or self._selection[1] not in self._parasite_by_id
            ):
                pid = self._parasite_at(pos)
                if pid is not None:
                    self._set_selection(("parasite", pid))
                self._update_cursor(pos)
                return
            scene_pt = self._scene_pos(pos)
            x, y = self._clamp_to_image(scene_pt.x(), scene_pt.y())
            self.command_requested.emit("move_parasite", (float(x), float(y)))
            self._update_cursor(pos)
            return
        if tool == "assign":
            if not scope_is_combined(self._scope, self._ui_metadata):
                return
            if self._assign_parasite_id is None or self._assign_parasite_id not in self._parasite_by_id:
                pid = self._parasite_at(pos)
                if pid is not None:
                    self._assign_parasite_id = pid
                    self._set_selection(("parasite", pid))
                self._update_cursor(pos)
                return
            # Deliberate nucleus targeting: assign ignores parasites on top.
            nid = self._nucleus_at(pos)
            if nid is not None:
                source = ("parasite", int(self._assign_parasite_id))
                if self._selection != source:
                    self._set_selection(source)
                self.command_requested.emit("assign", int(nid))
                self._update_cursor(pos)
                return
            pid = self._parasite_at(pos)
            if pid is not None:
                self._assign_parasite_id = pid
                self._set_selection(("parasite", pid))
            self._update_cursor(pos)
            return

        if tool == "edit":
            if not self._scope_allows("nucleus"):
                # Target-only scope: nucleus edits are unavailable; plain selection only.
                target = self._precise_hit(
                    pos, nucleus_only=nucleus_only, skip_discarded=True
                )
                self._set_selection(target)
                self._update_cursor(pos)
                return
            # Unified nucleus gesture: existing nucleus -> edit/select, free image
            # -> size a new one. Existing regions always win over parasites and
            # never fall through to a new nucleus (even locked/discarded ones).
            if (
                self._selected_editable_nucleus() is not None
                and self._handle_edit_press(pos)
            ):
                return
            targets = self._targets_at(
                pos, nucleus_only=nucleus_only, skip_discarded=True
            )
            kinds = {t[0] for t in targets}
            if "nucleus" in kinds and "parasite" in kinds:
                # Mixed generic selection: explicit chooser before selecting or
                # dragging anything; confirmed nucleus becomes editable.
                self._open_mixed_chooser(pos, targets, for_actions=False)
                self._update_cursor(pos)
                return
            hit_nid = self._nucleus_at(pos, skip_discarded=True)
            if hit_nid is not None:
                self._set_selection(("nucleus", int(hit_nid)))
                self._update_cursor(pos)
                return
            scene_pt = self._scene_pos(pos)
            if self._scene_in_image(scene_pt):
                self._set_selection(None)
                self._begin_nucleus(pos)
                self._update_cursor(pos)
                return
            self._set_selection(None)
            self._update_cursor(pos)
            return

        # Ordinary selection uses the closest mark hit. Shift skips
        # parasites to deliberately reach a nucleus under dense overlays. Mixed
        # overlaps always ask explicitly before selecting.
        targets = self._targets_at(pos, nucleus_only=nucleus_only)
        kinds = {t[0] for t in targets}
        if "nucleus" in kinds and "parasite" in kinds:
            self._open_mixed_chooser(pos, targets, for_actions=False)
            return
        target = self._precise_hit(pos, nucleus_only=nucleus_only)
        self._set_selection(target)

    def mouseMoveEvent(self, event) -> None:
        pos = QPointF(event.position())
        self._last_view_pos = pos
        if self._v_down:
            self._update_v_pointer(pos)
        if self._v_hold_active:
            event.accept()
            return
        if self._grow is not None:
            self._set_hover_tooltip("")
            self._update_nucleus(pos)
            event.accept()
            return
        if self._panning:
            self._set_hover_tooltip("")
            delta = pos - self._pan_start
            self._pan_start = pos
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - int(delta.x())
            )
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - int(delta.y())
            )
            event.accept()
            return
        if self._drag is not None:
            self._set_hover_tooltip("")
            self._update_drag(pos)
            event.accept()
            return
        if self._lasso_points is not None:
            self._set_hover_tooltip("")
            self._update_lasso(pos)
            event.accept()
            return
        if self._radial is not None:
            self._radial_mark_move(pos)
            self._set_hover_tooltip("")
            event.accept()
            return
        if self._draft_points:
            self._update_draft_preview(pos)
        self._update_hover_tooltip(pos)
        self._update_cursor(pos)
        event.accept()

    def _set_hover_tooltip(self, text: str) -> None:
        if self.toolTip() != text:
            self.setToolTip(text)
        viewport = self.viewport()
        if viewport.toolTip() != text:
            viewport.setToolTip(text)

    def _update_hover_tooltip(self, view_pos: QPointF) -> None:
        if (
            not self._show_overlays
            or self._overlays_hidden
            or self._v_hold_active
            or self._result is None
        ):
            self._set_hover_tooltip("")
            return
        text = ""
        for nid in self._nucleus_hits_at(view_pos):
            if nid in self._nucleus_review:
                reason = self._nucleus_review.get(nid, "")
                text = (
                    f"Review nucleus #{nid}: {reason}"
                    if reason
                    else f"Review nucleus #{nid}"
                )
                break
        self._set_hover_tooltip(text)

    def mouseReleaseEvent(self, event) -> None:
        pos = QPointF(event.position())
        self._last_view_pos = pos
        btn = event.button()
        if self._grow is not None and btn == Qt.LeftButton:
            self._finish_nucleus(pos)
            event.accept()
            return
        if btn == Qt.RightButton and self._radial_mark_start is not None:
            self._finish_radial_mark(pos)
            event.accept()
            return
        if self._lasso_points is not None and btn == Qt.LeftButton:
            self._finish_lasso(pos)
            event.accept()
            return
        if self._panning:
            if btn == self._pan_button:
                self._panning = False
                self._pan_button = None
                self._update_cursor()
                if not self._draft_points:
                    self.gesture_finished.emit()
            event.accept()
            return
        if self._drag is not None:
            if btn == Qt.LeftButton:
                self._finish_drag(pos)
            event.accept()
            return
        event.accept()

    def keyPressEvent(self, event) -> None:
        key = event.key()
        mods = event.modifiers()
        if key == Qt.Key_Shift and not event.isAutoRepeat():
            scan = int(getattr(event, "nativeScanCode", lambda: 0)())
            if scan == _RIGHT_SHIFT_SCAN:
                self._shift_right_down = True
            elif scan == _LEFT_SHIFT_SCAN:
                self._shift_left_down = True
            else:
                self._shift_unknown_down = True
            self._update_cursor(self._last_view_pos)
            event.accept()
            return
        command = action_for(
            event,
            ("cancel", "close_contour", "pan", "marks", "insert_vertex", "remove_vertex"),
        )
        if command == "cancel":
            if self._lasso_points is not None:
                self._cancel_lasso_gesture()
                event.accept()
                return
            if self._radial_group:
                self._on_radial_dismiss()
                self._clear_lasso_group()
                event.accept()
                return
            if self._lasso_host_targets:
                self._clear_lasso_group()
                event.accept()
                return
            if self.has_gesture:
                self.cancel_gesture()
                event.accept()
                return
            if self._lasso_selection or self._lasso_polygon:
                self._clear_lasso_group()
                event.accept()
                return
            if self._armed_command is not None:
                self._clear_armed_command()
                self._update_cursor()
                event.accept()
                return
            if self._tool != "review":
                # Idle Escape in an armed tool returns to Review.
                self.command_requested.emit("tool:review", None)
                self._update_cursor()
                event.accept()
                return
            super().keyPressEvent(event)
            return
        cycle = action_for(event, ("radial_previous", "radial_next"))
        if cycle and self._radial is not None and len(self._radial_targets) > 1:
            self._cycle_radial_target(-1 if cycle == "radial_previous" else 1)
            event.accept()
            return
        if command == "close_contour":
            if self._draft_points:
                self._finalize_draft()
                self._update_cursor()
                event.accept()
                return
        if command == "pan" and not event.isAutoRepeat():
            self._space_down = True
            if not self._panning and self._drag is None:
                self._update_cursor()
            event.accept()
            return
        if command == "marks" and not event.isAutoRepeat():
            if (
                not self._v_down
                and not self._v_hold_active
                and self._radial is None
                and self._drag is None
                and self._grow is None
                and not self._panning
                and self._lasso_points is None
                and not self._lasso_host_targets
            ):
                self._v_down = True
                self._v_pointer_view = self._pointer_view_pos()
                self._v_timer.start()
            event.accept()
            return
        if command == "insert_vertex" and not event.isAutoRepeat():
            self._add_vertex_on_edge()
            event.accept()
            return
        if command == "remove_vertex" and not event.isAutoRepeat():
            self._remove_selected_vertex()
            event.accept()
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event) -> None:
        key = event.key()
        if key == Qt.Key_Shift and not event.isAutoRepeat():
            scan = int(getattr(event, "nativeScanCode", lambda: 0)())
            if scan == _RIGHT_SHIFT_SCAN:
                self._shift_right_down = False
            elif scan == _LEFT_SHIFT_SCAN:
                self._shift_left_down = False
            else:
                self._shift_left_down = False
                self._shift_right_down = False
                self._shift_unknown_down = False
            self._update_cursor(self._last_view_pos)
            event.accept()
            return
        if is_key("pan", key) and not event.isAutoRepeat():
            self._space_down = False
            if not self._panning:
                self._update_cursor()
            event.accept()
            return
        if is_key("marks", key) and not event.isAutoRepeat():
            if self._v_down or self._v_hold_active:
                self._v_down = False
                if self._v_timer.isActive():
                    # Released before the hold threshold: a tap toggles markup.
                    self._v_timer.stop()
                    if not self._v_hold_active:
                        self._overlays_hidden = not self._overlays_hidden
                        self._apply_hidden_state()
                        self._update_cursor()
                elif self._v_hold_active:
                    # Hold ended: restore prior visibility state (tap toggle if any).
                    self._end_v_hold(restore=True)
                else:
                    self._v_timer.stop()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def focusOutEvent(self, event) -> None:
        if self._radial is not None and self._radial_owns_focus():
            # Focus moved within our own radial controls: never close the popover.
            self._reset_held_keys()
            super().focusOutEvent(event)
            return
        self.cancel_gesture()
        self._reset_held_keys()
        super().focusOutEvent(event)

    def _reset_held_keys(self) -> None:
        self._space_down = False
        self._shift_left_down = False
        self._shift_right_down = False
        self._shift_unknown_down = False
        self._cancel_v_gesture()
        if not self._panning:
            self._update_cursor()

    def showEvent(self, event) -> None:
        super().showEvent(event)
        win = self.window()
        if self._watched_window is None and self._img_w > 0:
            # The first field loads before Qt gives the viewport its final size.
            QTimer.singleShot(0, self, self.fit_to_window)
        if win is not self._watched_window:
            if self._watched_window is not None:
                self._watched_window.removeEventFilter(self)
            self._watched_window = win
            win.installEventFilter(self)
        self.viewport().installEventFilter(self)

    def eventFilter(self, watched, event) -> bool:
        etype = event.type()
        if (
            watched is self._radial
            and etype == QEvent.Type.KeyPress
            and event.key() == qt_key("cancel")
            and self._radial_group
        ):
            self._on_radial_dismiss()
            self._clear_lasso_group()
            return True
        own_radial = self._radial is not None and self._radial_owns_focus()
        if watched is self.viewport() and etype in (
            QEvent.Type.FocusOut,
            QEvent.Type.UngrabMouse,
            QEvent.Type.WindowDeactivate,
        ):
            if not own_radial:
                self.cancel_gesture()
                self._reset_held_keys()
        elif watched is self._watched_window and etype in (
            QEvent.Type.WindowDeactivate,
            QEvent.Type.Close,
        ):
            if etype == QEvent.Type.Close or not own_radial:
                self.cancel_gesture()
                self._reset_held_keys()
        return super().eventFilter(watched, event)

    def event(self, event) -> bool:
        if (
            event.type() == QEvent.Type.ShortcutOverride
            and self._radial is not None
            and len(self._radial_targets) > 1
            and action_for(event, ("radial_previous", "radial_next"))
        ):
            # Keep the arrows for the radial instead of the photo shortcuts.
            event.accept()
            return True
        if event.type() in (QEvent.Type.UngrabMouse, QEvent.Type.WindowDeactivate):
            if not (self._radial is not None and self._radial_owns_focus()):
                self.cancel_gesture()
                self._reset_held_keys()
        return super().event(event)

    def hideEvent(self, event) -> None:
        self.cancel_gesture()
        self._reset_held_keys()
        super().hideEvent(event)

    def stop(self) -> None:
        """Cancel active gestures/timers and detach filters for accepted close."""
        self.cancel_gesture()
        self._clear_lasso_group(emit=False)
        self._reset_held_keys()
        self._v_timer.stop()
        if self._watched_window is not None:
            self._watched_window.removeEventFilter(self)
            self._watched_window = None
        self.viewport().removeEventFilter(self)
