"""Profile-agnostic annotated overlay renderer.

Colors, labels and shapes are injected by the active profile so this module
never depends on a concrete assay vocabulary.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping, Optional

import cv2
import numpy as np

from .models import FieldStats, HostObject, TargetObject

RGB = tuple[int, int, int]


@dataclass(frozen=True)
class OverlayClassVisual:
    """How one target class is drawn in the quality-control overlay."""

    shape: str
    color: RGB
    width: float
    radius: float = 0.0
    center_color: Optional[RGB] = None
    center_radius: float = 0.0
    arm: float = 0.0
    label_offset: tuple[int, int] = (0, 0)
    label_font_scale: float = 0.0
    label_template: Optional[str] = None
    draw_link: bool = False


@dataclass(frozen=True)
class OverlayStyle:
    """Complete visual style for a field overlay."""

    link_color: RGB
    link_width: float
    nucleus_uninfected_color: RGB
    nucleus_uninfected_width: float
    nucleus_infected_color: RGB
    nucleus_infected_width: float
    nucleus_ring_gap: float
    nucleus_min_radius: float
    nucleus_label_offset: tuple[int, int]
    nucleus_label_font_scale: float
    label_uninfected_color: RGB
    label_infected_color: RGB
    class_visuals: Mapping[str, OverlayClassVisual]
    uncertain_ring_color: RGB
    uncertain_ring_width: float
    uncertain_ring_radius: float
    uncertain_ring_segments: int
    uncertain_ring_gap_fraction: float
    target_visual_key: Optional[Callable[[TargetObject], str]] = None
    cluster_contour_color: RGB = (0, 230, 120)
    cluster_contour_width: float = 1.2
    cluster_contour_alpha: int = 200
    cluster_fill_alpha: int = 40
    cluster_contour_radius_px: float = 11.0

    def visual_key_for(self, target: TargetObject) -> str:
        """Resolve the class visual key for a target (profile-owned)."""
        if self.target_visual_key is not None:
            return self.target_visual_key(target)
        return target.class_id or ""


@dataclass(frozen=True)
class OverlayLabels:
    """Profile-provided text and visibility decisions for an overlay."""

    format_nucleus_label: Callable[[int, int], str]
    should_show_uncertain_ring: Callable[[TargetObject], bool]
    format_hud: Callable[[FieldStats], str]

@dataclass(frozen=True)
class LinkAnchor:
    """Resolved geometric link from an assignment unit centroid to its host center."""

    start_x: float
    start_y: float
    end_x: float
    end_y: float
    host_id: int
    member_ids: tuple[int, ...]


def _px(value: float) -> int:
    """Round a style dimension to an OpenCV integer pixel value."""
    return max(1, int(round(value)))


def _draw_dashed_circle(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: RGB,
    thickness: int,
    segments: int,
    gap_fraction: float,
) -> None:
    """Draw a dashed circle as short arcs separated by gaps."""
    step = 360.0 / segments
    gap = step * gap_fraction
    for idx in range(segments):
        start = idx * step
        end = start + step - gap
        cv2.ellipse(
            canvas,
            (cx, cy),
            (radius, radius),
            0.0,
            start,
            end,
            color,
            thickness,
            cv2.LINE_AA,
        )

def build_cluster_contour_polygon(
    targets: list[TargetObject],
    radius_px: float = 11.0,
) -> Optional[np.ndarray]:
    """Build a deterministic smooth closed contour enveloping a cluster (>=2).

    Every member counts as the same disc of ``radius_px`` around its center,
    however it was detected or placed.  Centers are also chained along their
    minimum spanning tree so the outline stays in one piece.  Returns a closed
    ``(N, 2)`` float32 polygon.
    """
    if len(targets) < 2:
        return None
    radius = max(1, int(round(radius_px)))
    margin = radius + 4
    xy = np.array([(t.x, t.y) for t in targets], dtype=np.float64)
    x0, y0 = (int(v) - margin for v in np.floor(xy.min(axis=0)))
    x1, y1 = (int(v) + margin for v in np.ceil(xy.max(axis=0)))
    centers = [(int(x), int(y)) for x, y in np.round(xy - (x0, y0))]
    mask = np.zeros((y1 - y0 + 1, x1 - x0 + 1), dtype=np.uint8)
    for center in centers:
        cv2.circle(mask, center, radius, 255, -1)
    # Prim: join each member to its nearest already joined one.
    joined = np.zeros(len(xy), dtype=bool)
    joined[0] = True
    nearest = np.hypot(*(xy - xy[0]).T)
    parent = np.zeros(len(xy), dtype=int)
    for _ in range(len(xy) - 1):
        j = int(np.argmin(np.where(joined, np.inf, nearest)))
        cv2.line(mask, centers[parent[j]], centers[j], 255, 2 * radius)
        joined[j] = True
        dist = np.hypot(*(xy - xy[j]).T)
        closer = dist < nearest
        nearest[closer] = dist[closer]
        parent[closer] = j
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None
    largest = max(contours, key=cv2.contourArea)
    pts = largest.reshape(-1, 2).astype(np.float64)
    if len(pts) < 3:
        return None
    # Light periodic moving-average smoothing to avoid stair-stepping.
    if len(pts) >= 7:
        smoothed = pts.copy()
        for _ in range(2):
            smoothed = (
                np.roll(smoothed, -1, axis=0)
                + 2.0 * smoothed
                + np.roll(smoothed, 1, axis=0)
            ) * 0.25
        pts = smoothed
    pts[:, 0] += float(x0)
    pts[:, 1] += float(y0)
    return pts.astype(np.float32)


def _draw_cluster_hull(canvas: np.ndarray, poly: np.ndarray, style: OverlayStyle) -> None:
    """Blend a faint fill and its thin outline over ``canvas``."""
    pts = np.round(poly).astype(np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    x0, y0 = max(0, x - 2), max(0, y - 2)
    roi = canvas[y0 : y + h + 2, x0 : x + w + 2]
    if roi.size == 0:
        return
    local = pts - (x0, y0)
    for alpha, fill in ((style.cluster_fill_alpha, True), (style.cluster_contour_alpha, False)):
        layer = roi.copy()
        if fill:
            cv2.fillPoly(layer, [local], style.cluster_contour_color, cv2.LINE_AA)
        else:
            cv2.polylines(
                layer,
                [local],
                True,
                style.cluster_contour_color,
                _px(style.cluster_contour_width),
                cv2.LINE_AA,
            )
        weight = alpha / 255.0
        cv2.addWeighted(layer, weight, roi, 1.0 - weight, 0.0, dst=roi)


def render_overlay(
    base_rgb: np.ndarray,
    nuclei: list[HostObject],
    parasites: list[TargetObject],
    stats: FieldStats,
    *,
    style: OverlayStyle,
    labels: OverlayLabels,
    show_links: bool = True,
    show_numbers: bool = True,
    show_hud: bool = True,
    cluster_groups: Optional[list[list[TargetObject]]] = None,
    link_anchors: Optional[list[LinkAnchor]] = None,
) -> np.ndarray:
    """Draw numbered hosts, class-specific targets, links and the HUD banner."""
    canvas = base_rgb.copy()
    host_map = {n.id: n for n in nuclei}

    # 0. Draw cluster contours underneath links and nuclei.
    if cluster_groups:
        for group in cluster_groups:
            if len(group) < 2:
                continue
            poly = build_cluster_contour_polygon(
                group, radius_px=style.cluster_contour_radius_px
            )
            if poly is not None:
                _draw_cluster_hull(canvas, poly, style)

    # 1. Draw connection lines from resolved unit centroids (or targets) to their host.
    if show_links:
        if link_anchors is not None:
            for anchor in link_anchors:
                cv2.line(
                    canvas,
                    (int(round(anchor.start_x)), int(round(anchor.start_y))),
                    (int(round(anchor.end_x)), int(round(anchor.end_y))),
                    color=style.link_color,
                    thickness=_px(style.link_width),
                    lineType=cv2.LINE_AA,
                )
        else:
            for target in parasites:
                visual = style.class_visuals.get(style.visual_key_for(target))
                if visual is None or not visual.draw_link:
                    continue
                host = host_map.get(target.host_id)
                if host is None:
                    continue
                cv2.line(
                    canvas,
                    (int(round(target.x)), int(round(target.y))),
                    (int(round(host.x)), int(round(host.y))),
                    color=style.link_color,
                    thickness=_px(style.link_width),
                    lineType=cv2.LINE_AA,
                )

    # 2. Draw host circles and labels.
    for host in nuclei:
        cx, cy = int(round(host.x)), int(round(host.y))
        radius = max(
            int(round(style.nucleus_min_radius)),
            int(round(host.equiv_radius)),
        )
        count = stats.per_host_counts.get(host.id, 0)

        if count > 0:
            cv2.circle(
                canvas,
                (cx, cy),
                radius + int(round(style.nucleus_ring_gap)),
                style.nucleus_infected_color,
                thickness=_px(style.nucleus_infected_width),
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.circle(
                canvas,
                (cx, cy),
                radius,
                style.nucleus_uninfected_color,
                thickness=_px(style.nucleus_uninfected_width),
                lineType=cv2.LINE_AA,
            )

        if show_numbers:
            label = labels.format_nucleus_label(host.id, count)
            text_color = (
                style.label_infected_color
                if count > 0
                else style.label_uninfected_color
            )
            tx = cx + style.nucleus_label_offset[0]
            ty = cy + style.nucleus_label_offset[1]
            cv2.putText(
                canvas,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                style.nucleus_label_font_scale,
                (0, 0, 0),
                thickness=3,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                style.nucleus_label_font_scale,
                text_color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    # 3. Draw targets according to their class visuals.
    class_counts: dict[str, int] = {}
    for target in parasites:
        class_id = style.visual_key_for(target)
        visual = style.class_visuals.get(class_id)
        if visual is None:
            continue
        px, py = int(round(target.x)), int(round(target.y))
        label_text: Optional[str] = None
        if visual.label_template is not None:
            count = class_counts.get(class_id, 0) + 1
            class_counts[class_id] = count
            label_text = visual.label_template.format(index=count)

        if visual.shape == "ring_dot":
            cv2.circle(
                canvas,
                (px, py),
                _px(visual.radius),
                visual.color,
                thickness=_px(visual.width),
                lineType=cv2.LINE_AA,
            )
            if visual.center_color is not None:
                cv2.circle(
                    canvas,
                    (px, py),
                    _px(visual.center_radius),
                    visual.center_color,
                    thickness=-1,
                    lineType=cv2.LINE_AA,
                )
        elif visual.shape == "cross":
            cv2.drawMarker(
                canvas,
                (px, py),
                color=visual.color,
                markerType=cv2.MARKER_TILTED_CROSS,
                markerSize=_px(visual.arm * 2.0),
                thickness=_px(visual.width),
                line_type=cv2.LINE_AA,
            )
        elif visual.shape == "ring":
            cv2.circle(
                canvas,
                (px, py),
                _px(visual.radius),
                visual.color,
                thickness=_px(visual.width),
                lineType=cv2.LINE_AA,
            )

        if show_numbers and label_text is not None:
            dx, dy = visual.label_offset
            cv2.putText(
                canvas,
                label_text,
                (px + dx, py + dy),
                cv2.FONT_HERSHEY_SIMPLEX,
                visual.label_font_scale,
                visual.color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

        if labels.should_show_uncertain_ring(target):
            _draw_dashed_circle(
                canvas,
                px,
                py,
                _px(style.uncertain_ring_radius),
                style.uncertain_ring_color,
                _px(style.uncertain_ring_width),
                style.uncertain_ring_segments,
                style.uncertain_ring_gap_fraction,
            )

    # 4. Compact HUD banner at top-left.
    if show_hud:
        hud = labels.format_hud(stats)
        (tw, th), _ = cv2.getTextSize(hud, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(canvas, (8, 8), (20 + tw, 18 + th + 6), (0, 0, 0), thickness=-1)
        cv2.putText(
            canvas,
            hud,
            (14, 14 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (240, 240, 240),
            thickness=1,
            lineType=cv2.LINE_AA,
        )

    return canvas
