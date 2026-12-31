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
    cluster_contour_color: RGB = (27, 94, 32)
    cluster_contour_width: float = 2.0
    cluster_contour_dash_px: float = 7.0
    cluster_contour_gap_px: float = 5.0
    cluster_contour_padding_px: float = 6.0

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
    padding_px: float = 6.0,
) -> Optional[np.ndarray]:
    """Build a deterministic smooth closed contour enveloping a cluster (>=2).

    Uses each member's ``contour_xy`` if available, otherwise a circle of
    ``equiv_radius`` (fallback 5.0 px).  The union mask is dilated by
    ``padding_px`` and gently smoothed into a closed ``(N, 2)`` float32 polygon.
    """
    if len(targets) < 2:
        return None
    pad = max(1, int(round(padding_px)))
    margin = pad + 4
    min_x = float("inf")
    min_y = float("inf")
    max_x = float("-inf")
    max_y = float("-inf")
    for t in targets:
        if t.contour_xy is not None and len(t.contour_xy) >= 3:
            pts = np.asarray(t.contour_xy, dtype=np.float64)
            min_x = min(min_x, float(pts[:, 0].min()))
            min_y = min(min_y, float(pts[:, 1].min()))
            max_x = max(max_x, float(pts[:, 0].max()))
            max_y = max(max_y, float(pts[:, 1].max()))
        else:
            r = max(1.0, float(t.equiv_radius or 5.0))
            min_x = min(min_x, float(t.x) - r)
            min_y = min(min_y, float(t.y) - r)
            max_x = max(max_x, float(t.x) + r)
            max_y = max(max_y, float(t.y) + r)
    x0 = int(np.floor(min_x)) - margin
    y0 = int(np.floor(min_y)) - margin
    w = int(np.ceil(max_x)) + margin - x0 + 1
    h = int(np.ceil(max_y)) + margin - y0 + 1
    if w <= 0 or h <= 0:
        return None
    mask = np.zeros((h, w), dtype=np.uint8)
    for t in targets:
        if t.contour_xy is not None and len(t.contour_xy) >= 3:
            pts = np.asarray(t.contour_xy, dtype=np.float64)
            shifted = np.round(pts - np.array([x0, y0])).astype(np.int32)
            cv2.fillPoly(mask, [shifted], 255)
        else:
            r = max(1, int(round(float(t.equiv_radius or 5.0))))
            cx = int(round(float(t.x) - x0))
            cy = int(round(float(t.y) - y0))
            cv2.circle(mask, (cx, cy), r, 255, -1)
    ksize = 2 * pad + 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ksize, ksize))
    dilated = cv2.dilate(mask, kernel)
    contours, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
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


def _draw_dashed_polygon(
    canvas: np.ndarray,
    pts: np.ndarray,
    color: RGB,
    thickness: int,
    dash_px: float,
    gap_px: float,
) -> None:
    """Draw a closed polygon outline with alternating dash and gap segments."""
    n = len(pts)
    if n < 2:
        return
    dash = max(1.0, float(dash_px))
    gap = max(1.0, float(gap_px))
    drawing = True
    remaining = dash
    for i in range(n):
        p0 = pts[i]
        p1 = pts[(i + 1) % n]
        dx = float(p1[0] - p0[0])
        dy = float(p1[1] - p0[1])
        seg_len = float(np.hypot(dx, dy))
        if seg_len <= 1e-6:
            continue
        pos = 0.0
        while pos < seg_len:
            step = min(remaining, seg_len - pos)
            if drawing:
                t0 = pos / seg_len
                t1 = (pos + step) / seg_len
                a = (int(round(p0[0] + dx * t0)), int(round(p0[1] + dy * t0)))
                b = (int(round(p0[0] + dx * t1)), int(round(p0[1] + dy * t1)))
                cv2.line(canvas, a, b, color, thickness, cv2.LINE_AA)
            pos += step
            remaining -= step
            if remaining <= 1e-6:
                drawing = not drawing
                remaining = dash if drawing else gap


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
                group, padding_px=style.cluster_contour_padding_px
            )
            if poly is not None:
                _draw_dashed_polygon(
                    canvas,
                    poly,
                    style.cluster_contour_color,
                    _px(style.cluster_contour_width),
                    style.cluster_contour_dash_px,
                    style.cluster_contour_gap_px,
                )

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
