"""Annotated quality-control overlay renderer."""

from __future__ import annotations

import cv2
import numpy as np

from . import palette
from .associate import ImageStats
from .nuclei import NucleusDetection
from .parasites import ParasiteDetection


def _px(value: float) -> int:
    """Round a shared float style dimension to an OpenCV integer pixel value."""
    return max(1, int(round(value)))


def _draw_dashed_circle(
    canvas: np.ndarray,
    cx: int,
    cy: int,
    radius: int,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    """Draw a genuinely dashed circle as short arcs separated by gaps."""
    step = 360.0 / palette.UNCERTAIN_RING_SEGMENTS
    gap = step * palette.UNCERTAIN_RING_GAP_FRACTION
    for idx in range(palette.UNCERTAIN_RING_SEGMENTS):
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


def render_overlay(
    base_rgb: np.ndarray,
    nuclei: list[NucleusDetection],
    parasites: list[ParasiteDetection],
    stats: ImageStats,
    show_links: bool = True,
    show_numbers: bool = True,
    show_hud: bool = True,
) -> np.ndarray:
    """Draw numbered nuclei, infected cell rings, amastigotes, trypomastigotes, and links.

    All colors, radii, and label formatting come from `palette` so the GUI canvas and
    exported overlays share a single visual contract.
    """
    canvas = base_rgb.copy()
    nuc_map = {n.id: n for n in nuclei}

    # 1. Draw subtle connection lines from each assigned amastigote to its host nucleus
    if show_links:
        for p in parasites:
            if p.kind == "amastigote" and p.assigned_cell_id in nuc_map:
                n = nuc_map[p.assigned_cell_id]
                cv2.line(
                    canvas,
                    (int(round(p.x)), int(round(p.y))),
                    (int(round(n.x)), int(round(n.y))),
                    color=palette.LINK_COLOR,
                    thickness=_px(palette.LINK_WIDTH),
                    lineType=cv2.LINE_AA,
                )

    # 2. Draw nuclei circles & IDs
    for n in nuclei:
        cx, cy = int(round(n.x)), int(round(n.y))
        r = max(int(round(palette.NUCLEUS_MIN_RADIUS)), int(round(n.equiv_radius)))
        ama_count = stats.per_cell_ama_counts.get(n.id, 0)

        if ama_count > 0:
            if ama_count == 1:
                ring_color = palette.NUCLEUS_INFECTED_1_COLOR
                ring_width = palette.NUCLEUS_INFECTED_1_WIDTH
            else:
                ring_color = palette.NUCLEUS_INFECTED_2PLUS_COLOR
                ring_width = palette.NUCLEUS_INFECTED_2PLUS_WIDTH
            cv2.circle(
                canvas,
                (cx, cy),
                r + int(round(palette.NUCLEUS_RING_GAP)),
                ring_color,
                thickness=_px(ring_width),
                lineType=cv2.LINE_AA,
            )
        else:
            cv2.circle(
                canvas,
                (cx, cy),
                r,
                palette.NUCLEUS_UNINFECTED_COLOR,
                thickness=_px(palette.NUCLEUS_UNINFECTED_WIDTH),
                lineType=cv2.LINE_AA,
            )

        if show_numbers:
            label = palette.format_nucleus_label(n.id, ama_count)
            text_color = (
                palette.LABEL_INFECTED_COLOR if ama_count > 0 else palette.LABEL_UNINFECTED_COLOR
            )
            tx = cx + palette.NUCLEUS_LABEL_OFFSET[0]
            ty = cy + palette.NUCLEUS_LABEL_OFFSET[1]
            cv2.putText(
                canvas,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                palette.NUCLEUS_LABEL_FONT_SCALE,
                (0, 0, 0),
                thickness=3,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                label,
                (tx, ty),
                cv2.FONT_HERSHEY_SIMPLEX,
                palette.NUCLEUS_LABEL_FONT_SCALE,
                text_color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    # 3. Draw parasites
    tripo_idx = 0
    for p in parasites:
        px, py = int(round(p.x)), int(round(p.y))
        if p.kind == "amastigote":
            cv2.circle(
                canvas,
                (px, py),
                _px(palette.AMASTIGOTE_RADIUS),
                palette.AMASTIGOTE_COLOR,
                thickness=_px(palette.AMASTIGOTE_WIDTH),
                lineType=cv2.LINE_AA,
            )
            cv2.circle(
                canvas,
                (px, py),
                _px(palette.AMASTIGOTE_CENTER_RADIUS),
                palette.AMASTIGOTE_CENTER_COLOR,
                thickness=-1,
                lineType=cv2.LINE_AA,
            )
        elif p.kind == "trypomastigote":
            tripo_idx += 1
            cv2.drawMarker(
                canvas,
                (px, py),
                color=palette.TRYPOMASTIGOTE_COLOR,
                markerType=cv2.MARKER_TILTED_CROSS,
                markerSize=_px(palette.TRYPOMASTIGOTE_ARM * 2.0),
                thickness=_px(palette.TRYPOMASTIGOTE_WIDTH),
                line_type=cv2.LINE_AA,
            )
            if show_numbers:
                dx, dy = palette.TRYPOMASTIGOTE_LABEL_OFFSET
                cv2.putText(
                    canvas,
                    f"T{tripo_idx}",
                    (px + dx, py + dy),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    palette.TRYPOMASTIGOTE_LABEL_FONT_SCALE,
                    palette.TRYPOMASTIGOTE_COLOR,
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
        else:  # extracellular
            cv2.circle(
                canvas,
                (px, py),
                _px(palette.EXTRACELLULAR_RADIUS),
                palette.EXTRACELLULAR_COLOR,
                thickness=_px(palette.EXTRACELLULAR_WIDTH),
                lineType=cv2.LINE_AA,
            )

        if palette.should_show_uncertain_ring(p):
            _draw_dashed_circle(
                canvas,
                px,
                py,
                _px(palette.UNCERTAIN_RING_RADIUS),
                palette.UNCERTAIN_RING_COLOR,
                _px(palette.UNCERTAIN_RING_WIDTH),
            )

    # 4. Compact HUD banner at top-left
    if show_hud:
        hud = (
            f"Cells: {stats.n_cells_total} | Inf: {stats.n_cells_infected} ({stats.pct_infected:.1f}%) "
            f"[1ama:{stats.n_cells_1_ama}, 2+:{stats.n_cells_2plus_ama}] | "
            f"Amas: {stats.n_amas} | Tripos: {stats.n_tripos}"
        )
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
