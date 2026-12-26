"""Annotated quality-control overlay renderer."""

from __future__ import annotations

import cv2
import numpy as np

from .associate import ImageStats
from .nuclei import NucleusDetection
from .parasites import ParasiteDetection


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

    Color convention (RGB):
      - Uninfected nucleus number: light cyan / soft red
      - Infected cell ring & link: bright red (255, 65, 65) — matches `contar` convention!
      - Amastigote marker: bright red/magenta dot + circle
      - Trypomastigote (flagellated) marker: bright yellow (255, 230, 0) — matches `contar`!
      - Extracellular (no flagellum, far from cell): gray-orange (255, 165, 60)
      - Uncertain flag: dashed/outer white ring so human spots it instantly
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
                    color=(220, 60, 60),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )

    # 2. Draw nuclei circles & IDs
    for n in nuclei:
        cx, cy = int(round(n.x)), int(round(n.y))
        r = max(12, int(round(n.equiv_radius)))
        ama_count = stats.per_cell_ama_counts.get(n.id, 0)

        if ama_count > 0:
            # Red ring around infected nucleus (thicker if >= 2 amastigotes)
            ring_color = (255, 55, 55) if ama_count == 1 else (255, 30, 140)
            cv2.circle(canvas, (cx, cy), r + 4, ring_color, thickness=2, lineType=cv2.LINE_AA)
        else:
            cv2.circle(canvas, (cx, cy), r, (90, 170, 255), thickness=1, lineType=cv2.LINE_AA)

        if show_numbers:
            label = f"{n.id}" if ama_count == 0 else f"{n.id}({ama_count})"
            text_color = (255, 90, 90) if ama_count > 0 else (255, 130, 130)
            cv2.putText(
                canvas,
                label,
                (cx - 10, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 0, 0),
                thickness=3,
                lineType=cv2.LINE_AA,
            )
            cv2.putText(
                canvas,
                label,
                (cx - 10, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                text_color,
                thickness=1,
                lineType=cv2.LINE_AA,
            )

    # 3. Draw parasites
    tripo_idx = 0
    for p in parasites:
        px, py = int(round(p.x)), int(round(p.y))
        if p.kind == "amastigote":
            cv2.circle(canvas, (px, py), 6, (255, 50, 50), thickness=2, lineType=cv2.LINE_AA)
            cv2.circle(canvas, (px, py), 2, (255, 255, 255), thickness=-1, lineType=cv2.LINE_AA)
        elif p.kind == "trypomastigote":
            tripo_idx += 1
            cv2.drawMarker(
                canvas,
                (px, py),
                color=(255, 230, 0),
                markerType=cv2.MARKER_TILTED_CROSS,
                markerSize=12,
                thickness=2,
                line_type=cv2.LINE_AA,
            )
            if show_numbers:
                cv2.putText(
                    canvas,
                    f"T{tripo_idx}",
                    (px + 8, py - 6),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 230, 0),
                    thickness=1,
                    lineType=cv2.LINE_AA,
                )
        else:  # extracellular
            cv2.circle(canvas, (px, py), 6, (255, 165, 40), thickness=2, lineType=cv2.LINE_AA)

        if p.uncertain:
            cv2.circle(canvas, (px, py), 11, (255, 255, 255), thickness=1, lineType=cv2.LINE_AA)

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
