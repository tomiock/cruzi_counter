"""T. cruzi visual styles and labels, without Qt or export dependencies."""

from __future__ import annotations

from types import MappingProxyType

from ...core.api import OverlayClassVisual, OverlayLabels, OverlayStyle
from ...review.contracts import OverlaySpec, UiMetadata

RGB = tuple[int, int, int]

# Parasite -> nucleus association links
LINK_COLOR: RGB = (235, 70, 70)
LINK_ALPHA: int = 190
LINK_WIDTH: float = 1.3

# Host nuclei
NUCLEUS_UNINFECTED_COLOR: RGB = (90, 175, 255)
NUCLEUS_UNINFECTED_ALPHA: int = 200
NUCLEUS_UNINFECTED_WIDTH: float = 1.4
NUCLEUS_INFECTED_1_COLOR: RGB = (255, 65, 65)
NUCLEUS_INFECTED_1_ALPHA: int = 240
NUCLEUS_INFECTED_1_WIDTH: float = 2.4
NUCLEUS_INFECTED_2PLUS_COLOR: RGB = (255, 45, 165)
NUCLEUS_INFECTED_2PLUS_ALPHA: int = 245
NUCLEUS_INFECTED_2PLUS_WIDTH: float = 2.8
NUCLEUS_RING_GAP: float = 4.0
NUCLEUS_MIN_RADIUS: float = 12.0

NUCLEUS_LABEL_OFFSET: tuple[int, int] = (-10, 5)
NUCLEUS_LABEL_FONT_SCALE: float = 0.45
LABEL_UNINFECTED_COLOR: RGB = (180, 220, 255)
LABEL_INFECTED_COLOR: RGB = (255, 110, 110)

# Parasites
AMASTIGOTE_COLOR: RGB = (255, 55, 55)
AMASTIGOTE_WIDTH: float = 2.0
AMASTIGOTE_RADIUS: float = 5.5
AMASTIGOTE_CENTER_COLOR: RGB = (255, 255, 255)
AMASTIGOTE_CENTER_RADIUS: float = 1.5

TRYPOMASTIGOTE_COLOR: RGB = (255, 230, 0)
TRYPOMASTIGOTE_WIDTH: float = 2.2
TRYPOMASTIGOTE_ARM: float = 6.5
TRYPOMASTIGOTE_LABEL_OFFSET: tuple[int, int] = (8, -12)
TRYPOMASTIGOTE_LABEL_FONT_SCALE: float = 0.45

EXTRACELLULAR_COLOR: RGB = (255, 165, 45)
EXTRACELLULAR_WIDTH: float = 2.0
EXTRACELLULAR_RADIUS: float = 5.5

# Uncertain-parasite dashed ring
UNCERTAIN_RING_COLOR: RGB = (255, 255, 255)
UNCERTAIN_RING_ALPHA: int = 210
UNCERTAIN_RING_WIDTH: float = 1.3
UNCERTAIN_RING_RADIUS: float = 11.0
UNCERTAIN_RING_SEGMENTS: int = 12
UNCERTAIN_RING_GAP_FRACTION: float = 0.4


def format_nucleus_label(nucleus_id: int, ama_count: int) -> str:
    """Format a nucleus label as `id` when uninfected, or `id (count)` when infected."""
    return f"{nucleus_id}" if ama_count == 0 else f"{nucleus_id} ({ama_count})"


def should_show_uncertain_ring(parasite: object) -> bool:
    """Uncertain rings only mark algorithm-flagged, non-manual parasites."""
    return bool(
        getattr(parasite, "uncertain", False)
        and not getattr(parasite, "manual", False)
    )


def format_hud(stats: object) -> str:
    """Render the compact overlay HUD banner text."""
    return (
        f"Cells: {stats.n_cells_total} | Inf: {stats.n_cells_infected} "
        f"({stats.pct_infected:.1f}%) "
        f"[1ama:{stats.n_cells_1_ama}, 2+:{stats.n_cells_2plus_ama}] | "
        f"Amas: {stats.n_amas} | Tripos: {stats.n_tripos}"
    )


TCRUZI_OVERLAY_STYLE = OverlayStyle(
    link_color=LINK_COLOR,
    link_width=LINK_WIDTH,
    nucleus_uninfected_color=NUCLEUS_UNINFECTED_COLOR,
    nucleus_uninfected_width=NUCLEUS_UNINFECTED_WIDTH,
    nucleus_infected_1_color=NUCLEUS_INFECTED_1_COLOR,
    nucleus_infected_1_width=NUCLEUS_INFECTED_1_WIDTH,
    nucleus_infected_2plus_color=NUCLEUS_INFECTED_2PLUS_COLOR,
    nucleus_infected_2plus_width=NUCLEUS_INFECTED_2PLUS_WIDTH,
    nucleus_ring_gap=NUCLEUS_RING_GAP,
    nucleus_min_radius=NUCLEUS_MIN_RADIUS,
    nucleus_label_offset=NUCLEUS_LABEL_OFFSET,
    nucleus_label_font_scale=NUCLEUS_LABEL_FONT_SCALE,
    label_uninfected_color=LABEL_UNINFECTED_COLOR,
    label_infected_color=LABEL_INFECTED_COLOR,
    class_visuals=MappingProxyType(
        {
            "amastigote": OverlayClassVisual(
                shape="ring_dot",
                color=AMASTIGOTE_COLOR,
                width=AMASTIGOTE_WIDTH,
                radius=AMASTIGOTE_RADIUS,
                center_color=AMASTIGOTE_CENTER_COLOR,
                center_radius=AMASTIGOTE_CENTER_RADIUS,
                draw_link=True,
            ),
            "trypomastigote": OverlayClassVisual(
                shape="cross",
                color=TRYPOMASTIGOTE_COLOR,
                width=TRYPOMASTIGOTE_WIDTH,
                arm=TRYPOMASTIGOTE_ARM,
                label_offset=TRYPOMASTIGOTE_LABEL_OFFSET,
                label_font_scale=TRYPOMASTIGOTE_LABEL_FONT_SCALE,
                label_template="T{index}",
            ),
            "extracellular": OverlayClassVisual(
                shape="ring",
                color=EXTRACELLULAR_COLOR,
                width=EXTRACELLULAR_WIDTH,
                radius=EXTRACELLULAR_RADIUS,
            ),
        }
    ),
    uncertain_ring_color=UNCERTAIN_RING_COLOR,
    uncertain_ring_width=UNCERTAIN_RING_WIDTH,
    uncertain_ring_radius=UNCERTAIN_RING_RADIUS,
    uncertain_ring_segments=UNCERTAIN_RING_SEGMENTS,
    uncertain_ring_gap_fraction=UNCERTAIN_RING_GAP_FRACTION,
)

TCRUZI_OVERLAY_LABELS = OverlayLabels(
    format_nucleus_label=format_nucleus_label,
    should_show_uncertain_ring=should_show_uncertain_ring,
    format_hud=format_hud,
)

UI_METADATA = UiMetadata(
    overlay=OverlaySpec(
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
    ),
    branding=MappingProxyType(
        {
            "app_name": "Biocounter",
            "window_title": "Biocounter — T. cruzi Infection Analyzer",
            "settings_organization": "Biocounter",
            "settings_application": "Biocounter",
            "session_file": "biocounter_session.json",
            "autosave_file": "biocounter_autosave.json",
            "config_file": "biocounter_config.json",
            "excel_file": "biocounter_results.xlsx",
        }
    ),
)
