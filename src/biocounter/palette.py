"""Canonical visual style shared by the Qt GUI canvas and exported overlays.

Alpha channels are kept as separate constants because OpenCV overlays draw opaque
colors while Qt pens accept RGBA. The selection ring and HUD are renderer-specific
and intentionally live outside this shared specification.
"""

from __future__ import annotations

from .parasites import ParasiteDetection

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


def should_show_uncertain_ring(parasite: ParasiteDetection) -> bool:
    """Uncertain rings only mark algorithm-flagged, non-manual parasites."""
    return bool(parasite.uncertain and not parasite.manual)
