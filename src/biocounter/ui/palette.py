"""Generic visual palette primitives shared by UI widgets.

Assay-specific colors and labels belong to the active profile, never here.
"""

from __future__ import annotations

RGB = tuple[int, int, int]
RGBA = tuple[int, int, int, int]


def with_alpha(color: RGB, alpha: int) -> RGBA:
    """Return an RGBA color with alpha clamped to the valid byte range."""
    clamped = max(0, min(255, int(alpha)))
    return (int(color[0]), int(color[1]), int(color[2]), clamped)
