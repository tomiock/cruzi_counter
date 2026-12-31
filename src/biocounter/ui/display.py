"""Pure deterministic per-channel visual enhancement pipeline (display-only)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Optional

import cv2
import numpy as np

from ..core.api import estimate_background_and_illumination
ILLUM_BG_RADIUS = 85
ILLUM_FLOOR = 0.22
ILLUM_CLIP_MAX = 1.8
UNSHARP_SIGMA = 2.0

GAIN_MIN = 0.5
GAIN_MAX = 3.5
BLACK_POINT_MIN = 0.0
BLACK_POINT_MAX = 64.0
GAMMA_MIN = 0.5
GAMMA_MAX = 2.0
SHARPEN_MIN = 0.0
SHARPEN_MAX = 1.0
ILLUM_MIN = 0.0
ILLUM_MAX = 1.0


def _clamp_finite(value: Any, low: float, high: float, default: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return default
    f = float(value)
    if not math.isfinite(f):
        return default
    return max(low, min(high, f))


@dataclass(frozen=True)
class ChannelDisplaySettings:
    """Display-only enhancement parameters for one channel."""

    gain: float = 1.0
    black_point: float = 0.0
    gamma: float = 1.0
    sharpen: float = 0.0
    illumination: float = 0.0

    def is_neutral(self) -> bool:
        return (
            abs(self.gain - 1.0) < 0.01
            and self.black_point == 0.0
            and abs(self.gamma - 1.0) < 1e-6
            and self.sharpen == 0.0
            and self.illumination == 0.0
        )

    def to_dict(self) -> dict[str, float]:
        return {
            "gain": float(self.gain),
            "black_point": float(self.black_point),
            "gamma": float(self.gamma),
            "sharpen": float(self.sharpen),
            "illumination": float(self.illumination),
        }

    @classmethod
    def from_dict(cls, raw: Any) -> ChannelDisplaySettings:
        if not isinstance(raw, Mapping):
            return cls()
        return cls(
            gain=_clamp_finite(raw.get("gain"), GAIN_MIN, GAIN_MAX, 1.0),
            black_point=_clamp_finite(
                raw.get("black_point"), BLACK_POINT_MIN, BLACK_POINT_MAX, 0.0
            ),
            gamma=_clamp_finite(raw.get("gamma"), GAMMA_MIN, GAMMA_MAX, 1.0),
            sharpen=_clamp_finite(raw.get("sharpen"), SHARPEN_MIN, SHARPEN_MAX, 0.0),
            illumination=_clamp_finite(
                raw.get("illumination"), ILLUM_MIN, ILLUM_MAX, 0.0
            ),
        )


def estimate_illumination_field(
    image: np.ndarray,
    *,
    bg_radius: int = ILLUM_BG_RADIUS,
    floor: float = ILLUM_FLOOR,
    clip_max: float = ILLUM_CLIP_MAX,
) -> np.ndarray:
    """Estimate a smooth multiplicative illumination field clipped to [floor, clip_max]."""
    if image.ndim == 3:
        gray = image.mean(axis=2, dtype=np.float32)
    else:
        gray = image.astype(np.float32, copy=False)
    _, illum = estimate_background_and_illumination(gray, bg_radius)
    return np.clip(illum, floor, clip_max).astype(np.float32, copy=False)


class IlluminationCache:
    """Per-field/channel cache for estimated illumination fields."""

    def __init__(self) -> None:
        self._entries: dict[Any, tuple[tuple[int, ...], np.dtype[Any], np.ndarray]] = {}

    def get_or_compute(self, key: Any, image: np.ndarray) -> np.ndarray:
        entry = self._entries.get(key)
        if entry is not None:
            shape, dtype, field = entry
            if shape == image.shape and dtype == image.dtype:
                return field
        field = estimate_illumination_field(image)
        self._entries[key] = (image.shape, image.dtype, field)
        return field

    def invalidate(self, key: Any) -> None:
        self._entries.pop(key, None)

    def clear(self) -> None:
        self._entries.clear()


def apply_display_pipeline(
    image: np.ndarray,
    settings: ChannelDisplaySettings,
    *,
    illum_field: Optional[np.ndarray] = None,
    illum_cache: Optional[IlluminationCache] = None,
    cache_key: Any = None,
) -> np.ndarray:
    """Apply the deterministic float32 visual enhancement pipeline to an image.

    Order:
      1. Illumination compensation blend
      2. Black point subtraction + clip [0, 255]
      3. Gain multiply + clip [0, 255]
      4. Gamma: 255 * (x / 255) ** gamma
      5. Unsharp sharpening (sigma=2px): x + sharp * (x - blur(x))
    Final clip [0, 255] and uint8 truncation cast.
    Neutral settings return ``image`` unchanged (no illumination/blur run).
    """
    if settings.is_neutral():
        return image

    x = image.astype(np.float32)

    if settings.illumination > 0.0:
        field = illum_field
        if field is None:
            if illum_cache is not None and cache_key is not None:
                field = illum_cache.get_or_compute(cache_key, image)
            else:
                field = estimate_illumination_field(image)
        if x.ndim == 3:
            corrected = x / field[..., None]
        else:
            corrected = x / field
        x = x + settings.illumination * (corrected - x)

    if settings.black_point > 0.0:
        x = np.clip(x - settings.black_point, 0.0, 255.0)

    if abs(settings.gain - 1.0) >= 0.01:
        x = np.clip(x * settings.gain, 0.0, 255.0)

    if abs(settings.gamma - 1.0) > 1e-6:
        x = 255.0 * np.power(np.clip(x, 0.0, 255.0) / 255.0, settings.gamma)

    if settings.sharpen > 0.0:
        blurred = cv2.GaussianBlur(
            x, (0, 0), sigmaX=UNSHARP_SIGMA, sigmaY=UNSHARP_SIGMA
        )
        x = x + settings.sharpen * (x - blurred)

    return np.clip(x, 0.0, 255.0).astype(np.uint8)
