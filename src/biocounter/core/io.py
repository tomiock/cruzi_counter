"""Generic image loading, shape validation and microscope metadata helpers."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Optional

import numpy as np
from PIL import Image


def _tiff_bits_per_sample(im: Image.Image) -> Optional[int]:
    """Return the TIFF BitsPerSample tag value when available (e.g. 12 for 12-bit data)."""
    tag_v2 = getattr(im, "tag_v2", None)
    if tag_v2 is None:
        return None
    try:
        bits = tag_v2.get(258)
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return None
    if isinstance(bits, (tuple, list)):
        bits = bits[0] if bits else None
    try:
        return int(bits) if bits is not None else None
    except (TypeError, ValueError):
        return None


def load_rgb_image(path: str | Path, max_value: Optional[float] = None) -> np.ndarray:
    """Load a microscopy image as uint8 RGB (H, W, 3).

    8-bit images are converted exactly as before. 16-bit (`I;16*`, `I`) and float (`F`)
    images are scaled deterministically into 0..255 instead of being clamped at 255:
    an explicit `max_value` wins; otherwise 12-bit TIFFs (`BitsPerSample == 12`) divide
    by 4095, float images are treated as [0, 1], and other high-bit images divide by 65535.
    """
    with Image.open(path) as im:
        mode = im.mode
        if not (mode.startswith("I;16") or mode in ("I", "F")):
            return np.asarray(im.convert("RGB"), dtype=np.uint8)

        raw = np.asarray(im)
        if max_value is not None:
            scale = float(max_value)
        elif mode == "F":
            scale = 1.0
        else:
            bits = _tiff_bits_per_sample(im)
            scale = 4095.0 if bits == 12 else 65535.0
        if scale <= 0:
            raise ValueError(f"Invalid image scale max_value: {scale}")

        arr = raw.astype(np.float64)
        if arr.ndim == 3:
            if arr.shape[0] in (3, 4) and arr.shape[-1] not in (3, 4):
                arr = np.moveaxis(arr, 0, -1)
            if arr.shape[-1] == 1:
                arr = arr[:, :, 0]
            elif arr.shape[-1] > 3:
                arr = arr[:, :, :3]
        if arr.ndim == 2:
            arr = np.repeat(arr[:, :, None], 3, axis=2)
        scaled = np.clip(np.rint(arr * (255.0 / scale)), 0.0, 255.0).astype(np.uint8)
        return scaled


def apply_channel_color(
    image: np.ndarray,
    color: Optional[tuple[int, int, int]],
) -> np.ndarray:
    """Tint a monochrome RGB image with a declared channel color.

    Already-colored RGB images and channels without a declared color are
    returned unchanged. Monochrome images (R == G == B) are scaled per channel
    by ``gray * color / 255`` with deterministic rounding.
    """
    if color is None:
        return image
    if not isinstance(color, (tuple, list)) or len(color) != 3:
        raise ValueError("Channel color must be an (R, G, B) triple")
    rgb = tuple(int(component) for component in color)
    if any(component < 0 or component > 255 for component in rgb):
        raise ValueError("Channel color components must be in 0..255")
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError("Image must have shape (H, W, 3)")
    if not (
        np.array_equal(arr[..., 0], arr[..., 1])
        and np.array_equal(arr[..., 0], arr[..., 2])
    ):
        return image
    gray = arr[..., 0].astype(np.float32)
    scale = np.asarray(rgb, dtype=np.float32) / 255.0
    tinted = np.clip(np.rint(gray[..., None] * scale), 0.0, 255.0)
    return tinted.astype(np.uint8)


def validate_image_shapes(
    first: np.ndarray,
    second: np.ndarray,
    third: Optional[np.ndarray] = None,
) -> None:
    """Validate that the primary/secondary images share a shape and optional third matches."""
    if first.ndim < 2 or second.ndim < 2:
        raise ValueError(f"Image shape mismatch: first {first.shape} vs second {second.shape}")
    if first.shape[:2] != second.shape[:2]:
        raise ValueError(f"Image shape mismatch: first {first.shape} vs second {second.shape}")
    if third is not None and third.shape != first.shape:
        raise ValueError(
            f"Image shape mismatch: third {third.shape} vs first/second {first.shape}"
        )


def make_merged_rgb(
    first_rgb: np.ndarray,
    second_rgb: np.ndarray,
    merged_rgb: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Return provided merged image or synthesize a screen/max merge of the two inputs."""
    validate_image_shapes(first_rgb, second_rgb, merged_rgb)
    if merged_rgb is not None:
        return merged_rgb
    return np.maximum(first_rgb, second_rgb)


def read_microscope_metadata(path: str | Path) -> dict[str, str]:
    """Extract microscope & objective string from vendor TIFF metadata if present."""
    info: dict[str, str] = {}
    try:
        with Image.open(path) as im:
            info["width"] = str(im.width)
            info["height"] = str(im.height)
            tag = im.tag_v2.get(37500)
            if isinstance(tag, (bytes, bytearray)):
                text = tag.decode("ascii", errors="ignore")
                strings = [s.strip() for s in re.findall(r"[A-Za-z0-9.\- ]{4,}", text)]
                if strings:
                    info["microscope_tags"] = " | ".join(strings[:4])
    except Exception:
        pass
    return info
