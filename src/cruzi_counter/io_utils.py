"""Dataset discovery, TIFF image loading, and microscope metadata extraction."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
from typing import Optional

import numpy as np
from PIL import Image


_CHANNEL_RE = re.compile(
    r"^(?P<prefix>.+?)_(?P<channel>CH[1234])(?P<contar>_?contar)?\.tif{1,2}$",
    re.IGNORECASE,
)
_NESTED_CHANNEL_RE = re.compile(
    r"^(?P<channel>CH[1234])(?P<contar>_?contar)?\.tif{1,2}$",
    re.IGNORECASE,
)
_FIELD_RE = re.compile(
    r"^(?P<timepoint>\d+\s*h[pìi]*|\d+)[_\-\s]+(?P<field>\d+)$",
    re.IGNORECASE,
)
_UNSAFE_FILENAME_RE = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


def safe_overlay_filename(sample_id: str) -> str:
    """Return a filesystem-safe, collision-resistant PNG filename for a sample_id."""
    stem = _UNSAFE_FILENAME_RE.sub("_", sample_id).strip(" .")
    stem = stem[:120] or "sample"
    digest = hashlib.sha1(sample_id.encode("utf-8")).hexdigest()[:8]
    return f"{stem}_{digest}.png"


@dataclass
class ImageSet:
    """A matched field-of-view containing CH1 (nuclei), CH2 (parasites), and optional CH4 (merged)."""

    sample_id: str  # e.g. "MOI10/New/4hpi_1"
    condition: str  # e.g. "MOI10-New-4hpi" (used as Excel sheet name)
    field_label: str  # e.g. "N1"
    field_number: int  # integer sort key
    timepoint: str  # e.g. "4hpi" or "24hpi"
    ch1_path: Path
    ch2_path: Path
    ch4_path: Optional[Path] = None
    contar_path: Optional[Path] = None


def _normalize_timepoint(raw: str) -> str:
    digits = re.match(r"^(\d+)", raw.strip())
    if digits:
        return f"{digits.group(1)}hpi"
    return raw.strip()


def _parse_prefix(prefix: str) -> tuple[str, int]:
    """Parse prefix like '4hpi_1', '24_11', '24hì_3' into (timepoint, field_number)."""
    m = _FIELD_RE.match(prefix.strip())
    if m:
        tp = _normalize_timepoint(m.group("timepoint"))
        num = int(m.group("field"))
        return tp, num
    # Fallback: extract trailing number if present
    num_m = re.search(r"(\d+)$", prefix)
    num = int(num_m.group(1)) if num_m else 0
    return "unknown", num


def _clean_condition_parts(rel_dir: Path) -> list[str]:
    """Build clean condition tokens from relative folder path, skipping numeric timestamp dirs."""
    parts: list[str] = []
    for part in rel_dir.parts:
        if part in (".", ""):
            continue
        # Skip Keyence-style timestamp subdirectories like "20030417015427"
        if re.fullmatch(r"\d{8,}", part):
            continue
        parts.append(part)
    return parts


def discover_image_sets(root_dir: str | Path) -> list[ImageSet]:
    """Recursively discover matched CH1/CH2(/CH4) TIFF image sets under root_dir."""
    root = Path(root_dir).resolve()
    grouped: dict[tuple[Path, str], dict[str, Path]] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        m = _CHANNEL_RE.match(path.name)
        if m:
            prefix = m.group("prefix")
            folder = path.parent
        else:
            m = _NESTED_CHANNEL_RE.match(path.name)
            if not m or path.parent == root:
                continue
            prefix = path.parent.name
            folder = path.parent.parent
        channel = m.group("channel").upper()
        is_contar = bool(m.group("contar"))

        key = (folder, prefix)
        entry = grouped.setdefault(key, {})
        if is_contar:
            entry["CONTAR"] = path
        else:
            entry[channel] = path

    image_sets: list[ImageSet] = []
    used_sample_ids: set[str] = set()
    for (folder, prefix), files in grouped.items():
        if "CH1" not in files or "CH2" not in files:
            continue
        rel_dir = folder.relative_to(root)
        cond_parts = _clean_condition_parts(rel_dir)
        timepoint, field_num = _parse_prefix(prefix)
        # Standardized layouts group fields under a timepoint directory (e.g.
        # MOI10/New/4hpi/4hpi_1_CH1.tif); drop it so condition/sample_id match
        # the legacy flat layout without duplicating the timepoint.
        if (
            timepoint != "unknown"
            and cond_parts
            and cond_parts[-1].casefold() == timepoint.casefold()
        ):
            cond_parts = cond_parts[:-1]

        if timepoint != "unknown":
            condition = "-".join(cond_parts + [timepoint]) if cond_parts else timepoint
        else:
            condition = "-".join(cond_parts) if cond_parts else root.name

        # Keep the full condition name; Excel sheet-name truncation happens only at export.
        base_sample_rel = "/".join(
            cond_parts + [f"{timepoint}_{field_num}" if timepoint != "unknown" else prefix]
        )
        # Duplicate Keyence timestamp subdirectories share the same clean path/prefix:
        # keep the first sample_id unstamped and suffix later ones deterministically.
        sample_rel = base_sample_rel
        suffix = 2
        while sample_rel in used_sample_ids:
            sample_rel = f"{base_sample_rel}_{suffix}"
            suffix += 1
        used_sample_ids.add(sample_rel)
        field_label = f"N{field_num}" if field_num > 0 else prefix

        image_sets.append(
            ImageSet(
                sample_id=sample_rel,
                condition=condition,
                field_label=field_label,
                field_number=field_num,
                timepoint=timepoint,
                ch1_path=files["CH1"],
                ch2_path=files["CH2"],
                ch4_path=files.get("CH4"),
                contar_path=files.get("CONTAR"),
            )
        )

    image_sets.sort(key=lambda s: (s.condition, s.field_number, s.sample_id))
    return image_sets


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


def extract_dominant_channel(rgb: np.ndarray) -> np.ndarray:
    """Extract the strongest fluorescence signal channel as float32 (0..255).

    Works identically regardless of fluorophore color (blue DAPI, green GFP, red mCherry),
    even when an image contains only a single sparse parasite (<0.05% of pixels).
    """
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    scores: list[tuple[float, float]] = []
    for c in range(3):
        ch = rgb[:, :, c]
        med = float(np.median(ch))
        # Use 99.98th percentile above median, with max above median as tie-breaker
        p_hi = float(np.percentile(ch, 99.98)) - med
        mx = float(ch.max()) - med
        scores.append((p_hi, mx))
    best_c = int(max(range(3), key=lambda i: scores[i]))
    return rgb[:, :, best_c].astype(np.float32)


def validate_image_shapes(
    ch1: np.ndarray, ch2: np.ndarray, ch4: Optional[np.ndarray] = None
) -> None:
    """Validate that CH1/CH2 share the same image shape and CH4 matches them."""
    if ch1.ndim < 2 or ch2.ndim < 2:
        raise ValueError(f"Image shape mismatch: CH1 {ch1.shape} vs CH2 {ch2.shape}")
    if ch1.shape[:2] != ch2.shape[:2]:
        raise ValueError(f"Image shape mismatch: CH1 {ch1.shape} vs CH2 {ch2.shape}")
    if ch4 is not None and ch4.shape != ch1.shape:
        raise ValueError(f"Image shape mismatch: CH4 {ch4.shape} vs CH1/CH2 {ch1.shape}")


def make_merged_rgb(ch1_rgb: np.ndarray, ch2_rgb: np.ndarray, ch4_rgb: Optional[np.ndarray] = None) -> np.ndarray:
    """Return CH4 if provided, otherwise synthesize a screen/max merge of CH1 + CH2."""
    validate_image_shapes(ch1_rgb, ch2_rgb, ch4_rgb)
    if ch4_rgb is not None:
        return ch4_rgb
    return np.maximum(ch1_rgb, ch2_rgb)


def read_microscope_metadata(path: str | Path) -> dict[str, str]:
    """Extract microscope & objective string from Keyence BIO ZERO TIFF Tag 37500 if present."""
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
