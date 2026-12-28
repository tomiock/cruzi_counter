"""T. cruzi channel discovery, naming and fluorescence helpers."""

from __future__ import annotations

import hashlib
from pathlib import Path
import re

import numpy as np

from ...core.contracts import ChannelSpec, MetadataFieldSpec
from ...core.models import ImageSet


CHANNELS = (
    ChannelSpec("ch1", "Nuclei", order=0, required=True),
    ChannelSpec("ch2", "Parasites", order=1, required=True),
    ChannelSpec("ch4", "Combined", order=2, required=False),
)
METADATA_FIELDS = (
    MetadataFieldSpec("condition", "Condition", "str", 0),
    MetadataFieldSpec("field_label", "Field", "str", 1),
    MetadataFieldSpec("field_number", "Field number", "int", 2),
    MetadataFieldSpec("timepoint", "Timepoint", "str", 3),
)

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
    num_m = re.search(r"(\d+)$", prefix)
    num = int(num_m.group(1)) if num_m else 0
    return "unknown", num


def _clean_condition_parts(rel_dir: Path) -> list[str]:
    parts: list[str] = []
    for part in rel_dir.parts:
        if part in (".", ""):
            continue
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

        base_sample_rel = "/".join(
            cond_parts + [f"{timepoint}_{field_num}" if timepoint != "unknown" else prefix]
        )
        sample_rel = base_sample_rel
        suffix = 2
        while sample_rel in used_sample_ids:
            sample_rel = f"{base_sample_rel}_{suffix}"
            suffix += 1
        used_sample_ids.add(sample_rel)
        field_label = f"N{field_num}" if field_num > 0 else prefix

        channels: dict[str, Path] = {
            "ch1": files["CH1"],
            "ch2": files["CH2"],
        }
        if "CH4" in files:
            channels["ch4"] = files["CH4"]
        if "CONTAR" in files:
            channels["contar"] = files["CONTAR"]
        image_sets.append(
            ImageSet(
                sample_id=sample_rel,
                metadata={
                    "condition": condition,
                    "field_label": field_label,
                    "field_number": field_num,
                    "timepoint": timepoint,
                },
                channels=channels,
            )
        )

    image_sets.sort(key=lambda s: (s.condition, s.field_number, s.sample_id))
    return image_sets


def extract_dominant_channel(rgb: np.ndarray) -> np.ndarray:
    """Extract the strongest fluorescence signal channel as float32 (0..255)."""
    if rgb.ndim == 2:
        return rgb.astype(np.float32)
    scores: list[tuple[float, float]] = []
    for c in range(3):
        ch = rgb[:, :, c]
        med = float(np.median(ch))
        p_hi = float(np.percentile(ch, 99.98)) - med
        mx = float(ch.max()) - med
        scores.append((p_hi, mx))
    best_c = int(max(range(3), key=lambda i: scores[i]))
    return rgb[:, :, best_c].astype(np.float32)
