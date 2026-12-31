"""T. cruzi channel discovery, naming and fluorescence helpers."""

from __future__ import annotations

from dataclasses import dataclass, field
import colorsys
import hashlib
from pathlib import Path
import re
from typing import Optional, Sequence
import unicodedata

import numpy as np

from ...core.api import ChannelSpec, ImageSet, MetadataFieldSpec


CHANNELS = (
    ChannelSpec(
        "ch1",
        "Nuclei",
        order=0,
        required=True,
        role="host",
        aliases=("CH1",),
    ),
    ChannelSpec(
        "ch2",
        "Parasites",
        order=1,
        required=True,
        role="target",
        aliases=("CH2",),
    ),
)
METADATA_FIELDS = (
    MetadataFieldSpec("condition", "Condition", "str", 0),
    MetadataFieldSpec("field_label", "Field", "str", 1),
    MetadataFieldSpec("field_number", "Field number", "int", 2),
    MetadataFieldSpec("timepoint", "Timepoint", "str", 3),
)

def _color_display_name(color: tuple[int, int, int]) -> str:
    """Return a short Spanish color name for a channel RGB triple."""
    r, g, b = (max(0, min(255, int(component))) for component in color)
    high, low = max(r, g, b), min(r, g, b)
    if high - low <= 24:
        if high >= 230:
            return "blanco"
        if high <= 25:
            return "negro"
        return "gris"
    hue, _saturation, _value = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    degrees = hue * 360.0
    if degrees < 15 or degrees >= 345:
        return "rojo"
    if degrees < 45:
        return "naranja"
    if degrees < 70:
        return "amarillo"
    if degrees < 165:
        return "verde"
    if degrees < 200:
        return "cian"
    if degrees < 260:
        return "azul"
    if degrees < 320:
        return "violeta"
    return "magenta"


def channel_display_label(spec: ChannelSpec) -> str:
    """Derive the visible label from a channel label and declared metadata."""
    base = str(getattr(spec, "label", "") or getattr(spec, "id", "")).strip()
    qualifiers: list[str] = []
    color = getattr(spec, "color", None)
    if color is not None:
        try:
            rgb = tuple(int(component) for component in color)
            if len(rgb) == 3:
                qualifiers.append(_color_display_name(rgb))
        except (TypeError, ValueError):
            pass
    fluorophore = str(getattr(spec, "fluorophore", "") or "").strip()
    if fluorophore:
        qualifiers.append(fluorophore)
    if not qualifiers:
        aliases = tuple(getattr(spec, "aliases", ()) or ())
        if aliases:
            qualifiers.append(str(aliases[0]))
        else:
            qualifiers.append(str(getattr(spec, "id", "")))
    suffix = " · ".join(part for part in qualifiers if part)
    return f"{base} ({suffix})" if base and suffix else base


def channel_tooltip_text(spec: ChannelSpec) -> str:
    """Build a tooltip including stable id, role, and optical metadata."""
    parts = [
        channel_display_label(spec),
        f"id: {getattr(spec, 'id', '')}",
        f"role: {getattr(spec, 'role', '')}",
    ]
    fluorophore = str(getattr(spec, "fluorophore", "") or "").strip()
    if fluorophore:
        parts.append(f"fluorophore: {fluorophore}")
    color = getattr(spec, "color", None)
    if color is not None:
        try:
            r, g, b = (int(component) for component in color)
            parts.append(f"color: RGB({r}, {g}, {b})")
        except (TypeError, ValueError):
            pass
    return " · ".join(parts)


_TOKEN_SPLIT_RE = re.compile(r"[_\-\.\s]+")
_TIFF_RE = re.compile(r"\.tif{1,2}$", re.IGNORECASE)
_CONTAR_TOKEN = "contar"
_CHANNEL_LIKE_RE = re.compile(r"^(?:ch\d+|c\d+)$", re.IGNORECASE)
_KNOWN_EXTRA_CHANNEL_TOKENS = frozenset(
    {
        "r",
        "g",
        "b",
        "red",
        "green",
        "blue",
        "rojo",
        "verde",
        "azul",
        "tritc",
        "mcherry",
        "fitc",
        "dapi",
        "cy3",
        "cy5",
        "gfp",
        "rfp",
        "hoechst",
    }
)
_FIELD_RE = re.compile(
    r"^(?P<timepoint>\d+\s*h[pìi]*|\d+)[_\-\s]+(?P<field>\d+)$",
    re.IGNORECASE,
)
_UNSAFE_FILENAME_RE = re.compile(r'[\x00-\x1f<>:"/\\|?*]+')


@dataclass
class ChannelDiscoveryDiagnostics:
    """Warnings and errors collected while discovering image sets."""

    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def normalize_channel_alias(raw: str) -> str:
    """Normalize a channel alias token: strip accents, casefold, drop delimiters."""
    text = unicodedata.normalize("NFKD", str(raw))
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    text = _TOKEN_SPLIT_RE.sub("", text).casefold().strip()
    return text


def validate_channel_specs(
    channels: Sequence[ChannelSpec],
) -> tuple[ChannelSpec, ...]:
    """Validate T. cruzi channel specs: exactly one host and one target, disjoint aliases."""
    specs = tuple(channels)
    if not specs:
        raise ValueError("Channel specs must not be empty")
    seen_ids: set[str] = set()
    seen_orders: set[int] = set()
    seen_aliases: dict[str, str] = {}
    role_counts: dict[str, int] = {"host": 0, "target": 0}
    for spec in specs:
        if not spec.id or not str(spec.id).strip():
            raise ValueError("ChannelSpec.id must be non-empty")
        if spec.id in seen_ids:
            raise ValueError(f"Duplicate channel id: {spec.id!r}")
        seen_ids.add(spec.id)
        if spec.order in seen_orders:
            raise ValueError(f"Duplicate channel order: {spec.order!r}")
        seen_orders.add(spec.order)
        if spec.role not in ("host", "target"):
            raise ValueError(
                f"Unsupported channel role {spec.role!r} for {spec.id!r}; "
                "T. cruzi requires 'host' or 'target'"
            )
        role_counts[spec.role] += 1
        raw_aliases = spec.aliases
        if not raw_aliases:
            raise ValueError(f"Channel {spec.id!r} must declare at least one alias")
        for alias in raw_aliases:
            norm = normalize_channel_alias(alias)
            if not norm:
                raise ValueError(
                    f"Channel {spec.id!r} has an empty alias after normalization: {alias!r}"
                )
            if norm in seen_aliases:
                raise ValueError(
                    f"Duplicate/overlapping normalized alias {norm!r} "
                    f"between {seen_aliases[norm]!r} and {spec.id!r}"
                )
            seen_aliases[norm] = spec.id
    if role_counts["host"] != 1 or role_counts["target"] != 1:
        raise ValueError(
            "T. cruzi requires exactly one 'host' and one 'target' channel; "
            f"got host={role_counts['host']}, target={role_counts['target']}"
        )
    return specs


def resolve_channel_id(channels: Sequence[ChannelSpec], role: str) -> str:
    """Return the channel id matching the requested semantic role."""
    for spec in channels:
        if getattr(spec, "role", None) == role:
            return str(spec.id)
    raise ValueError(f"No channel declared with role {role!r}")


def _with_alias_overrides(
    channels: Sequence[ChannelSpec],
    host_aliases: Optional[Sequence[str]],
    target_aliases: Optional[Sequence[str]],
) -> tuple[ChannelSpec, ...]:
    if host_aliases is None and target_aliases is None:
        return validate_channel_specs(channels)
    updated: list[ChannelSpec] = []
    for spec in channels:
        if spec.role == "host" and host_aliases is not None:
            updated.append(
                ChannelSpec(
                    id=spec.id,
                    label=spec.label,
                    order=spec.order,
                    required=spec.required,
                    role=spec.role,
                    aliases=tuple(host_aliases),
                    fluorophore=spec.fluorophore,
                    color=spec.color,
                    emission_nm=spec.emission_nm,
                    excitation_nm=spec.excitation_nm,
                )
            )
        elif spec.role == "target" and target_aliases is not None:
            updated.append(
                ChannelSpec(
                    id=spec.id,
                    label=spec.label,
                    order=spec.order,
                    required=spec.required,
                    role=spec.role,
                    aliases=tuple(target_aliases),
                    fluorophore=spec.fluorophore,
                    color=spec.color,
                    emission_nm=spec.emission_nm,
                    excitation_nm=spec.excitation_nm,
                )
            )
        else:
            updated.append(spec)
    return validate_channel_specs(updated)


def _is_channel_like_token(norm_token: str) -> bool:
    return bool(
        _CHANNEL_LIKE_RE.match(norm_token) or norm_token in _KNOWN_EXTRA_CHANNEL_TOKENS
    )


def _split_tiff_name(name: str) -> Optional[tuple[str, str, bool, str, str]]:
    """Split a TIFF name into (prefix, norm_token, is_contar, raw_token, stem)."""
    if not _TIFF_RE.search(name):
        return None
    stem = _TIFF_RE.sub("", name)
    parts = [p for p in _TOKEN_SPLIT_RE.split(stem) if p]
    if not parts:
        return None

    is_contar = False
    last_norm = normalize_channel_alias(parts[-1])
    if last_norm == _CONTAR_TOKEN:
        is_contar = True
        parts = parts[:-1]
        if not parts:
            return None
    elif last_norm.endswith(_CONTAR_TOKEN) and len(last_norm) > len(_CONTAR_TOKEN):
        stripped = parts[-1][: -len(_CONTAR_TOKEN)]
        if not stripped:
            return None
        parts[-1] = stripped
        is_contar = True

    raw_token = parts[-1]
    norm_token = normalize_channel_alias(raw_token)
    prefix_parts = parts[:-1]
    prefix = ""
    if prefix_parts:
        suffix_pat = re.escape(raw_token)
        if is_contar:
            suffix_pat += r"[_\-\.\s]*" + _CONTAR_TOKEN
        suffix_pat += r"$"
        prefix_raw = re.sub(suffix_pat, "", stem, flags=re.IGNORECASE)
        prefix = re.sub(r"[_\-\.\s]+$", "", prefix_raw)
    return prefix, norm_token, is_contar, raw_token, stem


def _parse_tiff_tokens(
    path: Path,
    root: Path,
    alias_to_spec: dict[str, ChannelSpec],
) -> Optional[tuple[Path, str, str, bool, str]]:
    """Parse a TIFF filename into (folder, prefix, norm_token, is_contar, raw_token)."""
    split = _split_tiff_name(path.name)
    if split is None:
        return None
    prefix, norm_token, is_contar, raw_token, _stem = split
    if not prefix:
        # Nested layout: <folder>/<prefix>/<token>[_contar].tif
        if path.parent == root:
            return None
        prefix = path.parent.name
        folder = path.parent.parent
    else:
        folder = path.parent

    if (
        norm_token not in alias_to_spec
        and norm_token != "ch4"
        and not _is_channel_like_token(norm_token)
    ):
        return None
    return folder, prefix, norm_token, is_contar, raw_token


def parse_channel_tiff(
    path: Path,
    root: Path,
    *,
    channels: Sequence[ChannelSpec] = CHANNELS,
    host_aliases: Optional[Sequence[str]] = None,
    target_aliases: Optional[Sequence[str]] = None,
) -> Optional[tuple[Path, str, str, bool, str]]:
    """Parse a TIFF path against profile channel aliases.

    Returns ``(folder, prefix, channel_id, is_contar, raw_token)`` or ``None``
    when the file is not a recognized channel image.
    """
    specs = _with_alias_overrides(channels, host_aliases, target_aliases)
    alias_to_spec = {
        normalize_channel_alias(alias): spec
        for spec in specs
        for alias in spec.aliases
    }
    parsed = _parse_tiff_tokens(Path(path), Path(root), alias_to_spec)
    if parsed is None:
        return None
    folder, prefix, norm_token, is_contar, raw_token = parsed
    spec = alias_to_spec.get(norm_token)
    if spec is None:
        return None
    return folder, prefix, str(spec.id), is_contar, raw_token


def channel_id_from_filename(
    name: str,
    *,
    channels: Sequence[ChannelSpec] = CHANNELS,
    host_aliases: Optional[Sequence[str]] = None,
    target_aliases: Optional[Sequence[str]] = None,
) -> Optional[str]:
    """Return the channel id matching a channel TIFF filename, if any."""
    specs = _with_alias_overrides(channels, host_aliases, target_aliases)
    alias_to_spec = {
        normalize_channel_alias(alias): spec
        for spec in specs
        for alias in spec.aliases
    }
    split = _split_tiff_name(Path(name).name)
    if split is None:
        return None
    _prefix, norm_token, is_contar, _raw_token, _stem = split
    if is_contar:
        return None
    spec = alias_to_spec.get(norm_token)
    return None if spec is None else str(spec.id)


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


def discover_image_sets_with_diagnostics(
    root_dir: str | Path,
    *,
    channels: Sequence[ChannelSpec] = CHANNELS,
    host_aliases: Optional[Sequence[str]] = None,
    target_aliases: Optional[Sequence[str]] = None,
) -> tuple[list[ImageSet], ChannelDiscoveryDiagnostics]:
    """Recursively discover matched channel TIFF image sets with diagnostics."""
    specs = _with_alias_overrides(channels, host_aliases, target_aliases)
    alias_to_spec: dict[str, ChannelSpec] = {}
    for spec in specs:
        for alias in spec.aliases:
            alias_to_spec[normalize_channel_alias(alias)] = spec

    root = Path(root_dir).resolve()
    diag = ChannelDiscoveryDiagnostics()
    grouped: dict[tuple[Path, str], dict[str, list[Path]]] = {}
    contar_map: dict[tuple[Path, str], Path] = {}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        parsed = _parse_tiff_tokens(path, root, alias_to_spec)
        if parsed is None:
            continue
        folder, prefix, norm_token, is_contar, raw_token = parsed
        key = (folder, prefix)
        if is_contar:
            contar_map[key] = path
            continue
        spec = alias_to_spec.get(norm_token)
        if spec is None:
            if norm_token == "ch4":
                continue
            diag.warnings.append(
                f"Ignored extra/unknown channel-like token {raw_token!r} in {path.name}"
            )
            continue
        grouped.setdefault(key, {}).setdefault(spec.id, []).append(path)

    image_sets: list[ImageSet] = []
    used_sample_ids: set[str] = set()
    required_ids = [spec.id for spec in specs if spec.required]

    for (folder, prefix), role_files in grouped.items():
        # Check duplicate candidates for any channel
        duplicate = False
        for spec in specs:
            candidates = role_files.get(spec.id, [])
            if len(candidates) > 1:
                names = ", ".join(p.name for p in candidates)
                diag.errors.append(
                    f"Duplicate candidates for channel {spec.id!r} ({spec.role}) "
                    f"in group {prefix!r}: {names}"
                )
                duplicate = True
        if duplicate:
            continue

        missing = [cid for cid in required_ids if cid not in role_files]
        if missing:
            diag.warnings.append(
                f"Incomplete group {prefix!r} in {folder}: missing required channel(s) {missing}"
            )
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

        channel_paths: dict[str, Path] = {
            spec.id: role_files[spec.id][0]
            for spec in specs
            if spec.id in role_files
        }
        reference_paths: dict[str, Path] = {}
        if (folder, prefix) in contar_map:
            reference_paths["contar"] = contar_map[(folder, prefix)]

        image_sets.append(
            ImageSet(
                sample_id=sample_rel,
                metadata={
                    "condition": condition,
                    "field_label": field_label,
                    "field_number": field_num,
                    "timepoint": timepoint,
                },
                channels=channel_paths,
                reference_paths=reference_paths,
            )
        )

    image_sets.sort(key=lambda s: (s.condition, s.field_number, s.sample_id))
    return image_sets, diag


def discover_image_sets(
    root_dir: str | Path,
    *,
    channels: Sequence[ChannelSpec] = CHANNELS,
    host_aliases: Optional[Sequence[str]] = None,
    target_aliases: Optional[Sequence[str]] = None,
    diagnostics: Optional[ChannelDiscoveryDiagnostics] = None,
) -> list[ImageSet]:
    """Recursively discover matched channel TIFF image sets under root_dir."""
    image_sets, diag = discover_image_sets_with_diagnostics(
        root_dir,
        channels=channels,
        host_aliases=host_aliases,
        target_aliases=target_aliases,
    )
    if diagnostics is not None:
        diagnostics.warnings.extend(diag.warnings)
        diagnostics.errors.extend(diag.errors)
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
