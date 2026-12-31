"""Static registry of built-in Biocounter profiles."""

from __future__ import annotations

import inspect
from pathlib import Path
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

from ..core.api import (
    DataAdapter,
    DatasetError,
    ImageSet,
    InputError,
    LegacyDataCodec,
    Profile,
    ProfileContractError,
    open_dataset,
)
from ..profiles.tcruzi.data import TCRUZI_DATA_ADAPTERS, TCRUZI_LEGACY_CODEC
from ..profiles.tcruzi.evaluation import (
    render_benchmark_visuals as _tcruzi_render_benchmark_visuals,
)
from ..profiles.tcruzi.io import discover_image_sets as _tcruzi_discover_image_sets
from ..profiles.tcruzi.profile import TCRUZI_PROFILE

PROFILES: MappingProxyType = MappingProxyType({"tcruzi": TCRUZI_PROFILE})
DATA_ADAPTERS: MappingProxyType[str, tuple[DataAdapter, ...]] = MappingProxyType(
    {"tcruzi": TCRUZI_DATA_ADAPTERS}
)
LEGACY_CODECS: MappingProxyType[str, LegacyDataCodec] = MappingProxyType(
    {"tcruzi": TCRUZI_LEGACY_CODEC}
)
DISCOVERERS: MappingProxyType[str, Callable[..., Any]] = MappingProxyType(
    {"tcruzi": _tcruzi_discover_image_sets}
)
BENCHMARK_VISUALIZERS: MappingProxyType[str, Callable[..., Any]] = MappingProxyType(
    {"tcruzi": _tcruzi_render_benchmark_visuals}
)
DEFAULT_PROFILE_ID = next(iter(PROFILES))


def _resolve_profile_id(profile_id: str | None) -> str:
    return DEFAULT_PROFILE_ID if profile_id is None else profile_id


def profile_ids() -> tuple[str, ...]:
    return tuple(PROFILES)


def get_profile(profile_id: str | None = None) -> Profile:
    resolved = _resolve_profile_id(profile_id)
    try:
        return PROFILES[resolved]
    except KeyError as exc:
        available = ", ".join(profile_ids())
        raise ProfileContractError(
            f"Unknown profile {resolved!r}; available profiles: {available}"
        ) from exc


def get_data_adapters(profile_id: str | None = None) -> tuple[DataAdapter, ...]:
    resolved = _resolve_profile_id(profile_id)
    get_profile(resolved)
    return DATA_ADAPTERS.get(resolved, ())


def get_legacy_codec(profile_id: str | None = None) -> LegacyDataCodec:
    resolved = _resolve_profile_id(profile_id)
    get_profile(resolved)
    try:
        return LEGACY_CODECS[resolved]
    except KeyError as exc:
        raise ProfileContractError(
            f"No legacy data codec registered for profile {resolved!r}"
        ) from exc


def image_set_from_channels(
    ch1: str | Path,
    ch2: str | Path,
    *,
    sample_id: str | None = None,
    metadata: Mapping[str, Any] | None = None,
    profile_id: str | None = None,
) -> ImageSet:
    """Build an ImageSet from explicit channel file paths without scanning a folder."""
    resolved = _resolve_profile_id(profile_id)
    profile = get_profile(resolved)
    ch1_path = Path(ch1)
    ch2_path = Path(ch2)
    for label, path in (("ch1", ch1_path), ("ch2", ch2_path)):
        if path is not None and not path.is_file():
            raise InputError(f"Channel file for --{label} does not exist: {path}")
    host_id = target_id = None
    for spec in getattr(profile, "channels", ()) or ():
        if getattr(spec, "role", None) == "host" and host_id is None:
            host_id = str(spec.id)
        elif getattr(spec, "role", None) == "target" and target_id is None:
            target_id = str(spec.id)
    if host_id is None or target_id is None:
        raise ProfileContractError(
            f"Profile {resolved!r} must declare host and target channels."
        )
    channels: dict[str, Path] = {
        host_id: ch1_path,
        target_id: ch2_path,
    }
    meta = dict(metadata) if metadata is not None else {}
    if sample_id is None or not str(sample_id).strip():
        name = ch1_path.name
        for suffix in ("_CH1.tif", "_CH1.tiff", "_ch1.tif", "_ch1.tiff"):
            if name.endswith(suffix):
                derived = name[: -len(suffix)]
                break
        else:
            derived = ch1_path.stem
        sample_id = derived or ch1_path.stem
    return ImageSet(sample_id=str(sample_id), channels=channels, metadata=meta)


def _discover_standardized_dataset(
    root: Path, profile: Profile, profile_id: str
) -> list[ImageSet]:
    legacy_codec = LEGACY_CODECS.get(profile_id)
    try:
        dataset = open_dataset(root, profile=profile, legacy_codec=legacy_codec)
    except (DatasetError, OSError, ValueError) as exc:
        raise InputError(f"Invalid standardized dataset at {root}: {exc}") from exc
    image_sets: list[ImageSet] = []
    for field in dataset.iter_fields():
        channels: dict[str, Path] = {}
        for img in field.images:
            if img.path is not None:
                channels[str(img.channel_id)] = Path(img.path)
        if channels:
            image_sets.append(
                ImageSet(
                    sample_id=str(field.sample_id),
                    channels=channels,
                    metadata=dict(field.metadata),
                )
            )
    return image_sets


def discover_image_sets(
    root_dir: Any,
    *,
    profile_id: str | None = None,
    input_format: str = "auto",
    diagnostics: Any = None,
) -> list[Any]:
    resolved = _resolve_profile_id(profile_id)
    profile = get_profile(resolved)
    if input_format not in ("auto", "standardized", "folder"):
        raise InputError(
            f"Unsupported input_format {input_format!r}; expected 'auto', 'standardized', or 'folder'"
        )
    root = Path(root_dir)
    if not root.is_dir():
        raise InputError(f"Input directory does not exist: {root}")
    if input_format == "standardized" or (
        input_format == "auto" and (root / "manifest.json").is_file()
    ):
        return _discover_standardized_dataset(root, profile, resolved)
    discoverer = DISCOVERERS.get(resolved)
    if discoverer is None:
        raise ProfileContractError(
            f"No image-set discovery registered for profile {resolved!r}"
        )
    if diagnostics is not None:
        try:
            params = inspect.signature(discoverer).parameters
        except (TypeError, ValueError):
            params = {}
        if "diagnostics" in params or any(
            param.kind is inspect.Parameter.VAR_KEYWORD
            for param in params.values()
        ):
            return list(discoverer(root, diagnostics=diagnostics))
    return list(discoverer(root))


def render_benchmark_visuals(
    results: Sequence[Any],
    ground_truth: Any,
    *,
    vis_root: Any,
    profile_id: str | None = None,
) -> list[dict[str, Any]]:
    resolved = _resolve_profile_id(profile_id)
    get_profile(resolved)
    renderer = BENCHMARK_VISUALIZERS.get(resolved)
    if renderer is None:
        raise ProfileContractError(
            f"No benchmark visualizer registered for profile {resolved!r}"
        )
    return list(renderer(results, ground_truth, vis_root=vis_root))
