"""Static registry of built-in Biocounter profiles."""

from __future__ import annotations

from types import MappingProxyType
from typing import Any, Callable, Sequence

from ..core.contracts import Profile
from ..core.data import DataAdapter, LegacyDataCodec
from ..core.errors import ProfileContractError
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


def discover_image_sets(root_dir: Any, *, profile_id: str | None = None) -> list[Any]:
    resolved = _resolve_profile_id(profile_id)
    get_profile(resolved)
    discoverer = DISCOVERERS.get(resolved)
    if discoverer is None:
        raise ProfileContractError(
            f"No image-set discovery registered for profile {resolved!r}"
        )
    return list(discoverer(root_dir))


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
