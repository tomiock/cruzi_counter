"""Composition root: static profile registry, headless engine CLI, and GUI launcher."""

from .registry import (
    DEFAULT_PROFILE_ID,
    PROFILES,
    discover_image_sets,
    get_data_adapters,
    get_legacy_codec,
    get_profile,
    image_set_from_channels,
    profile_ids,
    render_benchmark_visuals,
)

__all__ = [
    "DEFAULT_PROFILE_ID",
    "PROFILES",
    "discover_image_sets",
    "get_data_adapters",
    "get_legacy_codec",
    "get_profile",
    "image_set_from_channels",
    "profile_ids",
    "render_benchmark_visuals",
]
