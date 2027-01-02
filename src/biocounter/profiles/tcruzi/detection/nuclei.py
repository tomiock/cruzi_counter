"""T. cruzi host-detection strategy and channel-aware wrapper."""

from __future__ import annotations

import numpy as np

from ....core.api import (
    ConfigValues,
    HostDetectionResult,
    InputError,
    LoadedField,
    NucleiParams,
    estimate_background_and_illumination,
    extract_border_nuclei as _extract_border_nuclei,
    segment_nuclei as _segment_nuclei,
)
from ..config import DEFAULT_CONFIG
from ..io import CHANNELS, extract_dominant_channel, resolve_channel_id

STRATEGY_ID = "tcruzi.host_detector.v1"
STAGE_ID = "host_detection"


def nuclei_params(config: ConfigValues | None = None) -> NucleiParams:
    """Build explicit engine parameters from the T. cruzi configuration."""
    cfg = config or DEFAULT_CONFIG
    return NucleiParams(
        bg_radius=cfg.get_int("nuclei_bg_radius"),
        illum_floor=cfg.get_float("nuclei_illum_floor"),
        smooth_sigma=cfg.get_float("nuclei_smooth_sigma"),
        snr_threshold=cfg.get_float("nuclei_snr_threshold"),
        min_intensity=cfg.get_float("nuclei_min_intensity"),
        min_area=cfg.get_int("nuclei_min_area"),
        max_area=cfg.get_int("nuclei_max_area"),
        min_solidity=cfg.get_float("nuclei_min_solidity"),
        split_smooth_sigma=cfg.get_float("nuclei_split_smooth_sigma"),
        split_min_distance=cfg.get_int("nuclei_split_min_distance"),
        border_margin=cfg.get_int("nuclei_border_margin"),
        exclude_border=cfg.get_bool("exclude_border_nuclei"),
        border_blocker_min_area=cfg.get_int("border_blocker_min_area"),
        border_blocker_max_radius=cfg.get_float("border_blocker_max_radius_px"),
    )


def _grayscale(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    return extract_dominant_channel(arr)


def segment_nuclei(
    ch1_rgb: np.ndarray,
    config: ConfigValues | None = None,
    return_diagnostics: bool = False,
):
    """T. cruzi adapter preserving the legacy segmentation harness signature."""
    gray = _grayscale(ch1_rgb)
    params = nuclei_params(config)
    return _segment_nuclei(
        gray,
        params,
        return_diagnostics=return_diagnostics,
        stage_id=STAGE_ID,
    )


def extract_border_nuclei(
    clean_labels: np.ndarray,
    config: ConfigValues | None = None,
    *,
    return_label_map: bool = False,
):
    """T. cruzi adapter preserving the legacy blocker harness signature."""
    return _extract_border_nuclei(
        clean_labels,
        nuclei_params(config),
        return_label_map=return_label_map,
    )


class TcruziHostDetector:
    """Host detector implementing the generic ``HostDetector`` protocol."""

    strategy_id = STRATEGY_ID

    def detect(self, field: LoadedField, config: ConfigValues) -> HostDetectionResult:
        channel_id = resolve_channel_id(CHANNELS, "host")
        image = field.channels.get(channel_id)
        if image is None:
            raise InputError(
                f"Loaded field is missing required host channel {channel_id!r}"
            )
        gray = _grayscale(image)
        params = nuclei_params(config)
        target = field.channels.get(resolve_channel_id(CHANNELS, "target"))
        hosts, labels, diagnostics = _segment_nuclei(
            gray,
            params,
            parasite_image=None if target is None else _grayscale(target),
            return_diagnostics=True,
            stage_id=STAGE_ID,
        )
        border_hosts, assoc_labels = _extract_border_nuclei(
            labels,
            params,
            return_label_map=True,
        )
        return HostDetectionResult(
            hosts=hosts,
            border_hosts=border_hosts,
            labels=assoc_labels,
            diagnostics=diagnostics,
        )


HOST_DETECTOR = TcruziHostDetector()
