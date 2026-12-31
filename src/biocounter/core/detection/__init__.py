"""Generic detection engines."""

from .nuclei import (
    NucleiParams,
    estimate_background_and_illumination,
    extract_border_nuclei,
    segment_nuclei,
)
from .parasites import TargetDetectionParams, compensate_target_illumination, detect_targets

__all__ = [
    "NucleiParams",
    "TargetDetectionParams",
    "compensate_target_illumination",
    "detect_targets",
    "estimate_background_and_illumination",
    "extract_border_nuclei",
    "segment_nuclei",
]
