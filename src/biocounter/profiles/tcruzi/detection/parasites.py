"""T. cruzi target detection/classification strategies and legacy facade."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Literal, Optional

import numpy as np

from ....core.api import (
    ConfigValues,
    HostDetectionResult,
    InputError,
    LoadedField,
    StageDiagnostics,
    TargetClassificationResult,
    TargetDetectionParams,
    TargetDetectionResult,
    TargetObject,
    compensate_target_illumination,
    detect_targets as _detect_targets,
)
from ..io import CHANNELS, extract_dominant_channel, resolve_channel_id
from ..config import DEFAULT_CONFIG

ParasiteKind = Literal["amastigote"]
VALID_PARASITE_KINDS: tuple[ParasiteKind, ...] = ("amastigote",)

DETECTOR_STRATEGY_ID = "tcruzi.target_detector.v1"
CLASSIFIER_STRATEGY_ID = "tcruzi.target_classifier.v1"
STAGE_ID = "target_detection"
CLASSIFICATION_STAGE_ID = "target_classification"


@dataclass(frozen=True)
class TargetClassificationParams:
    flagellum_max_tail_length: float
    flagellum_max_aspect_ratio: float
    flagellum_min_solidity: float
    flagellum_max_enclosing_fill: float
    flagellum_max_major_axis: float
    flagellum_tail_area_ratio: float


def target_detection_params(config: ConfigValues | None = None) -> TargetDetectionParams:
    cfg = config or DEFAULT_CONFIG
    return TargetDetectionParams(
        bg_sigma=cfg.get_float("parasite_bg_sigma"),
        core_snr=cfg.get_float("parasite_core_snr"),
        core_min_intensity=cfg.get_float("parasite_core_min_intensity"),
        tail_snr=cfg.get_float("parasite_tail_snr"),
        tail_min_intensity=cfg.get_float("parasite_tail_min_intensity"),
        min_peak_intensity=cfg.get_float("parasite_min_peak_intensity"),
        min_area=cfg.get_int("parasite_min_area"),
        max_single_area=cfg.get_int("parasite_max_single_area"),
        split_min_distance=cfg.get_int("parasite_split_min_distance"),
        split_smooth_sigma=cfg.get_float("parasite_split_smooth_sigma"),
        collapse_min_tail_length=cfg.get_float("flagellum_max_tail_length"),
    )


def target_classification_params(
    config: ConfigValues | None = None,
) -> TargetClassificationParams:
    cfg = config or DEFAULT_CONFIG
    return TargetClassificationParams(
        flagellum_max_tail_length=cfg.get_float("flagellum_max_tail_length"),
        flagellum_max_aspect_ratio=cfg.get_float("flagellum_max_aspect_ratio"),
        flagellum_min_solidity=cfg.get_float("flagellum_min_solidity"),
        flagellum_max_enclosing_fill=cfg.get_float("flagellum_max_enclosing_fill"),
        flagellum_max_major_axis=cfg.get_float("flagellum_max_major_axis"),
        flagellum_tail_area_ratio=cfg.get_float("flagellum_tail_area_ratio"),
    )


def _grayscale(image: np.ndarray) -> np.ndarray:
    arr = np.asarray(image)
    if arr.ndim == 2:
        return arr.astype(np.float32)
    return extract_dominant_channel(arr)


def _target_gray(image: np.ndarray, config: ConfigValues | None) -> np.ndarray:
    gray = _grayscale(image)
    cfg = config or DEFAULT_CONFIG
    if cfg.get_bool("parasite_illumination_compensation"):
        gray = compensate_target_illumination(
            gray, floor=cfg.get_float("parasite_illum_floor")
        )
    return gray


def classify_targets(
    targets: list[TargetObject],
    params: TargetClassificationParams,
    *,
    stage_id: str = CLASSIFICATION_STAGE_ID,
    return_diagnostics: bool = False,
) -> list[TargetObject] | tuple[list[TargetObject], StageDiagnostics]:
    """Apply the T. cruzi flagellum rule to detected targets."""
    t0 = perf_counter()
    n_uncertain = 0
    for target in targets:
        m = target.measurements
        collapsed = bool(m.get("collapse", 0.0))
        cluster_like = bool(m.get("cluster_like", 0.0))
        if collapsed:
            target.class_id = "amastigote"
            target.flagellated = True
            target.uncertain = False
        elif cluster_like:
            target.class_id = "amastigote"
            target.flagellated = False
            target.uncertain = False
        else:
            major = float(m.get("major_axis", 0.0))
            aspect = float(target.aspect_ratio)
            solidity = float(target.solidity)
            tail_len = float(target.tail_length)
            enclosing_fill = float(m.get("enclosing_fill", 0.0))
            tail_area_ratio = float(m.get("tail_area_ratio", 0.0))
            non_circular = (
                enclosing_fill <= params.flagellum_max_enclosing_fill
                or aspect >= params.flagellum_max_aspect_ratio
                or solidity <= params.flagellum_min_solidity
            )
            has_flagellum = (
                (tail_len >= params.flagellum_max_tail_length and non_circular)
                or (aspect >= params.flagellum_max_aspect_ratio and major >= 22.0)
                or (
                    major >= params.flagellum_max_major_axis
                    and enclosing_fill <= 0.50
                )
                or (
                    solidity <= params.flagellum_min_solidity
                    and tail_len >= 18.0
                )
                or (
                    tail_area_ratio >= params.flagellum_tail_area_ratio
                    and aspect >= 2.0
                )
            )
            if has_flagellum:
                target.class_id = "amastigote"
                target.flagellated = True
                target.uncertain = (
                    tail_len < params.flagellum_max_tail_length * 1.4
                    and aspect < 2.8
                )
            else:
                target.class_id = "amastigote"
                target.flagellated = False
                target.uncertain = (
                    (
                        tail_len >= params.flagellum_max_tail_length * 0.85
                        and enclosing_fill <= 0.55
                    )
                    or aspect >= 1.85
                    or solidity <= 0.86
                )
        if target.uncertain:
            n_uncertain += 1
    diag = StageDiagnostics(
        stage_id=stage_id,
        duration_ms=(perf_counter() - t0) * 1000.0,
        counts={
            "n_targets": int(len(targets)),
            "n_uncertain": int(n_uncertain),
        },
        metrics={},
    )
    if return_diagnostics:
        return targets, diag
    return targets


def detect_parasites(
    ch2_rgb: np.ndarray,
    config: ConfigValues | None = None,
    return_diagnostics: bool = False,
):
    """Legacy harness adapter over the split target strategies."""
    gray = _target_gray(ch2_rgb, config)
    targets, det_diag = _detect_targets(
        gray,
        target_detection_params(config),
        stage_id=STAGE_ID,
        return_diagnostics=True,
    )
    targets, cls_diag = classify_targets(
        targets,
        target_classification_params(config),
        stage_id=CLASSIFICATION_STAGE_ID,
        return_diagnostics=True,
    )
    det_diag.duration_ms = float(det_diag.duration_ms + cls_diag.duration_ms)
    det_diag.counts.update(
        {
            "n_classified": int(cls_diag.counts["n_targets"]),
            "n_uncertain": int(cls_diag.counts["n_uncertain"]),
        }
    )
    if return_diagnostics:
        return targets, det_diag
    return targets


class TcruziTargetDetector:
    """T. cruzi target detector implementing ``TargetDetector``."""

    strategy_id = DETECTOR_STRATEGY_ID

    def detect(
        self, field: LoadedField, hosts: Optional[HostDetectionResult], config: ConfigValues
    ) -> TargetDetectionResult:
        channel_id = resolve_channel_id(CHANNELS, "target")
        image = field.channels.get(channel_id)
        if image is None:
            if len(field.channels) == 1:
                image = next(iter(field.channels.values()))
            else:
                raise InputError(f"Loaded field is missing required target channel {channel_id!r}")
        target_list, diag = _detect_targets(
            _target_gray(image, config),
            target_detection_params(config),
            stage_id=STAGE_ID,
            return_diagnostics=True,
        )
        return TargetDetectionResult(targets=target_list, diagnostics=diag)


class TcruziTargetClassifier:
    """T. cruzi target classifier implementing ``TargetClassifier``."""

    strategy_id = CLASSIFIER_STRATEGY_ID

    def classify(
        self,
        field: LoadedField,
        hosts: Optional[HostDetectionResult],
        targets: TargetDetectionResult,
        config: ConfigValues,
    ) -> TargetClassificationResult:
        result, diag = classify_targets(
            targets.targets,
            target_classification_params(config),
            stage_id=CLASSIFICATION_STAGE_ID,
            return_diagnostics=True,
        )
        return TargetClassificationResult(targets=result, diagnostics=diag)


TARGET_DETECTOR = TcruziTargetDetector()
TARGET_CLASSIFIER = TcruziTargetClassifier()
