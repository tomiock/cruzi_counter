"""Generic target-detection engine for fluorescence channel images."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from ..geometry import region_solidity
from ..models import Geometry, StageDiagnostics, TargetObject
from .nuclei import estimate_background_and_illumination


@dataclass(frozen=True)
class TargetDetectionParams:
    """Explicit numeric parameters for the generic target detection engine."""

    bg_sigma: float
    core_snr: float
    core_min_intensity: float
    tail_snr: float
    tail_min_intensity: float
    min_peak_intensity: float
    min_area: int
    max_single_area: int
    split_min_distance: int
    split_smooth_sigma: float
    collapse_min_tail_length: float


def compensate_target_illumination(
    gray: np.ndarray,
    *,
    floor: float = 0.50,
    bg_radius: int = 85,
    clip_max: float = 1.8,
) -> np.ndarray:
    """Divide a 2-D target channel by its clipped smooth illumination field."""
    if gray.ndim != 2:
        raise ValueError("gray must be a 2-D array")
    gray32 = np.asarray(gray, dtype=np.float32)
    _, illum = estimate_background_and_illumination(gray32, bg_radius)
    gain = np.clip(illum, float(floor), float(clip_max))
    return gray32 / gain


def detect_targets(
    channel_image: np.ndarray,
    params: TargetDetectionParams,
    *,
    stage_id: str = "target_detection",
    return_diagnostics: bool = False,
) -> list[TargetObject] | tuple[list[TargetObject], StageDiagnostics]:
    """Detect unclassified targets and shape measurements in a 2-D channel."""
    if channel_image.ndim != 2:
        raise ValueError("channel_image must be a 2-D grayscale array")
    t0 = perf_counter()
    gray = channel_image
    h, w = gray.shape

    bg = cv2.GaussianBlur(
        gray, (0, 0), sigmaX=params.bg_sigma, sigmaY=params.bg_sigma
    )
    fg = np.maximum(gray - bg, 0.0)
    fg_smooth = cv2.GaussianBlur(
        fg,
        (0, 0),
        sigmaX=params.split_smooth_sigma,
        sigmaY=params.split_smooth_sigma,
    )

    low_vals = fg_smooth[fg_smooth <= np.percentile(fg_smooth, 80)]
    med = float(np.median(low_vals)) if low_vals.size else 0.0
    mad = float(np.median(np.abs(low_vals - med))) if low_vals.size else 0.5
    sigma_noise = max(1.4826 * mad, 0.5)

    core_thresh = max(
        params.core_min_intensity, med + params.core_snr * sigma_noise
    )
    tail_thresh = max(
        params.tail_min_intensity, med + params.tail_snr * sigma_noise
    )
    counts = {
        "n_core_cc": 0,
        "n_peaks": 0,
        "n_multi_peak_cc": 0,
        "n_candidates": 0,
        "n_multicore_components": 0,
        "n_collapse": 0,
        "n_detections": 0,
    }
    diag = StageDiagnostics(
        stage_id=stage_id,
        counts=counts,
        metrics={
            "sigma_noise": float(sigma_noise),
            "core_threshold": float(core_thresh),
            "tail_threshold": float(tail_thresh),
        },
    )

    core_mask = fg_smooth > core_thresh
    if not np.any(core_mask):
        diag.duration_ms = (perf_counter() - t0) * 1000.0
        return ([], diag) if return_diagnostics else []

    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core_mask = cv2.morphologyEx(core_mask.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
    if not np.any(core_mask):
        diag.duration_ms = (perf_counter() - t0) * 1000.0
        return ([], diag) if return_diagnostics else []

    raw_tail_mask = fg_smooth > tail_thresh
    raw_tail_mask = (
        cv2.morphologyEx(raw_tail_mask.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
    )
    raw_tail_mask = raw_tail_mask | core_mask

    tail_labels, n_tail = ndi.label(
        raw_tail_mask, structure=np.ones((3, 3), dtype=int)
    )
    touched_ids = np.unique(tail_labels[core_mask])
    touched_ids = touched_ids[touched_ids > 0]
    keep_lut = np.zeros(n_tail + 1, dtype=bool)
    keep_lut[touched_ids] = True
    tail_mask = keep_lut[tail_labels]
    tail_labels = np.where(tail_mask, tail_labels, 0)

    core_cc, n_core_cc = ndi.label(core_mask)
    counts["n_core_cc"] = int(n_core_cc)

    peaks = peak_local_max(
        fg_smooth,
        min_distance=params.split_min_distance,
        threshold_abs=params.min_peak_intensity,
        labels=core_mask.astype(np.int32),
    )
    counts["n_peaks"] = int(len(peaks))
    if len(peaks) > 0:
        peak_cc = core_cc[peaks[:, 0], peaks[:, 1]]
        _, peak_counts = np.unique(peak_cc[peak_cc > 0], return_counts=True)
        counts["n_multi_peak_cc"] = int(np.sum(peak_counts > 1))

    markers = np.zeros((h, w), dtype=np.int32)
    for idx, (r, c) in enumerate(peaks, start=1):
        markers[r, c] = idx

    next_id = len(peaks) + 1
    marked = set(core_cc[markers > 0].tolist())
    for cc_id, crop in enumerate(ndi.find_objects(core_cc), start=1):
        if cc_id not in marked:
            sub = np.where(core_cc[crop] == cc_id, fg_smooth[crop], -1.0)
            rm, cm = np.unravel_index(int(np.argmax(sub)), sub.shape)
            if float(sub[rm, cm]) >= params.min_peak_intensity:
                markers[crop[0].start + rm, crop[1].start + cm] = next_id
                next_id += 1

    if next_id == 1:
        diag.duration_ms = (perf_counter() - t0) * 1000.0
        return ([], diag) if return_diagnostics else []

    core_labels = watershed(-fg_smooth, markers, mask=core_mask)

    core_props = regionprops(core_labels, intensity_image=fg)
    tail_props_map = {
        p.label: p for p in regionprops(tail_labels, intensity_image=fg)
    }

    tail_to_cores: dict[int, list] = {}
    for cp in core_props:
        if cp.area < params.min_area:
            continue
        if float(cp.intensity_max) < params.min_peak_intensity:
            continue
        cy, cx = cp.centroid
        t_id = int(tail_labels[int(round(cy)), int(round(cx))])
        if t_id == 0:
            coords = cp.coords
            t_vals = tail_labels[coords[:, 0], coords[:, 1]]
            nonzero = t_vals[t_vals > 0]
            t_id = int(nonzero[0]) if nonzero.size else 0
        tail_to_cores.setdefault(t_id, []).append(cp)
        counts["n_candidates"] += 1

    detections: list[TargetObject] = []
    for t_id, cores in tail_to_cores.items():
        tp = tail_props_map.get(t_id)

        if tp is not None and 2 <= len(cores) <= 3:
            tp_major = float(tp.axis_major_length)
            tp_minor = max(float(tp.axis_minor_length), 1.0)
            tp_aspect = tp_major / tp_minor
            brightest = max(cores, key=lambda c: float(c.intensity_max))
            by, bx = brightest.centroid
            coords = tp.coords
            dists = np.hypot(coords[:, 0] - by, coords[:, 1] - bx)
            t_len = float(dists.max()) if dists.size else 0.0
            enc_fill = float(tp.area) / max(float(np.pi * t_len * t_len), 1.0)
            if (
                tp_aspect >= 2.8
                and enc_fill <= 0.30
                and t_len >= params.collapse_min_tail_length
            ):
                counts["n_collapse"] += 1
                detections.append(
                    TargetObject(
                        id=0,
                        geometry=Geometry(
                            x=float(bx),
                            y=float(by),
                            area=int(brightest.area),
                            solidity=region_solidity(tp.image, tp.area),
                            peak_intensity=float(brightest.intensity_max),
                        ),
                        measurements={
                            "tail_length": t_len,
                            "aspect_ratio": tp_aspect,
                            "major_axis": tp_major,
                            "enclosing_fill": enc_fill,
                            "tail_area_ratio": 0.0,
                            "collapse": 1.0,
                            "cluster_like": 0.0,
                        },
                    )
                )
                continue

        is_cluster = len(cores) >= 2
        if is_cluster:
            counts["n_multicore_components"] += 1

        for cp in cores:
            cy, cx = cp.centroid
            peak_val = float(cp.intensity_max)
            core_area = int(cp.area)

            if is_cluster or tp is None:
                major = float(cp.axis_major_length)
                minor = max(float(cp.axis_minor_length), 1.0)
                aspect = major / minor
                solidity = region_solidity(cp.image, cp.area)
                tail_len = major * 0.5
                measurements = {
                    "tail_length": tail_len,
                    "aspect_ratio": aspect,
                    "major_axis": major,
                    "enclosing_fill": 0.0,
                    "tail_area_ratio": 0.0,
                    "collapse": 0.0,
                    "cluster_like": 1.0,
                }
            else:
                major = float(tp.axis_major_length)
                minor = max(float(tp.axis_minor_length), 1.0)
                aspect = major / minor
                solidity = region_solidity(tp.image, tp.area)
                coords = tp.coords
                dists = np.hypot(coords[:, 0] - cy, coords[:, 1] - cx)
                tail_len = float(dists.max()) if dists.size else 0.0
                enclosing_fill = float(tp.area) / max(
                    float(np.pi * tail_len * tail_len), 1.0
                )
                tail_area_ratio = float(tp.area) / max(float(core_area), 1.0)
                measurements = {
                    "tail_length": tail_len,
                    "aspect_ratio": aspect,
                    "major_axis": major,
                    "enclosing_fill": enclosing_fill,
                    "tail_area_ratio": tail_area_ratio,
                    "collapse": 0.0,
                    "cluster_like": 0.0,
                }

            detections.append(
                TargetObject(
                    id=0,
                    geometry=Geometry(
                        x=float(cx),
                        y=float(cy),
                        area=core_area,
                        solidity=solidity,
                        peak_intensity=peak_val,
                    ),
                    measurements=measurements,
                    manual=False,
                )
            )

    detections.sort(key=lambda t: (int(t.y // 80), t.x))
    for i, det in enumerate(detections, start=1):
        det.id = i

    counts["n_detections"] = int(len(detections))
    diag.duration_ms = (perf_counter() - t0) * 1000.0
    if return_diagnostics:
        return detections, diag
    return detections
