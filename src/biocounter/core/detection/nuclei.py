"""Generic host-detection engine for fluorescence channel images."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from ..geometry import region_solidity
from ..models import Geometry, HostObject, StageDiagnostics


@dataclass(frozen=True)
class NucleiParams:
    """Explicit numeric parameters for the generic host segmentation engine."""

    bg_radius: int
    illum_floor: float
    smooth_sigma: float
    snr_threshold: float
    min_intensity: float
    min_area: int
    max_area: int
    min_solidity: float
    split_smooth_sigma: float
    split_min_distance: int
    border_margin: int
    exclude_border: bool
    border_blocker_min_area: int
    border_blocker_max_radius: float


def estimate_background_and_illumination(
    gray: np.ndarray, bg_radius: int
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate smooth additive background and multiplicative vignetting envelope."""
    h, w = gray.shape
    scale = 4
    small_w = max(16, w // scale)
    small_h = max(16, h // scale)
    small = cv2.resize(gray, (small_w, small_h), interpolation=cv2.INTER_AREA)

    k = max(5, int(round(bg_radius / scale)) * 2 + 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_OPEN, kernel)
    sigma_s = max(3.0, k * 0.35)
    bg_small = cv2.GaussianBlur(bg_small, (0, 0), sigmaX=sigma_s, sigmaY=sigma_s)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)

    illum_med = float(np.median(bg))
    if illum_med > 2.0:
        illum = bg / illum_med
    else:
        illum = np.ones_like(bg, dtype=np.float32)
    return bg, illum


def segment_nuclei(
    channel_image: np.ndarray,
    params: NucleiParams,
    *,
    return_diagnostics: bool = False,
    stage_id: str = "nuclei",
) -> (
    tuple[list[HostObject], np.ndarray]
    | tuple[list[HostObject], np.ndarray, StageDiagnostics]
):
    """Segment hosts from a 2-D fluorescence channel image."""
    if channel_image.ndim != 2:
        raise ValueError("channel_image must be a 2-D grayscale array")
    t0 = perf_counter()
    gray = channel_image.astype(np.float32)
    h, w = gray.shape

    bg, illum = estimate_background_and_illumination(gray, params.bg_radius)
    fg = np.maximum(gray - bg, 0.0)
    gain = np.clip(illum, params.illum_floor, 1.8)
    fg_corr = fg / gain

    smooth = cv2.GaussianBlur(
        fg_corr,
        (0, 0),
        sigmaX=params.smooth_sigma,
        sigmaY=params.smooth_sigma,
    )

    low_pixels = smooth[smooth <= np.percentile(smooth, 65)]
    med = float(np.median(low_pixels)) if low_pixels.size else 0.0
    mad = float(np.median(np.abs(low_pixels - med))) if low_pixels.size else 1.0
    sigma_noise = max(1.4826 * mad, 0.75)
    thresh = max(params.min_intensity, med + params.snr_threshold * sigma_noise)

    binary = smooth > thresh
    k_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_OPEN, k_small) > 0
    binary = ndi.binary_fill_holes(binary)
    binary = cv2.morphologyEx(binary.astype(np.uint8), cv2.MORPH_CLOSE, k_small) > 0
    binary = ndi.binary_fill_holes(binary)

    counts: dict[str, int] = {}
    metrics: dict[str, float] = {
        "sigma_noise": float(sigma_noise),
        "threshold": float(thresh),
    }
    diagnostic = StageDiagnostics(
        stage_id=stage_id,
        counts=counts,
        metrics=metrics,
    )

    if not np.any(binary):
        diagnostic.duration_ms = (perf_counter() - t0) * 1000.0
        if return_diagnostics:
            return [], np.zeros((h, w), dtype=np.int32), diagnostic
        return [], np.zeros((h, w), dtype=np.int32)

    dist = ndi.distance_transform_edt(binary)
    dist_smooth = ndi.gaussian_filter(dist, sigma=params.split_smooth_sigma)
    coords = peak_local_max(
        dist_smooth,
        min_distance=params.split_min_distance,
        threshold_abs=6.0,
        labels=binary.astype(np.int32),
    )
    cc_labels, n_cc = ndi.label(binary)
    counts["n_binary_cc"] = int(n_cc)
    counts["n_peaks"] = int(len(coords))
    if len(coords) > 0:
        peak_cc = cc_labels[coords[:, 0], coords[:, 1]]
        _, peak_counts = np.unique(peak_cc[peak_cc > 0], return_counts=True)
        counts["n_multi_peak_cc"] = int(np.sum(peak_counts > 1))

    markers = np.zeros((h, w), dtype=np.int32)
    if len(coords) > 0:
        for idx, (r, c) in enumerate(coords, start=1):
            markers[r, c] = idx
        next_id = len(coords) + 1
        marked = set(cc_labels[coords[:, 0], coords[:, 1]].tolist())
        for cc_id, crop in enumerate(ndi.find_objects(cc_labels), start=1):
            if cc_id not in marked:
                sub_dist = np.where(cc_labels[crop] == cc_id, dist[crop], -1.0)
                r_max, c_max = np.unravel_index(int(np.argmax(sub_dist)), sub_dist.shape)
                markers[crop[0].start + r_max, crop[1].start + c_max] = next_id
                next_id += 1
        raw_labels = watershed(-dist_smooth, markers, mask=binary)
    else:
        raw_labels = cc_labels

    margin = params.border_margin
    tiny_noise_area = max(25, params.min_area // 8)
    detections: list[HostObject] = []
    clean_labels = np.zeros((h, w), dtype=np.int32)
    props = regionprops(raw_labels, intensity_image=fg_corr)
    counts["n_candidates"] = int(len(props))
    valid_props = []
    for p in props:
        area = int(p.area)
        min_r, min_c, max_r, max_c = p.bbox
        touches_border = (
            min_r < margin
            or min_c < margin
            or max_r > h - margin
            or max_c > w - margin
        )
        if params.exclude_border and touches_border and area >= tiny_noise_area:
            clean_labels[p.slice][p.image] = -1
            counts["n_border_owned"] = counts.get("n_border_owned", 0) + 1
            continue
        if area < params.min_area or area > params.max_area:
            counts["n_out_of_range"] = counts.get("n_out_of_range", 0) + 1
            continue
        solidity = region_solidity(p.image, p.area)
        if solidity < params.min_solidity:
            counts["n_low_solidity"] = counts.get("n_low_solidity", 0) + 1
            continue
        valid_props.append((p, touches_border, solidity))

    valid_props.sort(key=lambda item: (int(item[0].centroid[0] // 80), item[0].centroid[1]))
    counts["n_selected"] = int(len(valid_props))

    for new_id, (p, touches_border, solidity) in enumerate(valid_props, start=1):
        cy, cx = p.centroid
        equiv_r = float(np.sqrt(p.area / np.pi))
        clean_labels[p.slice][p.image] = new_id
        detections.append(
            HostObject(
                id=new_id,
                geometry=Geometry(
                    x=float(cx),
                    y=float(cy),
                    area=int(p.area),
                    solidity=solidity,
                    equiv_radius=equiv_r,
                    mean_intensity=float(p.intensity_mean),
                ),
                touches_border=touches_border,
                manual=False,
            )
        )

    diagnostic.duration_ms = (perf_counter() - t0) * 1000.0
    if return_diagnostics:
        return detections, clean_labels, diagnostic
    return detections, clean_labels


def extract_border_nuclei(
    clean_labels: np.ndarray,
    params: NucleiParams,
    *,
    return_label_map: bool = False,
) -> list[HostObject] | tuple[list[HostObject], np.ndarray]:
    """Extract nuclear-aspect border blockers and optionally a remapped label image."""
    border_mask = clean_labels < 0
    assoc_labels = clean_labels
    if not np.any(border_mask):
        return ([], assoc_labels) if return_label_map else []
    cc_labels, _ = ndi.label(border_mask, structure=np.ones((3, 3), dtype=int))
    blockers: list[HostObject] = []
    assoc_labels = np.zeros_like(clean_labels, dtype=np.int32)
    accepted = clean_labels > 0
    assoc_labels[accepted] = clean_labels[accepted]
    for p in regionprops(cc_labels):
        if int(p.area) < params.border_blocker_min_area:
            continue
        solidity = region_solidity(p.image, p.area)
        if solidity < params.min_solidity:
            continue
        idx = len(blockers) + 1
        cy, cx = p.centroid
        blockers.append(
            HostObject(
                id=-idx,
                geometry=Geometry(
                    x=float(cx),
                    y=float(cy),
                    area=int(p.area),
                    solidity=solidity,
                    equiv_radius=float(
                        min(np.sqrt(p.area / np.pi), params.border_blocker_max_radius)
                    ),
                    mean_intensity=0.0,
                ),
                touches_border=True,
                manual=False,
                border_state="out",
            )
        )
        assoc_labels[p.slice][p.image] = -idx
    return (blockers, assoc_labels) if return_label_map else blockers
