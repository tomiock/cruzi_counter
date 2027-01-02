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


# Parasite DNA also takes the nuclear stain. Where the parasite channel has signal,
# these decide which host-channel pixels are parasite rather than nucleus.
# ponytail: fixed values tuned on 8-bit fluorescence fields; move to config if
# another microscope needs different ones.
_PARASITE_MIN_SIGNAL = 20.0  # floor for the parasite mask, above background
_TOUCHED_COVERAGE = 0.05  # regions with less parasite signal stay exactly as they are
_NUCLEUS_FLOOR = 0.3  # of the region's own core brightness
_PARASITE_GATE = 0.8  # parasite pixels survive only if at least this bright
_CLUMP_COVERAGE = 0.5
_CLUMP_CORE_RATIO = 0.8  # of the field's median nucleus core brightness
_OPEN_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))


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


def _split_touching(
    binary: np.ndarray, params: NucleiParams
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Separate touching objects; return (labels, peaks, components, n_components)."""
    dist = ndi.distance_transform_edt(binary)
    dist_smooth = ndi.gaussian_filter(dist, sigma=params.split_smooth_sigma)
    coords = peak_local_max(
        dist_smooth,
        min_distance=params.split_min_distance,
        threshold_abs=6.0,
        labels=binary.astype(np.int32),
    )
    cc_labels, n_cc = ndi.label(binary)
    if len(coords) == 0:
        return cc_labels, coords, cc_labels, int(n_cc)
    markers = np.zeros(binary.shape, dtype=np.int32)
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
    labels = watershed(-dist_smooth, markers, mask=binary)
    return labels, coords, cc_labels, int(n_cc)


def _remove_parasite_signal(
    labels: np.ndarray,
    smooth: np.ndarray,
    parasite_image: np.ndarray,
    params: NucleiParams,
    counts: dict[str, int],
) -> np.ndarray:
    """Take parasite DNA and glow out of host regions, then split them again.

    A pixel is dropped when the parasite channel has signal there and the host
    channel is dimmer than the region's core (parasites can lie over a nucleus, so
    the parasite signal alone is not enough). Dim regions mostly covered by
    parasite signal are parasite clumps and are removed.
    """
    background, _ = estimate_background_and_illumination(
        parasite_image.astype(np.float32), params.bg_radius
    )
    signal = np.maximum(parasite_image - background, 0.0)
    otsu, _ = cv2.threshold(
        np.clip(signal, 0, 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )
    parasites = signal > max(otsu, _PARASITE_MIN_SIGNAL)

    keep = np.zeros(labels.shape, dtype=bool)
    n_trimmed = 0
    for region_id, crop in enumerate(ndi.find_objects(labels), start=1):
        if crop is None:
            continue
        mask = labels[crop] == region_id
        if parasites[crop][mask].mean() < _TOUCHED_COVERAGE:
            keep[crop] |= mask
            continue
        n_trimmed += 1
        values = smooth[crop]
        core = float(np.percentile(values[mask], 90))
        kept = (
            mask
            & (values > _NUCLEUS_FLOOR * core)
            & ~(parasites[crop] & (values < _PARASITE_GATE * core))
        )
        opened = cv2.morphologyEx(kept.astype(np.uint8), cv2.MORPH_OPEN, _OPEN_KERNEL)
        keep[crop] |= ndi.binary_fill_holes(opened > 0)
    if not n_trimmed:
        return labels

    labels = _split_touching(keep, params)[0]
    regions = []
    for region_id, crop in enumerate(ndi.find_objects(labels), start=1):
        if crop is None:
            continue
        mask = labels[crop] == region_id
        if int(mask.sum()) >= params.min_area:
            regions.append((crop, mask, float(np.percentile(smooth[crop][mask], 90))))
    n_clumps = 0
    if regions:
        typical = float(np.median([core for _, _, core in regions]))
        for crop, mask, core in regions:
            if (
                core < _CLUMP_CORE_RATIO * typical
                and parasites[crop][mask].mean() > _CLUMP_COVERAGE
            ):
                labels[crop][mask] = 0
                n_clumps += 1
    counts["n_parasite_trimmed"] = n_trimmed
    counts["n_parasite_clumps"] = n_clumps
    return labels


def segment_nuclei(
    channel_image: np.ndarray,
    params: NucleiParams,
    *,
    parasite_image: Optional[np.ndarray] = None,
    return_diagnostics: bool = False,
    stage_id: str = "nuclei",
) -> (
    tuple[list[HostObject], np.ndarray]
    | tuple[list[HostObject], np.ndarray, StageDiagnostics]
):
    """Segment hosts from a 2-D fluorescence channel image.

    ``parasite_image`` (same shape) lets parasite signal be told apart from nuclei.
    """
    if channel_image.ndim != 2:
        raise ValueError("channel_image must be a 2-D grayscale array")
    if parasite_image is not None and parasite_image.shape != channel_image.shape:
        raise ValueError("parasite_image must match channel_image")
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

    raw_labels, coords, cc_labels, n_cc = _split_touching(binary, params)
    counts["n_binary_cc"] = n_cc
    counts["n_peaks"] = int(len(coords))
    if len(coords) > 0:
        peak_cc = cc_labels[coords[:, 0], coords[:, 1]]
        _, peak_counts = np.unique(peak_cc[peak_cc > 0], return_counts=True)
        counts["n_multi_peak_cc"] = int(np.sum(peak_counts > 1))
    if parasite_image is not None:
        raw_labels = _remove_parasite_signal(
            raw_labels, smooth, parasite_image, params, counts
        )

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
