"""CH1 photometric review for nucleus detections.

``review_nuclei`` only reads ``ch1_rgb``/``labels`` and returns advisory
English reason strings keyed by existing label id. The exact raster label
stays outside this module; nothing here writes, redetects or re-splits.
"""

from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage as ndi

from .profiles.tcruzi.config import DEFAULT_CONFIG
from .profiles.tcruzi.io import extract_dominant_channel
from .core.detection.nuclei import estimate_background_and_illumination


def review_nuclei(
    ch1_rgb: np.ndarray,
    labels: np.ndarray,
) -> dict[int, str]:
    """Return conservative CH1 photometric review reasons keyed by label id.

    Only reads ``ch1_rgb`` and ``labels``; never mutates or changes detections,
    counts or masks.  A label is flagged only for specific CH1 evidence:

    * possible artificial watershed split: a touching fragment is at most half
      as bright as its brightest touching neighbor and lacks an independent
      intensity maximum (no dip to the shared boundary beyond noise); or
    * weak core: its background-corrected smoothed CH1 peak sits within 4σ of
      the segmentation threshold and within 4σ of its local background shell.

    Border clipping, shape irregularity, low solidity and small area are never
    reasons.  Unflagged ids are omitted (empty dict when nothing is flagged).
    """
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 2:
        raise ValueError("labels must be a 2-D array")
    ch1_arr = np.asarray(ch1_rgb)
    if ch1_arr.ndim not in (2, 3) or ch1_arr.shape[:2] != labels_arr.shape:
        raise ValueError("ch1_rgb shape must match labels")
    h, w = labels_arr.shape
    uniq = np.unique(labels_arr)
    ids = [int(v) for v in uniq if int(v) != 0]
    if not ids:
        return {}

    gray = extract_dominant_channel(ch1_arr)
    cfg = DEFAULT_CONFIG
    bg, illum = estimate_background_and_illumination(gray, cfg.nuclei_bg_radius)
    fg = np.maximum(gray - bg, 0.0)
    fg_corr = fg / np.clip(illum, cfg.nuclei_illum_floor, 1.8)
    smooth = cv2.GaussianBlur(
        fg_corr, (0, 0), sigmaX=cfg.nuclei_smooth_sigma, sigmaY=cfg.nuclei_smooth_sigma
    )

    low = smooth[smooth <= np.percentile(smooth, 65)]
    med = float(np.median(low)) if low.size else 0.0
    mad = float(np.median(np.abs(low - med))) if low.size else 1.0
    sigma = max(1.4826 * mad, 0.75)
    threshold = max(
        cfg.nuclei_min_intensity, med + cfg.nuclei_snr_threshold * sigma
    )

    background = labels_arr == 0
    shell_fallback = float(np.median(smooth[background])) if background.any() else 0.0

    # Map labels to compact positive indices once so find_objects gives crops;
    # each label is then analyzed in a padded crop instead of the full image.
    uniq_vals, inv = np.unique(labels_arr, return_inverse=True)
    remap = (inv.reshape(h, w) + 1).astype(np.int32)
    remap[labels_arr == 0] = 0
    slices = ndi.find_objects(remap, max_label=len(uniq_vals))
    index_of = {int(v): int(i) + 1 for i, v in enumerate(uniq_vals)}

    peaks: dict[int, float] = {}
    boxes: dict[int, tuple[int, int, int, int]] = {}
    for lab in ids:
        k = index_of[lab]
        sl = slices[k - 1] if k - 1 < len(slices) else None
        if sl is None:
            continue
        y0, y1 = int(sl[0].start), int(sl[0].stop)
        x0, x1 = int(sl[1].start), int(sl[1].stop)
        boxes[lab] = (y0, y1, x0, x1)
        sub_labels = labels_arr[y0:y1, x0:x1]
        sub_smooth = smooth[y0:y1, x0:x1]
        peaks[lab] = float(sub_smooth[sub_labels == lab].max())

    ring_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15)) > 0
    touch_kernel = np.ones((3, 3), dtype=bool)
    pad = 9

    reasons: dict[int, str] = {}
    for lab in ids:
        box = boxes.get(lab)
        if box is None:
            continue
        y0, y1, x0, x1 = box
        cy0, cy1 = max(0, y0 - pad), min(h, y1 + pad)
        cx0, cx1 = max(0, x0 - pad), min(w, x1 + pad)
        sub_labels = labels_arr[cy0:cy1, cx0:cx1]
        sub_smooth = smooth[cy0:cy1, cx0:cx1]
        mask = sub_labels == lab
        peak = peaks[lab]

        ring = ndi.binary_dilation(mask, structure=ring_kernel) & (sub_labels == 0)
        shell = float(np.median(sub_smooth[ring])) if ring.any() else shell_fallback

        # Touching labelled neighbors: the highest intensity on the shared
        # boundary bounds the saddle toward that neighbor, so a peak with no
        # drop to the shared boundary is not an independent intensity maximum.
        dilated = ndi.binary_dilation(mask, structure=touch_kernel)
        neigh_vals = np.unique(sub_labels[dilated & ~mask])
        touching = [
            int(a)
            for a in neigh_vals
            if int(a) != 0 and int(a) != lab and int(a) in peaks
        ]
        best_neighbor = None
        shared_max = 0.0
        for a in touching:
            a_mask = sub_labels == a
            touch = ndi.binary_dilation(a_mask, structure=touch_kernel) & mask
            if not touch.any():
                continue
            a_shared = float(sub_smooth[touch].max())
            if best_neighbor is None or peaks[a] > peaks[best_neighbor]:
                best_neighbor = a
                shared_max = a_shared

        weak_core = (
            (peak - threshold) <= 4.0 * sigma
            and (peak - shell) <= 4.0 * sigma
        )
        split = False
        if best_neighbor is not None:
            nb_peak = peaks[best_neighbor]
            split = (
                peak <= 0.5 * nb_peak
                and (peak - shared_max) <= 2.5 * sigma
            )

        if split:
            reasons[lab] = (
                f"Possible artificial split (CH1): the weak nucleus "
                f"(max {peak:.1f} vs threshold {threshold:.1f}) has no "
                f"independent peak next to neighbor #{best_neighbor} "
                f"(max {nb_peak:.1f}; shared border {shared_max:.1f}); "
                f"possible false positive or adjacent faint nucleus."
            )
        elif weak_core:
            reasons[lab] = (
                f"Faint nucleus in CH1: max {peak:.1f} barely above threshold "
                f"{threshold:.1f} ({(peak - threshold) / sigma:.1f}σ) and "
                f"+{peak - shell:.1f} above the background ring "
                f"({shell:.1f}); possible false positive or truly faint nucleus."
            )
    return reasons
