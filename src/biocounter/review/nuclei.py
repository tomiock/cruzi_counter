"""Photometric review for host detections.

``review_nuclei`` only reads ``channel_image``/``labels`` and returns advisory
English reason strings keyed by existing label id. The exact raster label
stays outside this module; nothing here writes, redetects or re-splits.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np
from scipy import ndimage as ndi

from ..core.api import estimate_background_and_illumination


@dataclass(frozen=True)
class _GenericReviewSettings:
    bg_radius: int
    illum_floor: float
    smooth_sigma: float
    min_intensity: float
    snr_threshold: float
    channel_label: str = "channel"


def _dominant_signal_channel(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return image.astype(np.float32)
    scores = []
    for c in range(min(3, image.shape[2])):
        ch = image[:, :, c]
        med = float(np.median(ch))
        scores.append(
            (float(np.percentile(ch, 99.98)) - med, float(ch.max()) - med)
        )
    best = max(range(len(scores)), key=lambda i: (scores[i][0], scores[i][1], -i))
    return image[:, :, best].astype(np.float32)


def review_nuclei(
    channel_image: np.ndarray,
    labels: np.ndarray,
    *,
    policy: Any = None,
    config: Any = None,
) -> dict[int, str]:
    """Return conservative photometric review reasons keyed by label id.

    Only reads ``channel_image`` and ``labels``; never mutates or changes
    detections, counts or masks.  A label is flagged only for specific channel
    evidence:

    * possible artificial watershed split: a touching fragment is at most half
      as bright as its brightest touching neighbor and lacks an independent
      intensity maximum (no dip to the shared boundary beyond noise); or
    * weak core: its background-corrected smoothed channel peak sits within 4σ
      of the segmentation threshold and within 4σ of its local background shell.

    Border clipping, shape irregularity, low solidity and small area are never
    reasons.  Unflagged ids are omitted (empty dict when nothing is flagged).
    """
    labels_arr = np.asarray(labels)
    if labels_arr.ndim != 2:
        raise ValueError("labels must be a 2-D array")
    channel_arr = np.asarray(channel_image)
    if channel_arr.ndim not in (2, 3) or channel_arr.shape[:2] != labels_arr.shape:
        raise ValueError("channel_image shape must match labels")
    h, w = labels_arr.shape
    uniq = np.unique(labels_arr)
    ids = [int(v) for v in uniq if int(v) != 0]
    if not ids:
        return {}

    extractor = _dominant_signal_channel
    params = None
    hook = getattr(policy, "review_nuclei_settings", None)
    if callable(hook):
        params, hook_extractor = hook(config)
        if callable(hook_extractor):
            extractor = hook_extractor
    if params is None:
        params = _GenericReviewSettings(
            bg_radius=85,
            illum_floor=0.22,
            smooth_sigma=1.8,
            min_intensity=6.0,
            snr_threshold=3.8,
            channel_label="channel",
        )
    channel_label = str(getattr(params, "channel_label", "channel"))
    gray = extractor(channel_arr)
    bg, illum = estimate_background_and_illumination(gray, params.bg_radius)
    fg = np.maximum(gray - bg, 0.0)
    fg_corr = fg / np.clip(illum, params.illum_floor, 1.8)
    smooth = cv2.GaussianBlur(
        fg_corr, (0, 0), sigmaX=params.smooth_sigma, sigmaY=params.smooth_sigma
    )

    low = smooth[smooth <= np.percentile(smooth, 65)]
    med = float(np.median(low)) if low.size else 0.0
    mad = float(np.median(np.abs(low - med))) if low.size else 1.0
    sigma = max(1.4826 * mad, 0.75)
    threshold = max(
        params.min_intensity, med + params.snr_threshold * sigma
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
                f"Possible artificial split ({channel_label}): the weak nucleus "
                f"(max {peak:.1f} vs threshold {threshold:.1f}) has no "
                f"independent peak next to neighbor #{best_neighbor} "
                f"(max {nb_peak:.1f}; shared border {shared_max:.1f}); "
                f"possible false positive or adjacent faint nucleus."
            )
        elif weak_core:
            reasons[lab] = (
                f"Faint nucleus in {channel_label}: max {peak:.1f} barely above threshold "
                f"{threshold:.1f} ({(peak - threshold) / sigma:.1f}σ) and "
                f"+{peak - shell:.1f} above the background ring "
                f"({shell:.1f}); possible false positive or truly faint nucleus."
            )
    return reasons
