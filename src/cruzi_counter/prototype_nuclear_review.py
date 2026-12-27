"""Disposable Qt prototype: compact nucleus polygons and CH1 photometric review.

Owned module for the prototype only.  It never touches production detections,
counts or masks: ``compact_polygon`` only re-samples an incoming contour and
``review_nuclei`` only reads ``ch1_rgb``/``labels`` and returns advisory
English reason strings keyed by existing label id.  The exact production raster
label stays outside this module; nothing here writes, redetects or re-splits.
"""

from __future__ import annotations

import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from .config import DetectionConfig
from .io_utils import extract_dominant_channel
from .nuclei import _estimate_background_and_illumination

MAX_VERTICES = 14
_MIN_AREA_PX = 0.5


# ---------------------------------------------------------------------------
# compact_polygon
# ---------------------------------------------------------------------------

def _as_points(contour: np.ndarray) -> np.ndarray:
    arr = np.asarray(contour, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[1] != 1 or arr.shape[2] != 2:
        raise ValueError("contour must be an OpenCV contour of shape (N, 1, 2)")
    if arr.shape[0] < 3:
        raise ValueError("contour needs at least 3 points")
    if not np.isfinite(arr).all():
        raise ValueError("contour contains non-finite coordinates")
    pts = arr[:, 0, :].copy()
    if (
        len(pts) > 3
        and math.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1]) < 1e-9
    ):
        pts = pts[:-1]
    if len(pts) > 3:
        keep = np.ones(len(pts), dtype=bool)
        d = np.hypot(
            np.diff(pts[:, 0], append=pts[0, 0]),
            np.diff(pts[:, 1], append=pts[0, 1]),
        )
        keep[1:] = d[:-1] > 1e-9
        keep[0] = d[-1] > 1e-9
        if keep.any():
            pts = pts[keep]
    if len(pts) < 3:
        raise ValueError("contour needs at least 3 distinct points")
    return pts


def _shoelace(pts: np.ndarray) -> float:
    x = pts[:, 0]
    y = pts[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(np.roll(x, -1), y))


def _area(pts: np.ndarray) -> float:
    return abs(_shoelace(pts))


def _segments_intersect(p1, p2, p3, p4) -> bool:
    def cross(o, a, b):
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    d1 = cross(p3, p4, p1)
    d2 = cross(p3, p4, p2)
    d3 = cross(p1, p2, p3)
    d4 = cross(p1, p2, p4)
    return ((d1 > 0) != (d2 > 0)) and ((d3 > 0) != (d4 > 0))


def _is_simple(pts: np.ndarray) -> bool:
    n = len(pts)
    if n < 3:
        return False
    seg = [(pts[i], pts[(i + 1) % n]) for i in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            if j == (i + 1) % n or (j + 1) % n == i:
                continue
            if _segments_intersect(seg[i][0], seg[i][1], seg[j][0], seg[j][1]):
                return False
    return True


def _resample_uniform(pts: np.ndarray, target_count: int) -> np.ndarray:
    closed = np.vstack([pts, pts[:1]])
    seglen = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    cum = np.concatenate([[0.0], np.cumsum(seglen)])
    total = float(cum[-1])
    if total <= 0.0:
        return pts.copy()
    targets = np.linspace(0.0, total, target_count, endpoint=False)
    x = np.interp(targets, cum, closed[:, 0])
    y = np.interp(targets, cum, closed[:, 1])
    return np.stack([x, y], axis=1)


def _smooth_closed(pts: np.ndarray, sigma: float) -> np.ndarray:
    n = len(pts)
    if sigma <= 1e-9 or n < 4:
        return pts.copy()
    half = min(int(math.ceil(3.0 * sigma)), (n - 1) // 2)
    if half < 1:
        return pts.copy()
    k = 2 * half + 1
    kernel = np.exp(-0.5 * ((np.arange(k) - half) / sigma) ** 2)
    kernel /= kernel.sum()
    xpad = np.concatenate([pts[-half:, 0], pts[:, 0], pts[:half, 0]])
    ypad = np.concatenate([pts[-half:, 1], pts[:, 1], pts[:half, 1]])
    xsm = np.convolve(xpad, kernel, mode="valid")
    ysm = np.convolve(ypad, kernel, mode="valid")
    return np.stack([xsm, ysm], axis=1)


def _dedupe_close(pts: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    if len(pts) < 4:
        return pts.copy()
    d = np.hypot(
        np.diff(pts[:, 0], append=pts[0, 0]),
        np.diff(pts[:, 1], append=pts[0, 1]),
    )
    keep = np.ones(len(pts), dtype=bool)
    keep[1:] = d[:-1] > tol
    keep[0] = d[-1] > tol
    out = pts[keep]
    return out if len(out) >= 3 else pts.copy()


def _polar_fallback(points: np.ndarray, limit: int) -> np.ndarray:
    """Guaranteed-simple angular sampling at equal angular bins around centroid."""
    c = points.mean(axis=0)
    ang = np.arctan2(points[:, 1] - c[1], points[:, 0] - c[0])
    bins = np.floor((ang + math.pi) / (2.0 * math.pi) * limit).astype(int) % limit
    dist = np.hypot(points[:, 0] - c[0], points[:, 1] - c[1])
    chosen = []
    for b in range(limit):
        idx = np.where(bins == b)[0]
        if idx.size:
            chosen.append(points[idx[int(np.argmax(dist[idx]))]])
    if len(chosen) >= 3:
        out = np.asarray(chosen, dtype=np.float64)
        if _area(out) >= _MIN_AREA_PX and _is_simple(out):
            return out
    # Last resort: the triangle spanned by the farthest spread of samples.
    step = max(1, len(points) // 12)
    probe = points[::step]
    best = None
    best_area = 0.0
    for i in range(len(probe)):
        for j in range(i + 1, len(probe)):
            for k in range(j + 1, len(probe)):
                tri = probe[[i, j, k]]
                a = _area(tri)
                if a > best_area:
                    best_area = a
                    best = tri
    return best if best is not None else points[:3]


def _try_dp(contour: np.ndarray, eps: float, limit: int) -> np.ndarray | None:
    approx = cv2.approxPolyDP(contour, eps, True)
    if not (3 <= len(approx) <= limit):
        return None
    poly = _dedupe_close(approx.reshape(-1, 2).astype(np.float64))
    if (
        3 <= len(poly) <= limit
        and _area(poly) >= _MIN_AREA_PX
        and _is_simple(poly)
    ):
        return poly
    return None


def _simplify_dp(smoothed: np.ndarray, limit: int, r_eq: float) -> np.ndarray:
    """Keep broad bends, not every deviation from the smoothed boundary."""
    contour = smoothed.reshape(-1, 1, 2).astype(np.float32)
    eps = max(1.5, 0.045 * r_eq)
    eps_max = max(3.0, 0.35 * r_eq)
    prev_eps = eps
    found = None
    found_eps = eps
    while eps <= eps_max:
        poly = _try_dp(contour, eps, limit)
        if poly is not None:
            found = poly
            found_eps = eps
            break
        if eps >= eps_max:
            break
        prev_eps = eps
        eps = min(eps_max, eps * 1.12 + 0.05)
    if found is None:
        return _polar_fallback(smoothed, limit)
    # Refine toward the smallest tolerance that still fits, so the polygon uses
    # the vertex budget for fidelity instead of jumping to a coarser shape.
    lo, hi = prev_eps, found_eps
    for _ in range(8 if lo < hi else 0):
        mid = 0.5 * (lo + hi)
        poly = _try_dp(contour, mid, limit)
        if poly is not None:
            found = poly
            hi = mid
        else:
            lo = mid
    return found


def compact_polygon(
    contour: np.ndarray,
    max_vertices: int = MAX_VERTICES,
) -> np.ndarray:
    """Simplify an OpenCV contour to at most ``max_vertices`` meaningful corners.

    The contour is resampled at regular intervals, smoothed in image pixels
    to remove small notches, and simplified with Douglas-Peucker to fit the
    vertex budget while remaining simple and non-degenerate.  Concavities are
    kept: no convex hull or ellipse fit.  Returns ``(M, 1, 2)`` float32,
    implicitly closed, ``3 <= M <= max_vertices``.
    """
    limit = max(3, int(max_vertices))
    pts = _as_points(contour)
    area0 = _area(pts)
    if not np.isfinite(area0) or area0 < _MIN_AREA_PX:
        raise ValueError("contour is degenerate (area too small)")
    if len(pts) <= limit and _is_simple(pts):
        # Already compact and simple (e.g. edited polygon or tiny block
        # outline): keep its corners verbatim instead of re-smoothing them.
        return pts.reshape(-1, 1, 2).astype(np.float32)

    perimeter = float(cv2.arcLength(pts.reshape(-1, 1, 2).astype(np.float32), True))
    r_eq = math.sqrt(area0 / math.pi)
    if perimeter <= 0.0:
        raise ValueError("contour is degenerate (zero perimeter)")
    # Use arclength spacing so the smoothing scale is in image pixels, not
    # raster steps. Proportional smoothing keeps larger nuclei from using their
    # whole edit budget on short, noisy notches.
    step = min(2.0, max(0.75, perimeter / 400.0))
    count = int(max(24, min(720, round(perimeter / step))))
    samples = _resample_uniform(pts, count)
    sigma_px = min(7.0, max(2.0, 0.12 * r_eq))
    smoothed = _smooth_closed(samples, sigma_px * count / perimeter)
    poly = _simplify_dp(smoothed, limit, r_eq)
    return poly.reshape(-1, 1, 2).astype(np.float32)


# ---------------------------------------------------------------------------
# review_nuclei
# ---------------------------------------------------------------------------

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
    cfg = DetectionConfig()
    bg, illum = _estimate_background_and_illumination(gray, cfg.nuclei_bg_radius)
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
