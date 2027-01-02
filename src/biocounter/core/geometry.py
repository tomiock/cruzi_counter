"""Pure polygon, raster and label-map geometry helpers."""

from __future__ import annotations

import math
from typing import Any, Iterable, Optional, Sequence

import cv2
import numpy as np

MAX_VERTICES = 14
_MIN_AREA_PX = 0.5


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


def polygon_area(points: Sequence[tuple[float, float]]) -> float:
    """Return the absolute polygon area."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        return 0.0
    return float(_area(arr))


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


def _hull_reach(rows: list[int], cols: list[int]) -> int:
    """Sum, over every row spanned, of the last pixel column inside the right hull.

    ``cols`` is the last pixel of each occupied row. The hull is that of each
    pixel's four edge midpoints (scikit-image's definition), in doubled
    coordinates so that every step is exact integer arithmetic.
    """
    ys: list[int] = []
    xs: list[int] = []
    for row, col in zip(rows, cols):
        y, x = 2 * row, 2 * col
        if ys and ys[-1] == y - 1:
            xs[-1] = max(xs[-1], x)
        else:
            ys.append(y - 1)
            xs.append(x)
        ys += (y, y + 1)
        xs += (x + 1, x)
    hull: list[tuple[int, int]] = []
    for y, x in zip(ys, xs):
        while len(hull) >= 2:
            (y0, x0), (y1, x1) = hull[-2], hull[-1]
            if (x - x0) * (y1 - y0) < (x1 - x0) * (y - y0):
                break
            hull.pop()
        hull.append((y, x))
    total = 0
    edge = 0
    for y in range(2 * rows[0], 2 * rows[-1] + 1, 2):
        while hull[edge + 1][0] < y:
            edge += 1
        (y0, x0), (y1, x1) = hull[edge], hull[edge + 1]
        total += (x0 * (y1 - y0) + (x1 - x0) * (y - y0)) // (2 * (y1 - y0))
    return total


def region_solidity(mask: np.ndarray, area: float) -> float:
    """``regionprops`` solidity of a non-empty 2-D region crop, without Qhull.

    Same value as scikit-image (``area / convex hull pixels``), which rasterises
    a Qhull hull per region and dominates detection time.
    """
    rows = np.flatnonzero(mask.any(axis=1))
    first = mask[rows].argmax(axis=1)
    last = mask.shape[1] - 1 - mask[rows, ::-1].argmax(axis=1)
    row_list = rows.tolist()
    hull_area = (
        _hull_reach(row_list, last.tolist())
        + _hull_reach(row_list, (-first).tolist())
        + row_list[-1]
        - row_list[0]
        + 1
    )
    return float(area) / hull_area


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
    if 3 <= len(poly) <= limit and _area(poly) >= _MIN_AREA_PX and _is_simple(poly):
        return poly
    return None


def _simplify_dp(smoothed: np.ndarray, limit: int, r_eq: float) -> np.ndarray:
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
    """Simplify an OpenCV contour to at most ``max_vertices`` meaningful corners."""
    limit = max(3, int(max_vertices))
    pts = _as_points(contour)
    area0 = _area(pts)
    if not np.isfinite(area0) or area0 < _MIN_AREA_PX:
        raise ValueError("contour is degenerate (area too small)")
    if len(pts) <= limit and _is_simple(pts):
        return pts.reshape(-1, 1, 2).astype(np.float32)
    perimeter = float(cv2.arcLength(pts.reshape(-1, 1, 2).astype(np.float32), True))
    r_eq = math.sqrt(area0 / math.pi)
    if perimeter <= 0.0:
        raise ValueError("contour is degenerate (zero perimeter)")
    step = min(2.0, max(0.75, perimeter / 400.0))
    count = int(max(24, min(720, round(perimeter / step))))
    samples = _resample_uniform(pts, count)
    sigma_px = min(7.0, max(2.0, 0.12 * r_eq))
    smoothed = _smooth_closed(samples, sigma_px * count / perimeter)
    poly = _simplify_dp(smoothed, limit, r_eq)
    return poly.reshape(-1, 1, 2).astype(np.float32)


def mask_to_runs(mask: np.ndarray) -> tuple[tuple[int, int, int], ...]:
    """Encode a 2D boolean mask as sorted horizontal (row, start, end) runs."""
    arr = np.asarray(mask, dtype=bool)
    if arr.ndim != 2:
        raise ValueError("mask must be a 2-D array")
    runs: list[tuple[int, int, int]] = []
    for row in range(arr.shape[0]):
        padded = np.concatenate(([False], arr[row], [False]))
        changes = np.flatnonzero(padded[1:] != padded[:-1])
        for start, end in zip(changes[0::2], changes[1::2]):
            runs.append((row, int(start), int(end)))
    return tuple(runs)


def rasterize_host_labels(
    hosts: Iterable[Any],
    border_hosts: Optional[Iterable[Any]] = None,
    image_shape: Optional[tuple[int, int]] = None,
    *,
    min_border_area: int = 0,
    min_border_solidity: float = 0.0,
    max_border_radius: Optional[float] = None,
) -> Optional[np.ndarray]:
    """Deterministic host label raster using contours or equivalent-radius disks."""
    if image_shape is None:
        return None
    h, w = int(image_shape[0]), int(image_shape[1])
    labels = np.zeros((h, w), dtype=np.int32)

    def _draw(item: Any, radius: float) -> None:
        contour = getattr(item, "contour_xy", None)
        if contour is not None and len(contour) >= 3:
            pts = np.round(np.asarray(contour, dtype=np.float32)).astype(np.int32)
            cv2.fillPoly(labels, [pts.reshape(-1, 1, 2)], int(item.id))
        else:
            cv2.circle(
                labels,
                (int(round(item.x)), int(round(item.y))),
                max(1, int(round(radius))),
                int(item.id),
                thickness=-1,
            )

    for blocker in border_hosts or []:
        if int(blocker.area) < int(min_border_area):
            continue
        if float(blocker.solidity) < float(min_border_solidity):
            continue
        radius = float(blocker.equiv_radius)
        if max_border_radius is not None:
            radius = min(radius, float(max_border_radius))
        _draw(blocker, radius)
    for host in hosts:
        _draw(host, float(host.equiv_radius))
    return labels


def rasterize_nuclei_labels(
    nuclei: Iterable[Any],
    border_hosts: Optional[Iterable[Any]] = None,
    image_shape: Optional[tuple[int, int]] = None,
    config: Any = None,
) -> Optional[np.ndarray]:
    """Rasterize hosts, applying profile-supplied border-blocker thresholds."""
    values: dict[str, Any] = {}
    if config is not None:
        if isinstance(config, dict):
            values = config
        elif hasattr(config, "to_dict"):
            values = config.to_dict()

    def _value(key: str, default: Any) -> Any:
        if key in values:
            return values[key]
        return getattr(config, key, default) if config is not None else default

    return rasterize_host_labels(
        nuclei,
        border_hosts,
        image_shape,
        min_border_area=int(_value("border_blocker_min_area", 0)),
        min_border_solidity=float(_value("nuclei_min_solidity", 0.0)),
        max_border_radius=float(_value("border_blocker_max_radius_px", 0.0))
        or None,
    )


def signed_polygon_area(
    points: Sequence[tuple[float, float]] | np.ndarray,
) -> float:
    """Return the signed polygon area."""
    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 3 and arr.shape[1:] == (1, 2):
        arr = arr.reshape(-1, 2)
    if arr.ndim != 2 or arr.shape[1] != 2 or len(arr) < 3:
        return 0.0
    return float(_shoelace(arr))


def orient(
    a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]
) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def on_segment(
    a: tuple[float, float], b: tuple[float, float], p: tuple[float, float]
) -> bool:
    eps = 1e-9
    return (
        min(a[0], b[0]) - eps <= p[0] <= max(a[0], b[0]) + eps
        and min(a[1], b[1]) - eps <= p[1] <= max(a[1], b[1]) + eps
    )


def segments_intersect(
    a: tuple[float, float],
    b: tuple[float, float],
    c: tuple[float, float],
    d: tuple[float, float],
) -> bool:
    eps = 1e-9
    o1 = orient(a, b, c)
    o2 = orient(a, b, d)
    o3 = orient(c, d, a)
    o4 = orient(c, d, b)
    if ((o1 > eps and o2 < -eps) or (o1 < -eps and o2 > eps)) and (
        (o3 > eps and o4 < -eps) or (o3 < -eps and o4 > eps)
    ):
        return True
    if abs(o1) <= eps and on_segment(a, b, c):
        return True
    if abs(o2) <= eps and on_segment(a, b, d):
        return True
    if abs(o3) <= eps and on_segment(c, d, a):
        return True
    if abs(o4) <= eps and on_segment(c, d, b):
        return True
    return False


def point_in_polygon(x: float, y: float, pts: Sequence[tuple[float, float]]) -> bool:
    n = len(pts)
    if n < 3:
        return False
    for i in range(n):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % n]
        if abs(orient((ax, ay), (bx, by), (x, y))) <= 1e-9:
            if (
                min(ax, bx) - 1e-9 <= x <= max(ax, bx) + 1e-9
                and min(ay, by) - 1e-9 <= y <= max(ay, by) + 1e-9
            ):
                return True
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = pts[i]
        xj, yj = pts[j]
        if (yi > y) != (yj > y):
            x_cross = (xj - xi) * (y - yi) / (yj - yi) + xi
            if x < x_cross:
                inside = not inside
        j = i
    return inside


def field_shape(result: Any) -> Optional[tuple[int, int]]:
    shape = getattr(result, "image_shape", None)
    if isinstance(shape, tuple) and len(shape) == 2:
        height, width = int(shape[0]), int(shape[1])
        if height > 0 and width > 0:
            return height, width
    height = int(getattr(result, "image_height", 0) or 0)
    width = int(getattr(result, "image_width", 0) or 0)
    if height > 0 and width > 0:
        return height, width
    labels = getattr(result, "host_labels", None)
    if labels is None:
        labels = getattr(result, "nuclei_labels", None)
    if labels is not None:
        array = np.asarray(labels)
        if array.ndim == 2:
            return int(array.shape[0]), int(array.shape[1])
    return None


def rasterize_polygon_crop(
    points: Any, shape: tuple[int, int]
) -> Optional[tuple[np.ndarray, int, int]]:
    """Rasterize within the image using the contour editor's fixed-point grid."""
    height, width = int(shape[0]), int(shape[1])
    if height <= 0 or width <= 0:
        return None
    pts = np.asarray(points, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[0] < 3 or pts.shape[1] != 2:
        return None
    xs = pts[:, 0]
    ys = pts[:, 1]
    if not np.all(np.isfinite(pts)) or np.max(np.abs(pts)) > (2**31 - 1) / 256:
        return None
    x0 = max(0, int(math.floor(float(xs.min()))))
    x1 = min(width, int(math.ceil(float(xs.max()))) + 1)
    y0 = max(0, int(math.floor(float(ys.min()))))
    y1 = min(height, int(math.ceil(float(ys.max()))) + 1)
    if x0 >= x1 or y0 >= y1:
        return None
    fixed = np.rint(pts * 256)
    fixed -= (x0 * 256, y0 * 256)
    if fixed.min() < -(2**31) or fixed.max() >= 2**31:
        return None
    crop = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
    try:
        cv2.fillPoly(
            crop,
            [fixed.astype(np.int32).reshape(-1, 1, 2)],
            1,
            shift=8,
        )
    except cv2.error:
        return None
    return crop != 0, x0, y0


def edge_distance(x: float, y: float, width: int, height: int) -> float:
    return float(min(x, y, (width - 1) - x, (height - 1) - y))


def center_in_region(
    region: Optional[np.ndarray], x: float, y: float, height: int, width: int
) -> bool:
    if region is None:
        return True
    cx = int(round(float(x)))
    cy = int(round(float(y)))
    return 0 <= cy < height and 0 <= cx < width and bool(region[cy, cx])
