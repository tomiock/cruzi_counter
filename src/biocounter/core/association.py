"""Generic host/target association engine (no profile vocabulary)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Callable, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree
from skimage.measure import regionprops

from .geometry import region_solidity
from .models import (
    Geometry,
    HostObject,
    StageDiagnostics,
    TargetObject,
)


@dataclass(frozen=True)
class AssociationParams:
    """Explicit parameters for the profile-agnostic association engine."""

    max_distance: float
    reference_radius: float
    scale_min: float
    scale_max: float
    border_reference_edge: float
    border_fallback: float
    border_min_area: int
    border_min_solidity: float
    border_max_radius: float
    require_near_host: bool
    assigned_class: str
    unassigned_class: str
    skip_classes: tuple[str, ...] = ()
    manual_unassign_classes: tuple[str, ...] = ()
    fallback_warning: Optional[str] = None
    uncertain_reason: Optional[str] = None
    fallback_mode: str = "geometric_fallback_no_reference"
    fallback_eval_state: str = "fallback_geometric_unknown"
    primary_mode: str = "primary_edge_reference"
    fallback_all_mode: str = "fallback_all_linked"
    cluster_max_gap_px: float = 8.0
    cluster_max_span_px: float = 120.0
    cluster_tie_tolerance_px: float = 5.0


def _valid_contour(contour_xy: Optional[list[tuple[float, float]]]) -> Optional[np.ndarray]:
    if contour_xy is None or len(contour_xy) < 3:
        return None
    arr = np.asarray(contour_xy, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 2:
        return None
    return arr


def _point_to_segments_distance(
    px: float, py: float, poly: np.ndarray
) -> float:
    p = np.array([px, py], dtype=np.float64)
    a = poly
    b = np.roll(poly, -1, axis=0)
    ab = b - a
    denom = np.sum(ab * ab, axis=1)
    t = np.where(denom > 0.0, np.sum((p - a) * ab, axis=1) / np.where(denom > 0.0, denom, 1.0), 0.0)
    t = np.clip(t, 0.0, 1.0)
    proj = a + t[:, None] * ab
    diff = proj - p
    dists = np.hypot(diff[:, 0], diff[:, 1])
    return float(np.min(dists))


def _point_to_polygon_distance(px: float, py: float, poly: np.ndarray) -> float:
    poly32 = poly.astype(np.float32).reshape(-1, 1, 2)
    if cv2.pointPolygonTest(poly32, (float(px), float(py)), False) >= 0:
        return 0.0
    return _point_to_segments_distance(px, py, poly)


def _segments_intersect(
    p1: np.ndarray, p2: np.ndarray, q1: np.ndarray, q2: np.ndarray
) -> bool:
    def _orient(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> float:
        return float((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))

    o1 = _orient(p1, p2, q1)
    o2 = _orient(p1, p2, q2)
    o3 = _orient(q1, q2, p1)
    o4 = _orient(q1, q2, p2)
    if (o1 > 0) != (o2 > 0) and (o3 > 0) != (o4 > 0):
        return True
    return False


def _polygon_to_polygon_distance(poly_a: np.ndarray, poly_b: np.ndarray) -> float:
    poly_b32 = poly_b.astype(np.float32).reshape(-1, 1, 2)
    for pt in poly_a:
        if cv2.pointPolygonTest(poly_b32, (float(pt[0]), float(pt[1])), False) >= 0:
            return 0.0
    poly_a32 = poly_a.astype(np.float32).reshape(-1, 1, 2)
    for pt in poly_b:
        if cv2.pointPolygonTest(poly_a32, (float(pt[0]), float(pt[1])), False) >= 0:
            return 0.0
    n_a = len(poly_a)
    n_b = len(poly_b)
    for i in range(n_a):
        p1, p2 = poly_a[i], poly_a[(i + 1) % n_a]
        for j in range(n_b):
            if _segments_intersect(p1, p2, poly_b[j], poly_b[(j + 1) % n_b]):
                return 0.0
    best = float("inf")
    for pt in poly_a:
        best = min(best, _point_to_segments_distance(float(pt[0]), float(pt[1]), poly_b))
    for pt in poly_b:
        best = min(best, _point_to_segments_distance(float(pt[0]), float(pt[1]), poly_a))
    return max(0.0, float(best))


# Footprint radius of a hand-placed target, which is a point with no measured
# area.  ponytail: fixed pixels; derive from detected sizes if scales diverge.
POINT_TARGET_RADIUS_PX = 5.0


def _footprint_radius(target: TargetObject) -> float:
    if target.geometry.area > 0:
        return float(target.equiv_radius)
    return POINT_TARGET_RADIUS_PX


def target_footprint_gap(a: TargetObject, b: TargetObject) -> float:
    """Border-to-border gap between two targets (contour if present, else radius)."""
    poly_a = _valid_contour(a.contour_xy)
    poly_b = _valid_contour(b.contour_xy)
    if poly_a is not None and poly_b is not None:
        return _polygon_to_polygon_distance(poly_a, poly_b)
    if poly_a is not None:
        return max(0.0, _point_to_polygon_distance(b.x, b.y, poly_a) - _footprint_radius(b))
    if poly_b is not None:
        return max(0.0, _point_to_polygon_distance(a.x, a.y, poly_b) - _footprint_radius(a))
    return max(
        0.0,
        float(np.hypot(a.x - b.x, a.y - b.y))
        - (_footprint_radius(a) + _footprint_radius(b)),
    )


def _extent(x: float, y: float, radius: float, contour_xy) -> float:
    """Radius of a disc around ``(x, y)`` holding the whole footprint."""
    poly = _valid_contour(contour_xy)
    if poly is None:
        return float(radius)
    return max(float(radius), float(np.hypot(poly[:, 0] - x, poly[:, 1] - y).max()))


def target_to_host_gap(
    target: TargetObject,
    host: HostObject,
    border_cap: Optional[float] = None,
) -> float:
    """Border-to-border gap between a target footprint and a host footprint."""
    host_r = (
        min(float(host.equiv_radius), float(border_cap))
        if (host.id < 0 and border_cap is not None)
        else float(host.equiv_radius)
    )
    poly_t = _valid_contour(target.contour_xy)
    poly_h = _valid_contour(host.contour_xy)
    if poly_t is not None and poly_h is not None:
        return _polygon_to_polygon_distance(poly_t, poly_h)
    if poly_t is not None:
        return max(0.0, _point_to_polygon_distance(host.x, host.y, poly_t) - host_r)
    if poly_h is not None:
        return max(0.0, _point_to_polygon_distance(target.x, target.y, poly_h) - float(target.equiv_radius))
    return max(
        0.0,
        float(np.hypot(target.x - host.x, target.y - host.y))
        - (float(target.equiv_radius) + host_r),
    )


def group_spatial_clusters(
    targets: list[TargetObject],
    params: AssociationParams,
    *,
    scale: float = 1.0,
    excluded_target_ids: Optional[frozenset[int]] = None,
    pinned_target_ids: Optional[frozenset[int]] = None,
) -> tuple[list[list[TargetObject]], list[TargetObject]]:
    """Group eligible non-flagellated assigned-class targets into spatial clusters.

    Membership is geometric.  A member that is manual or listed in
    ``pinned_target_ids`` fixes its component's owner, so a pinned component
    never merges with a member currently owned by a different host.

    Returns ``(clusters, singletons)`` where each cluster has size >= 2.
    Deterministic and idempotent: never mutates targets or persists cluster IDs.
    """
    excluded = excluded_target_ids or frozenset()
    pinned = pinned_target_ids or frozenset()
    eligible = sorted(
        (
            t
            for t in targets
            if not t.flagellated
            and t.class_id == params.assigned_class
            and t.id not in excluded
        ),
        key=lambda t: t.id,
    )
    n = len(eligible)
    if n == 0:
        return [], []

    max_gap = float(params.cluster_max_gap_px) * float(scale)
    max_span = float(params.cluster_max_span_px) * float(scale)

    # Only pairs whose bounding discs are within ``max_gap`` can be linked.
    reach = max_gap + 2.0 * max(
        _extent(t.x, t.y, _footprint_radius(t), t.contour_xy) for t in eligible
    )
    pairs = cKDTree([(t.x, t.y) for t in eligible]).query_pairs(reach + 1e-6)
    edges: list[tuple[float, int, int, int, int]] = []
    for i, j in pairs:
        gap = target_footprint_gap(eligible[i], eligible[j])
        if gap <= max_gap:
            edges.append((gap, eligible[i].id, eligible[j].id, i, j))
    edges.sort(key=lambda e: (e[0], e[1], e[2]))

    parent = list(range(n))
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    hosts_of: list[set[int]] = [
        set() if t.host_id is None else {t.host_id} for t in eligible
    ]
    pin_of: list[Optional[int]] = [
        t.host_id if t.manual or t.id in pinned else None for t in eligible
    ]

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for _, _, _, i, j in edges:
        ri, rj = _find(i), _find(j)
        if ri == rj:
            continue
        pin_i, pin_j = pin_of[ri], pin_of[rj]
        if (pin_i is not None and hosts_of[rj] - {pin_i}) or (
            pin_j is not None and hosts_of[ri] - {pin_j}
        ):
            continue
        comp_i = members[ri]
        comp_j = members[rj]
        too_wide = False
        for a_idx in comp_i:
            ta = eligible[a_idx]
            for b_idx in comp_j:
                tb = eligible[b_idx]
                if float(np.hypot(ta.x - tb.x, ta.y - tb.y)) > max_span:
                    too_wide = True
                    break
            if too_wide:
                break
        if too_wide:
            continue
        if ri > rj:
            ri, rj = rj, ri
        parent[rj] = ri
        members[ri].extend(members.pop(rj))
        hosts_of[ri] |= hosts_of[rj]
        pin_of[ri] = pin_i if pin_i is not None else pin_j

    clusters: list[list[TargetObject]] = []
    singletons: list[TargetObject] = []
    for comp_indices in members.values():
        group = sorted((eligible[idx] for idx in comp_indices), key=lambda t: t.id)
        if len(group) >= 2:
            clusters.append(group)
        else:
            singletons.append(group[0])
    clusters.sort(key=lambda g: g[0].id)
    singletons.sort(key=lambda t: t.id)
    return clusters, singletons


def distance_to_host_boundary(x: float, y: float, host: HostObject) -> float:
    """Distance from a point to the host's estimated circular boundary."""
    return max(0.0, float(np.hypot(x - host.x, y - host.y)) - host.equiv_radius)


def effective_border_state(host: HostObject) -> str:
    """Resolve explicit border_state, keeping legacy payloads compatible."""
    if host.border_state in ("in", "out"):
        return host.border_state
    if host.id < 0 or host.touches_border:
        return "out"
    return "in"


def field_scale(hosts: list[HostObject], params: AssociationParams) -> float:
    """Deterministic field scale from the median accepted host radius."""
    radii = sorted(
        float(h.equiv_radius)
        for h in hosts
        if h.id > 0 and float(h.equiv_radius) > 0.0
    )
    if not radii:
        return 1.0
    median_radius = float(np.median(np.asarray(radii, dtype=np.float64)))
    reference = max(float(params.reference_radius), 1e-6)
    return float(
        np.clip(
            median_radius / reference,
            float(params.scale_min),
            float(params.scale_max),
        )
    )


def effective_max_distance(hosts: list[HostObject], params: AssociationParams) -> float:
    return float(params.max_distance * field_scale(hosts, params))


def _edge_dist(x: float, y: float, width: int, height: int) -> float:
    return float(min(x, y, (width - 1) - x, (height - 1) - y))


# ponytail: one slot per computation, so only the last field is remembered
# (~4 arrays of image size); key by field if switching ever shows up in timings.
_LAST: dict[str, tuple[np.ndarray, Any]] = {}


def _remembered(slot: str, array: np.ndarray, compute: Callable[[np.ndarray], Any]) -> Any:
    """``compute(array)``, reused while ``array`` is equal (parasite-only edits).

    Compares contents, not identity. Callers must not mutate the returned value.
    """
    hit = _LAST.get(slot)
    if hit is not None and np.array_equal(hit[0], array):
        return hit[1]
    value = compute(array)
    _LAST[slot] = (array.copy(), value)
    return value


def _border_regions(
    mask: np.ndarray,
) -> tuple[np.ndarray, list[tuple[float, float, int, int, float]]]:
    """Components of ``mask`` as ``(cy, cx, label, area, solidity)``, top-left first."""
    cc_labels, _ = ndi.label(mask, structure=np.ones((3, 3), dtype=int))
    regions = sorted(
        (float(p.centroid[0]), float(p.centroid[1]), int(p.label), int(p.area), region_solidity(p.image, p.area))
        for p in regionprops(cc_labels)
    )
    return cc_labels, regions


def _background_edt(owner_labels: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    return ndi.distance_transform_edt(owner_labels == 0, return_indices=True)


def _prepare_owner_labels(
    hosts: list[HostObject],
    border_hosts: Optional[list[HostObject]],
    host_labels: Optional[np.ndarray],
    params: AssociationParams,
) -> tuple[Optional[np.ndarray], list[HostObject]]:
    """Return owner label map (positive accepted, negative qualifying borders)."""
    if host_labels is None:
        owned: list[HostObject] = []
        for blocker in border_hosts or []:
            if blocker.area < params.border_min_area:
                continue
            if blocker.solidity < params.border_min_solidity:
                continue
            if blocker.equiv_radius > params.border_max_radius:
                measurements = dict(blocker.measurements)
                if blocker.membrane_unknown:
                    measurements["membrane_unknown"] = 1.0
                blocker = HostObject(
                    id=blocker.id,
                    geometry=Geometry(
                        x=blocker.x,
                        y=blocker.y,
                        area=blocker.area,
                        solidity=blocker.solidity,
                        equiv_radius=float(params.border_max_radius),
                        contour_xy=blocker.contour_xy,
                        mean_intensity=blocker.mean_intensity,
                    ),
                    class_id=blocker.class_id,
                    touches_border=blocker.touches_border,
                    manual=blocker.manual,
                    border_state=blocker.border_state,
                    uncertainty_reason=blocker.uncertainty_reason,
                    measurements=measurements,
                )
            owned.append(blocker)
        return None, owned

    labels = np.asarray(host_labels, dtype=np.int32)
    if any(h.contour_xy is not None for h in hosts):
        labels = labels.copy()
        for host in hosts:
            if host.contour_xy is not None:
                labels[labels == host.id] = 0
        for host in hosts:
            if host.contour_xy is not None and len(host.contour_xy) >= 3:
                pts = np.round(np.asarray(host.contour_xy, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(labels, [pts.reshape(-1, 1, 2)], int(host.id))

    border_mask = labels < 0
    owned_borders: list[HostObject] = []
    if not np.any(border_mask):
        return labels, owned_borders

    cc_labels, regions = _remembered("border", border_mask, _border_regions)
    new_labels = labels.copy()
    new_labels[border_mask] = 0
    provided = list(border_hosts or [])
    reserved_ids = {b.id for b in provided if b.id < 0}
    used_ids: set[int] = set()
    for cy, cx, label, area, solidity in regions:
        if area < params.border_min_area or solidity < params.border_min_solidity:
            continue
        match = None
        for blocker in provided:
            if blocker.id in used_ids:
                continue
            if abs(blocker.x - cx) <= 2.0 and abs(blocker.y - cy) <= 2.0:
                match = blocker
                break
        raw_id = match.id if match is not None and match.id < 0 else -(len(used_ids) + 1)
        if match is None:
            while raw_id in used_ids or raw_id in reserved_ids:
                raw_id -= 1
        elif raw_id in used_ids:
            raw_id = -1
            while raw_id in used_ids or raw_id in reserved_ids:
                raw_id -= 1
        used_ids.add(raw_id)
        if match is None:
            blocker = HostObject(
                id=raw_id,
                geometry=Geometry(
                    x=float(cx),
                    y=float(cy),
                    area=area,
                    solidity=solidity,
                    equiv_radius=float(
                        min(np.sqrt(area / np.pi), params.border_max_radius)
                    ),
                    mean_intensity=0.0,
                ),
                touches_border=True,
                manual=False,
                border_state="out",
            )
        else:
            blocker = match
            if blocker.id != raw_id:
                blocker.id = raw_id
        owned_borders.append(blocker)
        new_labels[cc_labels == label] = raw_id
    provided_order = {id(blocker): index for index, blocker in enumerate(provided)}
    owned_borders.sort(key=lambda blocker: provided_order.get(id(blocker), len(provided)))
    return new_labels, owned_borders


def _reference_margin(
    hosts: list[HostObject],
    targets: list[TargetObject],
    params: AssociationParams,
    image_shape: Optional[tuple[int, int]],
    max_manual_distance: float,
) -> tuple[float, dict[str, Any], str, bool, Optional[str]]:
    """Compute image-local reference margin from pre-border accepted links."""
    accepted_by_id = {h.id: h for h in hosts if h.id > 0}
    distances: dict[int, list[float]] = {}
    for target in targets:
        if (
            target.class_id != params.assigned_class
            or target.count_state == "excluded_border"
        ):
            continue
        owner = target.host_id
        host = accepted_by_id.get(owner) if owner is not None else None
        if host is not None:
            distance = float(np.hypot(target.x - host.x, target.y - host.y))
            if target.manual and distance > max_manual_distance:
                continue
            distances.setdefault(owner, []).append(distance)

    width = height = None
    if image_shape is not None:
        height, width = int(image_shape[0]), int(image_shape[1])

    candidates: list[tuple[HostObject, float]] = []
    for host in sorted(hosts, key=lambda item: item.id):
        if host.id not in distances:
            continue
        max_dist = max(distances[host.id])
        candidates.append((host, max_dist))
    primary = [
        max_dist
        for host, max_dist in candidates
        if (width is None or height is None)
        or _edge_dist(host.x, host.y, width, height) >= params.border_reference_edge
    ]

    if not candidates:
        return (
            float(params.border_fallback),
            {
                "mode": params.fallback_mode,
                "n_cells": 0,
                "edge_threshold_px": float(params.border_fallback),
                "values": [],
            },
            params.fallback_eval_state,
            True,
            params.fallback_warning,
        )

    if primary:
        mode = params.primary_mode
        values = primary
        edge_threshold: Optional[float] = float(params.border_reference_edge)
    else:
        mode = params.fallback_all_mode
        values = [max_dist for _, max_dist in candidates]
        edge_threshold = None
    r_mem = round(float(np.mean(np.asarray(values, dtype=np.float64))), 4)
    return (
        r_mem,
        {
            "mode": mode,
            "n_cells": len(values),
            "edge_threshold_px": edge_threshold,
            "values": [round(float(v), 4) for v in values],
        },
        "ok",
        False,
        None,
    )


def _nearest_by_circle(
    px: float,
    py: float,
    hosts: list[HostObject],
    owned_borders: list[HostObject],
    border_cap: float,
) -> tuple[Optional[int], Optional[float], bool]:
    best_id: Optional[int] = None
    best_d = float("inf")
    is_border_owner = False
    for host in hosts:
        distance = distance_to_host_boundary(px, py, host)
        if distance < best_d:
            best_d = distance
            best_id = host.id
            is_border_owner = False
    for border in owned_borders:
        radius = min(float(border.equiv_radius), border_cap)
        distance = max(0.0, float(np.hypot(px - border.x, py - border.y)) - radius)
        if distance <= best_d:
            best_d = distance
            best_id = border.id
            is_border_owner = True
    if best_id is None:
        return None, None, False
    return best_id, float(best_d), is_border_owner


def _unit_candidate_hosts(
    hosts: list[HostObject],
    owned_borders: list[HostObject],
) -> list[HostObject]:
    cands = [h for h in hosts if h.id > 0]
    cands.extend(owned_borders)
    cands.sort(key=lambda h: h.id)
    return cands


def _unit_host_gap(
    members: list[TargetObject],
    host: HostObject,
    border_cap: float,
) -> float:
    best = float("inf")
    cap = border_cap if host.id < 0 else None
    for member in members:
        g = target_to_host_gap(member, host, border_cap=cap)
        if g < best:
            best = g
    return float(best)


def _host_discs(hosts: list[HostObject]) -> np.ndarray:
    """``(x, y, extent)`` per host, to skip hosts too far to own a unit."""
    return np.array(
        [
            (h.x, h.y, _extent(h.x, h.y, h.equiv_radius, h.contour_xy))
            for h in hosts
        ],
        dtype=np.float64,
    ).reshape(-1, 3)


def _unit_host_dists(
    members: list[TargetObject],
    hosts: list[HostObject],
    discs: np.ndarray,
    border_cap: float,
    limit: Optional[float],
) -> list[tuple[float, HostObject]]:
    """``(gap, host)`` for hosts within ``limit`` of the unit, nearest first."""
    near = hosts
    if limit is not None and hosts:
        xy = np.array([(m.x, m.y) for m in members], dtype=np.float64)
        member_extent = max(
            _extent(m.x, m.y, m.equiv_radius, m.contour_xy) for m in members
        )
        delta = discs[:, None, :2] - xy[None, :, :]
        lower = np.hypot(delta[..., 0], delta[..., 1]).min(axis=1) - discs[:, 2]
        near = [
            hosts[i] for i in np.flatnonzero(lower <= limit + member_extent + 1e-6)
        ]
    dists = []
    for host in near:
        d = _unit_host_gap(members, host, border_cap)
        if limit is None or d <= limit:
            dists.append((d, host))
    dists.sort(key=lambda item: (item[0], item[1].id))
    return dists


def _assign_cluster_units(
    clusters: list[list[TargetObject]],
    hosts: list[HostObject],
    owned_borders: list[HostObject],
    params: AssociationParams,
    scale: float,
    eff_max: float,
    counts: dict[str, int],
    owner_by_id: dict[int, HostObject],
    warnings: list[str],
) -> set[int]:
    """Assign whole spatial clusters (and Voronoi-split subgroups) to owners."""
    cand_hosts = _unit_candidate_hosts(hosts, owned_borders)
    discs = _host_discs(cand_hosts)
    limit = eff_max if params.require_near_host else None
    border_cap = float(params.border_max_radius)
    tie_tol = float(params.cluster_tie_tolerance_px) * float(scale)
    handled_ids: set[int] = set()

    def _set_member(target: TargetObject, owner: Optional[HostObject]) -> None:
        target.count_state = None
        target.uncertainty_reason = None
        target.membrane_unknown = False
        target.manual = False
        if owner is None:
            target.class_id = params.unassigned_class
            target.host_id = None
            target.distance_to_host = None
            return
        target.class_id = params.assigned_class
        target.host_id = owner.id
        if owner.id < 0:
            radius = min(float(owner.equiv_radius), border_cap)
            target.distance_to_host = max(
                0.0, float(np.hypot(target.x - owner.x, target.y - owner.y)) - radius
            )
        else:
            target.distance_to_host = distance_to_host_boundary(
                target.x, target.y, owner
            )

    for group in clusters:
        for target in group:
            handled_ids.add(target.id)
        # Grouping never mixes pins: at most one pinned owner per cluster.
        pin = next(
            (
                t.host_id
                for t in group
                if t.manual and t.host_id is not None and t.host_id in owner_by_id
            ),
            None,
        )
        if pin is not None:
            counts["n_clusters"] += 1
            counts["n_cluster_members"] += len(group)
            for target in group:
                keep_manual = target.manual and target.host_id == pin
                _set_member(target, owner_by_id[pin])
                target.manual = keep_manual
                target.in_cluster = True
            counts["n_border_owned" if pin < 0 else "n_assigned"] += len(group)
            continue
        dists = _unit_host_dists(group, cand_hosts, discs, border_cap, limit)
        if not dists:
            counts["n_orphan_clusters"] += 1
            counts["n_clusters"] += 1
            counts["n_cluster_members"] += len(group)
            for target in group:
                _set_member(target, None)
                target.in_cluster = True
            counts["n_out_of_range"] += len(group)
            continue

        d1, h1 = dists[0]
        split = len(dists) >= 2 and (dists[1][0] - d1) <= tie_tol
        if not split:
            counts["n_clusters"] += 1
            counts["n_cluster_members"] += len(group)
            for target in group:
                _set_member(target, h1)
                target.in_cluster = True
            if h1.id < 0:
                counts["n_border_owned"] += len(group)
            else:
                counts["n_assigned"] += len(group)
            continue

        counts["n_tied_clusters"] += 1
        counts["n_split_clusters"] += 1
        buckets: dict[int, list[TargetObject]] = {}
        for target in group:
            best_host: Optional[HostObject] = None
            best_d = float("inf")
            for _, host in dists:
                g = target_to_host_gap(
                    target, host, border_cap=border_cap if host.id < 0 else None
                )
                if best_host is None or g < best_d - 1e-12:
                    best_d = g
                    best_host = host
                elif abs(g - best_d) <= 1e-12:
                    counts["n_exact_ties"] += 1
                    chosen = host if host.id < best_host.id else best_host
                    warnings.append(
                        f"Target {target.id}: Exact Voronoi tie between hosts "
                        f"{best_host.id} and {host.id}; chose host {chosen.id}"
                    )
                    if host.id < best_host.id:
                        best_host = host
            assert best_host is not None
            buckets.setdefault(best_host.id, []).append(target)

        for hid, members in sorted(buckets.items()):
            owner = owner_by_id.get(hid)
            if owner is None:
                for target in members:
                    _set_member(target, None)
                counts["n_out_of_range"] += len(members)
                continue
            is_cluster_group = len(members) >= 2
            if is_cluster_group:
                counts["n_clusters"] += 1
                counts["n_cluster_members"] += len(members)
            for target in members:
                _set_member(target, owner)
                target.in_cluster = is_cluster_group
            if owner.id < 0:
                counts["n_border_owned"] += len(members)
            else:
                counts["n_assigned"] += len(members)

    return handled_ids

def _expand_split_families(
    targets: list[TargetObject],
    split_families: tuple[tuple[tuple[int, ...], ...], ...],
    params: AssociationParams,
    scale: float,
    excluded_target_ids: Optional[frozenset[int]] = None,
) -> tuple[
    list[list[list[TargetObject]]],
    list[list[TargetObject]],
    set[int],
]:
    """Build active manual family parts and attach nearby eligible new targets.

    Each eligible non-flagellated, non-manual, non-excluded target not already
    in any family joins the part containing the nearest member (border-to-border
    gap <= ``cluster_max_gap_px * scale``; ties broken by smallest member ID).
    Parts are never merged with each other. Returns the parts grouped by family,
    the flattened parts, and all active member IDs (including attachments).
    """
    if not split_families:
        return [], [], set()
    by_id = {t.id: t for t in targets}
    excluded = excluded_target_ids or frozenset()
    families: list[list[list[TargetObject]]] = []
    parts: list[list[TargetObject]] = []
    member_ids: set[int] = set()
    for family in split_families:
        active_parts: list[list[TargetObject]] = []
        for part in family:
            members = [
                by_id[int(mid)]
                for mid in part
                if int(mid) in by_id
                and not bool(by_id[int(mid)].flagellated)
                and by_id[int(mid)].class_id not in params.skip_classes
            ]
            if members:
                active_parts.append(sorted(members, key=lambda t: t.id))
        # One part of >=2 members is a cluster joined by hand.
        if len(active_parts) >= 2 or (
            len(family) == 1 and active_parts and len(active_parts[0]) >= 2
        ):
            families.append(active_parts)
            parts.extend(active_parts)
            for part in active_parts:
                member_ids.update(m.id for m in part)
    if not parts:
        return [], [], set()

    max_gap = float(params.cluster_max_gap_px) * float(scale)
    new_candidates = sorted(
        (
            t
            for t in targets
            if not t.flagellated
            and t.class_id == params.assigned_class
            and not (t.manual and t.host_id is not None)
            and t.id not in excluded
            and t.id not in member_ids
        ),
        key=lambda t: t.id,
    )
    additions: dict[int, list[TargetObject]] = {}
    for cand in new_candidates:
        best_key: Optional[tuple[float, int, int]] = None
        for part_idx, part in enumerate(parts):
            for member in part:
                gap = target_footprint_gap(cand, member)
                if gap <= max_gap:
                    key = (gap, member.id, part_idx)
                    if best_key is None or key < best_key:
                        best_key = key
        if best_key is not None:
            additions.setdefault(best_key[2], []).append(cand)
            member_ids.add(cand.id)
    for part_idx, extra in additions.items():
        for cand in extra:
            # A newcomer is not an explicit owner of the part it joins.
            cand.manual = False
        parts[part_idx].extend(extra)
        parts[part_idx].sort(key=lambda t: t.id)
    return families, parts, member_ids


def _assign_manual_family_parts(
    parts: list[list[TargetObject]],
    hosts: list[HostObject],
    owned_borders: list[HostObject],
    params: AssociationParams,
    scale: float,
    eff_max: float,
    counts: dict[str, int],
    owner_by_id: dict[int, HostObject],
    warnings: list[str],
) -> set[int]:
    """Assign each manual split-family part atomically (never auto-splitting)."""
    if not parts:
        return set()
    cand_hosts = _unit_candidate_hosts(hosts, owned_borders)
    border_cap = float(params.border_max_radius)
    tie_tol = float(params.cluster_tie_tolerance_px) * float(scale)
    handled_ids: set[int] = set()

    def _set_member(
        target: TargetObject,
        owner: Optional[HostObject],
        *,
        preserve_manual: bool,
    ) -> None:
        target.count_state = None
        target.uncertainty_reason = None
        target.membrane_unknown = False
        if not preserve_manual:
            target.manual = False
        if owner is None:
            target.class_id = params.unassigned_class
            target.host_id = None
            target.distance_to_host = None
            return
        target.class_id = params.assigned_class
        target.host_id = owner.id
        if owner.id < 0:
            radius = min(float(owner.equiv_radius), border_cap)
            target.distance_to_host = max(
                0.0, float(np.hypot(target.x - owner.x, target.y - owner.y)) - radius
            )
        else:
            target.distance_to_host = distance_to_host_boundary(
                target.x, target.y, owner
            )

    discs = _host_discs(cand_hosts)
    limit = eff_max if params.require_near_host else None
    for part in parts:
        is_cluster_group = len(part) >= 2
        for target in part:
            handled_ids.add(target.id)
        if is_cluster_group:
            counts["n_clusters"] += 1
            counts["n_cluster_members"] += len(part)

        # An explicit owner on any member fixes the owner for the entire part.
        explicit_owners = sorted(
            {
                int(m.host_id)
                for m in part
                if bool(m.manual) and not bool(m.flagellated) and m.host_id is not None
            }
        )
        if explicit_owners:
            if len(explicit_owners) > 1:
                if is_cluster_group:
                    counts["n_orphan_clusters"] += 1
                warnings.append(
                    f"Manual split part {[t.id for t in part]}: conflicting "
                    f"explicit owners {explicit_owners}; left orphan without "
                    "auto-splitting."
                )
                for target in part:
                    _set_member(
                        target, None, preserve_manual=bool(target.manual)
                    )
                    target.in_cluster = is_cluster_group
                counts["n_out_of_range"] += len(part)
                continue
            owner = owner_by_id.get(explicit_owners[0])
            for target in part:
                _set_member(target, owner, preserve_manual=bool(target.manual))
                target.in_cluster = is_cluster_group
            if owner is None:
                counts["n_out_of_range"] += len(part)
            elif owner.id < 0:
                counts["n_border_owned"] += len(part)
            else:
                counts["n_assigned"] += len(part)
            continue

        dists = _unit_host_dists(part, cand_hosts, discs, border_cap, limit)
        if not dists:
            if is_cluster_group:
                counts["n_orphan_clusters"] += 1
            for target in part:
                _set_member(target, None, preserve_manual=bool(target.manual))
                target.in_cluster = is_cluster_group
            counts["n_out_of_range"] += len(part)
            continue

        d1, h1 = dists[0]
        is_tie = len(dists) >= 2 and (dists[1][0] - d1) <= tie_tol
        if is_tie:
            counts["n_tied_clusters"] += 1
            if is_cluster_group:
                counts["n_orphan_clusters"] += 1
            part_ids = [t.id for t in part]
            warnings.append(
                f"Manual split part {part_ids}: ambiguous tie between hosts "
                f"{h1.id} and {dists[1][1].id}; left orphan without auto-splitting."
            )
            for target in part:
                _set_member(target, None, preserve_manual=bool(target.manual))
                target.in_cluster = is_cluster_group
            counts["n_out_of_range"] += len(part)
            continue

        for target in part:
            _set_member(target, h1, preserve_manual=bool(target.manual))
            target.in_cluster = is_cluster_group
        if h1.id < 0:
            counts["n_border_owned"] += len(part)
        else:
            counts["n_assigned"] += len(part)

    return handled_ids



def associate(
    hosts: list[HostObject],
    border_hosts: list[HostObject],
    targets: list[TargetObject],
    params: AssociationParams,
    *,
    host_labels: Optional[np.ndarray] = None,
    image_shape: Optional[tuple[int, int]] = None,
    stage_id: str = "association",
    excluded_target_ids: Optional[frozenset[int]] = None,
    split_families: tuple[tuple[tuple[int, ...], ...], ...] = (),
    split_families_out: Optional[list[list[list[int]]]] = None,
) -> tuple[list[HostObject], list[HostObject], list[TargetObject], StageDiagnostics]:
    """Assign targets to nearest hosts and apply border/class association rules.

    Mutates the provided object lists in place and returns them together with a
    generic :class:`StageDiagnostics` describing counts and association metrics.
    """
    t0 = perf_counter()
    scale = field_scale(hosts, params)
    eff_max = float(params.max_distance * scale)
    counts: dict[str, int] = {
        "n_candidates": len(targets),
        "n_assigned": 0,
        "n_border_owned": 0,
        "n_out_of_range": 0,
        "n_skipped": 0,
        "n_clusters": 0,
        "n_cluster_members": 0,
        "n_orphan_clusters": 0,
        "n_tied_clusters": 0,
        "n_split_clusters": 0,
        "n_exact_ties": 0,
    }
    warnings: list[str] = []
    owner_labels, owned_borders = _prepare_owner_labels(
        hosts, border_hosts, host_labels, params
    )
    valid_hosts = {h.id for h in hosts if h.id > 0}
    border_by_id = {b.id: b for b in owned_borders}
    border_cap = float(params.border_max_radius)
    owner_by_id: dict[int, HostObject] = {h.id: h for h in hosts if h.id > 0}
    owner_by_id.update(border_by_id)

    dist_map: Optional[np.ndarray] = None
    nearest_indices: Optional[np.ndarray] = None
    if owner_labels is not None and len(owner_by_id) > 0 and np.any(owner_labels != 0):
        dist_map, nearest_indices = _remembered("edt", owner_labels, _background_edt)

    def _nearest_host(px: float, py: float) -> tuple[Optional[int], Optional[float], bool]:
        if not owner_by_id:
            return None, None, False
        if (
            dist_map is not None
            and nearest_indices is not None
            and owner_labels is not None
        ):
            h, w = owner_labels.shape
            r = int(np.clip(round(py), 0, h - 1))
            c = int(np.clip(round(px), 0, w - 1))
            d = float(dist_map[r, c])
            nr = int(nearest_indices[0, r, c])
            nc = int(nearest_indices[1, r, c])
            cid = int(owner_labels[nr, nc])
            if cid == 0:
                return None, None, False
            if cid > 0 and cid in valid_hosts:
                return cid, d, False
            if cid < 0 and cid in border_by_id:
                blocker = border_by_id[cid]
                centroid_dist = float(np.hypot(px - blocker.x, py - blocker.y))
                if d <= border_cap and centroid_dist <= border_cap:
                    return cid, d, True
                return _nearest_by_circle(px, py, hosts, owned_borders, border_cap)
        return _nearest_by_circle(px, py, hosts, owned_borders, border_cap)

    (
        expanded_families,
        family_parts,
        family_member_ids,
    ) = _expand_split_families(
        targets,
        split_families,
        params,
        scale,
        excluded_target_ids=excluded_target_ids,
    )
    if split_families_out is not None:
        split_families_out.clear()
        for family in expanded_families:
            family_parts_ids = sorted(
                (sorted(int(t.id) for t in part) for part in family if part),
                key=lambda part_ids: part_ids[0],
            )
            if len(family_parts_ids) >= 2 or len(family_parts_ids[0]) >= 2:
                split_families_out.append(family_parts_ids)
    auto_excluded = (excluded_target_ids or frozenset()) | family_member_ids
    clusters, _ = group_spatial_clusters(
        targets,
        params,
        scale=scale,
        excluded_target_ids=auto_excluded,
    )
    handled_cluster_ids = _assign_cluster_units(
        clusters,
        hosts,
        owned_borders,
        params,
        scale,
        eff_max,
        counts,
        owner_by_id,
        warnings,
    )
    handled_cluster_ids |= _assign_manual_family_parts(
        family_parts,
        hosts,
        owned_borders,
        params,
        scale,
        eff_max,
        counts,
        owner_by_id,
        warnings,
    )

    for target in targets:
        if target.id in handled_cluster_ids:
            continue
        target.in_cluster = False
        target.count_state = None
        target.uncertainty_reason = None
        target.membrane_unknown = False
        if target.flagellated or target.class_id in params.skip_classes:
            target.host_id = None
            _, distance, _ = _nearest_host(target.x, target.y)
            target.distance_to_host = distance
            counts["n_skipped"] += 1
            continue

        if target.class_id in params.manual_unassign_classes and target.manual:
            target.host_id = None
            _, distance, _ = _nearest_host(target.x, target.y)
            target.distance_to_host = distance
            continue

        if (
            target.manual
            and target.class_id == params.assigned_class
            and target.host_id in owner_by_id
        ):
            owner = owner_by_id[target.host_id]
            if owner.id < 0:
                radius = min(float(owner.equiv_radius), border_cap)
                target.distance_to_host = max(
                    0.0, float(np.hypot(target.x - owner.x, target.y - owner.y)) - radius
                )
            else:
                target.distance_to_host = distance_to_host_boundary(
                    target.x, target.y, owner
                )
            counts["n_assigned"] += 1
            continue

        best_id, best_d, is_border_owner = _nearest_host(target.x, target.y)
        target.distance_to_host = best_d
        out_of_range = (
            params.require_near_host
            and (best_id is None or best_d is None or best_d > eff_max)
        )
        if is_border_owner:
            counts["n_border_owned"] += 1
        elif out_of_range or best_id is None:
            counts["n_out_of_range"] += 1
        else:
            counts["n_assigned"] += 1

        if best_id is None or out_of_range:
            target.class_id = params.unassigned_class
            target.host_id = None
        else:
            target.class_id = params.assigned_class
            target.host_id = best_id
        target.manual = False

    shape = image_shape
    if shape is None and owner_labels is not None:
        shape = (int(owner_labels.shape[0]), int(owner_labels.shape[1]))
    r_mem, reference_info, eval_state, membrane_unknown, warning = _reference_margin(
        hosts, targets, params, shape, eff_max
    )

    if shape is not None:
        h, w = int(shape[0]), int(shape[1])
        for host in hosts:
            edge = _edge_dist(host.x, host.y, w, h)
            host.border_state = "in" if edge >= r_mem else "out"
            host.membrane_unknown = membrane_unknown
            host.uncertainty_reason = (
                params.uncertain_reason
                if membrane_unknown and host.border_state == "out"
                else None
            )
        for border in owned_borders:
            edge = _edge_dist(border.x, border.y, w, h)
            border.border_state = "in" if edge >= r_mem else "out"
            border.membrane_unknown = membrane_unknown
            border.uncertainty_reason = (
                params.uncertain_reason
                if membrane_unknown and border.border_state == "out"
                else None
            )
    else:
        for host in hosts:
            host.border_state = "in"
            host.membrane_unknown = False
            host.uncertainty_reason = None
        for border in owned_borders:
            border.border_state = "out"
            border.membrane_unknown = False
            border.uncertainty_reason = None

    for target in targets:
        if target.class_id != params.assigned_class or target.host_id is None:
            continue
        owner = owner_by_id.get(target.host_id)
        if owner is not None and effective_border_state(owner) == "out":
            target.count_state = "excluded_border"
            target.membrane_unknown = membrane_unknown
            target.uncertainty_reason = params.uncertain_reason if membrane_unknown else None
        else:
            target.count_state = None
            target.membrane_unknown = False
            target.uncertainty_reason = None

    diagnostics = StageDiagnostics(
        stage_id=stage_id,
        duration_ms=(perf_counter() - t0) * 1000.0,
        counts=counts,
        warnings=warnings,
        metrics={
            "max_cytoplasm_distance_px": float(params.max_distance),
            "effective_max_cytoplasm_distance_px": eff_max,
            "field_scale": scale,
            "r_mem_px": float(r_mem),
            "reference_info": dict(reference_info),
            "border_eval_state": eval_state,
            "membrane_unknown": bool(membrane_unknown),
            "border_warning": warning,
        },
    )
    return hosts, owned_borders, targets, diagnostics
