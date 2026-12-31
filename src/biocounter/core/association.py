"""Generic host/target association engine (no profile vocabulary)."""

from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Any, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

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

    cc_labels, _ = ndi.label(border_mask, structure=np.ones((3, 3), dtype=int))
    new_labels = labels.copy()
    new_labels[border_mask] = 0
    provided = list(border_hosts or [])
    reserved_ids = {b.id for b in provided if b.id < 0}
    used_ids: set[int] = set()
    for p in sorted(
        regionprops(cc_labels),
        key=lambda item: (float(item.centroid[0]), float(item.centroid[1])),
    ):
        area = int(p.area)
        solidity = float(p.solidity)
        if area < params.border_min_area or solidity < params.border_min_solidity:
            continue
        cy, cx = p.centroid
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
        new_labels[cc_labels == p.label] = raw_id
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


def associate(
    hosts: list[HostObject],
    border_hosts: list[HostObject],
    targets: list[TargetObject],
    params: AssociationParams,
    *,
    host_labels: Optional[np.ndarray] = None,
    image_shape: Optional[tuple[int, int]] = None,
    stage_id: str = "association",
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
    }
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
        dist_map, nearest_indices = ndi.distance_transform_edt(
            owner_labels == 0, return_indices=True
        )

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

    for target in targets:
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
