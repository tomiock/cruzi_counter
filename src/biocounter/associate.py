"""Phase 2a: Assign amastigotes to host cell nuclei and compute infection statistics."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from time import perf_counter
from typing import Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.measure import regionprops

from .core.config import ConfigValues
from .profiles.tcruzi.config import DEFAULT_CONFIG
from .core.models import Geometry, HostObject
from .parasites import ParasiteDetection

BORDER_FALLBACK_WARNING = "M_far without reference: geometric 2 px cut"
BORDER_UNCERTAIN_REASON = "geometric_2px_no_reference"


@dataclass
class ImageStats:
    """Per-field-of-view summary statistics matching the Ana Excel template."""

    n_amas: int
    n_tripos: int
    n_extracellular: int
    n_total_parasites: int
    n_cells_total: int
    n_cells_uninfected: int
    n_cells_1_ama: int
    n_cells_2plus_ama: int
    n_cells_infected: int
    pct_infected: float
    amas_per_infected_cell: float
    per_cell_ama_counts: dict[int, int]

    def to_dict(self) -> dict:
        return {
            "n_amas": self.n_amas,
            "n_tripos": self.n_tripos,
            "n_extracellular": self.n_extracellular,
            "n_total_parasites": self.n_total_parasites,
            "n_cells_total": self.n_cells_total,
            "n_cells_uninfected": self.n_cells_uninfected,
            "n_cells_1_ama": self.n_cells_1_ama,
            "n_cells_2plus_ama": self.n_cells_2plus_ama,
            "n_cells_infected": self.n_cells_infected,
            "pct_infected": round(self.pct_infected, 2),
            "amas_per_infected_cell": round(self.amas_per_infected_cell, 2),
        }


@dataclass
class AssociationDiagnostics:
    """Optional low-cost diagnostics for the cell-association stage."""

    n_candidates: int = 0
    n_assigned: int = 0
    n_border_owned: int = 0
    n_out_of_range: int = 0
    n_trypos: int = 0
    max_cytoplasm_distance_px: float = 0.0
    effective_max_cytoplasm_distance_px: float = 0.0
    field_scale: float = 1.0
    r_mem_px: float = 0.0
    reference_info: dict = field(default_factory=dict)
    border_eval_state: str = ""
    membrane_unknown: bool = False
    border_warning: Optional[str] = None
    ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def distance_to_nucleus_border(px: float, py: float, nucleus: HostObject) -> float:
    """Distance from point (px, py) to the nucleus' estimated circular boundary (0 if inside)."""
    return max(0.0, float(np.hypot(px - nucleus.x, py - nucleus.y)) - nucleus.equiv_radius)


def effective_border_state(nucleus: HostObject) -> str:
    """Resolve explicit border_state, keeping legacy payloads backward compatible."""
    if nucleus.border_state in ("in", "out"):
        return nucleus.border_state
    if nucleus.id < 0 or nucleus.touches_border:
        return "out"
    return "in"


def field_scale(nuclei: list[HostObject], config: ConfigValues | None = None) -> float:
    """Deterministic field scale from median accepted nuclear equivalent radius."""
    cfg = config or DEFAULT_CONFIG
    radii = sorted(
        float(n.equiv_radius)
        for n in nuclei
        if n.id > 0 and float(n.equiv_radius) > 0.0
    )
    if not radii:
        return 1.0
    median_radius = float(np.median(np.asarray(radii, dtype=np.float64)))
    ref = max(float(cfg.reference_nucleus_radius_px), 1e-6)
    return float(
        np.clip(
            median_radius / ref,
            float(cfg.cytoplasm_scale_min),
            float(cfg.cytoplasm_scale_max),
        )
    )


def effective_max_cytoplasm_distance(
    nuclei: list[HostObject], config: ConfigValues | None = None
) -> float:
    """Scale-aware cytoplasmic membership radius (95 px at reference scale)."""
    cfg = config or DEFAULT_CONFIG
    return float(cfg.max_cytoplasm_distance_px * field_scale(nuclei, cfg))


def _edge_dist(x: float, y: float, width: int, height: int) -> float:
    return float(min(x, y, (width - 1) - x, (height - 1) - y))


def _prepare_owner_labels(
    nuclei: list[HostObject],
    border_nuclei: Optional[list[HostObject]],
    nuclei_labels: Optional[np.ndarray],
    cfg: ConfigValues,
) -> tuple[Optional[np.ndarray], list[HostObject]]:
    """Return owner label map (positive accepted, negative qualifying borders)."""
    if nuclei_labels is None:
        owned: list[HostObject] = []
        for blocker in border_nuclei or []:
            if blocker.area < cfg.border_blocker_min_area:
                continue
            if blocker.solidity < cfg.nuclei_min_solidity:
                continue
            if blocker.equiv_radius > cfg.border_blocker_max_radius_px:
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
                        equiv_radius=float(cfg.border_blocker_max_radius_px),
                        contour_xy=blocker.contour_xy,
                        mean_intensity=blocker.mean_intensity,
                    ),
                    touches_border=blocker.touches_border,
                    manual=blocker.manual,
                    border_state=blocker.border_state,
                    uncertainty_reason=blocker.border_uncertain_reason,
                    measurements=measurements,
                )
            owned.append(blocker)
        return None, owned

    labels = np.asarray(nuclei_labels, dtype=np.int32)
    if any(n.contour_xy is not None for n in nuclei):
        labels = labels.copy()
        for n in nuclei:
            if n.contour_xy is not None:
                labels[labels == n.id] = 0
        for n in nuclei:
            if n.contour_xy is not None and len(n.contour_xy) >= 3:
                pts = np.round(np.asarray(n.contour_xy, dtype=np.float32)).astype(np.int32)
                cv2.fillPoly(labels, [pts.reshape(-1, 1, 2)], int(n.id))

    border_mask = labels < 0
    owned_borders: list[HostObject] = []
    if not np.any(border_mask):
        return labels, owned_borders

    cc_labels, _ = ndi.label(border_mask, structure=np.ones((3, 3), dtype=int))
    new_labels = labels.copy()
    new_labels[border_mask] = 0
    provided = list(border_nuclei or [])
    reserved_ids = {b.id for b in provided if b.id < 0}
    used_ids: set[int] = set()
    for p in sorted(
        regionprops(cc_labels),
        key=lambda item: (float(item.centroid[0]), float(item.centroid[1])),
    ):
        area = int(p.area)
        solidity = float(p.solidity)
        if area < cfg.border_blocker_min_area or solidity < cfg.nuclei_min_solidity:
            continue
        cy, cx = p.centroid
        match = None
        for b in provided:
            if b.id in used_ids:
                continue
            if abs(b.x - cx) <= 2.0 and abs(b.y - cy) <= 2.0:
                match = b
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
                        min(np.sqrt(area / np.pi), cfg.border_blocker_max_radius_px)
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
    return new_labels, owned_borders


def _reference_margin(
    nuclei: list[HostObject],
    parasites: list[ParasiteDetection],
    cfg: ConfigValues,
    image_shape: Optional[tuple[int, int]],
) -> tuple[float, dict, str, bool, Optional[str]]:
    """Compute image-local M_far reference from pre-border accepted assignments."""
    accepted_by_id = {n.id: n for n in nuclei if n.id > 0}
    distances: dict[int, list[float]] = {}
    for p in parasites:
        if p.kind != "amastigote" or p.count_state == "excluded_border":
            continue
        owner = p.assigned_cell_id
        nucleus = accepted_by_id.get(owner) if owner is not None else None
        if nucleus is not None:
            distances.setdefault(owner, []).append(
                float(np.hypot(p.x - nucleus.x, p.y - nucleus.y))
            )

    width = height = None
    if image_shape is not None:
        height, width = int(image_shape[0]), int(image_shape[1])

    candidates: list[tuple[HostObject, float]] = []
    for n in sorted(nuclei, key=lambda item: item.id):
        if n.id not in distances:
            continue
        max_dist = max(distances[n.id])
        edge = (
            _edge_dist(n.x, n.y, width, height)
            if width is not None and height is not None
            else float("inf")
        )
        candidates.append((n, max_dist))
    primary = [
        max_dist
        for n, max_dist in candidates
        if (width is None or height is None)
        or _edge_dist(n.x, n.y, width, height) >= cfg.border_reference_edge_px
    ]

    if not candidates:
        return (
            float(cfg.border_geometric_fallback_px),
            {
                "mode": "geometric_2px_no_reference",
                "n_cells": 0,
                "edge_threshold_px": float(cfg.border_geometric_fallback_px),
                "values": [],
            },
            "fallback_geometric_2px_unknown",
            True,
            BORDER_FALLBACK_WARNING,
        )

    if primary:
        mode = "primary_edge80"
        values = primary
        edge_threshold: Optional[float] = float(cfg.border_reference_edge_px)
    else:
        mode = "fallback_all_infected"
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
    nuclei: list[HostObject],
    owned_borders: list[HostObject],
    border_cap: float,
) -> tuple[Optional[int], Optional[float], bool]:
    best_id: Optional[int] = None
    best_d = float("inf")
    is_border_owner = False
    for n in nuclei:
        d = distance_to_nucleus_border(px, py, n)
        if d < best_d:
            best_d = d
            best_id = n.id
            is_border_owner = False
    for b in owned_borders:
        radius = min(float(b.equiv_radius), border_cap)
        d = max(0.0, float(np.hypot(px - b.x, py - b.y)) - radius)
        if d <= best_d:
            best_d = d
            best_id = b.id
            is_border_owner = True
    if best_id is None:
        return None, None, False
    return best_id, float(best_d), is_border_owner


def associate_parasites_to_cells(
    nuclei: list[HostObject],
    parasites: list[ParasiteDetection],
    config: ConfigValues | None = None,
    nuclei_labels: Optional[np.ndarray] = None,
    border_nuclei: Optional[list[HostObject]] = None,
    return_diagnostics: bool = False,
    image_shape: Optional[tuple[int, int]] = None,
) -> ImageStats | tuple[ImageStats, AssociationDiagnostics]:
    """Assign each amastigote to its nearest host cell and apply the border policy.

    ``nuclei_labels`` should be the exact label image: positive accepted nucleus ids and
    negative qualifying border-blocker ids. Legacy callers without labels fall back to a
    deterministic equivalent-radius geometry. A pure geometry pass runs first; then the
    image-local ``M_far`` reference determines border ``in``/``out`` states without
    demoting excluded border-owned parasites to ``extracellular``.
    """
    t0 = perf_counter()
    cfg = config or DEFAULT_CONFIG
    scale = field_scale(nuclei, cfg)
    eff_max = float(cfg.max_cytoplasm_distance_px * scale)
    diag = AssociationDiagnostics(
        n_candidates=len(parasites),
        max_cytoplasm_distance_px=float(cfg.max_cytoplasm_distance_px),
        effective_max_cytoplasm_distance_px=eff_max,
        field_scale=scale,
    )

    owner_labels, owned_borders = _prepare_owner_labels(
        nuclei, border_nuclei, nuclei_labels, cfg
    )
    valid_nuclei = {n.id for n in nuclei if n.id > 0}
    border_by_id = {b.id: b for b in owned_borders}
    border_cap = float(cfg.border_blocker_max_radius_px)
    owner_by_id: dict[int, HostObject] = {n.id: n for n in nuclei if n.id > 0}
    owner_by_id.update(border_by_id)

    dist_map: Optional[np.ndarray] = None
    nearest_indices: Optional[np.ndarray] = None
    if owner_labels is not None and len(owner_by_id) > 0 and np.any(owner_labels != 0):
        dist_map, nearest_indices = ndi.distance_transform_edt(
            owner_labels == 0, return_indices=True
        )

    def _nearest_nucleus(
        px: float, py: float
    ) -> tuple[Optional[int], Optional[float], bool]:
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
            if cid > 0 and cid in valid_nuclei:
                return cid, d, False
            if cid < 0 and cid in border_by_id:
                blocker = border_by_id[cid]
                centroid_dist = float(
                    np.hypot(px - blocker.x, py - blocker.y)
                )
                if d <= border_cap and centroid_dist <= border_cap:
                    return cid, d, True
                # Beyond the capped blocker influence radius; compare circle geometry.
                return _nearest_by_circle(px, py, nuclei, owned_borders, border_cap)
        return _nearest_by_circle(px, py, nuclei, owned_borders, border_cap)

    # Pure geometry pass: all nuclei (including future border-out ones) own their parasites.
    for p in parasites:
        p.count_state = None
        p.border_uncertain_reason = None
        p.membrane_unknown = False
        if p.kind == "trypomastigote":
            p.assigned_cell_id = None
            _, d, _ = _nearest_nucleus(p.x, p.y)
            p.distance_to_nucleus = d
            diag.n_trypos += 1
            continue

        if p.kind == "extracellular" and p.manual:
            p.assigned_cell_id = None
            _, d, _ = _nearest_nucleus(p.x, p.y)
            p.distance_to_nucleus = d
            continue

        # Explicit manual link to any existing owner (including a border blocker):
        # preserve the lock even when far away, recomputing its boundary distance.
        if p.manual and p.kind == "amastigote" and p.assigned_cell_id in owner_by_id:
            owner = owner_by_id[p.assigned_cell_id]
            if owner.id < 0:
                radius = min(float(owner.equiv_radius), border_cap)
                p.distance_to_nucleus = max(
                    0.0, float(np.hypot(p.x - owner.x, p.y - owner.y)) - radius
                )
            else:
                p.distance_to_nucleus = distance_to_nucleus_border(p.x, p.y, owner)
            diag.n_assigned += 1
            continue

        best_id, best_d, is_border_owner = _nearest_nucleus(p.x, p.y)
        p.distance_to_nucleus = best_d
        out_of_range = (
            cfg.require_near_nucleus_for_infection
            and (best_id is None or best_d is None or best_d > eff_max)
        )
        if is_border_owner:
            diag.n_border_owned += 1
        elif out_of_range or best_id is None:
            diag.n_out_of_range += 1
        else:
            diag.n_assigned += 1

        if best_id is None or out_of_range:
            p.kind = "extracellular"
            p.assigned_cell_id = None
        else:
            p.kind = "amastigote"
            p.assigned_cell_id = best_id
        p.manual = False

    shape = image_shape
    if shape is None and owner_labels is not None:
        shape = (int(owner_labels.shape[0]), int(owner_labels.shape[1]))
    r_mem, reference_info, eval_state, membrane_unknown, warning = _reference_margin(
        nuclei, parasites, cfg, shape
    )
    diag.r_mem_px = r_mem
    diag.reference_info = reference_info
    diag.border_eval_state = eval_state
    diag.membrane_unknown = membrane_unknown
    diag.border_warning = warning

    if shape is not None:
        h, w = int(shape[0]), int(shape[1])
        for n in nuclei:
            edge = _edge_dist(n.x, n.y, w, h)
            n.border_state = "in" if edge >= r_mem else "out"
            n.membrane_unknown = membrane_unknown
            n.border_uncertain_reason = (
                BORDER_UNCERTAIN_REASON
                if membrane_unknown and n.border_state == "out"
                else None
            )
        for b in owned_borders:
            edge = _edge_dist(b.x, b.y, w, h)
            b.border_state = "in" if edge >= r_mem else "out"
            b.membrane_unknown = membrane_unknown
            b.border_uncertain_reason = (
                BORDER_UNCERTAIN_REASON
                if membrane_unknown and b.border_state == "out"
                else None
            )
    else:
        for n in nuclei:
            n.border_state = "in"
            n.membrane_unknown = False
            n.border_uncertain_reason = None
        for b in owned_borders:
            b.border_state = "out"
            b.membrane_unknown = False
            b.border_uncertain_reason = None

    for p in parasites:
        if p.kind != "amastigote" or p.assigned_cell_id is None:
            continue
        owner = owner_by_id.get(p.assigned_cell_id)
        if owner is not None and effective_border_state(owner) == "out":
            p.count_state = "excluded_border"
            p.membrane_unknown = membrane_unknown
            p.border_uncertain_reason = (
                BORDER_UNCERTAIN_REASON if membrane_unknown else None
            )
        else:
            p.count_state = None
            p.membrane_unknown = False
            p.border_uncertain_reason = None

    stats = compute_stats(nuclei, parasites, border_nuclei=owned_borders)
    diag.ms = (perf_counter() - t0) * 1000.0
    if return_diagnostics:
        return stats, diag
    return stats


def compute_stats(
    nuclei: list[HostObject],
    parasites: list[ParasiteDetection],
    border_nuclei: Optional[list[HostObject]] = None,
) -> ImageStats:
    """Compute Ana-template counts from current detections and border states.

    Valid cells are accepted nuclei with ``border_state != 'out'`` plus any revived
    border components with ``border_state == 'in'``. Border-excluded cells and their
    assigned parasites never enter ``n_cells_total``, infection denominators, ``n_amas``
    or ``n_extracellular``. Orphan amastigotes (missing/deleted owner) are counted in
    ``n_extracellular``; ``sum(per_cell_ama_counts) == n_amas`` always holds.
    """
    per_cell: dict[int, int] = {}
    excluded_ids: set[int] = set()
    for n in nuclei:
        if effective_border_state(n) == "out":
            excluded_ids.add(n.id)
        else:
            per_cell[n.id] = 0
    for b in border_nuclei or []:
        if effective_border_state(b) == "out":
            excluded_ids.add(b.id)
        else:
            per_cell[b.id] = 0

    n_amas = 0
    n_tripos = 0
    n_extra = 0
    for p in parasites:
        if p.kind == "amastigote":
            if p.count_state == "excluded_border":
                continue
            if p.assigned_cell_id in per_cell:
                n_amas += 1
                per_cell[p.assigned_cell_id] += 1
            elif p.assigned_cell_id in excluded_ids:
                continue
            else:
                n_extra += 1
        elif p.kind == "trypomastigote":
            n_tripos += 1
        else:
            n_extra += 1

    n_cells_total = len(per_cell)
    n_cells_1 = sum(1 for c in per_cell.values() if c == 1)
    n_cells_2plus = sum(1 for c in per_cell.values() if c >= 2)
    n_cells_infected = n_cells_1 + n_cells_2plus
    n_cells_uninfected = n_cells_total - n_cells_infected
    pct = (100.0 * n_cells_infected / n_cells_total) if n_cells_total > 0 else 0.0
    amas_per_inf = (n_amas / n_cells_infected) if n_cells_infected > 0 else 0.0

    return ImageStats(
        n_amas=n_amas,
        n_tripos=n_tripos,
        n_extracellular=n_extra,
        n_total_parasites=n_amas + n_tripos,
        n_cells_total=n_cells_total,
        n_cells_uninfected=n_cells_uninfected,
        n_cells_1_ama=n_cells_1,
        n_cells_2plus_ama=n_cells_2plus,
        n_cells_infected=n_cells_infected,
        pct_infected=pct,
        amas_per_infected_cell=amas_per_inf,
        per_cell_ama_counts=per_cell,
    )
