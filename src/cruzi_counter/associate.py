"""Phase 2a: Assign amastigotes to host cell nuclei and compute infection statistics."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy import ndimage as ndi

from .config import DetectionConfig
from .nuclei import NucleusDetection
from .parasites import ParasiteDetection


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


def distance_to_nucleus_border(px: float, py: float, nucleus: NucleusDetection) -> float:
    """Distance from point (px, py) to the nucleus' estimated circular boundary (0 if inside)."""
    return max(0.0, float(np.hypot(px - nucleus.x, py - nucleus.y)) - nucleus.equiv_radius)


def associate_parasites_to_cells(
    nuclei: list[NucleusDetection],
    parasites: list[ParasiteDetection],
    config: DetectionConfig | None = None,
    nuclei_labels: Optional[np.ndarray] = None,
    border_nuclei: Optional[list[NucleusDetection]] = None,
) -> ImageStats:
    """Assign each amastigote to its nearest host nucleus and compute statistics.

    Modifies `parasites` in-place (setting `assigned_cell_id`, `distance_to_nucleus`,
    and demoting out-of-range non-manual amastigotes to `extracellular` if configured).
    """
    cfg = config or DetectionConfig()
    valid_ids = {n.id for n in nuclei}

    dist_map: Optional[np.ndarray] = None
    nearest_indices: Optional[np.ndarray] = None
    if nuclei_labels is not None and len(nuclei) > 0 and np.any(nuclei_labels != 0):
        # Include border-excluded nuclei (-1) in distance transform so their surrounding
        # amastigotes are recognized as belonging to an excluded border cell instead of
        # being falsely stolen by a distant interior cell.
        dist_map, nearest_indices = ndi.distance_transform_edt(
            nuclei_labels == 0, return_indices=True
        )

    def _nearest_nucleus(px: float, py: float) -> tuple[Optional[int], Optional[float], bool]:
        """Returns (cell_id, boundary_distance, belongs_to_border_cell)."""
        if not nuclei and not border_nuclei:
            return None, None, False
        if dist_map is not None and nearest_indices is not None and nuclei_labels is not None:
            h, w = nuclei_labels.shape
            r = int(np.clip(round(py), 0, h - 1))
            c = int(np.clip(round(px), 0, w - 1))
            d = float(dist_map[r, c])
            nr = int(nearest_indices[0, r, c])
            nc = int(nearest_indices[1, r, c])
            cid = int(nuclei_labels[nr, nc])
            if cid == -1:
                return None, d, True
            if cid in valid_ids:
                return cid, d, False
        # Fallback: Euclidean distance to estimated nucleus boundary using (x, y, equiv_radius)
        best_id: Optional[int] = None
        best_d = float("inf")
        is_border_owner = False
        for n in nuclei:
            d = distance_to_nucleus_border(px, py, n)
            if d < best_d:
                best_d = d
                best_id = n.id
                is_border_owner = False
        for b in border_nuclei or []:
            d = distance_to_nucleus_border(px, py, b)
            if d <= best_d:
                best_d = d
                best_id = None
                is_border_owner = True
        return best_id, best_d, is_border_owner

    for p in parasites:
        if p.kind == "trypomastigote":
            p.assigned_cell_id = None
            _, d, _ = _nearest_nucleus(p.x, p.y)
            p.distance_to_nucleus = d
            continue

        if p.kind == "extracellular" and p.manual:
            p.assigned_cell_id = None
            _, d, _ = _nearest_nucleus(p.x, p.y)
            p.distance_to_nucleus = d
            continue

        # Explicit manual link to a valid cell: preserve the lock even if the cell is far away,
        # recomputing and reporting the true boundary distance.
        if p.manual and p.kind == "amastigote" and p.assigned_cell_id in valid_ids:
            n_match = next(n for n in nuclei if n.id == p.assigned_cell_id)
            p.distance_to_nucleus = distance_to_nucleus_border(p.x, p.y, n_match)
            continue

        best_id, best_d, is_border_owner = _nearest_nucleus(p.x, p.y)
        p.distance_to_nucleus = best_d

        out_of_range = (
            cfg.require_near_nucleus_for_infection
            and (best_id is None or best_d is None or best_d > cfg.max_cytoplasm_distance_px)
        )

        # Orphan amastigotes (no valid locked cell) follow the normal distance rules;
        # border ownership, missing owner, or out-of-range demote them even if manual.
        if is_border_owner or out_of_range or best_id is None:
            p.kind = "extracellular"
            p.assigned_cell_id = None
        else:
            p.kind = "amastigote"
            p.assigned_cell_id = best_id
        p.manual = False

    return compute_stats(nuclei, parasites)


def compute_stats(
    nuclei: list[NucleusDetection],
    parasites: list[ParasiteDetection],
) -> ImageStats:
    """Compute Ana-template counts and derived percentages from current detections.

    Only amastigotes assigned to an existing nucleus count as intracellular (`n_amas`),
    so `sum(per_cell_ama_counts.values()) == n_amas` and `amas_per_infected_cell` is
    consistent. Orphan amastigotes (missing or deleted `assigned_cell_id`) are counted
    explicitly in `n_extracellular` and never inflate infection counts.
    """
    per_cell: dict[int, int] = {n.id: 0 for n in nuclei}
    n_amas = 0
    n_tripos = 0
    n_extra = 0

    for p in parasites:
        if p.kind == "amastigote":
            if p.assigned_cell_id in per_cell:
                n_amas += 1
                per_cell[p.assigned_cell_id] += 1
            else:
                n_extra += 1
        elif p.kind == "trypomastigote":
            n_tripos += 1
        else:
            n_extra += 1

    n_cells_total = len(nuclei)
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
