"""T. cruzi association strategy, count policy, and legacy harness adapters."""

from __future__ import annotations

from typing import Optional

import numpy as np

from ...core.api import (
    AssociationParams,
    AssociationResult,
    ConfigValues,
    FieldStats,
    HostDetectionResult,
    HostObject,
    StageDiagnostics,
    TargetClassificationResult,
    TargetObject,
    associate as _associate,
    distance_to_host_boundary,
    effective_border_state,
    effective_max_distance,
    field_scale as _field_scale,
    group_spatial_clusters,
)
from .config import DEFAULT_CONFIG

BORDER_FALLBACK_WARNING = "M_far without reference: geometric 2 px cut"
BORDER_UNCERTAIN_REASON = "geometric_2px_no_reference"


def _params(config: ConfigValues | None = None) -> AssociationParams:
    cfg = config or DEFAULT_CONFIG
    return AssociationParams(
        max_distance=cfg.get_float("max_cytoplasm_distance_px"),
        reference_radius=cfg.get_float("reference_nucleus_radius_px"),
        scale_min=cfg.get_float("cytoplasm_scale_min"),
        scale_max=cfg.get_float("cytoplasm_scale_max"),
        border_reference_edge=cfg.get_float("border_reference_edge_px"),
        border_fallback=cfg.get_float("border_geometric_fallback_px"),
        border_min_area=cfg.get_int("border_blocker_min_area"),
        border_min_solidity=cfg.get_float("nuclei_min_solidity"),
        border_max_radius=cfg.get_float("border_blocker_max_radius_px"),
        require_near_host=cfg.get_bool("require_near_nucleus_for_infection"),
        cluster_max_gap_px=cfg.get_float("cluster_max_gap_px"),
        cluster_max_span_px=cfg.get_float("cluster_max_span_px"),
        cluster_tie_tolerance_px=cfg.get_float("cluster_tie_tolerance_px"),
        assigned_class="amastigote",
        unassigned_class="amastigote",
        skip_classes=(),
        manual_unassign_classes=(),
        fallback_warning=BORDER_FALLBACK_WARNING,
        uncertain_reason=BORDER_UNCERTAIN_REASON,
        fallback_mode="geometric_2px_no_reference",
        fallback_eval_state="fallback_geometric_2px_unknown",
        primary_mode="primary_edge80",
        fallback_all_mode="fallback_all_infected",
    )


def field_scale(
    hosts: list[HostObject], config: ConfigValues | None = None
) -> float:
    return _field_scale(hosts, _params(config))


def effective_max_cytoplasm_distance(
    hosts: list[HostObject], config: ConfigValues | None = None
) -> float:
    return effective_max_distance(hosts, _params(config))


def compute_stats(
    hosts: list[HostObject],
    targets: list[TargetObject],
    border_hosts: Optional[list[HostObject]] = None,
) -> FieldStats:
    """Compute the T. cruzi count profile from current detections and states."""
    per_host: dict[int, int] = {}
    excluded_ids: set[int] = set()
    for host in hosts:
        if effective_border_state(host) == "out":
            excluded_ids.add(host.id)
        else:
            per_host[host.id] = 0
    for border in border_hosts or []:
        if effective_border_state(border) == "out":
            excluded_ids.add(border.id)
        else:
            per_host[border.id] = 0

    n_amas = 0
    n_tripos = 0
    n_extra = 0
    for target in targets:
        if target.flagellated:
            n_tripos += 1
        elif target.class_id == "amastigote":
            if target.count_state == "excluded_border":
                continue
            if target.host_id in per_host:
                n_amas += 1
                per_host[target.host_id] += 1
            elif target.host_id in excluded_ids:
                continue
            else:
                n_extra += 1
        else:
            n_extra += 1

    n_cells_total = len(per_host)
    n_cells_1 = sum(1 for count in per_host.values() if count == 1)
    n_cells_2plus = sum(1 for count in per_host.values() if count >= 2)
    n_cells_infected = n_cells_1 + n_cells_2plus
    n_cells_uninfected = n_cells_total - n_cells_infected
    pct = (100.0 * n_cells_infected / n_cells_total) if n_cells_total > 0 else 0.0
    amas_per_infected = (n_amas / n_cells_infected) if n_cells_infected > 0 else 0.0

    return FieldStats(
        values={
            "n_amas": n_amas,
            "n_tripos": n_tripos,
            "n_extracellular": n_extra,
            "n_total_parasites": n_amas + n_tripos,
            "n_cells_total": n_cells_total,
            "n_cells_uninfected": n_cells_uninfected,
            "n_cells_1_ama": n_cells_1,
            "n_cells_2plus_ama": n_cells_2plus,
            "n_cells_infected": n_cells_infected,
            "pct_infected": pct,
            "amas_per_infected_cell": amas_per_infected,
        },
        per_host_counts=per_host,
    )


def associate_parasites_to_cells(
    nuclei: list[HostObject],
    parasites: list[TargetObject],
    config: ConfigValues | None = None,
    nuclei_labels: Optional[np.ndarray] = None,
    border_nuclei: Optional[list[HostObject]] = None,
    return_diagnostics: bool = False,
    image_shape: Optional[tuple[int, int]] = None,
) -> FieldStats | tuple[FieldStats, StageDiagnostics]:
    """Legacy harness adapter over the generic association engine."""
    cfg = config or DEFAULT_CONFIG
    _, owned_borders, _, diagnostics = _associate(
        nuclei,
        border_nuclei or [],
        parasites,
        _params(cfg),
        host_labels=nuclei_labels,
        image_shape=image_shape,
        stage_id="association",
    )
    diagnostics.counts["n_trypos"] = int(diagnostics.counts.get("n_skipped", 0))
    stats = compute_stats(nuclei, parasites, border_hosts=owned_borders)
    if return_diagnostics:
        return stats, diagnostics
    return stats


def distance_to_nucleus_border(px: float, py: float, host: HostObject) -> float:
    return distance_to_host_boundary(px, py, host)


class TcruziAssociator:
    """T. cruzi host-target associator implementing the generic protocol."""

    strategy_id = "tcruzi.associator.v1"

    def associate(
        self,
        field,
        hosts: HostDetectionResult,
        targets: TargetClassificationResult,
        config: ConfigValues,
    ) -> AssociationResult:
        host_labels = hosts.labels
        image_shape = (
            (int(host_labels.shape[0]), int(host_labels.shape[1]))
            if host_labels is not None
            else None
        )
        if image_shape is None:
            for array in field.channels.values():
                image_shape = (int(array.shape[0]), int(array.shape[1]))
                break
        expanded_families: list[list[list[int]]] = []
        associated_hosts, owned_borders, associated_targets, diagnostics = _associate(
            list(hosts.hosts),
            list(hosts.border_hosts),
            list(targets.targets),
            _params(config),
            host_labels=host_labels,
            image_shape=image_shape,
            stage_id="association",
            excluded_target_ids=targets.excluded_target_ids,
            split_families=targets.split_families,
            split_families_out=expanded_families,
        )
        diagnostics.counts["n_trypos"] = int(diagnostics.counts.get("n_skipped", 0))
        return AssociationResult(
            hosts=associated_hosts,
            border_hosts=owned_borders,
            targets=associated_targets,
            diagnostics=diagnostics,
            split_families=tuple(
                tuple(tuple(part) for part in family)
                for family in expanded_families
            ),
        )

    def cluster_groups(
        self,
        targets: list[TargetObject],
        hosts: list[HostObject],
        config: ConfigValues | None = None,
        *,
        excluded_target_ids: Optional[frozenset[int]] = None,
        pinned_target_ids: Optional[frozenset[int]] = None,
    ) -> list[list[TargetObject]]:
        """Return current spatial clusters (>=2) using this profile's params."""
        params = _params(config)
        scale = _field_scale(list(hosts), params)
        clusters, _singletons = group_spatial_clusters(
            list(targets),
            params,
            scale=scale,
            excluded_target_ids=excluded_target_ids,
            pinned_target_ids=pinned_target_ids,
        )
        return clusters


class TcruziCountPolicy:
    """Field count policy producing T. cruzi FieldStats values."""

    strategy_id = "tcruzi.count_policy.v1"

    def compute(self, result: AssociationResult, config: ConfigValues) -> FieldStats:
        return compute_stats(
            result.hosts,
            result.targets,
            border_hosts=result.border_hosts,
        )


ASSOCIATOR = TcruziAssociator()
COUNT_POLICY = TcruziCountPolicy()
