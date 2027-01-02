"""Unit tests for spatial clustering and cluster-based association."""

from __future__ import annotations

from copy import deepcopy

import numpy as np
import pytest

from biocounter.core.association import (
    AssociationParams,
    associate,
    group_spatial_clusters,
    target_footprint_gap,
)
from biocounter.core.models import Geometry, HostObject, TargetObject


def _params(**overrides) -> AssociationParams:
    base = dict(
        max_distance=95.0,
        reference_radius=40.0,
        scale_min=0.25,
        scale_max=4.0,
        border_reference_edge=80.0,
        border_fallback=2.0,
        border_min_area=100,
        border_min_solidity=0.5,
        border_max_radius=40.0,
        require_near_host=True,
        assigned_class="amastigote",
        unassigned_class="amastigote",
        cluster_max_gap_px=8.0,
        cluster_max_span_px=120.0,
        cluster_tie_tolerance_px=5.0,
    )
    base.update(overrides)
    return AssociationParams(**base)


def _host(
    hid: int,
    x: float,
    y: float,
    radius: float = 40.0,
    *,
    contour_xy: list[tuple[float, float]] | None = None,
    touches_border: bool = False,
    border_state: str = "in",
) -> HostObject:
    area = int(round(3.14159 * radius * radius))
    return HostObject(
        id=hid,
        geometry=Geometry(
            x=x,
            y=y,
            area=area,
            solidity=0.95,
            equiv_radius=radius,
            contour_xy=contour_xy,
        ),
        touches_border=touches_border,
        border_state=border_state,
    )


def _target(
    tid: int,
    x: float,
    y: float,
    radius: float = 5.0,
    *,
    class_id: str = "amastigote",
    flagellated: bool = False,
    manual: bool = False,
    host_id: int | None = None,
    in_cluster: bool = False,
    contour_xy: list[tuple[float, float]] | None = None,
) -> TargetObject:
    area = int(round(3.14159 * radius * radius))
    t = TargetObject(
        id=tid,
        geometry=Geometry(
            x=x,
            y=y,
            area=area,
            solidity=0.95,
            equiv_radius=radius,
            contour_xy=contour_xy,
        ),
        class_id=class_id,
        flagellated=flagellated,
        manual=manual,
        host_id=host_id,
    )
    if in_cluster:
        t.in_cluster = True
    return t


def _square(cx: float, cy: float, half: float) -> list[tuple[float, float]]:
    return [
        (cx - half, cy - half),
        (cx + half, cy - half),
        (cx + half, cy + half),
        (cx - half, cy + half),
    ]


def test_exact_gap_and_contact_zero() -> None:
    p = _params(cluster_max_gap_px=8.0)
    # r=5 each, centers 10 apart -> contact gap 0.0
    a = _target(1, 100.0, 100.0, 5.0)
    b = _target(2, 110.0, 100.0, 5.0)
    # centers 18 apart -> gap 8.0 (exact boundary -> included)
    c = _target(3, 128.0, 100.0, 5.0)
    # centers 18.1 apart from c -> gap 8.1 (excluded)
    d = _target(4, 146.1, 100.0, 5.0)
    assert target_footprint_gap(a, b) == 0.0
    assert target_footprint_gap(b, c) == pytest.approx(8.0)
    assert target_footprint_gap(c, d) == pytest.approx(8.1)

    clusters, singletons = group_spatial_clusters([d, c, b, a], p, scale=1.0)
    assert [[t.id for t in g] for g in clusters] == [[1, 2, 3]]
    assert [t.id for t in singletons] == [4]


def test_span_chain_cap_prevents_overwide_merge() -> None:
    p = _params(cluster_max_gap_px=10.0, cluster_max_span_px=30.0)
    # Chain of 4 targets spaced 15px apart (gap=5 <= 10).
    # 1-2 span=15, 2-3 span=15, 3-4 span=15; 1-3 span=30 (<=30), 1-4 span=45 (>30).
    t1 = _target(1, 0.0, 0.0, 5.0)
    t2 = _target(2, 15.0, 0.0, 5.0)
    t3 = _target(3, 30.0, 0.0, 5.0)
    t4 = _target(4, 45.0, 0.0, 5.0)

    clusters, singletons = group_spatial_clusters([t1, t2, t3, t4], p, scale=1.0)
    assert [[t.id for t in g] for g in clusters] == [[1, 2, 3]]
    assert [t.id for t in singletons] == [4]


def test_contours_vs_circles_gap() -> None:
    p = _params(cluster_max_gap_px=4.0)
    # Square contours with half=6 at x=0 and x=16 -> border-to-border gap 4.0
    a = _target(1, 0.0, 0.0, 2.0, contour_xy=_square(0.0, 0.0, 6.0))
    b = _target(2, 16.0, 0.0, 2.0, contour_xy=_square(16.0, 0.0, 6.0))
    assert target_footprint_gap(a, b) == pytest.approx(4.0)
    clusters, singletons = group_spatial_clusters([a, b], p, scale=1.0)
    assert len(clusters) == 1
    assert singletons == []


def test_long_outline_links_and_reaches_host_far_from_its_center() -> None:
    # Centers 120 px apart, outlines 4 px apart, host rim 4 px past the outline:
    # the neighbour search must go by extent, not by center or equiv_radius.
    long = [(0.0, -3.0), (100.0, -3.0), (100.0, 3.0), (0.0, 3.0)]
    a = _target(1, 0.0, 0.0, 2.0, contour_xy=long)
    b = _target(2, 120.0, 0.0, 5.0)
    c = _target(3, 109.0, 0.0, 5.0)
    p = _params(cluster_max_gap_px=8.0, cluster_max_span_px=200.0)
    clusters, _ = group_spatial_clusters([a, c], p, scale=1.0)
    assert [[t.id for t in g] for g in clusters] == [[1, 3]]

    host = _host(1, -134.0, 0.0, radius=40.0)
    _, _, targets, _ = associate([host], [], [a, b, c], p, image_shape=(600, 600))
    assert [t.host_id for t in targets] == [1, 1, 1]


def test_cached_transforms_and_copies_follow_the_current_objects() -> None:
    # Same array object, edited in place: the reused transform must not be stale.
    labels = np.zeros((100, 300), dtype=np.int32)
    labels[40:60, 20:40] = 1
    labels[40:60, 220:240] = 2
    hosts = [_host(1, 30.0, 50.0), _host(2, 230.0, 50.0)]

    def owner():
        target = _target(1, 70.0, 50.0)
        associate(hosts, [], [target], _params(), host_labels=labels)
        return target.host_id

    assert owner() == 1
    labels[40:60, 20:40] = 0
    labels[40:60, 80:100] = 2
    assert owner() == 2

    original = _target(1, 0.0, 0.0, contour_xy=_square(0.0, 0.0, 6.0))
    clone = deepcopy(original)
    assert clone == original
    clone.contour_xy.append((0.0, 9.0))
    clone.measurements["tail_length"] = 3.0
    clone.x = 5.0
    assert (len(original.contour_xy), original.measurements, original.x) == (4, {}, 0.0)


def test_cluster_assigns_whole_group_to_nearest_host() -> None:
    p = _params(cluster_max_gap_px=8.0, cluster_tie_tolerance_px=5.0)
    h1 = _host(1, 200.0, 200.0, radius=40.0)
    h2 = _host(2, 380.0, 200.0, radius=40.0)
    # Cluster near h1 (gap to h1 much smaller than to h2)
    t1 = _target(1, 250.0, 200.0, 5.0)
    t2 = _target(2, 265.0, 200.0, 5.0)

    _, _, targets, diag = associate([h1, h2], [], [t1, t2], p, image_shape=(600, 600))
    assert [t.host_id for t in targets] == [1, 1]
    assert all(t.in_cluster for t in targets)
    assert diag.counts["n_clusters"] == 1
    assert diag.counts["n_cluster_members"] == 2
    assert diag.counts["n_assigned"] == 2
    assert diag.counts["n_tied_clusters"] == 0
    assert diag.counts["n_split_clusters"] == 0


def test_tie_split_both_subgroups_at_least_two() -> None:
    p = _params(cluster_max_gap_px=10.0, cluster_tie_tolerance_px=5.0, max_distance=100.0, reference_radius=20.0)
    h1 = _host(1, 100.0, 200.0, radius=20.0)
    h2 = _host(2, 220.0, 200.0, radius=20.0)
    # 4 targets forming a bridge between h1 (border x=120) and h2 (border x=200).
    t1 = _target(1, 134.0, 200.0, 5.0)
    t2 = _target(2, 150.0, 200.0, 5.0)
    t3 = _target(3, 166.0, 200.0, 5.0)
    t4 = _target(4, 182.0, 200.0, 5.0)

    _, _, targets, diag = associate([h1, h2], [], [t1, t2, t3, t4], p, image_shape=(600, 600))
    by_id = {t.id: t for t in targets}
    assert by_id[1].host_id == 1
    assert by_id[2].host_id == 1
    assert by_id[3].host_id == 2
    assert by_id[4].host_id == 2
    assert all(t.in_cluster for t in targets)
    assert diag.counts["n_tied_clusters"] == 1
    assert diag.counts["n_split_clusters"] == 1
    assert diag.counts["n_clusters"] == 2
    assert diag.counts["n_cluster_members"] == 4


def test_tie_split_singleton_clears_in_cluster() -> None:
    p = _params(cluster_max_gap_px=10.0, cluster_tie_tolerance_px=5.0, max_distance=100.0, reference_radius=20.0)
    h1 = _host(1, 100.0, 200.0, radius=20.0)
    h2 = _host(2, 190.0, 200.0, radius=20.0)
    # Two targets: t1 closer to h1, t2 closer to h2; both within tie tolerance.
    t1 = _target(1, 136.0, 200.0, 5.0)
    t2 = _target(2, 152.0, 200.0, 5.0)

    _, _, targets, diag = associate([h1, h2], [], [t1, t2], p, image_shape=(600, 600))
    by_id = {t.id: t for t in targets}
    assert by_id[1].host_id == 1
    assert by_id[2].host_id == 2
    assert not by_id[1].in_cluster
    assert not by_id[2].in_cluster
    assert diag.counts["n_tied_clusters"] == 1
    assert diag.counts["n_split_clusters"] == 1
    assert diag.counts["n_clusters"] == 0
    assert diag.counts["n_cluster_members"] == 0


def test_exact_tie_breaks_by_host_id_ascending() -> None:
    p = _params(cluster_max_gap_px=10.0, cluster_tie_tolerance_px=5.0, max_distance=100.0)
    # Pass hosts in reverse id order to verify ascending id tie-break.
    h2 = _host(2, 200.0, 200.0, radius=20.0)
    h1 = _host(1, 200.0, 200.0, radius=20.0)
    t1 = _target(1, 240.0, 200.0, 5.0)
    t2 = _target(2, 255.0, 200.0, 5.0)

    _, _, targets, diag = associate([h2, h1], [], [t1, t2], p, image_shape=(600, 600))
    assert [t.host_id for t in targets] == [1, 1]
    assert all(t.in_cluster for t in targets)
    assert diag.counts["n_tied_clusters"] == 1
    assert diag.counts["n_exact_ties"] == 2
    assert any("Exact Voronoi tie" in warning for warning in diag.warnings)


def test_border_out_owner_excludes_whole_cluster() -> None:
    p = _params(cluster_max_gap_px=8.0, border_reference_edge=80.0, border_fallback=20.0)
    # Host near left edge (x=10) -> border_state="out" after border pass.
    h = _host(1, 10.0, 200.0, radius=40.0)
    t1 = _target(1, 60.0, 200.0, 5.0)
    t2 = _target(2, 75.0, 200.0, 5.0)

    _, _, targets, _ = associate([h], [], [t1, t2], p, image_shape=(400, 400))
    assert [t.host_id for t in targets] == [1, 1]
    assert all(t.count_state == "excluded_border" for t in targets)
    assert all(t.in_cluster for t in targets)


def test_orphan_cluster_remains_in_cluster_and_unassigned() -> None:
    p = _params(cluster_max_gap_px=8.0, max_distance=50.0, reference_radius=20.0)
    h = _host(1, 50.0, 50.0, radius=20.0)
    t1 = _target(1, 300.0, 300.0, 5.0)
    t2 = _target(2, 315.0, 300.0, 5.0)

    _, _, targets, diag = associate([h], [], [t1, t2], p, image_shape=(600, 600))
    assert all(t.host_id is None for t in targets)
    assert all(t.class_id == p.unassigned_class for t in targets)
    assert all(t.in_cluster for t in targets)
    assert diag.counts["n_orphan_clusters"] == 1
    assert diag.counts["n_clusters"] == 1
    assert diag.counts["n_cluster_members"] == 2
    assert diag.counts["n_out_of_range"] == 2


def test_flags_manual_and_excluded_ids_bypass_cluster_graph() -> None:
    p = _params(cluster_max_gap_px=8.0)
    h = _host(1, 200.0, 200.0, radius=40.0)
    t_flag = _target(1, 250.0, 200.0, 5.0, flagellated=True, in_cluster=True)
    t_man = _target(2, 260.0, 200.0, 5.0, manual=True, host_id=1, in_cluster=True)
    t_excl = _target(3, 270.0, 200.0, 5.0, in_cluster=True)
    t_free = _target(4, 280.0, 200.0, 5.0, in_cluster=True)

    _, _, targets, diag = associate(
        [h],
        [],
        [t_flag, t_man, t_excl, t_free],
        p,
        image_shape=(600, 600),
        excluded_target_ids=frozenset({3}),
    )
    by_id = {t.id: t for t in targets}
    assert by_id[1].host_id is None
    assert not by_id[1].in_cluster
    assert by_id[2].host_id == 1
    assert by_id[2].manual is True
    assert not by_id[2].in_cluster
    assert not by_id[3].in_cluster
    assert not by_id[4].in_cluster
    assert diag.counts["n_clusters"] == 0
    assert diag.counts["n_skipped"] == 1


def test_scaling_config_and_determinism_idempotence() -> None:
    p = _params(cluster_max_gap_px=8.0, reference_radius=40.0)
    # Host radius 80 -> field_scale=2.0 -> max_gap=16.0
    h = _host(1, 200.0, 200.0, radius=80.0)
    # gap between t1 and t2 = 24 - 10 = 14 (<=16 at scale 2.0, >8 at scale 1.0)
    t1 = _target(1, 290.0, 200.0, 5.0)
    t2 = _target(2, 314.0, 200.0, 5.0)

    _, _, first_targets, first_diag = associate(
        [deepcopy(h)], [], [deepcopy(t1), deepcopy(t2)], p, image_shape=(800, 800)
    )
    assert first_diag.metrics["field_scale"] == pytest.approx(2.0)
    assert first_diag.counts["n_clusters"] == 1
    assert all(t.in_cluster and t.host_id == 1 for t in first_targets)

    # Re-running on the mutated output must be idempotent.
    _, _, second_targets, second_diag = associate(
        [deepcopy(h)], [], deepcopy(first_targets), p, image_shape=(800, 800)
    )
    assert [(t.id, t.host_id, t.class_id, t.in_cluster, t.count_state) for t in second_targets] == [
        (t.id, t.host_id, t.class_id, t.in_cluster, t.count_state) for t in first_targets
    ]
    assert second_diag.counts == first_diag.counts
