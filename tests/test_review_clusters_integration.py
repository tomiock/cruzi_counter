"""Integration tests for ticket 03: review cluster exclusions, atomic assign, contours, and export."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QGraphicsPolygonItem, QGraphicsScene

from biocounter.core.api import FieldStats, build_cluster_contour_polygon, render_overlay
from biocounter.core.models import Geometry
from biocounter.profiles.tcruzi.config import DEFAULT_CONFIG
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.profiles.tcruzi.ui import TCRUZI_OVERLAY_LABELS, TCRUZI_OVERLAY_STYLE
from biocounter.review.export import _cluster_groups_for_overlay, _overlay_inputs
from biocounter.review.state import ReviewState
from biocounter.ui.canvas import ContourCanvas
from _model_helpers import make_host, make_target


def _target(tid, x, y, r=5.0, *, host_id=None):
    geom = Geometry(
        x=float(x),
        y=float(y),
        area=int(round(3.14159 * r * r)),
        solidity=1.0,
        equiv_radius=float(r),
    )
    return make_target(tid, x, y, geometry=geom, class_id="amastigote", host_id=host_id)


def _make_field_result(hosts, targets, *, shape=(300, 300)):
    h, w = shape
    result = SimpleNamespace(
        hosts=list(hosts),
        border_hosts=[],
        targets=list(targets),
        parasites=list(targets),
        nuclei=list(hosts),
        host_labels=np.zeros((h, w), dtype=np.int32),
        nuclei_labels=np.zeros((h, w), dtype=np.int32),
        applied_config=copy.deepcopy(DEFAULT_CONFIG),
        stats=FieldStats(
            values={},
            per_host_counts={int(n.id): 0 for n in hosts},
        ),
        image_set=SimpleNamespace(sample_id="s1", metadata={}),
        diagnostics=[],
        review_state=None,
    )
    state = ReviewState(profile=TCRUZI_PROFILE)
    result.review_state = state
    return result, state


def test_cluster_excluded_target_ids_prevents_bridging():
    h1 = make_host(1, 100.0, 40.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0)
    t2 = _target(2, 114.0, 100.0, 5.0)
    t3 = _target(3, 128.0, 100.0, 5.0)

    result, state = _make_field_result([h1], [t1, t2, t3])
    assert len(state.cluster_groups(result)) == 1
    assert [t.id for t in state.cluster_groups(result)[0]] == [1, 2, 3]

    for attr in (
        "manual_kind_targets",
        "explicit_owner_targets",
        "unassigned_targets",
        "locked_targets",
        "moved_targets",
        "created_targets",
        "discarded_targets",
    ):
        r, s = _make_field_result([h1], [copy.deepcopy(t1), copy.deepcopy(t2), copy.deepcopy(t3)])
        getattr(s, attr).add(2)
        assert 2 in s.cluster_excluded_target_ids(r)
        assert s.cluster_groups(r) == []

    # Targets owned by a locked host are also excluded from bridging.
    r_lock, s_lock = _make_field_result(
        [h1],
        [
            copy.deepcopy(t1),
            _target(2, 114.0, 100.0, 5.0, host_id=1),
            copy.deepcopy(t3),
        ],
    )
    s_lock.locked_hosts.add(1)
    assert 2 in s_lock.cluster_excluded_target_ids(r_lock)
    assert s_lock.cluster_groups(r_lock) == []


def test_atomic_assign_expands_to_full_cluster_and_tie_subcluster():
    h1 = make_host(1, 80.0, 50.0, equiv_radius=20.0)
    h2 = make_host(2, 200.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)

    result, state = _make_field_result([h1, h2], [t1, t2])
    changed = state._assign(result, ("parasite", 1), 2)
    assert changed is True
    for t in (t1, t2):
        assert t.host_id == 2
        assert t.manual is True
        assert t.id in state.explicit_owner_targets
        assert t.id in state.manual_kind_targets

    # Tie-split subcluster: only members sharing the selected target's host_id expand.
    t10 = _target(10, 100.0, 150.0, 5.0, host_id=1)
    t11 = _target(11, 112.0, 150.0, 5.0, host_id=1)
    t12 = _target(12, 124.0, 150.0, 5.0, host_id=2)
    t13 = _target(13, 136.0, 150.0, 5.0, host_id=2)
    r_tie, s_tie = _make_field_result([h1, h2], [t10, t11, t12, t13])
    contour_groups = s_tie.cluster_contour_groups(r_tie)
    assert len(contour_groups) == 2
    assert s_tie._assign(r_tie, ("parasite", 10), 2) is True
    assert t10.host_id == 2 and t11.host_id == 2
    assert t10.id in s_tie.explicit_owner_targets and t11.id in s_tie.explicit_owner_targets
    assert t12.id not in s_tie.explicit_owner_targets
    assert t13.id not in s_tie.explicit_owner_targets


def test_build_cluster_contour_polygon_geometry():
    t1 = _target(1, 100.0, 100.0, 5.0)
    t2 = _target(2, 112.0, 100.0, 5.0)
    assert build_cluster_contour_polygon([t1]) is None
    poly = build_cluster_contour_polygon([t1, t2], padding_px=6.0)
    assert poly is not None
    assert poly.shape[1] == 2
    assert len(poly) >= 10
    assert float(poly[:, 0].min()) <= 100.0 - 5.0 - 4.0
    assert float(poly[:, 0].max()) >= 112.0 + 5.0 + 4.0
    poly2 = build_cluster_contour_polygon([t1, t2], padding_px=6.0)
    assert np.array_equal(poly, poly2)


def test_export_cluster_groups_truth_only_and_overlay_pixels():
    h1 = make_host(1, 100.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)
    o1 = _target(3, 200.0, 200.0, 5.0, host_id=None)
    o2 = _target(4, 212.0, 200.0, 5.0, host_id=None)

    result, state = _make_field_result([h1], [t1, t2, o1, o2])
    assert len(state.cluster_contour_groups(result)) == 2

    overlay_hosts, overlay_targets = _overlay_inputs(result, TCRUZI_PROFILE)
    truth_groups = _cluster_groups_for_overlay(
        result, TCRUZI_PROFILE, overlay_hosts, overlay_targets
    )
    assert len(truth_groups) == 1
    assert [t.id for t in truth_groups[0]] == [1, 2]

    base = np.zeros((250, 250, 3), dtype=np.uint8)
    stats = FieldStats(values={}, per_host_counts={1: 2})
    without = render_overlay(
        base,
        [h1],
        [t1, t2],
        stats,
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
        show_hud=False,
    )
    with_contour = render_overlay(
        base,
        [h1],
        [t1, t2],
        stats,
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
        show_hud=False,
        cluster_groups=[[t1, t2]],
    )
    diff = np.any(with_contour != without, axis=2)
    assert int(diff.sum()) > 20


def test_canvas_live_cluster_contours_style_and_toggle():
    QApplication.instance() or QApplication([])
    h1 = make_host(1, 100.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)
    o1 = _target(3, 200.0, 200.0, 5.0, host_id=None)
    o2 = _target(4, 212.0, 200.0, 5.0, host_id=None)
    result, _ = _make_field_result([h1], [t1, t2, o1, o2])

    canvas = ContourCanvas(ui_metadata=TCRUZI_PROFILE.ui)
    scene = QGraphicsScene()
    canvas.setScene(scene)
    canvas.draw_detections(result, show_overlays=True)

    poly_items = [
        item
        for item in canvas._overlay_items
        if isinstance(item, QGraphicsPolygonItem) and item.pen().style() == Qt.CustomDashLine
    ]
    assert len(poly_items) == 2
    for item in poly_items:
        pen = item.pen()
        assert pen.isCosmetic() is True
        assert pen.style() == Qt.CustomDashLine
        assert pen.color().rgb() == (255 << 24 | 27 << 16 | 94 << 8 | 32)
        assert item.brush().style() == Qt.NoBrush
        assert item.zValue() == 3
        assert item.acceptedMouseButtons() == Qt.NoButton

    canvas.draw_detections(result, show_overlays=False)
    assert canvas._overlay_items == []
