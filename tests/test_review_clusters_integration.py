"""Integration tests for ticket 03: review cluster exclusions, atomic assign, contours, and export."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
)

from biocounter.core.api import (
    FieldStats,
    build_cluster_contour_polygon,
    render_overlay,
)
from biocounter.core.models import Geometry
from biocounter.profiles.tcruzi.config import DEFAULT_CONFIG
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.profiles.tcruzi.ui import TCRUZI_OVERLAY_LABELS, TCRUZI_OVERLAY_STYLE
from biocounter.review.export import _cluster_groups_for_overlay, _overlay_inputs
from biocounter.review.state import ReviewState
from biocounter.review.service import ReviewService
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


def _row(*targets, h1=None, h2=None):
    hosts = [
        h1 or make_host(1, 80.0, 50.0, equiv_radius=20.0),
        h2 or make_host(2, 220.0, 50.0, equiv_radius=20.0),
    ]
    return _make_field_result(hosts, list(targets))


def _units(state, result):
    return [
        (a.host_id, a.member_ids) for a in state.cluster_link_anchors(result)
    ]


def test_cluster_graph_membership_is_geometric():
    for attr in (
        "manual_kind_targets",
        "explicit_owner_targets",
        "moved_targets",
        "created_targets",
        "locked_targets",
    ):
        result, state = _row(
            _target(1, 100.0, 100.0, host_id=1),
            _target(2, 114.0, 100.0, host_id=1),
            _target(3, 128.0, 100.0, host_id=1),
        )
        getattr(state, attr).add(2)
        assert [[t.id for t in g] for g in state.cluster_groups(result)] == [[1, 2, 3]]

    for attr in ("unassigned_targets", "discarded_targets"):
        result, state = _row(
            _target(1, 100.0, 100.0),
            _target(2, 114.0, 100.0),
            _target(3, 128.0, 100.0),
        )
        getattr(state, attr).add(2)
        assert state.cluster_groups(result) == []


def test_added_and_moved_amastigotes_join_and_inherit_manual_owner():
    result, state = _row(
        _target(1, 100.0, 100.0),
        _target(2, 112.0, 100.0),
        _target(3, 200.0, 200.0),
    )
    # Manual assignment to the far nucleus keeps one unit with one link.
    state.apply(result, "assign_host", ("parasite", 1), 2)
    assert _units(state, result) == [(2, (1, 2))]

    state.apply(result, "add_target:amastigote", None, (124.0, 100.0))
    new_id = max(t.id for t in result.targets)
    state.apply(result, "move_target", ("parasite", 3), (88.0, 100.0))
    state.recalculate(result)

    assert {t.host_id for t in result.targets} == {2}
    assert _units(state, result) == [(2, (1, 2, 3, new_id))]


def test_moved_pinned_amastigote_takes_the_owner_of_the_cluster_it_joins():
    result, state = _row(
        _target(1, 100.0, 100.0, host_id=1),
        _target(2, 112.0, 100.0, host_id=1),
        _target(3, 200.0, 200.0),
    )
    state.apply(result, "assign_host", ("parasite", 3), 2)
    state.apply(result, "move_target", ("parasite", 3), (124.0, 100.0))
    state.recalculate(result)

    assert {t.host_id for t in result.targets} == {1}
    assert 3 not in state.explicit_owner_targets


def test_bridge_never_merges_different_manual_owners():
    result, state = _row(
        _target(1, 100.0, 100.0),
        _target(2, 112.0, 100.0),
        _target(3, 140.0, 100.0),
        _target(4, 152.0, 100.0),
    )
    state.apply(result, "assign_host", ("parasite", 1), 1)
    state.apply(result, "assign_host", ("parasite", 3), 2)
    state.apply(result, "add_target:amastigote", None, (125.0, 100.0))
    new_id = max(t.id for t in result.targets)
    state.recalculate(result)

    owners = {t.id: t.host_id for t in result.targets}
    assert (owners[1], owners[2], owners[3], owners[4]) == (1, 1, 2, 2)
    groups = [{t.id for t in g} for g in state.cluster_groups(result)]
    assert len(groups) == 2
    assert sum(new_id in g for g in groups) == 1
    assert all(len({owners[i] for i in g}) == 1 for g in groups)


@pytest.mark.parametrize("lock", ["member", "nucleus"])
def test_lock_keeps_owner_and_newcomer_inherits_it(lock):
    result, state = _row(
        _target(1, 140.0, 60.0, host_id=2),
        _target(2, 128.0, 60.0, host_id=2),
    )
    # Nucleus 1 is nearer, so an automatic recount would move them.
    if lock == "member":
        state.locked_targets.add(1)
    else:
        state.locked_hosts.add(2)
    state.apply(result, "add_target:amastigote", None, (116.0, 60.0))
    state.recalculate(result)
    state.recalculate(result)

    assert [t.host_id for t in result.targets] == [2, 2, 2]
    assert len(state.cluster_groups(result)) == 1


def test_cluster_actions_change_locked_members_but_lone_ones_are_refused(tmp_path):
    h1 = make_host(1, 80.0, 50.0, equiv_radius=20.0)
    h2 = make_host(2, 220.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, host_id=1)
    win, res, app = _make_window_with_field(tmp_path, [h1, h2], [t1, t2])
    try:
        service = ReviewService(TCRUZI_PROFILE, DEFAULT_CONFIG)
        service.state_for(res).locked_targets.add(2)
        assert service.apply_transaction(res, "assign_host", ("parasite", 1), 2).changed
        assert [t.host_id for t in res.targets] == [2, 2]

        refused = service.apply_transaction(res, "unassign", ("parasite", 2))
        assert refused.error and res.targets[1].host_id == 2

        done = service.apply_transaction(
            res, "unassign", (("parasite", 1), ("parasite", 2))
        )
        assert done.error is None
        assert [t.host_id for t in res.targets] == [None, None]
    finally:
        win._dirty = False
        win.editor.stop()
        win.close()
        app.processEvents()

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
    detected = _target(1, 100.0, 100.0, 14.0)
    manual = _target(2, 160.0, 100.0, 0.0)  # point-placed: no area, far away
    assert build_cluster_contour_polygon([detected]) is None
    poly = build_cluster_contour_polygon([detected, manual], radius_px=11.0)
    assert poly is not None and poly.shape[1] == 2
    # Same reach around both members, and one outline holding both of them.
    assert float(poly[:, 0].min()) == pytest.approx(89.0, abs=1.5)
    assert float(poly[:, 0].max()) == pytest.approx(171.0, abs=1.5)
    assert float(np.ptp(poly[:, 1])) == pytest.approx(22.0, abs=2.5)
    assert np.array_equal(
        poly, build_cluster_contour_polygon([detected, manual], radius_px=11.0)
    )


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

    poly_items = _cluster_contours(canvas)
    assert len(poly_items) == 2
    for item in poly_items:
        pen = item.pen()
        assert pen.isCosmetic() is True
        assert pen.style() == Qt.SolidLine
        assert pen.color().getRgb() == (0, 230, 120, 200)
        assert item.brush().color().getRgb() == (0, 230, 120, 40)
        assert item.acceptedMouseButtons() == Qt.NoButton

    canvas.draw_detections(result, show_overlays=False)
    assert canvas._overlay_items == []


def test_selected_cluster_link_is_highlighted():
    QApplication.instance() or QApplication([])
    host = make_host(1, 100.0, 50.0, equiv_radius=20.0)
    members = [_target(i, 100.0 + 12.0 * i, 100.0, 5.0, host_id=1) for i in (1, 2, 3)]
    result, _ = _make_field_result([host], members)
    canvas = ContourCanvas(ui_metadata=TCRUZI_PROFILE.ui)
    scene = QGraphicsScene()
    canvas.setScene(scene)

    def link_colors():
        return [
            item.pen().color().getRgb()
            for item in canvas._overlay_items
            if isinstance(item, QGraphicsLineItem) and item.zValue() == 5
        ]

    canvas.draw_detections(result, show_overlays=True)
    assert link_colors() == [(255, 110, 110, 110)]

    canvas._selection = ("parasite", 2)
    canvas.draw_detections(result, show_overlays=True)
    assert link_colors() == [(255, 220, 0, 255)]



def _cluster_contours(canvas: ContourCanvas) -> list[QGraphicsPolygonItem]:
    return [
        item
        for item in canvas._overlay_items
        if isinstance(item, QGraphicsPolygonItem) and item.zValue() == 3
    ]


def _make_window_with_field(tmp_path, hosts, targets, *, shape=(300, 300)):
    from pathlib import Path
    from PIL import Image
    from PySide6.QtCore import QSettings
    from biocounter.profiles.tcruzi.association import compute_stats
    from biocounter.profiles.tcruzi.io import discover_image_sets
    from biocounter.review.session import SessionData
    from biocounter.ui.gui import BiocounterMainWindow
    from tests._field_helpers import make_field

    app = QApplication.instance() or QApplication([])
    ch1_path = Path(tmp_path) / "sample_CH1.tif"
    if not ch1_path.exists():
        h, w = shape
        Image.fromarray(np.zeros((h, w, 3), dtype=np.uint8)).save(ch1_path)
    res = make_field(
        sample_id="sample",
        condition="cond",
        field_label="4hpi_1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=ch1_path,
        ch2_path=ch1_path,
        hosts=list(hosts),
        border_hosts=[],
        targets=list(targets),
        stats=compute_stats(list(hosts), list(targets)),
        applied_config=copy.deepcopy(DEFAULT_CONFIG),
        reviewed=False,
        image_height=shape[0],
        image_width=shape[1],
    )
    settings = QSettings(str(Path(tmp_path) / "settings.ini"), QSettings.IniFormat)
    win = BiocounterMainWindow(
        settings=settings,
        autosave_dir=Path(tmp_path) / "autosave",
        profile=TCRUZI_PROFILE,
        discover_fn=discover_image_sets,
    )
    sess = SessionData(
        root_dir=str(tmp_path),
        config=copy.deepcopy(DEFAULT_CONFIG),
        results=[res],
    )
    win._load_session_object(sess, dirty=False)
    app.processEvents()
    return win, res, app


def test_gui_assign_dispatch_and_lasso_expand_cluster_and_undo(tmp_path):
    h1 = make_host(1, 80.0, 50.0, equiv_radius=20.0)
    h2 = make_host(2, 220.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)
    t3 = _target(3, 124.0, 100.0, 5.0, host_id=1)
    win, res, app = _make_window_with_field(tmp_path, [h1, h2], [t1, t2, t3])
    try:
        # Single assign via real editor dispatch (click / A / radial path).
        win.editor.canvas._set_selection(("parasite", 1))
        win.editor._dispatch("assign", 2)
        app.processEvents()

        state = res.review_state
        for t in res.targets:
            assert t.host_id == 2
            assert t.manual is True
            assert int(t.id) in state.explicit_owner_targets
            assert int(t.id) in state.manual_kind_targets

        # Undo restores exact previous owners and override sets.
        assert win.editor.undo() is True
        app.processEvents()
        state = res.review_state
        for t in res.targets:
            assert t.host_id == 1
            assert t.manual is False
            assert int(t.id) not in state.explicit_owner_targets
            assert int(t.id) not in state.manual_kind_targets

        # Lasso / batch assign dispatch also expands atomically and undoes cleanly.
        win.editor._dispatch_batch("assign", (("parasite", 2),), 2)
        app.processEvents()
        state = res.review_state
        for t in res.targets:
            assert t.host_id == 2
            assert t.manual is True
            assert int(t.id) in state.explicit_owner_targets
            assert int(t.id) in state.manual_kind_targets

        assert win.editor.undo() is True
        app.processEvents()
        state = res.review_state
        for t in res.targets:
            assert t.host_id == 1
            assert t.manual is False
            assert int(t.id) not in state.explicit_owner_targets
            assert int(t.id) not in state.manual_kind_targets
    finally:
        win._dirty = False
        win.editor.stop()
        win.close()
        app.processEvents()


def test_single_target_move_unassign_reclassify_delete_regroup_live():
    QApplication.instance() or QApplication([])

    def _setup():
        h1 = make_host(1, 100.0, 50.0, equiv_radius=20.0)
        t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
        t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)
        t3 = _target(3, 124.0, 100.0, 5.0, host_id=1)
        res, st = _make_field_result([h1], [t1, t2, t3])
        cv = ContourCanvas(ui_metadata=TCRUZI_PROFILE.ui)
        cv.setScene(QGraphicsScene())
        cv.draw_detections(res, show_overlays=True)
        assert len(st.cluster_contour_groups(res)) == 1
        assert len(_cluster_contours(cv)) == 1
        return res, st, cv

    # Move t1 away: t2 & t3 remain grouped immediately.
    res, st, cv = _setup()
    assert st.apply(res, "move_target", ("parasite", 1), (250.0, 250.0)) is True
    cv.draw_detections(res, show_overlays=True)
    assert [[t.id for t in g] for g in st.cluster_contour_groups(res)] == [[2, 3]]
    assert len(_cluster_contours(cv)) == 1

    # Unassign t2: only t3 left (singleton) -> 0 contours immediately.
    assert st.apply(res, "unassign", ("parasite", 2), None) is True
    cv.draw_detections(res, show_overlays=True)
    assert st.cluster_contour_groups(res) == []
    assert len(_cluster_contours(cv)) == 0

    # Reclassify t1 to flagellated: leaves t2 & t3 grouped immediately.
    res, st, cv = _setup()
    assert st.apply(res, "reclassify_trypomastigote", ("parasite", 1), None) is True
    cv.draw_detections(res, show_overlays=True)
    assert [[t.id for t in g] for g in st.cluster_contour_groups(res)] == [[2, 3]]
    assert len(_cluster_contours(cv)) == 1

    # Discard (delete) t1 leaves t2 & t3 grouped; discarding t2 drops to 0.
    res, st, cv = _setup()
    assert st.apply(res, "discard", ("parasite", 1), None) is True
    cv.draw_detections(res, show_overlays=True)
    assert [[t.id for t in g] for g in st.cluster_contour_groups(res)] == [[2, 3]]
    assert len(_cluster_contours(cv)) == 1
    assert st.apply(res, "discard", ("parasite", 2), None) is True
    cv.draw_detections(res, show_overlays=True)
    assert st.cluster_contour_groups(res) == []
    assert len(_cluster_contours(cv)) == 0


def test_merge_and_redetection_preserve_cluster_overrides_and_undo(tmp_path):
    h1 = make_host(1, 80.0, 50.0, equiv_radius=20.0)
    h2 = make_host(2, 220.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)
    t3 = _target(3, 124.0, 100.0, 5.0, host_id=1)
    win, res, app = _make_window_with_field(tmp_path, [h1, h2], [t1, t2, t3])
    try:
        # Atomically assign the whole cluster to host 2 (explicit overrides).
        win.editor.canvas._set_selection(("parasite", 1))
        win.editor._dispatch("assign", 2)
        app.processEvents()
        for t in res.targets:
            assert t.host_id == 2
            assert int(t.id) in res.review_state.explicit_owner_targets

        # Redetect with fresh hosts + a brand-new auto cluster [t4, t5].
        fresh_t4 = _target(4, 200.0, 180.0, 5.0, host_id=None)
        fresh_t5 = _target(5, 212.0, 180.0, 5.0, host_id=None)
        win.editor.apply_redetection(
            fresh_nuclei=[copy.deepcopy(h1), copy.deepcopy(h2)],
            fresh_border_nuclei=[],
            fresh_parasites=[
                _target(1, 100.0, 100.0, 5.0, host_id=1),
                _target(2, 112.0, 100.0, 5.0, host_id=1),
                _target(3, 124.0, 100.0, 5.0, host_id=1),
                fresh_t4,
                fresh_t5,
            ],
            image_shape=(300, 300),
        )
        app.processEvents()

        by_id = {int(t.id): t for t in res.targets}
        state = res.review_state
        for tid in (1, 2, 3):
            assert by_id[tid].host_id == 2
            assert tid in state.explicit_owner_targets
        # New automatic pair forms a spatial cluster contour group.
        groups = state.cluster_contour_groups(res)
        assert any({int(t.id) for t in g} == {4, 5} for g in groups)

        # Undo restores exact pre-redetection state.
        assert win.editor.undo() is True
        app.processEvents()
        by_id = {int(t.id): t for t in res.targets}
        assert set(by_id.keys()) == {1, 2, 3}
        for tid in (1, 2, 3):
            assert by_id[tid].host_id == 2
            assert tid in res.review_state.explicit_owner_targets
    finally:
        win._dirty = False
        win.editor.stop()
        win.close()
        app.processEvents()


def test_gui_click_assign_expands_cluster_and_undo(tmp_path):
    from PySide6.QtCore import QPointF
    from PySide6.QtTest import QTest


    h1 = make_host(1, 80.0, 50.0, equiv_radius=20.0)
    h2 = make_host(2, 220.0, 50.0, equiv_radius=20.0)
    t1 = _target(1, 100.0, 100.0, 5.0, host_id=1)
    t2 = _target(2, 112.0, 100.0, 5.0, host_id=1)
    t3 = _target(3, 124.0, 100.0, 5.0, host_id=1)
    win, res, app = _make_window_with_field(tmp_path, [h1, h2], [t1, t2, t3])
    try:
        canvas = win.editor.canvas
        def click_scene(x: float, y: float) -> None:
            viewport = canvas.viewport()
            pos = canvas.mapFromScene(QPointF(float(x), float(y)))
            QTest.mouseClick(viewport, Qt.LeftButton, Qt.NoModifier, pos)
            app.processEvents()

        click_scene(100.0, 100.0)  # select first cluster member
        win.editor._dispatch("tool:assign")  # same as pressing 'A'
        app.processEvents()
        click_scene(220.0, 50.0)  # host 2 nucleus -> emits assign
        app.processEvents()

        # The assigned cluster stays one unit with its contour, no auto timer.
        for redraw in (False, True):
            if redraw:
                canvas.draw_detections(res, show_overlays=True)
                app.processEvents()
            assert len(_cluster_contours(canvas)) == 1

        state = res.review_state
        for t in res.targets:
            assert t.host_id == 2
            assert t.manual is True
            assert int(t.id) in state.explicit_owner_targets
            assert int(t.id) in state.manual_kind_targets

        assert win.editor.undo() is True
        app.processEvents()
        state = res.review_state
        for t in res.targets:
            assert t.host_id == 1
            assert t.manual is False
            assert int(t.id) not in state.explicit_owner_targets
            assert int(t.id) not in state.manual_kind_targets

        canvas.draw_detections(res, show_overlays=True)
        app.processEvents()
        assert len(_cluster_contours(canvas)) == 1
    finally:
        win._dirty = False
        win.editor.stop()
        win.close()
        app.processEvents()


def test_gui_lasso_join_ignores_the_caught_nucleus(tmp_path):
    hosts = [make_host(1, 60.0, 60.0, equiv_radius=20.0)]
    targets = [
        _target(1, 100.0, 60.0, 5.0, host_id=1),
        _target(2, 180.0, 60.0, 5.0, host_id=None),
    ]
    win, res, app = _make_window_with_field(tmp_path, hosts, targets)
    try:
        canvas = win.editor.canvas
        canvas._lasso_selection = (("nucleus", 1), ("parasite", 1), ("parasite", 2))
        win.editor._dispatch("merge_clusters")
        app.processEvents()
        assert [t.host_id for t in res.targets] == [1, 1]
        assert res.review_state.split_families == [[[1, 2]]]
        assert len(_cluster_contours(canvas)) == 1
    finally:
        win._dirty = False
        win.close()
        app.processEvents()
