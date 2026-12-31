"""Tests for ticket 10: one link per cluster/split part/singleton assignment unit."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QApplication,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsScene,
)

from biocounter.core.api import FieldStats, LinkAnchor, render_overlay
from biocounter.core.models import Geometry
from biocounter.profiles.tcruzi.config import DEFAULT_CONFIG
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.profiles.tcruzi.ui import (
    TCRUZI_OVERLAY_LABELS,
    TCRUZI_OVERLAY_STYLE,
)
from biocounter.review.export import _link_anchors_for_overlay, _overlay_inputs
from biocounter.review.state import ReviewState
from biocounter.ui.canvas import ContourCanvas, _DEFAULT_LINK_ALPHA
from _model_helpers import make_host, make_target


def _target(tid, x, y, r=5.0, *, host_id=None, flagellated=False):
    geom = Geometry(
        x=float(x),
        y=float(y),
        area=int(round(3.14159 * r * r)),
        solidity=1.0,
        equiv_radius=float(r),
    )
    return make_target(
        tid,
        x,
        y,
        geometry=geom,
        class_id="amastigote",
        host_id=host_id,
        flagellated=flagellated,
    )


def _make_result(hosts, targets, *, border_hosts=(), shape=(300, 300)):
    h, w = shape
    result = SimpleNamespace(
        hosts=list(hosts),
        border_hosts=list(border_hosts),
        border_nuclei=list(border_hosts),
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
        image_set=SimpleNamespace(sample_id="links", metadata={}),
        diagnostics=[],
        review_state=None,
    )
    state = ReviewState(profile=TCRUZI_PROFILE)
    result.review_state = state
    return result, state


def _line_items(canvas: ContourCanvas) -> list[QGraphicsLineItem]:
    return [
        item for item in canvas._overlay_items if isinstance(item, QGraphicsLineItem)
    ]


def test_cluster_link_anchors_units_centroids_border_hosts_and_orphans():
    h1 = make_host(1, 100.0, 60.0)
    h2 = make_host(2, 400.0, 60.0)
    hb = make_host(7, -10.0, 60.0)
    hb.border_state = "out"
    targets = [
        _target(1, 200.0, 150.0, host_id=1),
        _target(2, 212.0, 150.0, host_id=1),
        _target(3, 224.0, 150.0, host_id=1),
        _target(4, 350.0, 220.0, host_id=2),
        _target(5, 250.0, 300.0),
        _target(6, 262.0, 300.0),
        _target(7, 300.0, 300.0, flagellated=True),
        _target(8, 50.0, 150.0, host_id=7),
    ]
    result, state = _make_result([h1, h2], targets, border_hosts=[hb])

    anchors = state.cluster_link_anchors(result)
    assert [(a.host_id, a.member_ids) for a in anchors] == [
        (1, (1, 2, 3)),
        (2, (4,)),
        (7, (8,)),
    ]
    cluster = anchors[0]
    assert (cluster.start_x, cluster.start_y) == pytest.approx((212.0, 150.0))
    assert (cluster.end_x, cluster.end_y) == pytest.approx((100.0, 60.0))
    singleton = anchors[1]
    assert (singleton.start_x, singleton.start_y) == pytest.approx((350.0, 220.0))
    border = anchors[2]
    assert (border.start_x, border.start_y) == pytest.approx((50.0, 150.0))
    assert (border.end_x, border.end_y) == pytest.approx((-10.0, 60.0))

    # Discarding the bridge member splits the remaining targets into singletons.
    state.discarded_targets.add(2)
    anchors_after = state.cluster_link_anchors(result)
    assert [(a.host_id, a.member_ids) for a in anchors_after] == [
        (1, (1,)),
        (1, (3,)),
        (2, (4,)),
        (7, (8,)),
    ]
    assert (anchors_after[0].start_x, anchors_after[0].start_y) == pytest.approx(
        (200.0, 150.0)
    )
    assert (anchors_after[1].start_x, anchors_after[1].start_y) == pytest.approx(
        (224.0, 150.0)
    )


def test_cluster_link_anchors_split_parts_remerge_and_tie_subclusters():
    h1 = make_host(1, 100.0, 50.0)
    h2 = make_host(2, 400.0, 50.0)
    targets = [
        _target(1, 200.0, 150.0, host_id=1),
        _target(2, 212.0, 150.0, host_id=1),
        _target(3, 224.0, 150.0, host_id=1),
        _target(4, 236.0, 150.0, host_id=1),
    ]
    result, state = _make_result([h1], targets)
    state.split_families = [[[1, 2], [3, 4]]]

    anchors = state.cluster_link_anchors(result)
    assert [(a.host_id, a.member_ids) for a in anchors] == [
        (1, (1, 2)),
        (1, (3, 4)),
    ]
    assert (anchors[0].start_x, anchors[0].start_y) == pytest.approx((206.0, 150.0))
    assert (anchors[1].start_x, anchors[1].start_y) == pytest.approx((230.0, 150.0))

    # A singleton part still gets its own link.
    state.split_families = [[[1, 2], [3]]]
    state.discarded_targets.add(4)
    anchors = state.cluster_link_anchors(result)
    assert [a.member_ids for a in anchors] == [(1, 2), (3,)]
    assert (anchors[1].start_x, anchors[1].start_y) == pytest.approx((224.0, 150.0))
    state.discarded_targets.clear()

    # Re-merging restores one link at the centroid of all four members.
    state.split_families = []
    anchors = state.cluster_link_anchors(result)
    assert [(a.host_id, a.member_ids) for a in anchors] == [(1, (1, 2, 3, 4))]
    assert (anchors[0].start_x, anchors[0].start_y) == pytest.approx((218.0, 150.0))

    # A spatial cluster split by ownership emits one anchor per owner subgroup.
    tie_targets = [
        _target(11, 300.0, 150.0, host_id=1),
        _target(12, 312.0, 150.0, host_id=1),
        _target(13, 324.0, 150.0, host_id=2),
        _target(14, 336.0, 150.0, host_id=2),
    ]
    tie_result, tie_state = _make_result([h1, h2], tie_targets)
    tie_anchors = tie_state.cluster_link_anchors(tie_result)
    assert [(a.host_id, a.member_ids) for a in tie_anchors] == [
        (1, (11, 12)),
        (2, (13, 14)),
    ]
    assert (tie_anchors[0].start_x, tie_anchors[0].start_y) == pytest.approx(
        (306.0, 150.0)
    )
    assert (tie_anchors[1].start_x, tie_anchors[1].start_y) == pytest.approx(
        (330.0, 150.0)
    )


def test_render_overlay_draws_one_link_per_anchor_and_respects_show_links():
    h1 = make_host(1, 100.0, 100.0)
    t1 = _target(1, 150.0, 160.0, host_id=1)
    t2 = _target(2, 170.0, 160.0, host_id=1)
    stats = FieldStats(values={}, per_host_counts={1: 2})
    base = np.zeros((250, 300, 3), dtype=np.uint8)
    kwargs = dict(
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
        show_hud=False,
        show_numbers=False,
    )
    without = render_overlay(base, [h1], [t1, t2], stats, show_links=False, **kwargs)
    anchor = LinkAnchor(
        start_x=160.0,
        start_y=160.0,
        end_x=100.0,
        end_y=100.0,
        host_id=1,
        member_ids=(1, 2),
    )
    with_anchor = render_overlay(
        base, [h1], [t1, t2], stats, link_anchors=[anchor], **kwargs
    )
    with_empty = render_overlay(
        base, [h1], [t1, t2], stats, link_anchors=[], **kwargs
    )
    with_fallback = render_overlay(base, [h1], [t1, t2], stats, **kwargs)
    no_links_anchor = render_overlay(
        base,
        [h1],
        [t1, t2],
        stats,
        show_links=False,
        link_anchors=[anchor],
        **kwargs,
    )
    assert np.array_equal(no_links_anchor, without)
    assert np.array_equal(with_empty, without)
    diff_anchor = int(np.any(with_anchor != without, axis=2).sum())
    diff_fallback = int(np.any(with_fallback != without, axis=2).sum())
    assert diff_anchor > 0
    assert diff_fallback > diff_anchor


def test_export_link_anchors_are_truth_only_and_drop_excluded_owners():
    h1 = make_host(1, 100.0, 60.0)
    h2 = make_host(2, 250.0, 60.0)
    h3 = make_host(3, 400.0, 60.0)
    h4 = make_host(4, 550.0, 60.0)
    h4.border_state = "out"
    targets = [
        _target(1, 200.0, 150.0, host_id=1),
        _target(2, 212.0, 150.0, host_id=1),
        _target(3, 250.0, 220.0, host_id=2),
        _target(4, 400.0, 220.0, host_id=3),
        _target(5, 550.0, 220.0, host_id=4),
        _target(6, 300.0, 280.0),
        _target(7, 312.0, 280.0),
    ]
    result, state = _make_result([h1, h2, h3, h4], targets)
    state.excluded_hosts = {2}
    state.discarded_hosts = {3}

    overlay_hosts, overlay_targets = _overlay_inputs(result, TCRUZI_PROFILE)
    # Excluded hosts remain in the overlay host list (and are filtered from
    # link anchors below); discarded hosts are removed entirely.
    assert {int(h.id) for h in overlay_hosts} == {1, 2, 4}
    by_id = {int(t.id): t for t in overlay_targets}
    assert by_id[3].host_id is None
    assert by_id[4].host_id is None
    assert by_id[5].host_id == 4
    assert by_id[1].host_id == 1

    anchors = _link_anchors_for_overlay(
        result, TCRUZI_PROFILE, overlay_hosts, overlay_targets
    )
    assert [(a.host_id, a.member_ids) for a in anchors] == [(1, (1, 2))]
    assert (anchors[0].start_x, anchors[0].start_y) == pytest.approx((206.0, 150.0))
    assert (anchors[0].end_x, anchors[0].end_y) == pytest.approx((100.0, 60.0))


def test_canvas_cluster_links_styles_scope_toggle_and_zoom():
    QApplication.instance() or QApplication([])
    h1 = make_host(1, 100.0, 60.0)
    h2 = make_host(2, 250.0, 60.0)
    h3 = make_host(3, 400.0, 60.0)
    h3.border_state = "out"
    h4 = make_host(4, 550.0, 60.0)
    h4.border_state = "out"
    targets = [
        _target(1, 100.0, 200.0, host_id=1),
        _target(2, 112.0, 200.0, host_id=1),
        _target(3, 250.0, 200.0, host_id=2),
        _target(4, 400.0, 200.0, host_id=3),
        _target(5, 550.0, 200.0, host_id=4),
        _target(6, 300.0, 280.0),
        _target(7, 312.0, 280.0),
    ]
    result, state = _make_result([h1, h2, h3], targets, border_hosts=[h4])
    state.excluded_hosts = {2}
    state.discarded_hosts = {3}

    canvas = ContourCanvas(ui_metadata=TCRUZI_PROFILE.ui)
    canvas.setScene(QGraphicsScene())
    canvas.set_review_marks(excluded_nuclei={2}, discarded_nuclei={3}, redraw=False)
    canvas.draw_detections(
        result, show_overlays=True, show_links=True, show_numbers=False
    )

    lines = _line_items(canvas)
    assert len(lines) == 4
    by_end_x = {round(line.line().p2().x()): line for line in lines}
    assert set(by_end_x) == {100, 250, 400, 550}

    cluster_line = by_end_x[100]
    assert cluster_line.line().p1().x() == pytest.approx(106.0)
    assert cluster_line.line().p1().y() == pytest.approx(200.0)
    assert cluster_line.pen().color().red() == TCRUZI_OVERLAY_STYLE.link_color[0]
    assert cluster_line.pen().color().green() == TCRUZI_OVERLAY_STYLE.link_color[1]
    assert cluster_line.pen().color().blue() == TCRUZI_OVERLAY_STYLE.link_color[2]
    assert cluster_line.pen().color().alpha() == _DEFAULT_LINK_ALPHA
    assert cluster_line.pen().style() == Qt.SolidLine
    assert cluster_line.pen().widthF() == pytest.approx(
        TCRUZI_OVERLAY_STYLE.link_width
    )

    excluded_line = by_end_x[250]
    assert excluded_line.pen().color().getRgb() == (135, 145, 155, 90)
    assert excluded_line.pen().style() == Qt.SolidLine
    discarded_line = by_end_x[400]
    assert discarded_line.pen().color().getRgb() == (135, 145, 155, 90)
    assert discarded_line.pen().style() == Qt.SolidLine
    border_line = by_end_x[550]
    assert border_line.pen().color() == canvas._border_out_color
    assert border_line.pen().style() == Qt.DashLine

    for line in lines:
        assert line.pen().isCosmetic() is True
        assert line.zValue() == 5
        assert line.acceptedMouseButtons() == Qt.NoButton
        assert not (line.flags() & QGraphicsItem.GraphicsItemFlag.ItemIsSelectable)
        assert not (line.flags() & QGraphicsItem.GraphicsItemFlag.ItemIsFocusable)

    # Pan/zoom keeps the pen width cosmetic and the scene geometry unchanged.
    line_shape_before = cluster_line.line()
    canvas.scale(2.0, 2.0)
    assert cluster_line.pen().isCosmetic() is True
    assert cluster_line.pen().widthF() == pytest.approx(
        TCRUZI_OVERLAY_STYLE.link_width
    )
    assert cluster_line.line() == line_shape_before

    # L toggle (show_links flag) hides only links; V/overlays hides everything.
    canvas.draw_detections(
        result, show_overlays=True, show_links=False, show_numbers=False
    )
    assert _line_items(canvas) == []
    canvas.draw_detections(
        result, show_overlays=False, show_links=True, show_numbers=False
    )
    assert canvas._overlay_items == []
    canvas.draw_detections(
        result, show_overlays=True, show_links=True, show_numbers=False
    )
    assert len(_line_items(canvas)) == 4

    # Scope: links require both roles visible.
    for scope in ("ch1", "ch2"):
        canvas.set_scope(scope)
        assert _line_items(canvas) == []
    canvas.set_scope("combined")
    assert len(_line_items(canvas)) == 4


def test_canvas_cluster_links_update_live_with_split_remerge_and_move():
    QApplication.instance() or QApplication([])
    h1 = make_host(1, 100.0, 50.0, equiv_radius=40.0)
    targets = [
        _target(1, 200.0, 150.0, host_id=1),
        _target(2, 212.0, 150.0, host_id=1),
        _target(3, 224.0, 150.0, host_id=1),
        _target(4, 236.0, 150.0, host_id=1),
    ]
    result, state = _make_result([h1], targets)
    canvas = ContourCanvas(ui_metadata=TCRUZI_PROFILE.ui)
    canvas.setScene(QGraphicsScene())
    canvas.draw_detections(
        result, show_overlays=True, show_links=True, show_numbers=False
    )
    lines = _line_items(canvas)
    assert len(lines) == 1
    assert lines[0].line().p1().x() == pytest.approx(218.0)

    state.split_families = [[[1, 2], [3, 4]]]
    canvas.draw_detections(
        result, show_overlays=True, show_links=True, show_numbers=False
    )
    lines = _line_items(canvas)
    assert len(lines) == 2
    assert sorted(round(line.line().p1().x()) for line in lines) == [206, 230]

    state.split_families = []
    targets[1].x = 216.0
    canvas.draw_detections(
        result, show_overlays=True, show_links=True, show_numbers=False
    )
    lines = _line_items(canvas)
    assert len(lines) == 1
    assert lines[0].line().p1().x() == pytest.approx(219.0)
