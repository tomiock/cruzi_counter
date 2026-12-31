"""Offscreen UI tests for ticket 04 manual cluster split/merge visuals and radial actions."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest
from PySide6.QtCore import QPointF, Qt
from PySide6.QtWidgets import QApplication, QGraphicsPolygonItem, QGraphicsScene, QPushButton

from biocounter.core.api import FieldStats
from biocounter.core.models import Geometry
from biocounter.profiles.tcruzi.config import DEFAULT_CONFIG
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.profiles.tcruzi.ui import UI_METADATA
from biocounter.review.state import ReviewState
from biocounter.ui.canvas import ContourCanvas
from biocounter.ui.channels import scope_allows_action
from _model_helpers import make_host, make_target


@pytest.fixture(scope="module")
def qapp():
    app = QApplication.instance() or QApplication([])
    return app


def _target(tid: int, x: float, y: float, r: float = 5.0, *, host_id=None):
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


def _make_canvas(result):
    canvas = ContourCanvas(ui_metadata=TCRUZI_PROFILE.ui)
    canvas.setScene(QGraphicsScene())
    canvas.draw_detections(result, show_overlays=True)
    return canvas


def _contour_polygons(canvas: ContourCanvas):
    return [
        item
        for item in canvas._overlay_items
        if isinstance(item, QGraphicsPolygonItem) and item.zValue() in (3, 4)
    ]


def test_canvas_selection_highlights_only_selected_split_part(qapp):
    h1 = make_host(1, 100.0, 40.0, equiv_radius=20.0)
    # Four close parasites forming one cluster, then split into {1,2} and {3,4}.
    targets = [
        _target(1, 100.0, 100.0, 5.0),
        _target(2, 113.0, 100.0, 5.0),
        _target(3, 126.0, 100.0, 5.0),
        _target(4, 139.0, 100.0, 5.0),
    ]
    result, state = _make_field_result([h1], targets)
    state.split_targets(result, {1, 2})

    canvas = _make_canvas(result)
    qapp.processEvents()

    # No selection -> two base contours (z=3), zero highlights (z=4).
    polys = _contour_polygons(canvas)
    assert sum(1 for item in polys if item.zValue() == 3) == 2
    assert sum(1 for item in polys if item.zValue() == 4) == 0

    # Selecting member 1 highlights only its part's contour.
    canvas._set_selection(("parasite", 1))
    qapp.processEvents()
    polys = _contour_polygons(canvas)
    bases = [item for item in polys if item.zValue() == 3]
    highlights = [item for item in polys if item.zValue() == 4]
    assert len(bases) == 2
    assert len(highlights) == 1
    hl = highlights[0]
    assert hl.brush().style() == Qt.NoBrush
    assert hl.pen().isCosmetic()
    assert hl.pen().style() == Qt.DashLine
    assert hl.pen().color() == canvas._select_color
    assert hl.acceptedMouseButtons() == Qt.NoButton
    assert hl.flags().value == 0

    # Hiding annotations with V removes contours and highlights from scene.
    canvas._overlays_hidden = True
    canvas._apply_hidden_state()
    qapp.processEvents()
    assert all(not item.isVisible() for item in _contour_polygons(canvas))


def test_split_and_merge_are_rejected_in_host_scope():
    assert not scope_allows_action("ch1", "split_cluster", UI_METADATA)
    assert not scope_allows_action("ch1", "merge_clusters", UI_METADATA)
    assert scope_allows_action("ch2", "split_cluster", UI_METADATA)
    assert scope_allows_action("ch2", "merge_clusters", UI_METADATA)
    assert scope_allows_action("combined", "split_cluster", UI_METADATA)
    assert scope_allows_action("combined", "merge_clusters", UI_METADATA)


def test_canvas_radial_split_and_merge_visibility(qapp):
    h1 = make_host(1, 100.0, 40.0, equiv_radius=20.0)
    targets = [
        _target(1, 100.0, 100.0, 5.0),
        _target(2, 113.0, 100.0, 5.0),
        _target(3, 126.0, 100.0, 5.0),
        _target(4, 139.0, 100.0, 5.0),
    ]
    result, state = _make_field_result([h1], targets)
    canvas = _make_canvas(result)
    canvas.resize(400, 400)
    qapp.processEvents()

    # Before split: single radial has Split, not Merge.
    canvas._open_radial(QPointF(100.0, 100.0), ("parasite", 1))
    qapp.processEvents()
    menu = canvas._radial
    assert menu is not None
    split_btn = menu.findChild(QPushButton, "review_radial_split_cluster")
    merge_btn = menu.findChild(QPushButton, "review_radial_merge_clusters")
    assert split_btn is not None and split_btn.toolTip() == "Separar cúmulo"
    assert merge_btn is None
    canvas._destroy_radial()

    # After split: single radial has both Split and Merge.
    state.split_targets(result, {1, 2})
    canvas._open_radial(QPointF(100.0, 100.0), ("parasite", 1))
    qapp.processEvents()
    menu = canvas._radial
    assert menu is not None
    assert menu.findChild(QPushButton, "review_radial_split_cluster") is not None
    merge_btn = menu.findChild(QPushButton, "review_radial_merge_clusters")
    assert merge_btn is not None and merge_btn.toolTip() == "Unir subcúmulos"
    canvas._destroy_radial()

    # Group radial with lasso selection shows both actions.
    canvas._lasso_selection = (("parasite", 1), ("parasite", 2))
    canvas._open_group_radial(QPointF(100.0, 100.0))
    qapp.processEvents()
    menu = canvas._radial
    assert menu is not None
    assert menu.findChild(QPushButton, "review_radial_split_cluster") is not None
    assert menu.findChild(QPushButton, "review_radial_merge_clusters") is not None
    canvas._destroy_radial()
