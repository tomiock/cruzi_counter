"""Headless tests for the profile-agnostic review service."""

from __future__ import annotations

import copy
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from _config_helpers import make_config
from _model_helpers import make_host, make_target
from biocounter.core.geometry import rasterize_nuclei_labels
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.service import ReviewService
from tests._field_helpers import make_field

SHAPE = (120, 120)
CFG = make_config()


def _host(nucleus_id: int, x: float, y: float, radius: float = 20.0):
    return make_host(
        id=int(nucleus_id),
        x=float(x),
        y=float(y),
        area=int(3.14159 * radius * radius),
        equiv_radius=float(radius),
        solidity=0.95,
        mean_intensity=120.0,
    )


def _target(
    target_id: int,
    x: float,
    y: float,
    *,
    owner: int | None = None,
    kind: str = "amastigote",
):
    return make_target(
        id=int(target_id),
        x=float(x),
        y=float(y),
        kind=kind,
        core_area=12,
        peak_intensity=200.0,
        tail_length=2.0,
        aspect_ratio=1.0,
        solidity=0.9,
        assigned_cell_id=owner,
    )


def _make_service_field(
    sample_id: str,
    *,
    hosts=None,
    targets=None,
    shape=SHAPE,
    review_state="default",
    reviewed: bool = False,
):
    hosts = list(hosts if hosts is not None else [_host(1, 30, 30)])
    targets = list(targets if targets is not None else [])
    labels = rasterize_nuclei_labels(hosts, [], shape, CFG)
    state = None if review_state is None else review_state
    kwargs = {} if review_state == "default" else {"review_state": state}
    return make_field(
        sample_id=sample_id,
        ch1_path="ch1.png",
        ch2_path="ch2.png",
        hosts=hosts,
        border_hosts=[],
        targets=targets,
        host_labels=labels,
        image_shape=shape,
        image_width=shape[1],
        image_height=shape[0],
        applied_config=CFG,
        reviewed=reviewed,
        **kwargs,
    )


def _service(profile=TCRUZI_PROFILE, *, detector=None):
    return ReviewService(profile, CFG, detector=detector)


# --------------------------------------------------------------- transactions


def test_lazy_state_created_and_removed_on_noop_transaction():
    field = _make_service_field("lazy", review_state=None)
    service = _service()
    before_stats = copy.deepcopy(field.stats)

    outcome = service.apply_transaction(
        field, "delete_territory", ("nucleus", 1)
    )

    assert outcome.changed is False
    assert outcome.created_state_removed is True
    assert field.review_state is None
    assert field.stats == before_stats
    assert service.can_undo(field) is False


def test_lazy_state_removed_on_cleanup_and_error_rollback():
    field = _make_service_field("lazy-error", review_state=None)
    service = _service()

    outcome = service.apply_transaction(field, "exclude", ("nucleus", 999))

    assert outcome.changed is False
    assert outcome.rolled_back is True
    assert outcome.created_state_removed is True
    assert "Nucleus #999 not found." in outcome.error
    assert field.review_state is None


def test_transaction_success_updates_stats_pending_reviewed_and_undo():
    field = _make_service_field(
        "transaction",
        hosts=[_host(1, 40, 40)],
        targets=[_target(1, 45, 40, owner=1)],
        reviewed=True,
    )
    service = _service()
    before_stats = copy.deepcopy(field.stats)
    before_labels = field.result.host_labels

    outcome = service.apply_transaction(field, "lock", ("nucleus", 1))

    assert outcome.changed is True
    assert outcome.pushed_undo is True
    state = field.review_state
    assert state is not None
    assert state.locked_hosts == {1}
    assert state.pending_edits == 1
    assert field.reviewed is False
    assert field.stats != before_stats
    assert field.stats.n_cells_total == 1
    assert service.pending(field) == 1
    assert service.can_undo(field) is True

    assert service.undo(field) is True
    assert field.review_state is not None
    assert field.review_state.locked_hosts == set()
    assert field.review_state.pending_edits == 0
    assert field.reviewed is True
    assert field.stats == before_stats
    assert field.result.host_labels is before_labels
    assert service.can_undo(field) is False


def test_transaction_rollback_restores_labels_hosts_stats_and_state():
    field = _make_service_field(
        "rollback",
        hosts=[_host(1, 30, 30)],
        targets=[_target(1, 35, 30, owner=1)],
        reviewed=True,
    )
    service = _service()
    drawn = service.apply_transaction(
        field,
        "draw_host",
        None,
        [(80, 20), (110, 20), (110, 50), (80, 50)],
    )
    assert drawn.changed is True
    state = field.review_state
    assert state is not None
    created_id = next(iter(state.created_hosts))
    labels_before = field.result.host_labels.copy()
    assert np.any(labels_before == created_id)
    hosts_before = [n.id for n in field.hosts]
    stats_before = copy.deepcopy(field.stats)
    pending_before = state.pending_edits
    reviewed_before = field.reviewed

    outcome = service.apply_transaction(
        field,
        "delete",
        [("nucleus", 999), ("nucleus", created_id)],
    )

    assert outcome.changed is False
    assert outcome.rolled_back is True
    assert "Nucleus #999 not found." in outcome.error
    assert np.array_equal(field.result.host_labels, labels_before)
    assert [n.id for n in field.hosts] == hosts_before
    assert field.review_state is not None
    assert field.review_state.pending_edits == pending_before
    assert created_id in field.review_state.created_hosts
    assert field.stats == stats_before
    assert field.reviewed is reviewed_before


# --------------------------------------------------------------- recompute


@pytest.mark.parametrize("operation", ["recalculate", "relink"])
def test_recompute_changed_pushes_undo(operation):
    field = _make_service_field(
        "changed",
        hosts=[_host(1, 60, 60)],
        targets=[_target(1, 65, 60, owner=None)],
        review_state=None,
    )
    service = _service()

    if operation == "recalculate":
        outcome = service.recalculate(field, undo_on_change=True)
    else:
        outcome = service.relink(field)

    assert outcome.ran is True
    assert outcome.changed is True
    assert outcome.pushed_undo is True
    assert service.can_undo(field) is True
    target = next(p for p in field.targets if p.id == 1)
    assert target.host_id == 1


@pytest.mark.parametrize("operation", ["recalculate", "relink"])
def test_recompute_noop_does_not_push_undo(operation):
    field = _make_service_field(
        "noop",
        hosts=[_host(1, 60, 60)],
        targets=[_target(1, 65, 60, owner=1)],
    )
    first = _service()
    if operation == "recalculate":
        first.recalculate(field, undo_on_change=True)
    else:
        first.relink(field)

    second = _service()
    if operation == "recalculate":
        outcome = second.recalculate(field, undo_on_change=True)
    else:
        outcome = second.relink(field)

    assert outcome.ran is True
    assert outcome.changed is False
    assert outcome.pushed_undo is False
    assert second.can_undo(field) is False


# --------------------------------------------------------------- redetection


def test_redetect_area_injected_detector_preserves_locks_edits_and_undo():
    shape = (200, 360)
    hosts = [_host(1, 80, 80), _host(2, 270, 80)]
    targets = [_target(1, 85, 80, owner=1)]
    field = _make_service_field(
        "redetect-area",
        hosts=hosts,
        targets=targets,
        shape=shape,
    )
    service = _service()
    assert service.apply_transaction(field, "lock", ("nucleus", 1)).changed
    assert service.apply_transaction(field, "exclude", ("nucleus", 2)).changed
    state = field.review_state
    assert state is not None
    labels_before = field.result.host_labels.copy()
    host_ids_before = [n.id for n in field.hosts]
    pending_before = state.pending_edits
    assert pending_before == 2

    fresh_hosts = [_host(1, 81, 80), _host(2, 210, 95, radius=16.0)]
    fresh_labels = rasterize_nuclei_labels(fresh_hosts, [], shape, CFG)
    calls = []

    def detector(image_set, config, *, host_stages, target_stages, expected_shape):
        calls.append((host_stages, target_stages, expected_shape))
        return SimpleNamespace(
            hosts=fresh_hosts,
            border_hosts=[],
            host_labels=fresh_labels,
            targets=None,
            image_shape=shape,
        )

    outcome = service.redetect_area(
        field,
        [(0, 0), (360, 0), (360, 200), (0, 200)],
        scope="ch1",
        detector=detector,
    )

    assert outcome.error is None
    assert outcome.ran is True
    assert outcome.changed is True
    assert outcome.pushed_undo is True
    assert calls == [(True, False, shape)]
    assert state.locked_hosts == {1}
    assert state.excluded_hosts == {2}
    assert state.pending_edits == pending_before
    assert {1, 2}.issubset({n.id for n in field.hosts})
    assert any(n.id not in {1, 2} for n in field.hosts)
    assert service.can_undo(field) is True

    assert service.undo(field) is True
    assert [n.id for n in field.hosts] == host_ids_before
    assert np.array_equal(field.result.host_labels, labels_before)
    assert field.review_state is not None
    assert field.review_state.pending_edits == pending_before
    assert field.review_state.locked_hosts == {1}
    assert field.review_state.excluded_hosts == {2}


def test_apply_redetection_fresh_data_preserves_locks_edits_and_undo():
    shape = (200, 360)
    field = _make_service_field(
        "apply-redetect",
        hosts=[_host(1, 80, 80)],
        targets=[_target(1, 85, 80, owner=1)],
        shape=shape,
    )
    service = _service()
    assert service.apply_transaction(
        field, "reclassify_trypomastigote", ("parasite", 1)
    ).changed
    assert service.apply_transaction(field, "lock", ("nucleus", 1)).changed
    state = field.review_state
    assert state is not None
    labels_before = field.result.host_labels.copy()
    pending_before = state.pending_edits
    hosts_before = [n.id for n in field.hosts]
    targets_before = [p.id for p in field.targets]

    fresh_hosts = [_host(1, 81, 80), _host(2, 220, 100)]
    fresh_labels = rasterize_nuclei_labels(fresh_hosts, [], shape, CFG)
    fresh_targets = [_target(1, 225, 100, owner=2)]

    outcome = service.apply_redetection(
        field,
        fresh_nuclei=fresh_hosts,
        fresh_border_nuclei=[],
        fresh_nuclei_labels=fresh_labels,
        fresh_parasites=fresh_targets,
        image_shape=shape,
    )

    assert outcome.error is None
    assert outcome.ran is True
    assert outcome.changed is True
    assert outcome.pushed_undo is True
    assert state.locked_hosts == {1}
    assert any(n.id not in {1} for n in field.hosts)
    original = next(p for p in field.targets if p.id == 1)
    assert original.kind == "amastigote"
    assert original.flagellated is True
    assert len(field.targets) >= 2
    assert service.can_undo(field) is True

    assert service.undo(field) is True
    assert [n.id for n in field.hosts] == hosts_before
    assert [p.id for p in field.targets] == targets_before
    assert np.array_equal(field.result.host_labels, labels_before)
    assert field.review_state is not None
    assert field.review_state.pending_edits == pending_before
    assert field.review_state.locked_hosts == {1}
    restored = next(p for p in field.targets if p.id == 1)
    assert restored.kind == "amastigote"
    assert restored.flagellated is True


# --------------------------------------------------------------- contour


def test_commit_contour_valid_then_unchanged_and_undo():
    field = _make_service_field(
        "contour-valid",
        hosts=[_host(1, 60, 60)],
        reviewed=True,
    )
    service = _service()
    state = field.review_state
    assert state is not None
    labels_before = field.result.host_labels.copy()
    area_before = field.hosts[0].area
    points = [(35, 35), (85, 35), (85, 85), (35, 85)]

    outcome = service.commit_contour(field, 1, points)

    assert outcome.changed is True
    assert outcome.pushed_undo is True
    host = next(n for n in field.hosts if n.id == 1)
    assert host.contour_xy == points
    assert host.manual is True
    assert host.area != area_before
    assert np.any(field.result.host_labels == 1)
    assert state.pending_edits == 1
    assert field.reviewed is False

    unchanged = service.commit_contour(field, 1, points)
    assert unchanged.changed is False
    assert unchanged.pushed_undo is False
    assert unchanged.message == "Nucleus #1 contour unchanged — no edit recorded"
    assert state.pending_edits == 1

    assert service.undo(field) is True
    restored = next(n for n in field.hosts if n.id == 1)
    assert restored.contour_xy is None
    assert restored.manual is False
    assert restored.area == area_before
    assert np.array_equal(field.result.host_labels, labels_before)
    assert field.review_state is not None
    assert field.review_state.pending_edits == 0
    assert field.reviewed is True


def test_commit_contour_invalid_locked_rejected_and_failed_rollback():
    locked_field = _make_service_field("contour-locked", hosts=[_host(1, 60, 60)])
    locked_service = _service()
    assert locked_service.apply_transaction(
        locked_field, "lock_geometry", ("nucleus", 1)
    ).changed
    locked_outcome = locked_service.commit_contour(
        locked_field, 1, [(35, 35), (85, 35), (85, 85), (35, 85)]
    )
    assert locked_outcome.error == "Restore or unlock the nucleus before editing its contour."
    assert locked_outcome.changed is False
    assert locked_field.review_state.pending_edits == 1

    rejected_field = _make_service_field("contour-rejected", hosts=[_host(1, 60, 60)])
    rejected_service = _service()
    rejected = rejected_service.commit_contour(rejected_field, 1, [(1, 1), (2, 2)])
    assert rejected.error.startswith("Committed contour rejected:")
    assert rejected.changed is False
    assert rejected_field.review_state.pending_edits == 0
    assert rejected_service.can_undo(rejected_field) is False

    failed_field = _make_service_field("contour-failed", hosts=[_host(1, 60, 60)])
    failed_service = _service()
    labels_before = failed_field.result.host_labels.copy()
    failed = failed_service.commit_contour(
        failed_field, 1, [(150, 150), (170, 150), (170, 170), (150, 170)]
    )
    assert failed.error.startswith("Contour edit for nucleus #1 failed:")
    assert failed.rolled_back is True
    assert failed.changed is False
    assert np.array_equal(failed_field.result.host_labels, labels_before)
    assert failed_field.hosts[0].contour_xy is None
    assert failed_field.review_state.pending_edits == 0


# --------------------------------------------------------------- headless / profile


def test_service_import_is_headless_without_qt():
    code = (
        "import sys; "
        "import biocounter.review.service as service; "
        "assert hasattr(service, 'ReviewService'); "
        "assert 'PySide6' not in sys.modules"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def test_service_accepts_generic_profile_object():
    generic = SimpleNamespace(
        profile_id="generic-profile",
        config_schema=CONFIG_SCHEMA,
        classes=TCRUZI_PROFILE.classes,
        counts=TCRUZI_PROFILE.counts,
        channels=(),
        stages=(),
        review_policy=TCRUZI_PROFILE.review_policy,
        legacy_sessions=(),
    )
    field = _make_service_field("generic", review_state=None)
    service = _service(generic)

    assert service.schema is CONFIG_SCHEMA
    outcome = service.apply_transaction(field, "lock", ("nucleus", 1))

    assert outcome.changed is True
    assert field.review_state is not None
    assert field.review_state.profile is generic
    assert field.review_state.locked_hosts == {1}
    assert service.can_undo(field) is True
