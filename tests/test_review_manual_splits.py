"""Core tests for ticket 04 manual split families and atomic part ownership."""

from __future__ import annotations

import copy

import pytest

from _config_helpers import make_config
from _field_helpers import make_field
from _model_helpers import make_host, make_target
from biocounter.core.association import _expand_split_families
from biocounter.profiles.tcruzi.association import _params
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.service import ReviewService
from biocounter.review.state import ReviewState


def _target(
    tid: int,
    x: float,
    y: float,
    *,
    radius: float = 4.0,
    manual: bool = False,
    host_id: int | None = None,
):
    return make_target(
        id=tid,
        x=float(x),
        y=float(y),
        class_id="amastigote",
        core_area=int(round(3.14159265 * radius * radius)),
        manual=manual,
        host_id=host_id,
    )


def _host(nid: int, x: float, y: float, *, radius: float = 40.0):
    return make_host(
        id=nid,
        x=float(x),
        y=float(y),
        area=int(round(3.14159265 * radius * radius)),
        equiv_radius=float(radius),
        border_state="in",
    )


def _field(hosts, targets, *, shape=(400, 400)):
    config = make_config()
    field = make_field(
        sample_id="split-field",
        hosts=list(hosts),
        targets=list(targets),
        image_width=shape[1],
        image_height=shape[0],
        applied_config=config,
        review_state=ReviewState(profile=TCRUZI_PROFILE),
    )
    return field, field.review_state, config


def test_split_merge_roundtrip_validation_and_pruning():
    hosts = [_host(1, 100.0, 100.0)]
    targets = [_target(tid, 40.0 + 10 * (tid - 1), 100.0) for tid in range(1, 5)]
    field, state, _ = _field(hosts, targets)

    assert state.split_targets(field, {1, 2})
    assert state.split_families == [[[1, 2], [3, 4]]]
    payload = state.to_dict()
    loaded = ReviewState.from_dict(copy.deepcopy(payload), TCRUZI_PROFILE)
    assert loaded.split_families == [[[1, 2], [3, 4]]]

    assert state.split_targets(field, 1)
    assert state.split_families == [[[1], [2], [3, 4]]]

    with pytest.raises(ValueError, match="non-empty"):
        state.split_targets(field, ())
    with pytest.raises(ValueError, match="proper subset"):
        state.split_targets(field, {3, 4})

    invalid = copy.deepcopy(payload)
    invalid["split_families"] = [[[1, 2], [1, 3]]]
    with pytest.raises(ValueError, match="multiple parts"):
        ReviewState.from_dict(invalid, TCRUZI_PROFILE)

    state.split_families = [[[1, 99], [2]]]
    state.validate_against(field)
    assert state.split_families == [[[1], [2]]]
    state.discarded_targets.add(2)
    state.validate_against(field)
    assert state.split_families == []


def test_atomic_part_assignment_unassign_recalc_and_merge():
    hosts = [_host(1, 100.0, 100.0), _host(2, 235.0, 100.0)]
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 158.0, 100.0),
        _target(3, 171.0, 100.0),
        _target(4, 184.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    assert state.split_targets(field, {1, 2})

    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [1, 1, 2, 2]
    assert all(t.in_cluster for t in field.targets)

    assert state.apply(field, "unassign", ("parasite", 1))
    assert [t.host_id for t in field.targets] == [None, None, 2, 2]
    assert state.split_families == [[[1, 2], [3, 4]]]

    assert state.apply(field, "assign", ("parasite", 1), 2)
    assert [t.host_id for t in field.targets] == [2, 2, 2, 2]
    assert state.split_families == [[[1, 2], [3, 4]]]

    # Merging always works: an unassigned part joins the owner of the rest.
    assert state.apply(field, "unassign", ("parasite", 1))
    assert state.merge_split_family(field, {1})
    assert state.split_families == [[[1, 2, 3, 4]]]
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [2, 2, 2, 2]


def test_split_never_changes_owners_and_merge_takes_the_larger_part():
    hosts = [_host(1, 100.0, 100.0), _host(2, 235.0, 100.0)]
    targets = [_target(tid, 133.0 + 13 * tid, 100.0) for tid in range(1, 5)]
    field, state, _ = _field(hosts, targets)
    state.recalculate(field)
    owners = [t.host_id for t in field.targets]
    assert owners == [1, 1, 2, 2]  # one spatial group, two outlines

    with pytest.raises(ValueError, match="multiple clusters"):
        state.split_targets(field, {2, 3})
    with pytest.raises(ValueError, match="proper subset"):
        state.split_targets(field, {1, 2})
    assert state.split_targets(field, {1})
    assert state.split_families == [[[1], [2]]]
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == owners

    # (size of part on nucleus 1, size on nucleus 2, selected mark, merged owner)
    for first, second, pick, expected in ((2, 1, 3, 1), (1, 1, 2, 2), (1, 1, 1, 1)):
        ids = list(range(1, first + second + 1))
        trial, trial_state, _ = _field(
            hosts, [_target(tid, 132.0 + 13 * tid, 100.0) for tid in ids]
        )
        for target in trial.targets:
            target.host_id = 1 if target.id <= first else 2
        trial_state.split_families = [[ids[:first], ids[first:]]]
        assert trial_state.merge_split_family(trial, {pick})
        assert [t.host_id for t in trial.targets] == [expected] * len(ids)


def test_family_tie_leaves_whole_part_orphaned_without_mixing():
    hosts = [_host(1, 60.0, 100.0), _host(2, 220.0, 100.0)]
    targets = [
        _target(1, 135.0, 100.0),
        _target(2, 145.0, 100.0),
        _target(3, 155.0, 100.0),
        _target(4, 165.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    assert state.split_targets(field, {1, 2})
    state.recalculate(field)

    # Part {1,2} is tied between hosts 1 and 2: whole part orphaned.
    assert field.targets[0].host_id is None
    assert field.targets[1].host_id is None
    # Part {3,4} is closer to host 2 and assigned atomically.
    assert field.targets[2].host_id == 2
    assert field.targets[3].host_id == 2
    assert field.targets[0].in_cluster and field.targets[1].in_cluster
    warnings = field.diagnostics.get("association")
    text = repr(warnings)
    assert "ambiguous tie" in text


def test_part_almost_touches_host_and_singleton_parts_have_no_contour():
    hosts = [_host(1, 100.0, 100.0)]
    xs = [145.0 + 15 * idx for idx in range(8)]
    targets = [_target(tid, x, 100.0) for tid, x in enumerate(xs, start=1)]
    field, state, _ = _field(hosts, targets)
    # {1,8} is a valid part of the connected chain; member 1 touches host,
    # member 8 is far beyond the cutoff: the whole part must follow host 1.
    assert state.split_targets(field, {1, 8})
    state.recalculate(field)
    assert field.targets[0].host_id == 1
    assert field.targets[7].host_id == 1

    # Nested split isolates members 1 and 8 into singleton parts.
    assert state.split_targets(field, 1)
    assert state.split_families == [[[1], [2, 3, 4, 5, 6, 7], [8]]]
    state.recalculate(field)
    assert field.targets[0].host_id == 1
    assert field.targets[7].host_id == 1  # splitting never orphans
    assert field.targets[0].in_cluster is False
    assert field.targets[7].in_cluster is False
    contours = state.cluster_contour_groups(field)
    assert all(len(group) >= 2 for group in contours)


def test_new_candidates_attach_to_nearest_part_and_tie_breaks_by_member_id():
    hosts = [_host(1, 100.0, 100.0)]
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 155.0, 100.0),
        _target(3, 165.0, 100.0),
        _target(4, 175.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    assert state.split_targets(field, {1, 2})
    # Equidistant from member 2 (part A) and member 3 (part B): member id tie.
    field.targets.append(_target(5, 160.0, 107.0))
    # Clearly closer to member 4 (part B).
    field.targets.append(_target(6, 180.0, 100.0))
    state.recalculate(field)

    assert len(state.split_families) == 1
    parts = state.split_families[0]
    assert len(parts) == 2
    assert set(parts[0]) == {1, 2, 5}
    assert set(parts[1]) == {3, 4, 6}


def test_move_discard_reclassify_prune_family_but_assign_lock_exclude_keep_it():
    hosts = [_host(1, 100.0, 100.0)]
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 155.0, 100.0),
        _target(3, 165.0, 100.0),
        _target(4, 175.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    assert state.split_targets(field, {1, 2})
    assert state.apply(field, "lock", ("parasite", 1))
    assert state.apply(field, "exclude", ("nucleus", 1))
    assert state.split_families == [[[1, 2], [3, 4]]]
    assert state.apply(field, "lock", ("parasite", 1))
    assert state.apply(field, "exclude", ("nucleus", 1))

    # Moving a member out prunes it from its part.
    assert state.apply(field, "move_parasite", ("parasite", 1), (350.0, 350.0))
    assert state.split_families == [[[2], [3, 4]]]
    # Discarding the last member of a part dissolves the family.
    assert state.apply(field, "discard", ("parasite", 2))
    assert state.split_families == []

    # Reclassifying a family member as flagellated removes it and prunes.
    field2, state2, _ = _field(
        [_host(1, 100.0, 100.0)],
        [
            _target(1, 145.0, 100.0),
            _target(2, 155.0, 100.0),
            _target(3, 165.0, 100.0),
            _target(4, 175.0, 100.0),
        ],
    )
    assert state2.split_targets(field2, {1, 2})
    assert state2.apply(
        field2, "reclassify_target:trypomastigote", ("parasite", 1)
    )
    assert state2.split_families == [[[2], [3, 4]]]
    assert state2.apply(
        field2, "reclassify_target:trypomastigote", ("parasite", 2)
    )
    assert state2.split_families == []


def test_singleton_part_unassign_is_atomic_and_keeps_family():
    hosts = [_host(1, 100.0, 100.0)]
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 155.0, 100.0),
        _target(3, 165.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    assert state.split_targets(field, {1})
    state.recalculate(field)
    assert state.split_families == [[[1], [2, 3]]]
    assert field.targets[0].in_cluster is False
    assert field.targets[1].in_cluster is True
    assert field.targets[2].in_cluster is True

    assert state.apply(field, "unassign", ("parasite", 1))
    assert field.targets[0].host_id is None
    assert state.split_families == [[[1], [2, 3]]]


def test_service_split_and_merge_are_undoable_with_owners_and_family():
    hosts = [_host(1, 100.0, 100.0), _host(2, 235.0, 100.0)]
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 158.0, 100.0),
        _target(3, 171.0, 100.0),
        _target(4, 184.0, 100.0),
    ]
    field, state, config = _field(hosts, targets)
    service = ReviewService(TCRUZI_PROFILE, config)

    outcome = service.apply_transaction(
        field, "split_cluster", (("parasite", 1), ("parasite", 2))
    )
    assert outcome.changed and outcome.error is None
    assert field.review_state.split_families == [[[1, 2], [3, 4]]]
    field.review_state.recalculate(field)
    assert [t.host_id for t in field.targets] == [1, 1, 2, 2]

    outcome = service.apply_transaction(
        field, "merge_clusters", (("parasite", 3),)
    )
    assert outcome.changed and outcome.error is None
    assert field.review_state.split_families == [[[1, 2, 3, 4]]]
    assert [t.host_id for t in field.targets] == [2, 2, 2, 2]

    # Undo merge restores family and owners; undo split removes the family.
    assert service.undo(field)
    assert field.review_state.split_families == [[[1, 2], [3, 4]]]
    assert [t.host_id for t in field.targets] == [1, 1, 2, 2]
    assert service.undo(field)
    assert field.review_state.split_families == []


def test_explicit_owner_pins_the_part_through_a_nested_split():
    hosts = [_host(1, 100.0, 100.0), _host(2, 235.0, 100.0)]
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 158.0, 100.0),
        _target(3, 171.0, 100.0),
        _target(4, 184.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    assert state.split_targets(field, {1, 2})
    state.recalculate(field)
    assert state.apply(field, "assign", ("parasite", 1), 2)
    assert [t.host_id for t in field.targets] == [2, 2, 2, 2]

    # Nested split inside an assigned part keeps the explicit owner rule.
    assert state.split_targets(field, {1})
    assert state.split_families == [[[1], [2], [3, 4]]]
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [2, 2, 2, 2]


def test_legacy_review_payload_without_split_families_loads_empty():
    field, _, _ = _field([_host(1, 100.0, 100.0)], [_target(1, 145.0, 100.0)])
    payload = ReviewState(profile=TCRUZI_PROFILE).to_dict()
    payload.pop("split_families", None)
    loaded = ReviewState.from_dict(payload, TCRUZI_PROFILE)
    assert loaded.split_families == []


def test_service_split_merge_accept_payload_when_selections_are_none():
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 158.0, 100.0),
        _target(3, 171.0, 100.0),
        _target(4, 184.0, 100.0),
    ]
    field, state, config = _field([_host(1, 100.0, 100.0)], targets)
    service = ReviewService(TCRUZI_PROFILE, config)

    outcome = service.apply_transaction(field, "split_cluster", None, (1, 2))
    assert outcome.changed and outcome.error is None
    assert state.split_families == [[[1, 2], [3, 4]]]

    outcome = service.apply_transaction(field, "merge_clusters", None, 1)
    assert outcome.changed and outcome.error is None
    assert state.split_families == [[[1, 2, 3, 4]]]


def test_degraded_single_part_family_does_not_exclude_targets_from_clustering():
    targets = [
        _target(1, 100.0, 100.0),
        _target(2, 110.0, 100.0),
        _target(3, 120.0, 100.0),
    ]
    targets[2].flagellated = True
    params = _params(make_config())
    families, parts, member_ids = _expand_split_families(
        targets,
        (((1, 2), (3,)),),
        params,
        1.0,
    )
    assert families == []
    assert parts == []
    assert member_ids == set()


def test_join_by_hand_makes_one_cluster_that_behaves_like_any_other():
    hosts = [_host(1, 100.0, 100.0), _host(2, 400.0, 100.0)]
    # A pair beside nucleus 1 and a loose parasite far beyond the cluster gap.
    targets = [
        _target(1, 145.0, 100.0),
        _target(2, 158.0, 100.0),
        _target(3, 260.0, 100.0),
    ]
    field, state, _ = _field(hosts, targets)
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [1, 1, None]

    # Selecting one member of the pair brings the whole pair; the majority wins.
    assert state.merge_split_family(field, {2, 3})
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [1, 1, 1]
    assert [len(g) for g in state.cluster_contour_groups(field)] == [3]
    assert len(state.cluster_link_anchors(field)) == 1

    # A parasite added next to it joins and takes the same nucleus.
    field.targets.append(_target(4, 270.0, 100.0))
    state.recalculate(field)
    assert field.targets[-1].host_id == 1
    assert state.split_families == [[[1, 2, 3, 4]]]
    loaded = ReviewState.from_dict(state.to_dict(), TCRUZI_PROFILE)
    assert loaded.split_families == state.split_families

    # Reassigning moves all of it; unassigning one member takes only that one out.
    assert state.apply(field, "assign", ("parasite", 3), 2)
    assert [t.host_id for t in field.targets] == [2, 2, 2, 2]
    assert state.apply(field, "unassign", ("parasite", 3))
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [2, 2, None, 2]
    assert state.split_families == [[[1, 2, 4]]]


def test_join_without_any_owner_takes_the_nearest_nucleus():
    hosts = [_host(1, 100.0, 100.0), _host(2, 900.0, 100.0)]
    targets = [_target(1, 300.0, 100.0), _target(2, 360.0, 100.0)]
    field, state, _ = _field(hosts, targets)
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [None, None]

    assert state.merge_split_family(field, {1, 2})
    state.recalculate(field)
    assert [t.host_id for t in field.targets] == [1, 1]
    with pytest.raises(ValueError, match="at least two"):
        state.merge_split_family(_field(hosts, [_target(1, 300.0, 100.0)])[0], {1})
