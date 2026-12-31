"""Persistence and export-safety tests for reviewed results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from _config_helpers import make_config
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA
from biocounter.review import export as review_export
from biocounter.review.export import _overlay_inputs
from _model_helpers import make_host, make_target
from biocounter.core.geometry import rasterize_nuclei_labels
from biocounter.core.models import TargetObject
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.api import ReviewedField, ReviewState
from biocounter.review.session import SessionData
from biocounter.review.storage import (
    SESSION_VERSION,
    load_session,
    save_session,
    session_from_dict,
)
from tests._field_helpers import (
    legacy_field_payload,
    legacy_session_payload,
    make_field,
)


def _nucleus(nucleus_id: int, x: float, y: float, radius: float = 24.0, **kwargs):
    return make_host(
        id=int(nucleus_id),
        x=float(x),
        y=float(y),
        area=int(3.14159 * radius * radius),
        equiv_radius=float(radius),
        solidity=0.95,
        mean_intensity=120.0,
        touches_border=bool(kwargs.pop("touches_border", nucleus_id < 0)),
        **kwargs,
    )


def _parasite(
    parasite_id: int,
    x: float,
    y: float,
    kind: str = "amastigote",
    owner: int | None = None,
    manual: bool = False,
):
    return make_target(
        id=int(parasite_id),
        x=float(x),
        y=float(y),
        kind=kind,
        core_area=12,
        peak_intensity=200.0,
        tail_length=2.0,
        aspect_ratio=1.0,
        solidity=0.9,
        assigned_cell_id=owner,
        manual=manual,
    )


def _make_result(tmp_path: Path, *, reviewed: bool = False) -> ReviewedField:
    ch1 = tmp_path / "field_CH1.png"
    ch2 = tmp_path / "field_CH2.png"
    if not ch1.exists():
        Image.new("RGB", (120, 80), (20, 20, 20)).save(ch1)
        Image.new("RGB", (120, 80), (30, 30, 30)).save(ch2)
    return make_field(
        sample_id="field",
        condition="cond",
        field_label="F1",
        field_number=1,
        timepoint="24hpi",
        ch1_path=ch1,
        ch2_path=ch2,
        hosts=[
            _nucleus(1, 90, 90),
            _nucleus(2, 240, 90),
            _nucleus(3, 420, 260, 20),
        ],
        border_hosts=[
            _nucleus(-1, 10, 10, 8, border_state="out"),
        ],
        targets=[
            _parasite(1, 100, 94, owner=1),
            _parasite(2, 250, 94, owner=2),
            _parasite(3, 180, 230, kind="trypomastigote"),
            _parasite(4, 470, 60, kind="extracellular"),
            _parasite(5, 430, 260, owner=3),
        ],
        reviewed=reviewed,
        image_width=520,
        image_height=360,
    )


def _apply_combined_decisions(result: ReviewedField) -> ReviewState:
    cfg = make_config()
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    state.apply(
        result,
        "draw_territory",
        ("nucleus", 1),
        [(60, 60), (120, 60), (120, 120), (60, 120)],
    )
    state.apply(result, "exclude", ("nucleus", 2))
    state.update_stats(result)
    assert result.parasites[1].count_state == "excluded_manual"
    state.apply(result, "discard", ("nucleus", 3))
    state.apply(
        result,
        "draw_nucleus",
        None,
        [(320, 60), (370, 60), (370, 100), (320, 100)],
    )
    state.apply(result, "lock_geometry", ("nucleus", 4))
    state.apply(result, "assign", ("parasite", 5), 4)
    state.apply(result, "unassign", ("parasite", 1))
    state.apply(result, "add_amastigote", None, (150, 150))
    state.apply(result, "add_trypomastigote", None, (200, 200))
    state.apply(result, "delete", ("parasite", 7))
    state.apply(result, "discard", ("parasite", 2))
    state.apply(result, "discard", ("parasite", 3))
    state.apply(result, "lock", ("nucleus", 1))
    state.apply(result, "lock", ("nucleus", -1))
    state.apply(result, "lock", ("parasite", 4))
    state.pending_edits = 4
    result.reviewed = True
    state.update_stats(result)
    return state


def test_review_roundtrip_pending_and_recalculated(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path, reviewed=True)
    state = _apply_combined_decisions(result)

    assert state.to_dict()["territories"] == {
        "1": [[60.0, 60.0], [120.0, 60.0], [120.0, 120.0], [60.0, 120.0]]
    }

    session_path = tmp_path / "pending_session.json"
    session = SessionData(
        root_dir=str(tmp_path),
        config=cfg,
        results=[result],
        errors=[],
        cancelled=False,
    )
    save_session(session, session_path, TCRUZI_PROFILE)

    raw = json.loads(session_path.read_text(encoding="utf-8"))
    assert raw["version"] == SESSION_VERSION == 6
    assert raw["profile_id"] == "tcruzi"
    assert raw["profile_version"] == 1
    review_payload = raw["results"][0]["review_state"]
    assert review_payload["pending_edits"] == 4
    assert "config" not in review_payload
    assert "stats" not in review_payload
    assert "undo" not in review_payload

    loaded = load_session(session_path, TCRUZI_PROFILE)
    loaded_result = loaded.results[0]
    loaded_state = loaded_result.review_state
    assert loaded_state is not None
    assert loaded_state.pending_edits == 4
    assert loaded_state.to_dict() == state.to_dict()
    assert loaded_result.result.applied_config == cfg
    assert loaded_state.territories == state.territories
    assert loaded_state.excluded_hosts == {2}
    assert loaded_state.discarded_hosts == {3}
    assert loaded_state.discarded_targets == {2, 3}
    assert loaded_state.created_hosts == {4}
    assert loaded_state.created_targets == {6}
    assert loaded_state.locked_hosts == {1, -1}
    assert loaded_state.geometry_locked_hosts == {4}
    assert loaded_state.locked_targets == {4}
    assert loaded_state.unassigned_targets == {1}
    assert loaded_state.explicit_owner_targets == {5}
    assert loaded_state.manual_kind_targets == {1, 5, 6}
    assert loaded_state.pre_discard_count_states == {2: "excluded_manual", 3: None}
    assert loaded_state.to_dict()["next_host_id"] == 5
    assert loaded_state.to_dict()["next_target_id"] == 8
    assert loaded_result.reviewed is True
    assert loaded_result.stats == result.stats
    assert loaded_result.stats.n_cells_total == 2
    assert loaded_result.stats.n_cells_infected == 1
    assert loaded_result.stats.n_amas == 1
    assert loaded_result.stats.n_tripos == 0
    assert loaded_result.stats.n_extracellular == 3
    assert loaded_result.parasites[1].assigned_cell_id == 2
    assert loaded_result.parasites[1].count_state == "excluded_manual"

    # Recalculate the original and round-trip the recomputed authoritative state.
    state.recalculate(result, cfg)
    assert state.pending_edits == 0
    assert state.excluded_hosts == {2}
    assert state.discarded_hosts == {3}
    assert state.created_targets == {6}
    assert state.locked_hosts == {1, -1}
    assert state.locked_targets == {4}
    assert state.to_dict()["next_target_id"] == 8

    recalc_path = tmp_path / "recalculated_session.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[result],
            errors=[],
            cancelled=False,
        ),
        recalc_path,
        TCRUZI_PROFILE,
    )
    recalc_loaded = load_session(recalc_path, TCRUZI_PROFILE)
    recalc_result = recalc_loaded.results[0]
    recalc_state = recalc_result.review_state
    assert recalc_state is not None
    assert recalc_state.pending_edits == 0
    assert recalc_state.to_dict() == state.to_dict()
    assert recalc_result.stats == result.stats

    # ID watermarks survive the round trip: the next added parasite is #8.
    assert recalc_state.apply(
        recalc_result, "add_amastigote", None, (160, 170)
    )
    assert recalc_result.parasites[-1].id == 8


def test_assign_extracellular_converts_and_orphan_amastigotes_count_as_extracellular(
    tmp_path,
):
    cfg = make_config()
    result = _make_result(tmp_path, reviewed=True)
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    state.update_stats(result)
    by_id = {int(p.id): p for p in result.parasites}
    p2, p4 = by_id[2], by_id[4]
    assert p4.kind == "amastigote"
    assert p4.flagellated is False
    assert p4.assigned_cell_id is None
    assert result.stats.n_amas == 3
    assert result.stats.n_extracellular == 1
    assert result.stats.n_total_parasites == 4

    assert state.apply(result, "assign", ("parasite", 4), 1)
    state.update_stats(result)
    assert p4.kind == "amastigote"
    assert p4.assigned_cell_id == 1
    assert p4.manual is True
    assert p4.count_state is None
    assert 4 in state.manual_kind_targets
    assert 4 in state.explicit_owner_targets
    assert 4 not in state.unassigned_targets
    assert result.stats.n_amas == 4
    assert result.stats.n_extracellular == 0
    assert result.stats.n_total_parasites == 5
    assert result.stats.per_host_counts[1] == 2

    state.recalculate(result, cfg)
    state.update_stats(result)
    assert p4.kind == "amastigote"
    assert p4.assigned_cell_id == 1
    assert result.stats.n_amas == 4
    assert result.stats.n_extracellular == 0
    assert result.stats.per_host_counts[1] == 2

    assert state.apply(result, "unassign", ("parasite", 2))
    state.update_stats(result)
    assert p2.kind == "amastigote"
    assert p2.assigned_cell_id is None
    assert p2.count_state == "unassigned_manual"
    assert result.stats.n_amas == 3
    assert result.stats.n_extracellular == 1
    assert result.stats.n_total_parasites == 4
    assert result.stats.per_host_counts[2] == 0

    state.recalculate(result, cfg)
    state.update_stats(result)
    assert p2.assigned_cell_id is None
    assert p2.count_state == "unassigned_manual"
    assert result.stats.n_extracellular == 1

    assert state.apply(result, "exclude", ("nucleus", 1))
    state.update_stats(result)
    assert result.stats.n_amas == 1
    assert result.stats.n_extracellular == 1
    assert p4.count_state == "excluded_manual"

    fresh = [
        _parasite(101, 100, 94),
        _parasite(102, 250, 94),
        _parasite(103, 180, 230, kind="trypomastigote"),
        _parasite(104, 470, 60, kind="extracellular"),
        _parasite(105, 430, 260),
    ]
    state.merge_redetection(result, cfg, fresh_targets=fresh)
    state.update_stats(result)
    assert p4.kind == "amastigote"
    assert p4.assigned_cell_id == 1
    assert p4.manual is True
    assert p4.count_state == "excluded_manual"
    assert all(p.kind == "amastigote" for p in result.parasites)
    assert result.stats.n_amas == 1
    assert result.stats.n_extracellular == 1


def test_review_optional_pending_edits_defaults_to_zero(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    payload = legacy_field_payload(result, cfg)
    payload["review"] = ReviewState(TCRUZI_PROFILE).to_dict()
    del payload["review"]["pending_edits"]

    path = tmp_path / "old-review.json"
    path.write_text(
        json.dumps(
            legacy_session_payload([payload], version=2, config=cfg, root_dir=str(tmp_path))
        ),
        encoding="utf-8",
    )
    loaded = load_session(path, TCRUZI_PROFILE).results[0]
    assert loaded.review_state is not None
    assert loaded.review_state.pending_edits == 0


@pytest.mark.parametrize(
    "label",
    [
        "non-object",
        "missing-required",
        "unknown-nucleus",
        "orphan-territory",
        "unknown-parasite",
        "bool-id",
        "string-id",
        "bad-watermark",
        "negative-pending",
        "bool-pending",
        "stray-locked-state",
        "stray-pre-discard",
        "bad-lock-shape",
        "bad-border-state",
        "bad-bool",
        "bad-count-state",
        "bad-coordinate",
        "short-territory",
        "nonfinite-coordinate",
        "archive-for-active-nucleus",
        "overlapping-archive-runs",
        "archive-outside-image",
        "unknown-moved-parasite",
        "unknown-moved-origin",
        "origin-without-moved",
        "bad-origin-shape",
        "bad-origin-coordinate",
        "nonfinite-origin",
        "overflow-origin",
        "bool-origin",
        "origin-for-created",
    ],
)
def test_bad_review_payload_fails_load(tmp_path, label):
    cfg = make_config()
    result = _make_result(tmp_path)
    payload = legacy_field_payload(result, cfg)
    payload["review"] = ReviewState(TCRUZI_PROFILE).to_dict()
    review = payload["review"]
    valid_lock_state = {
        "border_state": "in",
        "border_uncertain_reason": None,
        "membrane_unknown": False,
        "included": True,
    }

    if label == "non-object":
        payload["review"] = []
    elif label == "missing-required":
        del review["locked_targets"]
    elif label == "unknown-nucleus":
        review["excluded_hosts"] = [99]
    elif label == "unknown-parasite":
        review["locked_targets"] = [99]
    elif label == "bool-id":
        review["excluded_hosts"] = [True]
    elif label == "string-id":
        review["discarded_hosts"] = ["1"]
    elif label == "bad-watermark":
        review["next_target_id"] = 0
    elif label == "negative-pending":
        review["pending_edits"] = -1
    elif label == "bool-pending":
        review["pending_edits"] = True
    elif label == "stray-locked-state":
        review["locked_host_states"] = {"1": valid_lock_state}
    elif label == "stray-pre-discard":
        review["pre_discard_count_states"] = {"1": None}
    elif label == "bad-lock-shape":
        review["locked_hosts"] = [1]
        review["locked_host_states"] = {"1": {"border_state": "in"}}
    elif label == "bad-border-state":
        review["locked_hosts"] = [1]
        review["locked_host_states"] = {
            "1": {**valid_lock_state, "border_state": "maybe"}
        }
    elif label == "bad-bool":
        review["locked_hosts"] = [1]
        review["locked_host_states"] = {
            "1": {**valid_lock_state, "included": 1}
        }
    elif label == "bad-count-state":
        review["discarded_targets"] = [1]
        review["pre_discard_count_states"] = {"1": "bogus"}
    elif label == "bad-coordinate":
        review["territories"] = {
            "1": [[1, 2], [3, "x"], [4, 5]]
        }
    elif label == "orphan-territory":
        review["territories"] = {"99": [[60, 60], [120, 60], [120, 120]]}
    elif label == "short-territory":
        review["territories"] = {"1": [[1, 2], [3, 4]]}
    elif label == "nonfinite-coordinate":
        review["territories"] = {
            "1": [[1, 2], [3, float("nan")], [4, 5]]
        }
    elif label == "archive-for-active-nucleus":
        review["discarded_host_runs"] = {"1": [[0, 0, 1]]}
    elif label == "overlapping-archive-runs":
        review["discarded_hosts"] = [1]
        review["discarded_host_runs"] = {"1": [[0, 0, 2], [0, 1, 3]]}
    elif label == "archive-outside-image":
        review["discarded_hosts"] = [1]
        review["discarded_host_runs"] = {"1": [[result.image_height, 0, 1]]}
    elif label == "unknown-moved-parasite":
        review["moved_targets"] = [99]
    elif label == "unknown-moved-origin":
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"99": [1.0, 2.0]}
    elif label == "origin-without-moved":
        review["moved_target_origins"] = {"1": [100.0, 94.0]}
    elif label == "bad-origin-shape":
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"1": [100.0]}
    elif label == "bad-origin-coordinate":
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"1": [100.0, "x"]}
    elif label == "nonfinite-origin":
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"1": [100.0, float("nan")]}
    elif label == "overflow-origin":
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"1": [10**400, 94.0]}
    elif label == "bool-origin":
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"1": [True, 94.0]}
    elif label == "origin-for-created":
        review["created_targets"] = [1]
        review["moved_targets"] = [1]
        review["moved_target_origins"] = {"1": [100.0, 94.0]}

    with pytest.raises(ValueError, match="Review"):
        session_from_dict(
            legacy_session_payload([payload], version=2, config=cfg), TCRUZI_PROFILE
        )


def test_session_load_wraps_bad_review_error(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    payload = legacy_field_payload(result, cfg)
    payload["review"] = ReviewState(TCRUZI_PROFILE).to_dict()
    payload["review"]["locked_targets"] = [99]
    path = tmp_path / "bad_review.json"
    path.write_text(
        json.dumps(
            legacy_session_payload([payload], version=2, config=cfg, root_dir=str(tmp_path))
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match=r"Session result #0: Review"):
        load_session(path, TCRUZI_PROFILE)


def test_legacy_session_without_review_keeps_existing_stats_and_pins(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    result.parasites = [
        _parasite(1, 100, 94, owner=1, manual=True),
        _parasite(2, 250, 94, owner=2, manual=False),
        _parasite(3, 180, 230, kind="trypomastigote"),
    ]
    result.recompute_stats_only(cfg)

    payload = legacy_field_payload(result, cfg, include_review=False)
    assert "review" not in payload
    path = tmp_path / "legacy_v1.json"
    path.write_text(
        json.dumps(
            legacy_session_payload([payload], version=1, config=cfg, root_dir=str(tmp_path))
        ),
        encoding="utf-8",
    )

    loaded = load_session(path, TCRUZI_PROFILE)
    legacy = loaded.results[0]
    assert legacy.review_state is not None
    assert legacy.stats == result.stats
    assert legacy.stats.n_amas == 2
    assert legacy.parasites[0].manual is True
    assert legacy.parasites[0].assigned_cell_id == 1

    overlay_nuclei, overlay_parasites = _overlay_inputs(legacy)
    assert overlay_nuclei == legacy.nuclei
    assert overlay_parasites == legacy.parasites

    # An explicit owner pin already present in legacy data is recognized.
    state = legacy.review_state
    assert state.explicit_owner_targets == {1}
    assert state.created_targets == set()
    state.update_stats(legacy, cfg)
    assert legacy.parasites[0].assigned_cell_id == 1
    assert state.created_targets == set()
    state.recalculate(legacy, cfg)
    assert state.created_targets == set()
    assert legacy.parasites[0].assigned_cell_id == 1
    assert legacy.stats.n_amas == 2


def test_excel_overlay_hides_discarded_and_unlinks_non_counted(tmp_path, monkeypatch):
    cfg = make_config()
    result = _make_result(tmp_path, reviewed=True)
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    # Fixture parasite 3 starts as a trypomastigote; reclassify before pinning.
    state.apply(result, "reclassify_amastigote", ("parasite", 3))
    state.apply(result, "assign", ("parasite", 3), 3)
    state.apply(result, "exclude", ("nucleus", 2))
    state.apply(result, "discard", ("nucleus", 3))
    state.apply(result, "discard", ("parasite", 4))
    state.update_stats(result)
    assert result.parasites[1].assigned_cell_id == 2
    assert result.parasites[1].count_state == "excluded_manual"
    # The explicit pin to discarded nucleus 3 keeps its intent and owner ID.
    assert result.parasites[2].assigned_cell_id == 3
    assert result.parasites[2].count_state == "unassigned_manual"
    # Parasite 5 was auto-linked to nucleus 3 and is released by the discard.
    assert result.parasites[4].assigned_cell_id is None
    assert result.parasites[4].count_state == "unassigned_manual"

    overlay_nuclei, overlay_parasites = _overlay_inputs(result)
    assert {int(n.id) for n in overlay_nuclei} == {1, 2}
    by_id = {int(p.id): p for p in overlay_parasites}
    assert set(by_id) == {1, 2, 3, 5}
    assert 4 not in by_id
    assert by_id[1].assigned_cell_id == 1
    assert by_id[2].assigned_cell_id is None
    assert by_id[3].assigned_cell_id is None
    assert by_id[5].assigned_cell_id is None
    assert by_id[2] is not result.parasites[1]
    assert by_id[3] is not result.parasites[2]
    # Export copies must not mutate the live result.
    assert result.parasites[1].assigned_cell_id == 2
    assert result.parasites[2].assigned_cell_id == 3

    captured = {}

    def fake_render_overlay(base, nuclei, parasites, stats, **kwargs):
        captured["nuclei_ids"] = {int(n.id) for n in nuclei}
        captured["parasites"] = {int(p.id): p for p in parasites}
        return np.zeros_like(base)

    monkeypatch.setattr(review_export, "render_overlay", fake_render_overlay)
    out = tmp_path / "reviewed.xlsx"
    review_export.export_to_excel(
        [result],
        out,
        profile=TCRUZI_PROFILE,
        embed_images=True,
        image_width_px=120,
    )
    assert out.exists()
    assert captured["nuclei_ids"] == {1, 2}
    assert set(captured["parasites"]) == {1, 2, 3, 5}
    assert captured["parasites"][2].assigned_cell_id is None
    assert captured["parasites"][3].assigned_cell_id is None
    assert captured["parasites"][5].assigned_cell_id is None


def test_draw_territory_validates_whole_owner_and_no_other_active_labels(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    original_labels = result.ensure_nuclei_labels(cfg).copy()
    original_ids = [int(n.id) for n in result.nuclei]

    with pytest.raises(ValueError, match="must contain the whole nucleus"):
        state.apply(
            result,
            "draw_territory",
            ("nucleus", 1),
            [(300, 20), (340, 20), (340, 60), (300, 60)],
        )
    with pytest.raises(ValueError, match="must contain the whole nucleus"):
        state.apply(
            result,
            "draw_territory",
            ("nucleus", 1),
            [(70, 70), (130, 70), (130, 130), (70, 130)],
        )

    valid = [(50, 50), (140, 50), (140, 140), (50, 140)]
    valid_points = [(float(x), float(y)) for x, y in valid]
    assert state.apply(result, "draw_territory", ("nucleus", 1), valid)
    assert state.territories == {1: valid_points}
    assert not state.territories_needing_repair

    # A polygon enclosing a second nucleus, or merely touching its pixels, is rejected.
    with pytest.raises(ValueError, match="cannot include pixels of another active nucleus"):
        state.apply(
            result,
            "draw_territory",
            ("nucleus", 1),
            [(50, 50), (300, 50), (300, 140), (50, 140)],
        )
    with pytest.raises(ValueError, match="cannot include pixels of another active nucleus"):
        state.apply(
            result,
            "draw_territory",
            ("nucleus", 1),
            [(50, 50), (218, 50), (218, 140), (50, 140)],
        )

    # Redrawing the same owner replaces its region in place, never duplicates it.
    replacement = [(40, 40), (150, 40), (150, 150), (40, 150)]
    replacement_points = [(float(x), float(y)) for x, y in replacement]
    assert state.apply(result, "draw_territory", ("nucleus", 1), replacement)
    assert state.territories == {1: replacement_points}
    assert list(state.to_dict()["territories"]) == ["1"]
    assert [int(n.id) for n in result.nuclei] == original_ids
    assert state.created_hosts == set()
    assert np.array_equal(result.ensure_nuclei_labels(cfg), original_labels)

    # A locked neighbour still counts as active: its pixels remain forbidden and
    # the locked owner cannot receive a new territory.
    assert state.apply(result, "lock", ("nucleus", 2))
    with pytest.raises(ValueError, match="cannot include pixels of another active nucleus"):
        state.apply(
            result,
            "draw_territory",
            ("nucleus", 1),
            [(50, 50), (300, 50), (300, 140), (50, 140)],
        )
    with pytest.raises(ValueError, match="locked"):
        state.apply(
            result,
            "draw_territory",
            ("nucleus", 2),
            [(200, 50), (280, 50), (280, 140), (200, 140)],
        )
    assert state.territories == {1: replacement_points}
    assert np.array_equal(result.ensure_nuclei_labels(cfg), original_labels)


def test_territory_blocks_new_nucleus_inside_and_conflicting_restore(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    result.parasites.append(_parasite(6, 170, 170))
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    territory = [(50, 50), (200, 50), (200, 190), (50, 190)]
    territory_points = [(float(x), float(y)) for x, y in territory]
    assert state.apply(result, "draw_territory", ("nucleus", 1), territory)

    original_ids = [int(n.id) for n in result.nuclei]
    original_watermark = state.to_dict()["next_host_id"]
    original_labels = result.ensure_nuclei_labels(cfg).copy()
    inside = [(125, 140), (150, 140), (150, 165), (125, 165)]
    with pytest.raises(ValueError, match="would intrude into the estimated territory"):
        state.apply(result, "draw_nucleus", None, inside)
    assert [int(n.id) for n in result.nuclei] == original_ids
    assert state.to_dict()["next_host_id"] == original_watermark
    assert np.array_equal(result.ensure_nuclei_labels(cfg), original_labels)
    assert state.created_hosts == set()
    assert state.territories == {1: territory_points}

    # Discarding the owner suspends its territory for association and lets a new
    # nucleus occupy the freed pixels; restoring the owner must then conflict.
    assert state.apply(result, "discard", ("nucleus", 1))
    assert state.territories == {1: territory_points}
    assert 1 not in state.territories_needing_repair
    state.recalculate(result, cfg)
    parasite = next(p for p in result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id is None
    assert parasite.kind == "amastigote"
    assert parasite.flagellated is False

    assert state.apply(result, "draw_nucleus", None, inside)
    new_nucleus = result.nuclei[-1]
    assert int(new_nucleus.id) == 4
    assert state.created_hosts == {4}
    with pytest.raises(ValueError, match="cannot include pixels of another active nucleus"):
        state.apply(result, "discard", ("nucleus", 1))
    assert 1 in state.discarded_hosts
    assert state.territories[1] == territory_points

    # Deleting only the region is allowed for a discarded owner and unblocks restore.
    assert state.apply(result, "delete_territory", ("nucleus", 1))
    assert state.territories == {}
    assert 1 in state.discarded_hosts
    assert state.apply(result, "discard", ("nucleus", 1))
    assert 1 not in state.discarded_hosts
    assert any(int(n.id) == 4 for n in result.nuclei)


def test_valid_territory_reassigns_parasite_and_owner_delete_removes_territory(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    result.parasites.append(_parasite(6, 170, 170))
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    territory = [(50, 50), (200, 50), (200, 190), (50, 190)]
    territory_points = [(float(x), float(y)) for x, y in territory]
    assert state.apply(result, "draw_territory", ("nucleus", 1), territory)
    state.recalculate(result, cfg)
    parasite = next(p for p in result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id == 1
    assert parasite.kind == "amastigote"

    assert state.apply(result, "discard", ("nucleus", 1))
    assert state.territories[1] == territory_points
    state.recalculate(result, cfg)
    parasite = next(p for p in result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id is None
    assert parasite.kind == "amastigote"
    assert parasite.flagellated is False

    assert state.apply(result, "discard", ("nucleus", 1))
    assert 1 not in state.discarded_hosts
    state.recalculate(result, cfg)
    parasite = next(p for p in result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id == 1

    new_nucleus_points = [(330, 60), (390, 60), (390, 120), (330, 120)]
    assert state.apply(result, "draw_nucleus", None, new_nucleus_points)
    new_id = int(result.nuclei[-1].id)
    assert new_id == 4
    new_territory = [(320, 50), (400, 50), (400, 130), (320, 130)]
    new_territory_points = [(float(x), float(y)) for x, y in new_territory]
    assert state.apply(result, "draw_territory", ("nucleus", new_id), new_territory)
    assert state.territories == {1: territory_points, new_id: new_territory_points}
    assert state.apply(result, "delete", ("nucleus", new_id))
    assert new_id not in state.territories
    assert all(int(n.id) != new_id for n in result.nuclei)
    assert state.territories == {1: territory_points}


def test_legacy_invalid_territories_load_flagged_lossless_and_ignored_by_association(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    result.parasites.append(_parasite(6, 170, 170))
    invalid_owner = [(150.0, 150.0), (195.0, 150.0), (195.0, 195.0), (150.0, 195.0)]
    state = ReviewState(TCRUZI_PROFILE)
    state.territories = {1: invalid_owner}
    result.review_state = state

    session_path = tmp_path / "legacy_invalid_territories.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[result],
            errors=[],
            cancelled=False,
        ),
        session_path,
        TCRUZI_PROFILE,
    )
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    assert raw["version"] == 6
    assert "territories_needing_repair" not in raw["results"][0]["review_state"]
    assert raw["results"][0]["review_state"]["territories"]["1"] == [
        [150.0, 150.0],
        [195.0, 150.0],
        [195.0, 195.0],
        [150.0, 195.0],
    ]

    loaded = load_session(session_path, TCRUZI_PROFILE)
    loaded_result = loaded.results[0]
    loaded_state = loaded_result.review_state
    assert loaded_state is not None
    assert loaded_state.territories == {1: invalid_owner}
    assert loaded_state.territories_needing_repair == {1}
    assert "territories_needing_repair" not in loaded_state.to_dict()
    loaded_state.recalculate(loaded_result, cfg)
    assert loaded_state.territories == {1: invalid_owner}
    assert loaded_state.territories_needing_repair == {1}
    parasite = next(p for p in loaded_result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id is None
    assert parasite.kind == "amastigote"
    assert parasite.flagellated is False

    # Saving the loaded legacy invalid state is lossless; flags re-derive on load.
    resaved_path = tmp_path / "legacy_invalid_resaved.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[loaded_result],
            errors=[],
            cancelled=False,
        ),
        resaved_path,
        TCRUZI_PROFILE,
    )
    reloaded_result = load_session(resaved_path, TCRUZI_PROFILE).results[0]
    reloaded_state = reloaded_result.review_state
    assert reloaded_state is not None
    assert reloaded_state.territories == {1: invalid_owner}
    assert reloaded_state.territories_needing_repair == {1}

    # Old invalid polygons remain deletable and repairable by a legal replacement.
    assert reloaded_state.apply(reloaded_result, "delete_territory", ("nucleus", 1))
    assert not reloaded_state.territories
    assert not reloaded_state.territories_needing_repair
    repaired = [(50, 50), (200, 50), (200, 190), (50, 190)]
    repaired_points = [(float(x), float(y)) for x, y in repaired]
    assert reloaded_state.apply(
        reloaded_result, "draw_territory", ("nucleus", 1), repaired
    )
    assert reloaded_state.territories == {1: repaired_points}
    assert not reloaded_state.territories_needing_repair
    reloaded_state.recalculate(reloaded_result, cfg)
    parasite = next(p for p in reloaded_result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id == 1


def test_config_stage_fields_partition_schema():
    stages = CONFIG_SCHEMA.fields_by_stage
    keys = {
        stage: {spec.key for spec in specs} for stage, specs in stages.items()
    }
    assert set(keys) == {
        "host_detection",
        "target_detection",
        "target_classification",
        "association",
    }
    assert [len(keys[name]) for name in (
        "host_detection",
        "target_detection",
        "target_classification",
        "association",
    )] == [14, 10, 6, 10]
    assert len(CONFIG_SCHEMA.fields) == 40
    assert set().union(*keys.values()) == set(CONFIG_SCHEMA.fields_by_key)
    values = list(keys.values())
    assert all(
        not (values[i] & values[j])
        for i in range(len(values))
        for j in range(i + 1, len(values))
    )

    base = make_config()

    def changed(new):
        return CONFIG_SCHEMA.changed_stages(base, new)

    assert changed(make_config()) == {stage: False for stage in keys}
    assert changed(make_config(nuclei_snr_threshold=4.5)) == {
        "host_detection": True,
        "target_detection": False,
        "target_classification": False,
        "association": False,
    }
    assert changed(make_config(parasite_min_peak_intensity=18.0)) == {
        "host_detection": False,
        "target_detection": True,
        "target_classification": False,
        "association": False,
    }
    assert changed(make_config(max_cytoplasm_distance_px=40.0)) == {
        "host_detection": False,
        "target_detection": False,
        "target_classification": False,
        "association": True,
    }


def test_moved_parasite_roundtrips_in_session_and_survives_ch2_merge(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    assert state.apply(result, "move_parasite", ("parasite", 1), (112.0, 108.0))

    session_path = tmp_path / "moved_roundtrip.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[result],
            errors=[],
            cancelled=False,
        ),
        session_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(session_path, TCRUZI_PROFILE).results[0]
    loaded_state = loaded.review_state
    assert loaded_state is not None
    assert loaded_state.to_dict()["moved_targets"] == [1]

    # Fresh CH2 has a duplicate near the moved position and a new distant spot.
    fresh_parasites = [
        _parasite(1, 114.0, 109.0),
        _parasite(2, 300.0, 260.0),
    ]
    loaded_state.merge_redetection(
        loaded,
        make_config(parasite_min_peak_intensity=15.0),
        fresh_parasites=fresh_parasites,
    )
    by_id = {int(p.id): p for p in loaded.parasites}
    assert 1 in by_id
    assert (by_id[1].x, by_id[1].y) == (112.0, 108.0)
    # Duplicate near (114, 109) was suppressed; distant parasite got a new ID > 5.
    added = [p for p in loaded.parasites if int(p.id) > 5]
    assert len(added) == 1
    assert (added[0].x, added[0].y) == (300.0, 260.0)


def test_multiple_moves_roundtrip_suppress_source_and_current_not_distant(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    assert state.apply(result, "move_parasite", ("parasite", 1), (112.0, 108.0))
    first_path = tmp_path / "moved_once.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[result],
            errors=[],
            cancelled=False,
        ),
        first_path,
        TCRUZI_PROFILE,
    )
    first_loaded = load_session(first_path, TCRUZI_PROFILE).results[0]
    first_state = first_loaded.review_state
    assert first_state is not None
    assert first_state.moved_target_origins == {1: (100.0, 94.0)}
    assert first_state.apply(
        first_loaded, "move_parasite", ("parasite", 1), (130.0, 140.0)
    )
    assert first_state.moved_target_origins == {1: (100.0, 94.0)}

    second_path = tmp_path / "moved_twice.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[first_loaded],
            errors=[],
            cancelled=False,
        ),
        second_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(second_path, TCRUZI_PROFILE).results[0]
    loaded_state = loaded.review_state
    assert loaded_state is not None
    assert loaded_state.to_dict()["moved_targets"] == [1]
    assert loaded_state.to_dict()["moved_target_origins"] == {
        "1": [100.0, 94.0]
    }
    by_id = {int(p.id): p for p in loaded.parasites}
    assert (by_id[1].x, by_id[1].y) == (130.0, 140.0)

    loaded_state.merge_redetection(
        loaded,
        cfg,
        fresh_parasites=[
            _parasite(1, 101.0, 95.0),
            _parasite(2, 131.0, 141.0),
            _parasite(3, 300.0, 260.0),
        ],
    )
    by_id = {int(p.id): p for p in loaded.parasites}
    assert (by_id[1].x, by_id[1].y) == (130.0, 140.0)
    added = [p for p in loaded.parasites if int(p.id) != 1]
    assert [(p.x, p.y) for p in added] == [(300.0, 260.0)]


def test_legacy_moved_id_without_origin_loads_and_dedups_only_current(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    result.parasites[0].x = 112.0
    result.parasites[0].y = 108.0
    payload = legacy_field_payload(result, cfg)
    review = ReviewState(TCRUZI_PROFILE).to_dict()
    review["moved_targets"] = [1]
    payload["review"] = review
    path = tmp_path / "legacy_moved.json"
    path.write_text(
        json.dumps(
            legacy_session_payload([payload], version=2, config=cfg, root_dir=str(tmp_path))
        ),
        encoding="utf-8",
    )
    loaded = load_session(path, TCRUZI_PROFILE).results[0]
    loaded_state = loaded.review_state
    assert loaded_state is not None
    assert loaded_state.moved_targets == {1}
    assert loaded_state.moved_target_origins == {}
    assert "moved_target_origins" not in loaded_state.to_dict()

    loaded_state.merge_redetection(
        loaded,
        cfg,
        fresh_parasites=[
            _parasite(1, 114.0, 109.0),
            _parasite(2, 300.0, 260.0),
        ],
    )
    by_id = {int(p.id): p for p in loaded.parasites}
    assert (by_id[1].x, by_id[1].y) == (112.0, 108.0)
    added = [p for p in loaded.parasites if int(p.id) != 1]
    assert [(p.x, p.y) for p in added] == [(300.0, 260.0)]
    assert loaded_state.apply(
        loaded, "move_parasite", ("parasite", 1), (150.0, 150.0)
    )
    assert loaded_state.moved_target_origins == {}


def test_manual_created_parasite_move_does_not_record_detector_origin(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    assert state.apply(result, "add_amastigote", None, (200.0, 200.0))
    created_id = next(iter(state.created_targets))
    assert state.apply(
        result, "move_parasite", ("parasite", created_id), (240.0, 220.0)
    )
    assert created_id in state.moved_targets
    assert state.moved_target_origins == {}

    path = tmp_path / "manual_moved.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path),
            config=cfg,
            results=[result],
            errors=[],
            cancelled=False,
        ),
        path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(path, TCRUZI_PROFILE).results[0]
    loaded_state = loaded.review_state
    assert loaded_state is not None
    payload = loaded_state.to_dict()
    assert payload["moved_targets"] == [created_id]
    assert "moved_target_origins" not in payload

    loaded_state.merge_redetection(
        loaded,
        cfg,
        fresh_parasites=[
            _parasite(1, 200.0, 200.0),
            _parasite(2, 241.0, 221.0),
            _parasite(3, 300.0, 260.0),
        ],
    )
    by_id = {int(p.id): p for p in loaded.parasites}
    assert (by_id[created_id].x, by_id[created_id].y) == (240.0, 220.0)
    added = [p for p in loaded.parasites if int(p.id) != created_id]
    assert sorted((p.x, p.y) for p in added) == [
        (200.0, 200.0),
        (300.0, 260.0),
    ]


def test_delete_created_parasite_clears_move_provenance_and_roundtrips(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    assert state.apply(result, "add_amastigote", None, (160.0, 170.0))
    parasite_id = next(iter(state.created_targets))
    assert state.apply(
        result, "move_parasite", ("parasite", parasite_id), (170.0, 180.0)
    )
    assert state.moved_target_origins == {}
    assert state.apply(result, "delete", ("parasite", parasite_id))
    assert parasite_id not in state.moved_targets
    assert state.moved_target_origins == {}
    payload = state.to_dict()
    assert "moved_targets" not in payload
    assert "moved_target_origins" not in payload
    assert not state.is_empty()
    assert ReviewState.from_dict(payload, TCRUZI_PROFILE) == state


def test_discarded_parasite_keeps_owner_across_ch1_merge_and_restores(tmp_path):
    cfg = make_config()
    result = _make_result(tmp_path)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    state.recalculate(result, cfg)
    parasite = next(p for p in result.parasites if int(p.id) == 1)
    assert parasite.assigned_cell_id == 1 and not parasite.manual
    assert state.apply(result, "discard", ("parasite", 1))
    assert state.pre_discard_count_states[1] is None
    assert parasite.assigned_cell_id == 1
    assert parasite.count_state == "excluded_manual"

    shape = (result.image_height, result.image_width)
    fresh_nuclei = [
        _nucleus(1, 90, 90, radius=24),
        _nucleus(2, 400, 260, radius=20),
    ]
    fresh_labels = rasterize_nuclei_labels(fresh_nuclei, [], shape, cfg)
    state.merge_redetection(
        result,
        cfg,
        fresh_nuclei=fresh_nuclei,
        fresh_border_nuclei=[],
        fresh_nuclei_labels=fresh_labels,
        image_shape=shape,
    )
    by_nid = {int(n.id): n for n in result.nuclei}
    assert 1 in by_nid and (by_nid[1].x, by_nid[1].y) == (90.0, 90.0)
    assert len(result.nuclei) == 2
    kept = next(p for p in result.parasites if int(p.id) == 1)
    assert kept.assigned_cell_id == 1
    assert kept.count_state == "excluded_manual"
    assert 1 in state.discarded_targets

    assert state.apply(result, "discard", ("parasite", 1))
    assert 1 not in state.discarded_targets
    assert kept.assigned_cell_id == 1
    assert kept.count_state is None
    state.recalculate(result, cfg)
    restored = next(p for p in result.parasites if int(p.id) == 1)
    assert restored.assigned_cell_id == 1
    assert restored.count_state is None
    assert state.update_stats(result).n_amas >= 1


def test_merge_redetection_preserves_all_locks_and_human_edits(tmp_path):
    cfg = make_config()
    shape = (400, 480)
    # 6 interior nuclei:
    #   1: CH4 locked (with member parasite 1)
    #   2: CH1 geometry locked
    #   3: excluded + territory
    #   4: discarded (unarchived)
    #   5: unprotected auto nucleus (should be replaced by CH1 redetect)
    #   6: unprotected host of explicitly pinned parasite 6 (must stay to keep link)
    n1 = _nucleus(1, 70, 70, radius=20.0)
    n2 = _nucleus(2, 180, 70, radius=20.0)
    n3 = _nucleus(3, 300, 70, radius=20.0)
    n4 = _nucleus(4, 70, 200, radius=20.0)
    n5 = _nucleus(5, 220, 220, radius=20.0)
    n6 = _nucleus(6, 380, 200, radius=20.0)
    p1 = _parasite(1, 88, 70, owner=1)  # member of locked nucleus 1
    p2 = _parasite(2, 198, 70, owner=2)  # individually locked parasite
    p3 = _parasite(3, 318, 70, owner=3)  # reclassified to trypomastigote
    p4 = _parasite(4, 238, 220, owner=5)  # explicitly unassigned
    p5 = _parasite(5, 130, 200, owner=None, kind="extracellular")  # discarded
    p6 = _parasite(6, 395, 200, owner=6)  # explicitly pinned to n6
    p7 = _parasite(7, 235, 235, owner=5)  # unprotected auto parasite
    result = make_field(
        sample_id="merge_full",
        condition="MOI10-New",
        field_label="merge",
        field_number=1,
        timepoint="4hpi",
        ch1_path=tmp_path / "m_CH1.tif",
        ch2_path=tmp_path / "m_CH2.tif",
        ch4_path=None,
        hosts=[n1, n2, n3, n4, n5, n6],
        border_hosts=[],
        targets=[p1, p2, p3, p4, p5, p6, p7],
        image_width=shape[1],
        image_height=shape[0],
    )
    result.host_labels = rasterize_nuclei_labels(result.hosts, [], shape, cfg)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    state.recalculate(result, cfg)

    assert state.apply(result, "lock", ("nucleus", 1))
    assert state.apply(result, "lock_geometry", ("nucleus", 2))
    assert state.apply(result, "exclude", ("nucleus", 3))
    territory3 = [(265.0, 35.0), (355.0, 35.0), (355.0, 115.0), (265.0, 115.0)]
    assert state.apply(result, "draw_territory", ("nucleus", 3), territory3)
    assert state.apply(result, "discard", ("nucleus", 4))
    assert state.apply(result, "draw_nucleus", None, [(40, 310), (95, 310), (95, 360), (40, 360)])
    created_nid = next(iter(state.created_hosts))

    assert state.apply(result, "lock", ("parasite", 2))
    assert state.apply(result, "reclassify_trypomastigote", ("parasite", 3))
    assert state.apply(result, "unassign", ("parasite", 4))
    assert state.apply(result, "discard", ("parasite", 5))
    assert state.apply(result, "assign", ("parasite", 6), 6)
    assert state.apply(result, "add_amastigote", None, (420.0, 330.0))
    created_pid = next(iter(state.created_targets))

    # Fresh CH1 detections:
    #   - overlap locked n1 (must be suppressed)
    #   - overlap discarded n4 (must NOT resurrect n4)
    #   - land inside n3's active valid territory (must be suppressed)
    #   - replace unprotected n5 at (225, 225) (must be added with fresh ID)
    #   - brand new nucleus at (240, 340) (must be added with fresh ID)
    fresh_nuclei = [
        _nucleus(1, 71, 71, radius=20.0),
        _nucleus(2, 70, 200, radius=20.0),
        _nucleus(3, 340, 95, radius=14.0),
        _nucleus(4, 225, 225, radius=20.0),
        _nucleus(5, 240, 340, radius=20.0),
    ]
    fresh_labels = rasterize_nuclei_labels(fresh_nuclei, [], shape, cfg)

    # Fresh CH2 detections:
    #   - duplicate near discarded p5 at (131, 201) (must be suppressed)
    #   - duplicate near locked member p1 at (89, 71) (must be suppressed)
    #   - new parasite next to locked nucleus 1 at (68, 95) (cannot steal into locked n1!)
    #   - new parasite near fresh nucleus (240, 340) at (255, 340)
    fresh_parasites = [
        _parasite(1, 131, 201),
        _parasite(2, 89, 71),
        _parasite(3, 68, 95),
        _parasite(4, 255, 340),
    ]

    new_cfg = make_config(
        nuclei_snr_threshold=3.0,
        parasite_min_peak_intensity=18.0,
        max_cytoplasm_distance_px=55.0,
    )
    state.merge_redetection(
        result,
        new_cfg,
        fresh_nuclei=fresh_nuclei,
        fresh_border_nuclei=[],
        fresh_nuclei_labels=fresh_labels,
        fresh_parasites=fresh_parasites,
        image_shape=shape,
    )

    nuc_ids = {int(n.id) for n in result.nuclei}
    # Protected nuclei kept exact IDs; unprotected n5 replaced.
    assert {1, 2, 3, 4, 6, created_nid}.issubset(nuc_ids)
    assert 5 not in nuc_ids
    # Exactly 2 fresh nuclei survived (replacement near 225,225 and new 240,340).
    new_nuclei = [n for n in result.nuclei if int(n.id) not in {1, 2, 3, 4, 6, created_nid}]
    assert len(new_nuclei) == 2
    assert all(int(n.id) > created_nid for n in new_nuclei)
    # Discarded n4 (archived when draw_nucleus committed) stays suppressed and restorable.
    assert 4 in state.discarded_hosts
    assert state.discarded_nucleus_mask(4) is not None
    assert state.apply(result, "discard", ("nucleus", 4))
    assert 4 not in state.discarded_hosts
    assert result.nuclei_labels is not None
    assert np.any(result.nuclei_labels == 4)
    assert state.apply(result, "discard", ("nucleus", 4))
    assert 4 in state.discarded_hosts
    assert state.territories == {3: territory3}
    assert not state.territories_needing_repair

    # Protected parasites kept exact IDs; unprotected p7 replaced.
    par_by_id = {int(p.id): p for p in result.parasites}
    assert {1, 2, 3, 4, 5, 6, created_pid}.issubset(par_by_id)
    assert 7 not in par_by_id
    assert par_by_id[1].assigned_cell_id == 1
    assert par_by_id[2].assigned_cell_id == 2
    assert par_by_id[3].kind == "amastigote"
    assert par_by_id[3].flagellated is True
    assert par_by_id[4].assigned_cell_id is None
    assert 5 in state.discarded_targets
    assert par_by_id[6].assigned_cell_id == 6
    assert par_by_id[created_pid].kind == "amastigote"
    assert par_by_id[created_pid].flagellated is False
    assert par_by_id[created_pid].assigned_cell_id is None
    # Locked nucleus 1 membership remained strictly closed (no new parasite assigned to 1).
    owners_of_1 = [
        int(p.id)
        for p in result.parasites
        if int(p.id) not in state.discarded_targets and p.assigned_cell_id == 1
    ]
    assert owners_of_1 == [1]
    # New parasite near (255, 340) was added and linked to the fresh nucleus near (240, 340).
    fresh_near_new = [
        p for p in result.parasites if abs(p.x - 255.0) < 1.0 and abs(p.y - 340.0) < 1.0
    ]
    assert len(fresh_near_new) == 1
    assert fresh_near_new[0].assigned_cell_id in {int(n.id) for n in new_nuclei}


def test_result_recompute_association_respects_review_state_locks(tmp_path):
    cfg = make_config(max_cytoplasm_distance_px=95.0)
    result = _make_result(tmp_path)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    state.recalculate(result, cfg)
    assert state.apply(result, "lock", ("nucleus", 1))
    assert state.apply(result, "reclassify_trypomastigote", ("parasite", 2))

    # Shrinking cytoplasm distance to 1 px via result.recompute_association must
    # still honor locked nucleus 1 and manual kind of parasite 2.
    result.recompute_association(make_config(max_cytoplasm_distance_px=1.0))
    by_id = {int(p.id): p for p in result.parasites}
    assert by_id[1].assigned_cell_id == 1
    assert by_id[2].kind == "amastigote"
    assert by_id[2].flagellated is True


def test_merge_ch1_rasterizes_kept_nuclei_when_old_labels_missing_and_enforces_detector_gates(
    tmp_path,
):
    cfg = make_config(nuclei_min_area=420, nuclei_min_solidity=0.68)
    shape = (300, 300)
    # Legacy result: no cached nuclei_labels and missing image dimensions.
    kept = _nucleus(1, 100, 100, radius=20.0)
    result = make_field(
        sample_id="legacy_no_labels",
        condition="MOI10-New",
        field_label="legacy",
        field_number=1,
        timepoint="4hpi",
        ch1_path=tmp_path / "l_CH1.tif",
        ch2_path=tmp_path / "l_CH2.tif",
        ch4_path=None,
        hosts=[kept],
        border_hosts=[],
        targets=[],
        host_labels=None,
        image_width=0,
        image_height=0,
    )
    state = ReviewState(TCRUZI_PROFILE)
    result.review_state = state
    assert state.apply(result, "lock_geometry", ("nucleus", 1))

    # Fresh CH1:
    #   - cand 1 overlaps kept locked nucleus #1 -> must be suppressed
    #   - cand 2 barely brushes kept nucleus #1 and after clipping has area < nuclei_min_area (420)
    #     (radius=12 -> area ~452; overlap of ~70 px leaves ~382 px < 420 -> must be rejected!)
    #   - cand 3 far away with radius=16 -> area ~804 >= 420 -> must be accepted
    fresh_nuclei = [
        _nucleus(1, 101, 100, radius=20.0),
        _nucleus(2, 128, 100, radius=12.0),
        _nucleus(3, 220, 220, radius=16.0),
    ]
    fresh_labels = rasterize_nuclei_labels(fresh_nuclei, [], shape, cfg)

    state.merge_redetection(
        result,
        cfg,
        fresh_nuclei=fresh_nuclei,
        fresh_border_nuclei=[],
        fresh_nuclei_labels=fresh_labels,
        image_shape=shape,
    )

    assert result.nuclei_labels is not None
    assert np.any(result.nuclei_labels == 1)
    # Kept #1 + accepted far #3 only (duplicate #1 suppressed, under-min-area clipped #2 rejected).
    assert len(result.nuclei) == 2
    new_ids = [int(n.id) for n in result.nuclei if int(n.id) != 1]
    assert len(new_ids) == 1
    added = next(n for n in result.nuclei if int(n.id) == new_ids[0])
    assert abs(added.x - 220.0) <= 2.0 and abs(added.y - 220.0) <= 2.0

def _region_rect(shape, x0, y0, x1, y1):
    mask = np.zeros(shape, dtype=np.bool_)
    mask[y0:y1, x0:x1] = True
    return mask


def test_regional_merge_ch1_preserves_outside_labels_and_rebinds_outside_links(
    tmp_path,
):
    cfg = make_config()
    shape = (320, 400)
    region = _region_rect(shape, 60, 40, 220, 200)
    nuclei = [
        _nucleus(1, 100, 100, radius=20.0),
        _nucleus(2, 300, 100, radius=20.0),
        _nucleus(3, 150, 150, radius=20.0),
        _nucleus(4, 80, 280, radius=20.0),
    ]
    parasites = [
        _parasite(1, 105, 100, owner=1),
        _parasite(2, 305, 100, owner=2),
        _parasite(3, 150, 205, owner=3),
        _parasite(4, 85, 285, owner=4),
    ]
    result = make_field(
        sample_id="regional_ch1",
        condition="MOI10-New",
        field_label="regional",
        field_number=1,
        timepoint="4hpi",
        ch1_path=tmp_path / "r_CH1.tif",
        ch2_path=tmp_path / "r_CH2.tif",
        ch4_path=None,
        hosts=nuclei,
        border_hosts=[],
        targets=parasites,
        image_width=shape[1],
        image_height=shape[0],
    )
    result.host_labels = rasterize_nuclei_labels(nuclei, [], shape, cfg)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    state.recalculate(result, cfg)
    state.pending_edits = 3
    old_labels = result.nuclei_labels.copy()
    old_owners = {int(p.id): p.assigned_cell_id for p in result.parasites}
    assert old_owners[3] == 3  # outside parasite keeps its inside-region host link

    # Fresh CH1: duplicates of unprotected inside n1 and outside-link host n3
    # (both replaced), duplicate outside region (ignored), and a new
    # inside-region nucleus (added).
    fresh_nuclei = [
        _nucleus(1, 100, 100, radius=20.0),
        _nucleus(2, 150, 150, radius=20.0),
        _nucleus(3, 300, 100, radius=20.0),
        _nucleus(4, 150, 60, radius=16.0),
    ]
    fresh_labels = rasterize_nuclei_labels(fresh_nuclei, [], shape, cfg)
    new_cfg = make_config(parasite_min_peak_intensity=99.0)
    stats = state.merge_redetection(
        result,
        new_cfg,
        fresh_nuclei=fresh_nuclei,
        fresh_border_nuclei=[],
        fresh_nuclei_labels=fresh_labels,
        image_shape=shape,
        region=region,
    )
    assert stats is result.stats

    nuc_ids = {int(n.id) for n in result.nuclei}
    assert 2 in nuc_ids and 4 in nuc_ids and 3 not in nuc_ids
    assert 1 not in nuc_ids
    added = [n for n in result.nuclei if int(n.id) not in {2, 4}]
    assert len(added) == 3
    repl = next(n for n in added if abs(n.x - 100.0) <= 2.0 and abs(n.y - 100.0) <= 2.0)
    repl3 = next(n for n in added if abs(n.x - 150.0) <= 2.0 and abs(n.y - 150.0) <= 2.0)
    assert any(abs(n.x - 150.0) <= 2.0 and abs(n.y - 60.0) <= 2.0 for n in added)

    # Outside-region label pixels are preserved exactly.
    assert result.nuclei_labels is not None
    outside = ~region
    assert np.array_equal(result.nuclei_labels[outside], old_labels[outside])
    # The replaced outside-link host has fresh geometry under its new id.
    assert np.array_equal(
        result.nuclei_labels == int(repl3.id), fresh_labels == 2
    )
    # Outside nuclei geometry untouched.
    kept2 = next(n for n in result.nuclei if int(n.id) == 2)
    kept4 = next(n for n in result.nuclei if int(n.id) == 4)
    assert abs(kept2.x - 300.0) <= 1e-6 and abs(kept4.x - 80.0) <= 1e-6

    owners = {int(p.id): p.assigned_cell_id for p in result.parasites}
    assert owners[2] == 2 and owners[4] == 4
    assert owners[3] == int(repl3.id)
    assert owners[1] == int(repl.id)
    by_id = {int(p.id): p for p in result.parasites}
    assert by_id[1].kind == "amastigote"
    # Regional merge keeps pending edits and the stored config untouched.
    assert state.pending_edits == 3
    assert result.applied_config.parasite_min_peak_intensity == 28.0
    state.validate_against(result)


def test_regional_merge_ch2_preserves_outside_parasites_and_links(tmp_path):
    cfg = make_config()
    shape = (240, 320)
    region = _region_rect(shape, 40, 40, 160, 160)
    nuclei = [_nucleus(1, 90, 100, radius=20.0), _nucleus(2, 260, 100, radius=20.0)]
    parasites = [
        _parasite(1, 95, 100, owner=1),
        _parasite(2, 255, 100, owner=2),
        _parasite(3, 120, 130, owner=1, manual=True),
    ]
    result = make_field(
        sample_id="regional_ch2",
        condition="MOI10-New",
        field_label="regional",
        field_number=1,
        timepoint="24hpi",
        ch1_path=tmp_path / "rc_CH1.tif",
        ch2_path=tmp_path / "rc_CH2.tif",
        ch4_path=None,
        hosts=nuclei,
        border_hosts=[],
        targets=parasites,
        host_labels=rasterize_nuclei_labels(nuclei, [], shape, cfg),
        image_width=shape[1],
        image_height=shape[0],
    )
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.parasites)
    result.review_state = state
    state.recalculate(result, cfg)
    state.pending_edits = 2
    outside_before = next(p for p in result.parasites if p.id == 2)
    outside_snapshot = (
        outside_before.x,
        outside_before.y,
        outside_before.assigned_cell_id,
        outside_before.kind,
        outside_before.manual,
    )

    fresh_parasites = [
        _parasite(1, 96, 101),  # replaces unprotected inside auto parasite 1
        _parasite(2, 255, 101),  # outside area / duplicate of kept 2
        _parasite(3, 121, 131),  # duplicate of protected manual parasite 3
        _parasite(4, 110, 90),  # new inside
        _parasite(5, 250, 150),  # outside area
    ]
    new_cfg = make_config(max_cytoplasm_distance_px=1.0)
    stats = state.merge_redetection(
        result,
        new_cfg,
        fresh_parasites=fresh_parasites,
        image_shape=shape,
        region=region,
    )
    assert stats is result.stats

    by_id = {int(p.id): p for p in result.parasites}
    assert sorted(by_id) == [2, 3, 4, 5]
    # Outside auto parasite and its link are untouched; manual inside kept.
    outside = by_id[2]
    assert (
        outside.x,
        outside.y,
        outside.assigned_cell_id,
        outside.kind,
        outside.manual,
    ) == outside_snapshot
    assert by_id[3].assigned_cell_id == 1
    assert by_id[3].manual is True
    # Fresh inside candidates added; duplicates and outside candidates ignored.
    assert abs(by_id[4].x - 96.0) <= 1e-6 and abs(by_id[4].y - 101.0) <= 1e-6
    assert abs(by_id[5].x - 110.0) <= 1e-6 and abs(by_id[5].y - 90.0) <= 1e-6
    assert by_id[4].assigned_cell_id == 1
    # Regional merge keeps pending edits and the stored association config.
    assert state.pending_edits == 2
    assert result.applied_config.max_cytoplasm_distance_px == 95.0
    state.validate_against(result)

    before_ids = {int(p.id) for p in result.parasites}
    with pytest.raises(ValueError):
        state.merge_redetection(
            result,
            cfg,
            fresh_parasites=fresh_parasites,
            region=region.astype(np.uint8),
        )
    with pytest.raises(ValueError):
        state.merge_redetection(
            result,
            cfg,
            fresh_parasites=fresh_parasites,
            image_shape=shape,
            region=_region_rect((10, 10), 1, 1, 5, 5),
        )
    assert {int(p.id) for p in result.parasites} == before_ids


def _single_nucleus_result(tmp_path, shape, nucleus):
    cfg = make_config()
    result = make_field(
        sample_id="tight_lasso",
        condition="MOI10-New",
        field_label="tight",
        field_number=1,
        timepoint="4hpi",
        ch1_path=tmp_path / "t_CH1.tif",
        ch2_path=tmp_path / "t_CH2.tif",
        ch4_path=None,
        hosts=[nucleus],
        border_hosts=[],
        targets=[],
        host_labels=rasterize_nuclei_labels([nucleus], [], shape, cfg),
        image_width=shape[1],
        image_height=shape[0],
    )
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, [])
    result.review_state = state
    state.recalculate(result, cfg)
    return result, state


def test_regional_ch1_redetection_replaces_selected_nucleus_cut_by_lasso(tmp_path):
    shape = (220, 220)
    nucleus = _nucleus(1, 100, 100, radius=20.0)
    result, state = _single_nucleus_result(tmp_path, shape, nucleus)
    # Lasso selects the nucleus by its center but cuts off part of its mask.
    region = _region_rect(shape, 90, 90, 110, 110)
    assert result.nuclei_labels is not None
    assert np.any((result.nuclei_labels == nucleus.id) & ~region)
    strict_cfg = make_config(nuclei_min_area=int(nucleus.area) + 1)

    state.merge_redetection(
        result,
        strict_cfg,
        fresh_nuclei=[],
        fresh_border_nuclei=[],
        fresh_nuclei_labels=np.zeros(shape, dtype=np.int32),
        image_shape=shape,
        region=region,
    )

    assert result.nuclei == []
    assert result.nuclei_labels is not None
    assert not np.any(result.nuclei_labels == nucleus.id)


def test_regional_ch1_redetection_preserves_full_fresh_geometry_beyond_lasso(
    tmp_path,
):
    shape = (220, 220)
    old = _nucleus(1, 100, 100, radius=12.0)
    result, state = _single_nucleus_result(tmp_path, shape, old)
    region = _region_rect(shape, 90, 90, 110, 110)
    assert result.nuclei_labels is not None
    assert np.any((result.nuclei_labels == 1) & ~region)

    fresh = _nucleus(1, 100, 100, radius=16.0)
    fresh_labels = rasterize_nuclei_labels([fresh], [], shape, make_config())
    state.merge_redetection(
        result,
        make_config(),
        fresh_nuclei=[fresh],
        fresh_border_nuclei=[],
        fresh_nuclei_labels=fresh_labels,
        image_shape=shape,
        region=region,
    )

    assert len(result.nuclei) == 1
    replacement = result.nuclei[0]
    expected_area = int(np.count_nonzero(fresh_labels == 1))
    assert int(replacement.id) != 1
    assert int(replacement.area) == expected_area
    assert abs(float(replacement.x) - 100.0) <= 2.0
    assert abs(float(replacement.y) - 100.0) <= 2.0
    assert result.nuclei_labels is not None
    assert np.array_equal(
        result.nuclei_labels == int(replacement.id), fresh_labels == 1
    )
    assert np.any((result.nuclei_labels == int(replacement.id)) & ~region)
