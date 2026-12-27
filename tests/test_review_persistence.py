"""Persistence and export-safety tests for reviewed results."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from cruzi_counter import export_excel
from cruzi_counter.config import DetectionConfig
from cruzi_counter.export_excel import _overlay_inputs
from cruzi_counter.nuclei import NucleusDetection
from cruzi_counter.parasites import ParasiteDetection
from cruzi_counter.pipeline import (
    SESSION_VERSION,
    ImageAnalysisResult,
    SessionData,
)
from cruzi_counter.review_state import ReviewState


def _nucleus(nucleus_id: int, x: float, y: float, radius: float = 24.0, **kwargs):
    return NucleusDetection(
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
    return ParasiteDetection(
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


def _make_result(tmp_path: Path, *, reviewed: bool = False) -> ImageAnalysisResult:
    ch1 = tmp_path / "field_CH1.png"
    ch2 = tmp_path / "field_CH2.png"
    if not ch1.exists():
        Image.new("RGB", (120, 80), (20, 20, 20)).save(ch1)
        Image.new("RGB", (120, 80), (30, 30, 30)).save(ch2)
    return ImageAnalysisResult(
        sample_id="field",
        condition="cond",
        field_label="F1",
        field_number=1,
        timepoint="24hpi",
        ch1_path=ch1,
        ch2_path=ch2,
        ch4_path=None,
        nuclei=[
            _nucleus(1, 90, 90),
            _nucleus(2, 240, 90),
            _nucleus(3, 420, 260, 20),
        ],
        border_nuclei=[
            _nucleus(-1, 10, 10, 8, border_state="out"),
        ],
        parasites=[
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


def _apply_combined_decisions(result: ImageAnalysisResult) -> ReviewState:
    cfg = DetectionConfig()
    state = ReviewState(config=cfg)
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
    cfg = DetectionConfig()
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
    session.save(session_path)

    raw = json.loads(session_path.read_text(encoding="utf-8"))
    assert raw["version"] == SESSION_VERSION == 3
    review_payload = raw["results"][0]["review"]
    assert review_payload["pending_edits"] == 4
    assert "config" not in review_payload
    assert "stats" not in review_payload
    assert "undo" not in review_payload

    loaded = SessionData.load(session_path)
    loaded_result = loaded.results[0]
    loaded_state = loaded_result.review_state
    assert loaded_state is not None
    assert loaded_state.pending_edits == 4
    assert loaded_state.to_dict() == state.to_dict()
    assert loaded_state.config == cfg
    assert loaded_state.territories == state.territories
    assert loaded_state.excluded_nuclei == {2}
    assert loaded_state.discarded_nuclei == {3}
    assert loaded_state.discarded_parasites == {2, 3}
    assert loaded_state.created_nuclei == {4}
    assert loaded_state.created_parasites == {6}
    assert loaded_state.locked_nuclei == {1, -1}
    assert loaded_state.geometry_locked_nuclei == {4}
    assert loaded_state.locked_parasites == {4}
    assert loaded_state._unassigned_ids == {1}
    assert loaded_state._explicit_owner_ids == {5}
    assert loaded_state._manual_kind_ids == {1, 5, 6}
    assert loaded_state._pre_discard_count_state == {2: "excluded_manual", 3: None}
    assert loaded_state.to_dict()["next_nucleus_id"] == 5
    assert loaded_state.to_dict()["next_parasite_id"] == 8
    assert loaded_result.reviewed is True
    assert loaded_result.stats == result.stats
    assert loaded_result.stats.n_cells_total == 2
    assert loaded_result.stats.n_cells_infected == 1
    assert loaded_result.stats.n_amas == 1
    assert loaded_result.stats.n_tripos == 0
    assert loaded_result.stats.n_extracellular == 1
    assert loaded_result.parasites[1].assigned_cell_id == 2
    assert loaded_result.parasites[1].count_state == "excluded_manual"

    # Recalculate the original and round-trip the recomputed authoritative state.
    state.recalculate(result, cfg)
    assert state.pending_edits == 0
    assert state.excluded_nuclei == {2}
    assert state.discarded_nuclei == {3}
    assert state.created_parasites == {6}
    assert state.locked_nuclei == {1, -1}
    assert state.locked_parasites == {4}
    assert state.to_dict()["next_parasite_id"] == 8

    recalc_path = tmp_path / "recalculated_session.json"
    SessionData(
        root_dir=str(tmp_path),
        config=cfg,
        results=[result],
        errors=[],
        cancelled=False,
    ).save(recalc_path)
    recalc_loaded = SessionData.load(recalc_path)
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


def test_review_optional_pending_edits_defaults_to_zero(tmp_path):
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    payload = result.to_dict(config=cfg)
    payload["review"] = ReviewState(config=cfg).to_dict()
    del payload["review"]["pending_edits"]

    path = tmp_path / "old-review.json"
    path.write_text(json.dumps({"version": 2, "results": [payload]}), encoding="utf-8")
    loaded = SessionData.load(path).results[0]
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
    ],
)
def test_bad_review_payload_fails_load(tmp_path, label):
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    payload = result.to_dict(config=cfg)
    payload["review"] = ReviewState(config=cfg).to_dict()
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
        del review["locked_parasites"]
    elif label == "unknown-nucleus":
        review["excluded_nuclei"] = [99]
    elif label == "unknown-parasite":
        review["locked_parasites"] = [99]
    elif label == "bool-id":
        review["excluded_nuclei"] = [True]
    elif label == "string-id":
        review["discarded_nuclei"] = ["1"]
    elif label == "bad-watermark":
        review["next_parasite_id"] = 0
    elif label == "negative-pending":
        review["pending_edits"] = -1
    elif label == "bool-pending":
        review["pending_edits"] = True
    elif label == "stray-locked-state":
        review["locked_nucleus_states"] = {"1": valid_lock_state}
    elif label == "stray-pre-discard":
        review["pre_discard_count_states"] = {"1": None}
    elif label == "bad-lock-shape":
        review["locked_nuclei"] = [1]
        review["locked_nucleus_states"] = {"1": {"border_state": "in"}}
    elif label == "bad-border-state":
        review["locked_nuclei"] = [1]
        review["locked_nucleus_states"] = {
            "1": {**valid_lock_state, "border_state": "maybe"}
        }
    elif label == "bad-bool":
        review["locked_nuclei"] = [1]
        review["locked_nucleus_states"] = {
            "1": {**valid_lock_state, "included": 1}
        }
    elif label == "bad-count-state":
        review["discarded_parasites"] = [1]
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
        review["discarded_nucleus_runs"] = {"1": [[0, 0, 1]]}
    elif label == "overlapping-archive-runs":
        review["discarded_nuclei"] = [1]
        review["discarded_nucleus_runs"] = {"1": [[0, 0, 2], [0, 1, 3]]}
    elif label == "archive-outside-image":
        review["discarded_nuclei"] = [1]
        review["discarded_nucleus_runs"] = {"1": [[result.image_height, 0, 1]]}

    with pytest.raises(ValueError, match="Review"):
        ImageAnalysisResult.from_dict(payload, cfg)


def test_session_load_wraps_bad_review_error(tmp_path):
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    payload = result.to_dict(config=cfg)
    payload["review"] = ReviewState(config=cfg).to_dict()
    payload["review"]["locked_parasites"] = [99]
    session_payload = {
        "version": 2,
        "root_dir": str(tmp_path),
        "config": cfg.to_dict(),
        "results": [payload],
        "errors": [],
        "cancelled": False,
    }
    path = tmp_path / "bad_review.json"
    path.write_text(json.dumps(session_payload), encoding="utf-8")
    with pytest.raises(ValueError, match=r"Session result #0: Review"):
        SessionData.load(path)


def test_legacy_session_without_review_keeps_existing_stats_and_pins(tmp_path):
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    result.parasites = [
        _parasite(1, 100, 94, owner=1, manual=True),
        _parasite(2, 250, 94, owner=2, manual=False),
        _parasite(3, 180, 230, kind="trypomastigote"),
    ]
    result.recompute_stats_only(cfg)
    assert result.review_state is None

    payload = result.to_dict(config=cfg)
    assert "review" not in payload
    session_payload = {
        "version": 1,
        "root_dir": str(tmp_path),
        "config": cfg.to_dict(),
        "results": [payload],
        "errors": [],
        "cancelled": False,
    }
    path = tmp_path / "legacy_v1.json"
    path.write_text(json.dumps(session_payload), encoding="utf-8")

    loaded = SessionData.load(path)
    legacy = loaded.results[0]
    assert legacy.review_state is None
    assert legacy.stats == result.stats
    assert legacy.stats.n_amas == 2
    assert legacy.parasites[0].manual is True
    assert legacy.parasites[0].assigned_cell_id == 1

    overlay_nuclei, overlay_parasites = _overlay_inputs(legacy)
    assert overlay_nuclei is legacy.nuclei
    assert overlay_parasites is legacy.parasites

    # An explicit owner pin already present in legacy data is recognized.
    state = ReviewState(config=cfg)
    legacy.review_state = state
    assert state.created_parasites == set()
    assert state._explicit_owner_ids == set()
    state.update_stats(legacy)
    assert legacy.parasites[0].assigned_cell_id == 1
    assert state.created_parasites == set()
    state.recalculate(legacy, cfg)
    assert state.created_parasites == set()
    assert legacy.parasites[0].assigned_cell_id == 1
    assert legacy.stats.n_amas == 2


def test_excel_overlay_hides_discarded_and_unlinks_non_counted(tmp_path, monkeypatch):
    cfg = DetectionConfig()
    result = _make_result(tmp_path, reviewed=True)
    state = ReviewState(config=cfg)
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

    def fake_render_overlay(base, nuclei, parasites, stats):
        captured["nuclei_ids"] = {int(n.id) for n in nuclei}
        captured["parasites"] = {int(p.id): p for p in parasites}
        return np.zeros_like(base)

    monkeypatch.setattr(export_excel, "render_overlay", fake_render_overlay)
    out = tmp_path / "reviewed.xlsx"
    export_excel.export_to_excel(
        [result], out, embed_images=True, image_width_px=120
    )
    assert out.exists()
    assert captured["nuclei_ids"] == {1, 2}
    assert set(captured["parasites"]) == {1, 2, 3, 5}
    assert captured["parasites"][2].assigned_cell_id is None
    assert captured["parasites"][3].assigned_cell_id is None
    assert captured["parasites"][5].assigned_cell_id is None


def test_draw_territory_validates_whole_owner_and_no_other_active_labels(tmp_path):
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    state = ReviewState(config=cfg)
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
    assert state.created_nuclei == set()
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
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    result.parasites.append(_parasite(6, 170, 170))
    state = ReviewState(config=cfg)
    result.review_state = state
    territory = [(50, 50), (200, 50), (200, 190), (50, 190)]
    territory_points = [(float(x), float(y)) for x, y in territory]
    assert state.apply(result, "draw_territory", ("nucleus", 1), territory)

    original_ids = [int(n.id) for n in result.nuclei]
    original_watermark = state.to_dict()["next_nucleus_id"]
    original_labels = result.ensure_nuclei_labels(cfg).copy()
    inside = [(125, 140), (150, 140), (150, 165), (125, 165)]
    with pytest.raises(ValueError, match="would intrude into the estimated territory"):
        state.apply(result, "draw_nucleus", None, inside)
    assert [int(n.id) for n in result.nuclei] == original_ids
    assert state.to_dict()["next_nucleus_id"] == original_watermark
    assert np.array_equal(result.ensure_nuclei_labels(cfg), original_labels)
    assert state.created_nuclei == set()
    assert state.territories == {1: territory_points}

    # Discarding the owner suspends its territory for association and lets a new
    # nucleus occupy the freed pixels; restoring the owner must then conflict.
    assert state.apply(result, "discard", ("nucleus", 1))
    assert state.territories == {1: territory_points}
    assert 1 not in state.territories_needing_repair
    state.recalculate(result, cfg)
    parasite = next(p for p in result.parasites if int(p.id) == 6)
    assert parasite.assigned_cell_id is None
    assert parasite.kind == "extracellular"

    assert state.apply(result, "draw_nucleus", None, inside)
    new_nucleus = result.nuclei[-1]
    assert int(new_nucleus.id) == 4
    assert state.created_nuclei == {4}
    with pytest.raises(ValueError, match="cannot include pixels of another active nucleus"):
        state.apply(result, "discard", ("nucleus", 1))
    assert 1 in state.discarded_nuclei
    assert state.territories[1] == territory_points

    # Deleting only the region is allowed for a discarded owner and unblocks restore.
    assert state.apply(result, "delete_territory", ("nucleus", 1))
    assert state.territories == {}
    assert 1 in state.discarded_nuclei
    assert state.apply(result, "discard", ("nucleus", 1))
    assert 1 not in state.discarded_nuclei
    assert any(int(n.id) == 4 for n in result.nuclei)


def test_valid_territory_reassigns_parasite_and_owner_delete_removes_territory(tmp_path):
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    result.parasites.append(_parasite(6, 170, 170))
    state = ReviewState(config=cfg)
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
    assert parasite.kind == "extracellular"

    assert state.apply(result, "discard", ("nucleus", 1))
    assert 1 not in state.discarded_nuclei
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
    cfg = DetectionConfig()
    result = _make_result(tmp_path)
    result.parasites.append(_parasite(6, 170, 170))
    invalid_owner = [(150.0, 150.0), (195.0, 150.0), (195.0, 195.0), (150.0, 195.0)]
    state = ReviewState(config=cfg)
    state.territories = {1: invalid_owner}
    result.review_state = state

    session_path = tmp_path / "legacy_invalid_territories.json"
    SessionData(
        root_dir=str(tmp_path),
        config=cfg,
        results=[result],
        errors=[],
        cancelled=False,
    ).save(session_path)
    raw = json.loads(session_path.read_text(encoding="utf-8"))
    assert "territories_needing_repair" not in raw["results"][0]["review"]
    assert raw["results"][0]["review"]["territories"]["1"] == [
        [150.0, 150.0],
        [195.0, 150.0],
        [195.0, 195.0],
        [150.0, 195.0],
    ]

    loaded = SessionData.load(session_path)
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
    assert parasite.kind == "extracellular"

    # Saving the loaded legacy invalid state is lossless; flags re-derive on load.
    resaved_path = tmp_path / "legacy_invalid_resaved.json"
    SessionData(
        root_dir=str(tmp_path),
        config=cfg,
        results=[loaded_result],
        errors=[],
        cancelled=False,
    ).save(resaved_path)
    reloaded_result = SessionData.load(resaved_path).results[0]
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
