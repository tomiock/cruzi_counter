"""Contract tests for ReviewedField, v6 session storage, v4/v5 compat and legacy adapters."""

from __future__ import annotations

import copy
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from biocounter.core.api import (
    ConfigValues,
    FieldStats,
    ImageAnalysisResult,
    ImageSet,
    Provenance,
    StageDiagnostics,
)
from biocounter.core.storage import (
    pack_label_map,
    result_from_dict,
    result_to_dict,
    unpack_label_map,
)
from biocounter.profiles.tcruzi.legacy import LEGACY_ADAPTER
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.api import ReviewedField, ReviewState, SessionData
from biocounter.review.storage import (
    SESSION_VERSION,
    load_session,
    save_session,
    session_from_dict,
    session_to_dict,
)
from tests._config_helpers import make_config
from tests._model_helpers import make_host, make_target


def _labels() -> np.ndarray:
    labels = np.zeros((120, 240), dtype=np.int32)
    labels[55:85, 55:85] = 1
    labels[55:85, 145:175] = 2
    labels[55:85, 105:135] = 3
    labels[18:42, 18:42] = 4
    labels[100:118, 212:238] = -1
    return labels


def _diagnostics() -> dict[str, StageDiagnostics]:
    return {
        "host_detection": StageDiagnostics(
            stage_id="host_detection",
            duration_ms=12.5,
            counts={"n_candidates": 5},
            metrics={"sigma_noise": 1.25},
            warnings=["host warning"],
        ),
        "association": StageDiagnostics(
            stage_id="association",
            duration_ms=4.0,
            counts={"n_linked": 2},
            metrics={
                "r_mem_px": 34.5,
                "reference_info": {"mode": "labels"},
                "border_eval_state": "labels",
                "membrane_unknown": False,
                "border_warning": "warn",
            },
        ),
    }


def _build_v4_session() -> tuple[
    SessionData, ConfigValues, ImageAnalysisResult, ReviewState
]:
    base_config = make_config(nuclei_min_area=500)
    field_config = make_config(
        nuclei_min_area=700,
        max_cytoplasm_distance_px=40.0,
    )
    image_set = ImageSet(
        sample_id="exp/field_1",
        metadata={
            "condition": "cond",
            "field_label": "F1",
            "field_number": 3,
            "timepoint": "4hpi",
        },
        channels={
            "ch1": Path("field_CH1.tif"),
            "ch2": Path("field_CH2.tif"),
        },
    )
    hosts = [
        make_host(1, 70.0, 70.0, area=1500, equiv_radius=22.0),
        make_host(2, 160.0, 70.0, area=1500, equiv_radius=22.0),
        make_host(3, 120.0, 70.0, area=1500, equiv_radius=22.0),
        make_host(4, 30.0, 30.0, area=500, equiv_radius=12.0),
    ]
    border_hosts = [make_host(-1, 220.0, 110.0, area=1200, equiv_radius=19.0)]
    targets = [
        make_target(
            1,
            80.0,
            80.0,
            kind="amastigote",
            core_area=40,
            peak_intensity=90.0,
            tail_length=2.0,
            aspect_ratio=1.1,
            assigned_cell_id=1,
            distance_to_nucleus=14.1,
            manual=True,
        ),
        make_target(
            2,
            150.0,
            60.0,
            kind="trypomastigote",
            core_area=60,
            peak_intensity=80.0,
            tail_length=10.0,
            aspect_ratio=2.0,
        ),
        make_target(3, 100.0, 30.0, kind="extracellular", core_area=30),
        make_target(
            4,
            60.0,
            60.0,
            kind="amastigote",
            core_area=30,
            assigned_cell_id=1,
            distance_to_nucleus=14.1,
        ),
        make_target(
            5,
            35.0,
            35.0,
            kind="amastigote",
            core_area=25,
            assigned_cell_id=4,
            distance_to_nucleus=7.0,
        ),
        make_target(6, 90.0, 40.0, kind="amastigote", core_area=20),
        make_target(7, 105.0, 25.0, kind="extracellular", core_area=20),
    ]
    result = ImageAnalysisResult(
        image_set=image_set,
        hosts=hosts,
        border_hosts=border_hosts,
        targets=targets,
        stats=FieldStats(),
        host_labels=_labels(),
        image_shape=(120, 240),
        diagnostics=_diagnostics(),
        applied_config=field_config,
        provenance=Provenance(
            profile_id="tcruzi",
            profile_version=1,
            stage_strategy_ids={
                "host_detection": "tcruzi.host_detector.v1",
                "association": "tcruzi.associator.v1",
            },
        ),
    )
    state = ReviewState(
        profile=TCRUZI_PROFILE,
        excluded_hosts={3},
        discarded_hosts={2},
        discarded_host_runs={2: ((70, 155, 166), (71, 155, 166))},
        discarded_targets={4},
        created_hosts={4},
        created_targets={5},
        territories={1: [(45.0, 45.0), (95.0, 45.0), (95.0, 95.0), (45.0, 95.0)]},
        locked_hosts={1},
        geometry_locked_hosts={4},
        locked_targets={1},
        next_host_id=10,
        next_target_id=10,
        unassigned_targets={6},
        manual_kind_targets={7},
        explicit_owner_targets={1},
        moved_targets={2},
        moved_target_origins={2: (140.0, 60.0)},
        locked_host_states={1: ("in", None, False, True)},
        pre_discard_count_states={4: "excluded_manual"},
        pending_edits=2,
    )
    field = ReviewedField(result, state, reviewed=True)
    state.validate_against(field)
    state.update_stats(field, field_config)
    session = SessionData(
        root_dir="C:/data/root",
        config=base_config,
        results=[field],
        errors=[("field_2", "bad image")],
        cancelled=False,
    )
    return session, base_config, field_config, state


def test_v6_roundtrip_is_lossless_and_uses_generic_schema(tmp_path: Path) -> None:
    session, base_config, field_config, state = _build_v4_session()
    path = tmp_path / "session.json"
    save_session(session, path, TCRUZI_PROFILE)
    raw = json.loads(path.read_text(encoding="utf-8"))

    assert raw["version"] == SESSION_VERSION == 6
    assert raw["profile_id"] == "tcruzi"
    assert raw["profile_version"] == 1
    assert raw["root_dir"] == "C:/data/root"
    assert raw["config"] == base_config.to_dict()
    assert raw["errors"] == [["field_2", "bad image"]]
    assert raw["cancelled"] is False
    assert len(raw["results"]) == 1
    entry = raw["results"][0]
    assert set(entry) == {"result", "review_state", "reviewed", "excluded"}
    assert entry["reviewed"] is True
    assert entry["excluded"] is False
    assert entry["result"]["applied_config"] == field_config.to_dict()
    assert entry["result"]["stats"]["values"] != {}
    assert entry["result"]["provenance"] == {
        "profile_id": "tcruzi",
        "profile_version": 1,
        "stage_strategy_ids": {
            "host_detection": "tcruzi.host_detector.v1",
            "association": "tcruzi.associator.v1",
        },
    }
    review = entry["review_state"]
    assert review["discarded_hosts"] == [2]
    assert review["discarded_host_runs"] == {"2": [[70, 155, 166], [71, 155, 166]]}
    assert review["locked_hosts"] == [1]
    assert review["moved_target_origins"] == {"2": [140.0, 60.0]}
    assert "discarded_nuclei" not in review
    assert "moved_parasite_origins" not in review
    assert "label_map" not in entry["result"]
    assert not (tmp_path / "session.json.tmp").exists()

    loaded = load_session(path, TCRUZI_PROFILE)
    assert loaded.root_dir == session.root_dir
    assert loaded.config == base_config
    assert loaded.errors == [("field_2", "bad image")]
    assert loaded.cancelled is False
    assert len(loaded.results) == 1
    loaded_field = loaded.results[0]
    assert isinstance(loaded_field, ReviewedField)
    assert loaded_field.reviewed is True
    assert loaded_field.excluded is False
    assert loaded_field.result.applied_config == field_config
    assert loaded_field.result.provenance == session.results[0].result.provenance
    assert loaded_field.result.diagnostics == session.results[0].result.diagnostics
    assert loaded_field.result.stats == session.results[0].result.stats
    assert np.array_equal(loaded_field.result.host_labels, _labels())
    assert loaded_field.review_state.to_dict() == state.to_dict()
    assert loaded_field.review_state.territories_needing_repair == set()
    assert session_to_dict(loaded, TCRUZI_PROFILE) == raw


def test_core_result_storage_is_generic_and_roundtrips(tmp_path: Path) -> None:
    session, _, _, _ = _build_v4_session()
    result = session.results[0].result
    raw = result_to_dict(result)
    assert set(raw) == {
        "image_set",
        "hosts",
        "border_hosts",
        "targets",
        "stats",
        "host_labels",
        "image_shape",
        "diagnostics",
        "applied_config",
        "provenance",
    }
    assert "nuclei" not in raw and "parasites" not in raw and "label_map" not in raw
    assert raw["host_labels"]["encoding"] == "rle-zlib-b64"
    loaded = result_from_dict(raw, TCRUZI_PROFILE)
    assert loaded.image_set == result.image_set
    assert loaded.hosts == result.hosts
    assert loaded.border_hosts == result.border_hosts
    assert loaded.targets == result.targets
    assert loaded.stats == result.stats
    assert loaded.image_shape == result.image_shape
    assert loaded.diagnostics == result.diagnostics
    assert loaded.applied_config == result.applied_config
    assert loaded.provenance == result.provenance
    assert np.array_equal(loaded.host_labels, result.host_labels)
    assert result_to_dict(loaded) == raw


def _legacy_payload(
    version: int,
    *,
    with_review: bool = True,
    with_applied_config: bool = False,
    manual_target: bool = False,
) -> dict:
    labels = _labels()
    hosts = [
        make_host(1, 70.0, 70.0, area=1500, equiv_radius=22.0),
        make_host(2, 160.0, 70.0, area=1500, equiv_radius=22.0),
    ]
    border_hosts = [make_host(-1, 220.0, 110.0, area=1200, equiv_radius=19.0)]
    targets = [
        make_target(
            1,
            80.0,
            80.0,
            kind="amastigote",
            core_area=40,
            peak_intensity=90.0,
            assigned_cell_id=1,
            distance_to_nucleus=14.1,
            manual=manual_target,
        ),
        make_target(
            2,
            150.0,
            60.0,
            kind="trypomastigote",
            core_area=60,
            peak_intensity=80.0,
            tail_length=10.0,
            aspect_ratio=2.0,
        ),
        make_target(
            3,
            60.0,
            60.0,
            kind="amastigote",
            core_area=30,
            assigned_cell_id=1,
            distance_to_nucleus=14.1,
        ),
        make_target(4, 90.0, 40.0, kind="amastigote", core_area=20),
        make_target(5, 105.0, 25.0, kind="extracellular", core_area=20),
    ]
    payload: dict = {
        "version": version,
        "root_dir": "C:/legacy/root",
        "config": {"nuclei_min_area": 500},
        "results": [
            {
                "sample_id": "legacy/field",
                "condition": "old",
                "field_label": "L1",
                "field_number": 2,
                "timepoint": "24hpi",
                "ch1_path": "legacy_CH1.tif",
                "ch2_path": "legacy_CH2.tif",
                "ch4_path": "legacy_CH4.tif",
                "nuclei": [host.to_dict() for host in hosts],
                "border_nuclei": [host.to_dict() for host in border_hosts],
                "parasites": [target.to_dict() for target in targets],
                "label_map": pack_label_map(labels),
                "stats": {"values": {"n_cells_total": 999}, "per_host_counts": {}},
                "reviewed": True,
                "r_mem_px": 34.5,
                "reference_info": {"mode": "labels"},
                "border_eval_state": "labels",
                "membrane_unknown": False,
                "border_warning": "warn",
            }
        ],
        "errors": [["failed/field", "could not open"]],
        "cancelled": True,
    }
    if with_applied_config:
        payload["results"][0]["applied_config"] = {"nuclei_min_area": 700}
    if with_review:
        payload["results"][0]["review"] = {
            "excluded_nuclei": [],
            "discarded_nuclei": [2],
            "discarded_nucleus_runs": {"2": [[70, 155, 166]]},
            "discarded_parasites": [3],
            "created_nuclei": [],
            "created_parasites": [],
            "territories": {
                "1": [[45, 45], [95, 45], [95, 95], [45, 95]],
            },
            "locked_nuclei": [1],
            "geometry_locked_nuclei": [],
            "locked_parasites": [1],
            "next_nucleus_id": 5,
            "next_parasite_id": 6,
            "unassigned_parasites": [4],
            "manual_kind_parasites": [5],
            "explicit_owner_parasites": [1],
            "moved_parasites": [2],
            "moved_parasite_origins": {"2": [140.0, 60.0]},
            "locked_nucleus_states": {
                "1": {
                    "border_state": "in",
                    "border_uncertain_reason": None,
                    "membrane_unknown": False,
                    "included": True,
                }
            },
            "pre_discard_count_states": {"3": "excluded_manual"},
            "pending_edits": 2,
        }
    return payload


@pytest.mark.parametrize("version", [1, 2, 3])
def test_legacy_session_versions_convert_to_review_session(version: int) -> None:
    payload = _legacy_payload(
        version,
        with_applied_config=version == 3,
        manual_target=True,
    )
    session = session_from_dict(payload, TCRUZI_PROFILE)
    assert isinstance(session, SessionData)
    assert session.root_dir == "C:/legacy/root"
    assert session.config.nuclei_min_area == 500
    assert session.config.nuclei_max_area == make_config().nuclei_max_area
    assert session.errors == [("failed/field", "could not open")]
    assert session.cancelled is True
    assert len(session.results) == 1
    field = session.results[0]
    assert isinstance(field, ReviewedField)
    assert field.reviewed is True
    assert field.sample_id == "legacy/field"
    assert field.condition == "old" and field.field_label == "L1"
    assert field.field_number == 2 and field.timepoint == "24hpi"
    assert field.result.image_set.channels["ch1"] == Path("legacy_CH1.tif")
    assert field.result.image_set.channels["ch2"] == Path("legacy_CH2.tif")
    assert "ch4" not in field.result.image_set.channels
    assert field.image_shape == (120, 240)
    assert field.image_width == 240 and field.image_height == 120
    assert np.array_equal(field.host_labels, _labels())
    assert field.r_mem_px == 34.5
    assert field.reference_info == {"mode": "labels"}
    assert field.border_eval_state == "labels"
    assert field.border_warning == "warn"
    assert field.stats.n_cells_total != 999
    expected_min_area = 700 if version == 3 else 500
    assert field.applied_config is not None
    assert field.applied_config.nuclei_min_area == expected_min_area

    review = field.review_state
    assert review is not None
    assert review.excluded_hosts == set()
    assert review.discarded_hosts == {2}
    assert review.discarded_host_runs == {2: ((70, 155, 166),)}
    assert review.discarded_targets == {3}
    assert review.created_hosts == set()
    assert review.territories == {
        1: [(45.0, 45.0), (95.0, 45.0), (95.0, 95.0), (45.0, 95.0)]
    }
    assert review.locked_hosts == {1}
    assert review.locked_targets == {1}
    assert review.next_host_id == 5 and review.next_target_id == 6
    assert review.unassigned_targets == {4}
    assert review.manual_kind_targets == {5}
    assert review.explicit_owner_targets == {1}
    assert review.moved_targets == {2}
    assert review.moved_target_origins == {2: (140.0, 60.0)}
    assert review.locked_host_states == {1: ("in", None, False, True)}
    assert review.pre_discard_count_states == {3: "excluded_manual"}
    assert review.pending_edits == 2
    assert review.territories_needing_repair == set()

    converted = session_to_dict(session, TCRUZI_PROFILE)
    assert converted["version"] == 6
    reloaded = session_from_dict(converted, TCRUZI_PROFILE)
    reloaded_field = reloaded.results[0]
    assert reloaded_field.review_state.to_dict() == review.to_dict()
    assert reloaded_field.applied_config == field.applied_config
    assert session_to_dict(reloaded, TCRUZI_PROFILE) == converted


def test_legacy_session_without_review_preserves_manual_owner_pins() -> None:
    payload = _legacy_payload(1, with_review=False, manual_target=True)
    raw_result = payload["results"][0]
    raw_result.pop("label_map")
    raw_result["image_height"] = 120
    raw_result["image_width"] = 240
    session = session_from_dict(payload, TCRUZI_PROFILE)
    field = session.results[0]
    assert field.review_state.is_empty() is False
    assert field.review_state.explicit_owner_targets == {1}
    assert field.review_state.pending_edits == 0
    assert field.targets[0].manual is True
    assert field.targets[0].host_id == 1
    assert field.host_labels is not None
    assert field.host_labels.shape == (120, 240)
    assert field.stats.n_cells_total != 999

    payload_auto = _legacy_payload(2, with_review=False, manual_target=False)
    raw_auto = payload_auto["results"][0]
    raw_auto.pop("label_map")
    raw_auto["image_height"] = 120
    raw_auto["image_width"] = 240
    auto_field = session_from_dict(payload_auto, TCRUZI_PROFILE).results[0]
    assert auto_field.review_state.is_empty() is True
    assert auto_field.reviewed is True
    assert auto_field.host_labels is not None


def test_legacy_adapter_is_the_only_legacy_decoder() -> None:
    payload = _legacy_payload(3)
    profile_without_legacy = replace(TCRUZI_PROFILE, legacy_sessions=())
    with pytest.raises(
        ValueError,
        match=r"Unsupported session version 3; supported versions: \[4, 5, 6\]",
    ):
        session_from_dict(payload, profile_without_legacy)

    wrong_format = replace(
        TCRUZI_PROFILE,
        legacy_sessions=(
            {
                "legacy_format": "something_else",
                "supported_versions": (1, 2, 3),
                "convert": LEGACY_ADAPTER.convert,
            },
        ),
    )
    with pytest.raises(ValueError, match="Unsupported session version 3"):
        session_from_dict(payload, wrong_format)

    valid_v4 = session_to_dict(_build_v4_session()[0], TCRUZI_PROFILE)
    assert session_from_dict(valid_v4, profile_without_legacy).results
    with pytest.raises(
        ValueError,
        match=r"Session profile_id 'tcruzi' does not match profile 'other'",
    ):
        session_from_dict(valid_v4, replace(TCRUZI_PROFILE, profile_id="other"))


def test_loaded_result_infers_image_shape_from_host_labels() -> None:
    labels = _labels()
    session, _, _, _ = _build_v4_session()
    result = session.results[0].result
    payload = session_to_dict(session, TCRUZI_PROFILE)
    payload["results"][0]["result"]["image_shape"] = None

    loaded = session_from_dict(payload, TCRUZI_PROFILE)
    field = loaded.results[0]
    assert field.image_shape == (labels.shape[0], labels.shape[1])
    assert field.image_width == labels.shape[1]
    assert field.image_height == labels.shape[0]

    raw = result_to_dict(result)
    raw["image_shape"] = None
    reloaded = result_from_dict(raw, TCRUZI_PROFILE)
    assert reloaded.image_shape == (labels.shape[0], labels.shape[1])
    assert np.array_equal(reloaded.host_labels, labels)


def test_malformed_v4_and_legacy_payloads_are_rejected(tmp_path: Path) -> None:
    session, _, _, _ = _build_v4_session()
    valid = session_to_dict(session, TCRUZI_PROFILE)
    cases: list[tuple[str, object]] = []

    payload = copy.deepcopy(valid)
    payload.pop("version")
    cases.append(("missing version", payload))
    payload = copy.deepcopy(valid)
    payload["version"] = 7
    cases.append(("unsupported version", payload))
    payload = copy.deepcopy(valid)
    payload["version"] = True
    cases.append(("boolean version", payload))
    payload = copy.deepcopy(valid)
    payload["profile_id"] = "other"
    cases.append(("profile mismatch", payload))
    payload = copy.deepcopy(valid)
    payload["profile_version"] = 0
    cases.append(("bad profile version", payload))
    payload = copy.deepcopy(valid)
    payload["config"] = []
    cases.append(("config not object", payload))
    payload = copy.deepcopy(valid)
    payload["results"] = {}
    cases.append(("results not list", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0] = []
    cases.append(("entry not object", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0].pop("result")
    cases.append(("missing result", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0].pop("review_state")
    cases.append(("missing review_state", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0]["reviewed"] = "yes"
    cases.append(("bad reviewed", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0]["excluded"] = "yes"
    cases.append(("bad excluded", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0]["result"]["host_labels"] = {"encoding": "bad"}
    cases.append(("bad labels", payload))
    payload = copy.deepcopy(valid)
    payload["results"][0]["review_state"]["excluded_hosts"] = [999]
    cases.append(("unknown review id", payload))
    payload = copy.deepcopy(valid)
    payload["errors"] = [["only-one"]]
    cases.append(("bad errors", payload))

    for label, payload in cases:
        with pytest.raises(ValueError):
            session_from_dict(payload, TCRUZI_PROFILE)

    non_object = tmp_path / "array.json"
    non_object.write_text("[]", encoding="utf-8")
    with pytest.raises(ValueError, match="Session file must contain a JSON object"):
        load_session(non_object, TCRUZI_PROFILE)

    legacy_bad = _legacy_payload(3)
    legacy_bad["results"][0]["review"]["excluded_nuclei"] = [999]
    with pytest.raises(ValueError, match="Session result #0"):
        session_from_dict(legacy_bad, TCRUZI_PROFILE)
    legacy_bad = _legacy_payload(3)
    legacy_bad["errors"] = [["only-one"]]
    with pytest.raises(ValueError, match="Session 'errors' entries"):
        session_from_dict(legacy_bad, TCRUZI_PROFILE)
    legacy_bad = _legacy_payload(3)
    legacy_bad["results"][0].pop("ch1_path")
    with pytest.raises(ValueError, match="Missing required field"):
        session_from_dict(legacy_bad, TCRUZI_PROFILE)


def test_v6_excluded_roundtrip_and_v4_v5_compat(tmp_path: Path) -> None:
    session, _, _, _ = _build_v4_session()
    field = session.results[0]
    field.excluded = True

    path = tmp_path / "session_v6.json"
    save_session(session, path, TCRUZI_PROFILE)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["version"] == SESSION_VERSION == 6
    assert raw["results"][0]["excluded"] is True

    loaded = load_session(path, TCRUZI_PROFILE)
    assert loaded.results[0].excluded is True

    # v5 missing 'excluded' defaults to False
    v5_missing = copy.deepcopy(raw)
    v5_missing["version"] = 5
    v5_missing["results"][0].pop("excluded")
    assert session_from_dict(v5_missing, TCRUZI_PROFILE).results[0].excluded is False

    # v5 payload with 'excluded' still preserves it
    v5_payload = copy.deepcopy(raw)
    v5_payload["version"] = 5
    assert session_from_dict(v5_payload, TCRUZI_PROFILE).results[0].excluded is True

    # v4 payload (no 'excluded') loads with excluded=False
    v4_payload = copy.deepcopy(raw)
    v4_payload["version"] = 4
    for entry in v4_payload["results"]:
        entry.pop("excluded", None)
    v4_loaded = session_from_dict(v4_payload, TCRUZI_PROFILE)
    assert v4_loaded.results[0].excluded is False

    # v5/v6 non-bool 'excluded' is rejected
    v5_bad = copy.deepcopy(raw)
    v5_bad["version"] = 5
    v5_bad["results"][0]["excluded"] = 1
    with pytest.raises(ValueError, match="'excluded' must be a boolean"):
        session_from_dict(v5_bad, TCRUZI_PROFILE)


def test_legacy_target_class_ids_migrate_to_amastigote_flags() -> None:
    payload = _legacy_payload(3)
    raw_item = payload["results"][0]
    raw_item["parasites"][1]["kind"] = "trypomastigote"
    raw_item["parasites"][1].pop("flagellated", None)
    raw_item["parasites"][1]["assigned_cell_id"] = 1
    raw_item["parasites"][4]["kind"] = "extracellular"
    raw_item["parasites"][4].pop("flagellated", None)
    raw_item["parasites"][4]["assigned_cell_id"] = 1

    loaded = session_from_dict(payload, TCRUZI_PROFILE).results[0]
    by_id = {int(p.id): p for p in loaded.targets}
    assert by_id[2].class_id == "amastigote"
    assert by_id[2].flagellated is True
    assert by_id[2].host_id is None
    assert by_id[5].class_id == "amastigote"
    assert by_id[5].flagellated is False
    assert loaded.stats.n_tripos == 1


def test_v4_v5_class_id_migration_and_flag_validation() -> None:
    raw = session_to_dict(_build_v4_session()[0], TCRUZI_PROFILE)
    raw["version"] = 5
    result_payload = raw["results"][0]["result"]
    targets = result_payload["targets"]
    flag_target = targets[0]
    flag_target["class_id"] = "trypomastigote"
    flag_target.pop("flagellated", None)
    flag_target["host_id"] = 1
    extra_target = targets[2]
    extra_target["class_id"] = "extracellular"
    extra_target.pop("flagellated", None)
    extra_target["host_id"] = 1
    loaded = session_from_dict(raw, TCRUZI_PROFILE).results[0]
    by_id = {int(p.id): p for p in loaded.targets}
    assert by_id[1].class_id == "amastigote"
    assert by_id[1].flagellated is True
    assert by_id[1].host_id is None
    assert by_id[3].class_id == "amastigote"
    assert by_id[3].flagellated is False

    # An explicit flag with a stale owner is cleared during normalization.
    hostless_raw = copy.deepcopy(raw)
    hostless_raw["version"] = 4
    hostless_target = hostless_raw["results"][0]["result"]["targets"][3]
    hostless_target["class_id"] = "amastigote"
    hostless_target["flagellated"] = True
    hostless_target["host_id"] = 1
    loaded_v4 = session_from_dict(hostless_raw, TCRUZI_PROFILE).results[0]
    assert {int(p.id): p for p in loaded_v4.targets}[4].host_id is None

    # Malformed flags and malformed targets are rejected, not silently coerced.
    invalid_flag = copy.deepcopy(raw)
    invalid_flag["results"][0]["result"]["targets"][0]["flagellated"] = "yes"
    with pytest.raises(ValueError, match="flagellated.*boolean"):
        session_from_dict(invalid_flag, TCRUZI_PROFILE)
    malformed_targets = copy.deepcopy(raw)
    result_payload = malformed_targets["results"][0]["result"]
    result_payload["parasites"] = result_payload["targets"]
    result_payload["targets"] = "not-a-list"
    with pytest.raises(ValueError):
        session_from_dict(malformed_targets, TCRUZI_PROFILE)
