"""Ticket 07: border-owned exclusions, M_far hierarchy, scale and deterministic sessions."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from biocounter.profiles.tcruzi.association import (
    BORDER_FALLBACK_WARNING,
    associate_parasites_to_cells,
)
from _config_helpers import make_config
from _model_helpers import make_host, make_target
from biocounter.profiles.tcruzi.detection.nuclei import extract_border_nuclei
from biocounter.core.models import TargetObject
from biocounter.core.storage import result_from_dict, result_to_dict
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.session import SessionData
from biocounter.review.storage import (
    load_session,
    save_session,
    session_from_dict,
)
from tests._field_helpers import (
    legacy_session_payload,
    make_field,
    wrap_result,
)


def _disk_label(labels: np.ndarray, cx: int, cy: int, radius: int, value: int) -> None:
    cv2.circle(labels, (cx, cy), radius, value, thickness=-1)


def _parasite(pid: int, x: float, y: float, **kwargs) -> TargetObject:
    return make_target(
        id=pid,
        x=x,
        y=y,
        kind="amastigote",
        core_area=40,
        peak_intensity=200.0,
        tail_length=5.0,
        aspect_ratio=1.0,
        solidity=0.95,
        **kwargs,
    )


def _primary_scene():
    cfg = make_config()
    labels = np.zeros((500, 500), dtype=np.int32)
    _disk_label(labels, 250, 250, 40, 1)  # accepted reference nucleus (radius == ref scale)
    _disk_label(labels, 15, 250, 25, -1)  # clipped border nucleus
    blocker_list, assoc_labels = extract_border_nuclei(
        labels, cfg, return_label_map=True
    )
    assert len(blocker_list) == 1
    blocker = blocker_list[0]
    reference = make_host(1, 250.0, 250.0, 5026, 40.0, 1.0, 50.0)
    parasites = [
        _parasite(1, 310.0, 250.0),  # 60 px from reference centroid, in range
        _parasite(2, 30.0, 250.0),  # inside/next to the border blocker
    ]
    result = make_field(
        sample_id="synthetic/border-primary",
        condition="synthetic",
        field_label="N1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=Path("ch1.tif"),
        ch2_path=Path("ch2.tif"),
        hosts=[reference],
        border_hosts=[blocker],
        targets=parasites,
        host_labels=assoc_labels,
        image_width=500,
        image_height=500,
    )
    stats, diag = associate_parasites_to_cells(
        [reference],
        parasites,
        cfg,
        nuclei_labels=assoc_labels,
        border_nuclei=[blocker],
        return_diagnostics=True,
        image_shape=(500, 500),
    )
    result.stats = stats
    result.diagnostics["association"] = diag
    return result, cfg, reference, blocker


def _snapshot(result) -> dict:
    return {
        "stats": result.stats.to_dict(),
        "r_mem_px": result.r_mem_px,
        "reference_info": result.reference_info,
        "border_eval_state": result.border_eval_state,
        "membrane_unknown": result.membrane_unknown,
        "border_warning": result.border_warning,
        "nuclei": [
            (
                n.id,
                n.border_state,
                n.border_uncertain_reason,
                n.membrane_unknown,
                n.touches_border,
            )
            for n in result.nuclei
        ],
        "border_nuclei": [
            (
                b.id,
                b.border_state,
                b.border_uncertain_reason,
                b.membrane_unknown,
                b.touches_border,
            )
            for b in result.border_nuclei
        ],
        "parasites": [
            (
                p.id,
                p.kind,
                p.assigned_cell_id,
                p.count_state,
                p.border_uncertain_reason,
                p.membrane_unknown,
                p.distance_to_nucleus,
            )
            for p in result.parasites
        ],
    }


def test_m_far_primary_excludes_out_border_cell_without_extracellular():
    result, cfg, reference, blocker = _primary_scene()
    assert result.reference_info["mode"] == "primary_edge80"
    assert result.reference_info["n_cells"] == 1
    assert result.reference_info["values"] == [60.0]
    assert result.r_mem_px == pytest.approx(60.0)
    assert result.border_eval_state == "ok"
    assert result.membrane_unknown is False
    assert result.border_warning is None

    assert reference.border_state == "in"
    assert blocker.border_state == "out"
    assert blocker.border_uncertain_reason is None
    assert result.parasites[0].kind == "amastigote"
    assert result.parasites[0].assigned_cell_id == 1
    assert result.parasites[0].count_state is None
    assert result.parasites[1].kind == "amastigote"
    assert result.parasites[1].assigned_cell_id == -1
    assert result.parasites[1].count_state == "excluded_border"

    assert result.stats.n_amas == 1
    assert result.stats.n_extracellular == 0
    assert result.stats.n_cells_total == 1
    assert result.stats.n_cells_infected == 1
    assert result.stats.per_host_counts == {1: 1}
    assert sum(result.stats.per_host_counts.values()) == result.stats.n_amas

    # Recompute from persisted labels is idempotent.
    before = _snapshot(result)
    result.recompute_association(cfg)
    assert _snapshot(result) == before


def test_m_far_fallback_all_infected_when_no_edge80_candidate():
    cfg = make_config()
    labels = np.zeros((500, 500), dtype=np.int32)
    _disk_label(labels, 60, 250, 25, 1)
    nucleus = make_host(1, 60.0, 250.0, 1963, 25.0, 1.0, 50.0)
    p = _parasite(1, 95.0, 250.0)  # centroid distance 35, boundary 10 <= scaled 59.375
    stats, diag = associate_parasites_to_cells(
        [nucleus],
        [p],
        cfg,
        nuclei_labels=labels,
        image_shape=(500, 500),
        return_diagnostics=True,
    )
    assert diag.reference_info["mode"] == "fallback_all_infected"
    assert diag.reference_info["n_cells"] == 1
    assert diag.reference_info["values"] == [35.0]
    assert diag.r_mem_px == pytest.approx(35.0)
    assert diag.border_eval_state == "ok"
    assert diag.membrane_unknown is False
    assert nucleus.border_state == "in"
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == 1
    assert p.count_state is None
    assert stats.n_amas == 1
    assert stats.n_cells_total == 1


def test_geometric_2px_fallback_marks_uncertain_and_excludes_sliver():
    cfg = make_config()
    labels = np.zeros((700, 300), dtype=np.int32)
    _disk_label(labels, 150, 350, 25, 1)
    labels[50:650, 0:2] = -1  # 2x600 solid rectangle: area 1200, solidity 1, edge 0.5
    blockers, assoc_labels = extract_border_nuclei(
        labels, cfg, return_label_map=True
    )
    assert len(blockers) == 1
    blocker = blockers[0]
    assert blocker.id == -1
    nucleus = make_host(1, 150.0, 350.0, 1963, 25.0, 1.0, 50.0)
    p = _parasite(1, 1.0, 350.0)
    stats, diag = associate_parasites_to_cells(
        [nucleus],
        [p],
        cfg,
        nuclei_labels=assoc_labels,
        border_nuclei=[blocker],
        image_shape=(700, 300),
        return_diagnostics=True,
    )
    assert diag.reference_info["mode"] == "geometric_2px_no_reference"
    assert diag.reference_info["n_cells"] == 0
    assert diag.r_mem_px == pytest.approx(2.0)
    assert diag.border_eval_state == "fallback_geometric_2px_unknown"
    assert diag.membrane_unknown is True
    assert diag.border_warning == BORDER_FALLBACK_WARNING
    assert "M_far without reference: geometric 2 px cut" == BORDER_FALLBACK_WARNING
    assert nucleus.border_state == "in"
    assert nucleus.membrane_unknown is True
    assert nucleus.border_uncertain_reason is None
    assert blocker.border_state == "out"
    assert blocker.membrane_unknown is True
    assert blocker.border_uncertain_reason == "geometric_2px_no_reference"
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == -1
    assert p.count_state == "excluded_border"
    assert p.membrane_unknown is True
    assert p.border_uncertain_reason == "geometric_2px_no_reference"
    assert stats.n_amas == 0
    assert stats.n_extracellular == 0
    assert stats.n_cells_total == 1
    assert stats.n_cells_infected == 0
    assert sum(stats.per_host_counts.values()) == stats.n_amas


def test_geometric_2px_fallback_revives_qualifying_border_blocker():
    cfg = make_config()
    labels = np.zeros((400, 400), dtype=np.int32)
    labels[0:60, 0:30] = -1  # 30x60 solid corner component: area 1800, edge 14.5
    blockers, assoc_labels = extract_border_nuclei(
        labels, cfg, return_label_map=True
    )
    assert len(blockers) == 1
    blocker = blockers[0]
    assert blocker.area >= cfg.border_blocker_min_area
    assert blocker.solidity >= cfg.nuclei_min_solidity
    assert min(blocker.x, blocker.y) >= cfg.border_geometric_fallback_px

    p = _parasite(1, 20.0, 30.0)  # inside the blocker label region, no interior cells
    stats, diag = associate_parasites_to_cells(
        [],
        [p],
        cfg,
        nuclei_labels=assoc_labels,
        border_nuclei=[blocker],
        image_shape=(400, 400),
        return_diagnostics=True,
    )
    assert diag.reference_info["mode"] == "geometric_2px_no_reference"
    assert diag.reference_info["n_cells"] == 0
    assert diag.r_mem_px == pytest.approx(2.0)
    assert diag.border_eval_state == "fallback_geometric_2px_unknown"
    assert diag.membrane_unknown is True
    assert diag.border_warning == BORDER_FALLBACK_WARNING

    assert blocker.border_state == "in"
    assert blocker.membrane_unknown is True
    assert blocker.border_uncertain_reason is None
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == -1
    assert p.count_state is None
    assert p.border_uncertain_reason is None
    assert p.membrane_unknown is False

    assert stats.n_amas == 1
    assert stats.n_extracellular == 0
    assert stats.n_cells_total == 1
    assert stats.n_cells_infected == 1
    assert stats.n_cells_1_ama == 1
    assert stats.per_host_counts == {-1: 1}
    assert sum(stats.per_host_counts.values()) == stats.n_amas

    result = make_field(
        sample_id="synthetic/geometric-revived",
        condition="synthetic",
        field_label="N1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=Path("ch1.tif"),
        ch2_path=Path("ch2.tif"),
        border_hosts=[blocker],
        targets=[p],
        host_labels=assoc_labels,
        image_width=400,
        image_height=400,
        stats=stats,
    )
    result.diagnostics["association"] = diag
    before = _snapshot(result)
    result.recompute_association(cfg)
    assert _snapshot(result) == before


def test_scale_aware_cytoplasm_radius_small_and_large_cells():
    cfg = make_config()
    small = make_host(1, 100.0, 100.0, 1256, 20.0, 1.0, 50.0)
    p_small = _parasite(1, 180.0, 100.0)  # boundary distance 80 > 95*0.5
    small_stats, small_diag = associate_parasites_to_cells(
        [small], [p_small], cfg, return_diagnostics=True
    )
    assert small_diag.field_scale == pytest.approx(0.5)
    assert small_diag.effective_max_cytoplasm_distance_px == pytest.approx(47.5)
    assert p_small.kind == "amastigote"
    assert p_small.flagellated is False
    assert p_small.assigned_cell_id is None
    assert small_stats.n_amas == 0

    large = make_host(1, 200.0, 200.0, 20106, 80.0, 1.0, 50.0)
    p_large = _parasite(1, 390.0, 200.0)  # boundary distance 110; 95*2 = 190
    large_stats, large_diag = associate_parasites_to_cells(
        [large], [p_large], cfg, return_diagnostics=True
    )
    assert large_diag.field_scale == pytest.approx(2.0)
    assert large_diag.effective_max_cytoplasm_distance_px == pytest.approx(190.0)
    assert p_large.kind == "amastigote"
    assert p_large.assigned_cell_id == 1
    assert large_stats.n_amas == 1


def test_session_roundtrip_preserves_geometry_and_recompute_is_drift_free(tmp_path: Path):
    result, cfg, _, _ = _primary_scene()
    payload = result_to_dict(result.result)
    assert "nuclei_labels" not in payload
    assert payload["host_labels"]["encoding"] == "rle-zlib-b64"
    assert len(json.dumps(payload)) < 20_000

    restored = wrap_result(
        result_from_dict(
            json.loads(json.dumps(payload)), TCRUZI_PROFILE, fallback_config=cfg
        )
    )
    np.testing.assert_array_equal(restored.nuclei_labels, result.nuclei_labels)
    before = _snapshot(result)
    result.recompute_association(cfg)
    restored.recompute_association(cfg)
    assert _snapshot(restored) == _snapshot(result)
    assert _snapshot(restored) == before

    session = SessionData(root_dir=".", config=cfg, results=[result])
    session_path = tmp_path / "session.json"
    save_session(session, session_path, TCRUZI_PROFILE)
    loaded = load_session(session_path, TCRUZI_PROFILE)
    assert len(loaded.results) == 1
    loaded_result = loaded.results[0]
    np.testing.assert_array_equal(loaded_result.nuclei_labels, result.nuclei_labels)
    loaded_result.recompute_association(loaded.config)
    assert _snapshot(loaded_result) == before


def test_legacy_session_without_new_fields_loads_with_defaults():
    legacy_payload = {
        "sample_id": "legacy/field",
        "condition": "MOI10/New",
        "field_label": "A1",
        "field_number": 1,
        "timepoint": "24hpi",
        "ch1_path": "legacy_CH1.tif",
        "ch2_path": "legacy_CH2.tif",
        "nuclei": [
            {
                "id": 1,
                "x": 100.0,
                "y": 100.0,
                "area": 1256,
                "equiv_radius": 20.0,
                "solidity": 1.0,
                "mean_intensity": 50.0,
            }
        ],
        "border_nuclei": [],
        "parasites": [
            {
                "id": 1,
                "x": 110.0,
                "y": 100.0,
                "kind": "amastigote",
                "assigned_cell_id": 1,
            }
        ],
    }
    result = session_from_dict(
        legacy_session_payload([legacy_payload], version=1), TCRUZI_PROFILE
    ).results[0]
    assert result.nuclei_labels is None
    assert result.image_width == 0 and result.image_height == 0
    assert result.r_mem_px == 0.0
    assert result.reference_info == {}
    assert result.border_eval_state == ""
    assert result.membrane_unknown is False
    assert result.border_warning is None
    assert result.stats.n_amas == 1
    assert result.nuclei[0].border_state is None
    assert result.parasites[0].count_state is None
    # Legacy recompute still runs deterministically with the circle fallback.
    snap = (
        result.parasites[0].kind,
        result.parasites[0].assigned_cell_id,
        result.stats.n_amas,
    )
    result.recompute_association(make_config())
    assert (
        result.parasites[0].kind,
        result.parasites[0].assigned_cell_id,
        result.stats.n_amas,
    ) == snap


def test_large_border_blocker_influence_radius_is_bounded():
    cfg = make_config()
    labels = np.zeros((300, 300), dtype=np.int32)
    labels[0:80, 0:180] = -1  # 14,400 px solid corner component, equiv radius 67.7
    _disk_label(labels, 215, 75, 25, 1)
    blockers, assoc_labels = extract_border_nuclei(
        labels, cfg, return_label_map=True
    )
    assert len(blockers) == 1
    blocker = blockers[0]
    assert blocker.equiv_radius == pytest.approx(cfg.border_blocker_max_radius_px)
    interior = make_host(1, 215.0, 75.0, 1963, 25.0, 1.0, 50.0)
    p = _parasite(1, 175.0, 75.0)  # inside raw border mask, 15 px from interior
    stats, diag = associate_parasites_to_cells(
        [interior],
        [p],
        cfg,
        nuclei_labels=assoc_labels,
        border_nuclei=[blocker],
        image_shape=(300, 300),
        return_diagnostics=True,
    )
    # Beyond 60 px centroid radius of the blocker, geometry must not let the raw
    # label mask claim the parasite; the capped circle loses to the nearby cell.
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == 1
    assert p.count_state is None
    assert stats.n_amas == 1
    assert diag.n_border_owned == 0


def test_blocker_fragment_under_min_area_does_not_block_or_get_label():
    cfg = make_config()
    labels = np.zeros((400, 400), dtype=np.int32)
    labels[10:40, 0:20] = -1  # 30x20 = 600 px < 1000 px
    blockers, assoc_labels = extract_border_nuclei(
        labels, cfg, return_label_map=True
    )
    assert blockers == []
    assert not np.any(assoc_labels < 0)
    assert np.all(assoc_labels == 0)

    _disk_label(labels, 180, 180, 35, 1)
    labels[10:40, 0:20] = -1
    blockers, assoc_labels = extract_border_nuclei(
        labels, cfg, return_label_map=True
    )
    assert blockers == []
    assert np.all(assoc_labels >= 0)
    interior = make_host(1, 180.0, 180.0, 3848, 35.0, 1.0, 50.0)
    p = _parasite(1, 30.0, 25.0)  # near the non-blocking fragment, far from interior
    stats, diag = associate_parasites_to_cells(
        [interior],
        [p],
        cfg,
        nuclei_labels=assoc_labels,
        border_nuclei=blockers,
        image_shape=(400, 400),
        return_diagnostics=True,
    )
    # The fragment cannot own or block, and the far interior cell is out of range.
    assert p.kind == "amastigote"
    assert p.flagellated is False
    assert p.assigned_cell_id is None
    assert stats.n_amas == 0
    assert stats.n_extracellular == 1
    assert diag.n_border_owned == 0
    assert diag.reference_info["mode"] == "geometric_2px_no_reference"
