"""Regression tests for core audit bug tickets (nuclei, association, IO, pipeline)."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pytest
from PIL import Image

from biocounter.profiles.tcruzi.association import (
    associate_parasites_to_cells,
    compute_stats,
    distance_to_nucleus_border,
)
from _config_helpers import config_from_dict, load_config, make_config, save_config
from biocounter.core.io import load_rgb_image, make_merged_rgb, validate_image_shapes
from biocounter.profiles.tcruzi.io import discover_image_sets, safe_overlay_filename
from _model_helpers import make_host, make_target
from biocounter.profiles.tcruzi.detection.nuclei import (
    extract_border_nuclei,
    segment_nuclei,
)
from biocounter.core.models import TargetObject
from biocounter.profiles.tcruzi.detection.parasites import detect_parasites
from biocounter.composition.engine import main as engine_main
from biocounter.core.api import analyze_image_set, run_batch
from biocounter.core.storage import result_to_dict
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.session import SessionData
from biocounter.review.storage import (
    load_session,
    save_session,
    session_from_dict,
)
from tests._field_helpers import legacy_field_payload, legacy_session_payload, wrap_result
from biocounter.core.api import render_overlay
from biocounter.profiles.tcruzi import ui as palette
from biocounter.profiles.tcruzi.ui import (
    LABEL_INFECTED_COLOR,
    LABEL_UNINFECTED_COLOR,
    TCRUZI_OVERLAY_LABELS,
    TCRUZI_OVERLAY_STYLE,
    format_hud,
    format_nucleus_label,
    should_show_uncertain_ring,
)


def _paint_disk(ch: np.ndarray, cx: float, cy: float, r: float, channel: int = 2, value: int = 180) -> None:
    h, w = ch.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    ch[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r, channel] = value


# ---------------------------------------------------------------------------
# Ticket 15: border nuclei filter order and margin semantics
# ---------------------------------------------------------------------------


def test_border_margin_excludes_nuclei_within_m_pixels_on_all_four_sides():
    ch1 = np.zeros((400, 400, 3), dtype=np.uint8)
    _paint_disk(ch1, 200, 200, 20)  # interior
    _paint_disk(ch1, 60, 12, 20)    # top
    _paint_disk(ch1, 140, 388, 20)  # bottom
    _paint_disk(ch1, 12, 140, 20)   # left
    _paint_disk(ch1, 388, 300, 20)  # right

    cfg = make_config()
    nuclei, labels = segment_nuclei(ch1, cfg)

    assert len(nuclei) == 1
    assert abs(nuclei[0].x - 200) < 5 and abs(nuclei[0].y - 200) < 5
    # Every border nucleus is protected as -1 on its respective edge.
    assert labels[12, 60] == -1   # top
    assert labels[388, 140] == -1  # bottom
    assert labels[140, 12] == -1  # left
    assert labels[300, 388] == -1  # right
    assert nuclei[0].touches_border is False

    borders = extract_border_nuclei(labels)
    assert len(borders) == 4
    assert all(b.touches_border for b in borders)
    assert all(b.id < 0 for b in borders)
    assert all(b.area > 0 and b.equiv_radius > 0 for b in borders)


def test_border_margin_zero_excludes_nothing_even_at_edge():
    ch1 = np.zeros((400, 400, 3), dtype=np.uint8)
    _paint_disk(ch1, 200, 200, 20)
    _paint_disk(ch1, 60, 12, 20)  # clipped by top edge

    cfg = make_config(nuclei_border_margin=0)
    nuclei, labels = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 2
    assert np.all(labels >= 0)


def test_border_nucleus_failing_solidity_is_protected_and_blocks_stealing():
    ch1 = np.zeros((300, 320, 3), dtype=np.uint8)
    ch2 = np.zeros((300, 320, 3), dtype=np.uint8)
    # Irregular thin L-shaped blob touching left border: low solidity, single watershed peak.
    ch1[40:130, 0:9, 2] = 180
    ch1[121:130, 0:60, 2] = 180
    # Interior nucleus close enough (~78px) to steal the parasite if protection is lost.
    _paint_disk(ch1, 180, 150, 35)
    # Amastigote just next to the border blob's bottom foot.
    _paint_disk(ch2, 70, 125, 5, channel=1, value=200)

    # Sanity: with border exclusion disabled the irregular blob fails solidity anyway.
    no_border_cfg = make_config(exclude_border_nuclei=False)
    no_border_nuclei, _ = segment_nuclei(ch1, no_border_cfg)
    assert len(no_border_nuclei) == 1

    cfg = make_config()
    nuclei, labels = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 1
    assert labels[80, 4] == -1  # border blob marked protected despite failing solidity

    parasites = detect_parasites(ch2, cfg)
    assert len(parasites) == 1
    # Non-nuclear fragments (below blocker min area or low solidity) cannot block.
    assert extract_border_nuclei(labels, cfg) == []
    stats = associate_parasites_to_cells(nuclei, parasites, cfg, nuclei_labels=labels)
    assert parasites[0].kind == "amastigote"
    assert parasites[0].assigned_cell_id == 1
    assert stats.n_amas == 1
    assert stats.n_extracellular == 0


def test_segment_nuclei_signature_backwards_compatible():
    ch1 = np.zeros((120, 120, 3), dtype=np.uint8)
    result = segment_nuclei(ch1, make_config())
    assert isinstance(result, tuple) and len(result) == 2
    detections, labels = result
    assert detections == []
    assert labels.shape == (120, 120)


def test_border_margin_band_boundary_is_exact_on_top_and_bottom():
    # Top boundary: a nucleus whose topmost pixel is at row k is inside the margin (excluded)
    # only when k < margin; at margin == k it must be kept (this catches the old <= off-by-one).
    ch1 = np.zeros((320, 320, 3), dtype=np.uint8)
    _paint_disk(ch1, 160, 30, 20)
    nuclei0, labels0 = segment_nuclei(ch1, make_config(nuclei_border_margin=0))
    assert len(nuclei0) == 1
    top_row = int(np.nonzero(labels0 == nuclei0[0].id)[0].min())
    kept, _ = segment_nuclei(ch1, make_config(nuclei_border_margin=top_row))
    assert len(kept) == 1
    excluded, labels_excluded = segment_nuclei(ch1, make_config(nuclei_border_margin=top_row + 1))
    assert excluded == []
    assert np.any(labels_excluded == -1)

    # Bottom boundary: regionprops max row is exclusive, so a nucleus whose last pixel is at
    # row h-1-m is kept at margin == m and excluded at margin == m+1.
    ch1_bottom = np.zeros((320, 320, 3), dtype=np.uint8)
    _paint_disk(ch1_bottom, 160, 290, 20)
    nuclei_b0, labels_b0 = segment_nuclei(ch1_bottom, make_config(nuclei_border_margin=0))
    assert len(nuclei_b0) == 1
    max_row_excl = int(np.nonzero(labels_b0 == nuclei_b0[0].id)[0].max()) + 1
    bottom_margin = ch1_bottom.shape[0] - max_row_excl
    kept_b, _ = segment_nuclei(
        ch1_bottom, make_config(nuclei_border_margin=bottom_margin)
    )
    assert len(kept_b) == 1
    excluded_b, labels_b_excl = segment_nuclei(
        ch1_bottom, make_config(nuclei_border_margin=bottom_margin + 1)
    )
    assert excluded_b == []
    assert np.any(labels_b_excl == -1)


# ---------------------------------------------------------------------------
# Ticket 01: border-cell protection preserved across edits and save/load
# ---------------------------------------------------------------------------


def _make_border_fixture(tmp_path: Path):
    """Synthetic CH1/CH2 pair: left border nucleus, interior nucleus, amastigote near border."""
    ch1 = np.zeros((200, 240, 3), dtype=np.uint8)
    ch2 = np.zeros((200, 240, 3), dtype=np.uint8)
    _paint_disk(ch1, 15, 100, 25)   # clipped by left border -> excluded
    _paint_disk(ch1, 150, 100, 25)  # interior
    # Amastigote at x=50: 10px from border nucleus edge, 75px from interior edge (< 95 max).
    _paint_disk(ch2, 50, 100, 5, channel=1, value=200)
    folder = tmp_path / "MOI10" / "New"
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ch1).save(folder / "4hpi_1_CH1.tif")
    Image.fromarray(ch2).save(folder / "4hpi_1_CH2.tif")
    return discover_image_sets(tmp_path)[0]


def test_associate_fallback_uses_border_nuclei_blockers():
    interior = make_host(1, 150.0, 150.0, 1963, 40.0, 1.0, 50.0)
    border = make_host(-1, 30.0, 150.0, 1000, 25.0, 1.0, 0.0, touches_border=True)
    p = make_target(1, 30.0, 150.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95)

    cfg = make_config()
    # Without border blockers, the interior cell owns the parasite (distance 80 <= 95).
    associate_parasites_to_cells([interior], [p], cfg)
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == 1

    p2 = make_target(1, 30.0, 150.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95)
    stats = associate_parasites_to_cells([interior], [p2], cfg, border_nuclei=[border])
    assert p2.kind == "amastigote"
    assert p2.assigned_cell_id == -1
    assert p2.count_state == "excluded_border"
    assert border.border_state == "out"
    assert stats.n_amas == 0
    assert stats.n_extracellular == 0
    assert stats.n_cells_infected == 0
    assert sum(stats.per_host_counts.values()) == stats.n_amas


def test_result_border_nuclei_survive_recompute_and_session_roundtrip(tmp_path: Path):
    cfg = make_config()
    img_set = _make_border_fixture(tmp_path / "data")
    res = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))

    assert len(res.nuclei) == 1
    assert len(res.border_nuclei) == 1
    assert res.border_nuclei[0].touches_border is True
    assert res.border_nuclei[0].id < 0
    assert 0.0 < res.border_nuclei[0].x < 40.0
    assert abs(res.border_nuclei[0].y - 100.0) < 3.0

    assert len(res.parasites) == 1
    # No accepted cell is infected -> geometric 2 px fallback. The clipped border nucleus
    # centroid is away from the edge, so it is revived and keeps ownership of its parasite.
    assert res.border_eval_state == "fallback_geometric_2px_unknown"
    assert res.membrane_unknown is True
    assert res.reference_info["mode"] == "geometric_2px_no_reference"
    assert res.reference_info["n_cells"] == 0
    assert res.parasites[0].kind == "amastigote"
    assert res.parasites[0].assigned_cell_id == res.border_nuclei[0].id
    assert res.stats.n_amas == 1
    assert res.stats.n_extracellular == 0

    # Simulate a manual edit (nucleus moved, parasite reclassified) then recompute: owned.
    res.nuclei[0].x = 170.0
    res.parasites[0].kind = "amastigote"
    res.parasites[0].assigned_cell_id = None
    res.recompute_association(cfg)
    assert res.parasites[0].kind == "amastigote"
    assert res.parasites[0].assigned_cell_id == res.border_nuclei[0].id

    # Serialized form persists compact label geometry instead of a full JSON mask.
    payload = result_to_dict(res.result)
    assert "border_hosts" in payload and len(payload["border_hosts"]) == 1
    assert "nuclei_labels" not in payload
    assert "host_labels" in payload
    serialized = json.dumps(payload)
    assert len(serialized) < 20_000

    # Session save/load preserves border protection through subsequent recompute.
    session_path = tmp_path / "session.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=cfg, results=[res]),
        session_path,
        TCRUZI_PROFILE,
    )
    loaded = load_session(session_path, TCRUZI_PROFILE)
    loaded_res = loaded.results[0]
    assert len(loaded_res.border_nuclei) == 1
    assert abs(loaded_res.border_nuclei[0].x - res.border_nuclei[0].x) < 0.1
    loaded_res.recompute_association(cfg)
    assert loaded_res.parasites[0].kind == "amastigote"
    assert loaded_res.parasites[0].assigned_cell_id == loaded_res.border_nuclei[0].id
    assert loaded_res.stats.n_amas == 1

    # Legacy v1-v3 payload without border_nuclei defaults to [].
    legacy = legacy_field_payload(res)
    legacy.pop("border_nuclei")
    legacy_session = legacy_session_payload([legacy], version=1, config=cfg)
    legacy_res = session_from_dict(legacy_session, TCRUZI_PROFILE).results[0]
    assert legacy_res.border_nuclei == []


# ---------------------------------------------------------------------------
# Ticket 08: orphan amastigotes and manual-distance invariants
# ---------------------------------------------------------------------------


def test_distance_to_nucleus_border_helper():
    n = make_host(1, 10.0, 10.0, 79, 5.0, 1.0, 50.0)
    assert distance_to_nucleus_border(10.0, 20.0, n) == pytest.approx(5.0)
    assert distance_to_nucleus_border(13.0, 14.0, n) == pytest.approx(0.0)  # inside nucleus
    assert distance_to_nucleus_border(13.0, 18.0, n) == pytest.approx(float(np.hypot(3.0, 8.0)) - 5.0)


def test_compute_stats_orphan_amastigotes_do_not_inflate_counts():
    n1 = make_host(1, 100.0, 100.0, 1963, 25.0, 1.0, 50.0)
    valid_ama = make_target(1, 100.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95, assigned_cell_id=1)
    orphan_ama = make_target(2, 10.0, 10.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95, assigned_cell_id=99)
    unassigned_ama = make_target(3, 10.0, 10.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95)
    tripo = make_target(4, 10.0, 10.0, "trypomastigote", 40, 200.0, 30.0, 3.0, 0.7)

    stats = compute_stats([n1], [valid_ama, orphan_ama, unassigned_ama, tripo])

    assert stats.n_amas == 1
    assert sum(stats.per_host_counts.values()) == stats.n_amas
    assert stats.n_cells_infected == 1
    assert stats.amas_per_infected_cell == pytest.approx(1.0)
    assert stats.n_extracellular == 2  # orphans counted explicitly as extracellular
    assert stats.n_tripos == 1
    assert stats.n_total_parasites == 2


def test_associate_manual_link_and_orphan_invariants():
    n1 = make_host(1, 100.0, 100.0, 1256, 20.0, 1.0, 50.0)
    n2 = make_host(2, 300.0, 100.0, 1256, 20.0, 1.0, 50.0)
    cfg = make_config(max_cytoplasm_distance_px=10.0, require_near_nucleus_for_infection=True)

    # Explicit manual link to a valid cell is preserved and distance is recomputed.
    far_manual = make_target(
        1, 200.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=2, manual=True,
    )
    # Manual amastigote with no valid locked cell, far from every nucleus -> extracellular.
    loose_far_manual = make_target(
        2, 200.0, 220.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=None, manual=True,
    )
    # Manual amastigote whose locked nucleus was deleted, but sitting near cell 1 -> cell 1.
    deleted_owner = make_target(
        3, 125.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=99, manual=True,
    )
    # Manual amastigote with no link, near cell 1 -> assigned to cell 1.
    loose_near = make_target(
        4, 90.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        manual=True,
    )
    # Manual orphan amastigote far from every nucleus stays hostless/extracellular.
    manual_extra = make_target(
        5, 500.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=None, manual=True,
    )

    stats = associate_parasites_to_cells(
        [n1, n2],
        [far_manual, loose_far_manual, deleted_owner, loose_near, manual_extra],
        cfg,
    )

    assert far_manual.kind == "amastigote"
    assert far_manual.assigned_cell_id == 2
    assert far_manual.distance_to_nucleus == pytest.approx(80.0)

    assert loose_far_manual.kind == "amastigote"
    assert loose_far_manual.flagellated is False
    assert loose_far_manual.assigned_cell_id is None

    assert deleted_owner.kind == "amastigote"
    assert deleted_owner.assigned_cell_id == 1
    assert deleted_owner.distance_to_nucleus == pytest.approx(5.0)

    assert loose_near.kind == "amastigote"
    assert loose_near.assigned_cell_id == 1
    assert loose_near.distance_to_nucleus == pytest.approx(0.0)

    assert manual_extra.kind == "amastigote"
    assert manual_extra.flagellated is False
    assert manual_extra.assigned_cell_id is None

    assert stats.per_host_counts == {1: 2, 2: 1}
    assert stats.n_amas == 3
    assert stats.n_extracellular == 2


def test_associate_manual_unlinked_amastigote_near_border_cell_is_excluded_border():
    interior = make_host(1, 150.0, 150.0, 1963, 25.0, 1.0, 50.0)
    border = make_host(-1, 30.0, 150.0, 1000, 25.0, 1.0, 0.0, touches_border=True)
    p = make_target(
        1, 30.0, 150.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95, manual=True,
    )
    associate_parasites_to_cells([interior], [p], make_config(), border_nuclei=[border])
    assert p.kind == "amastigote"
    assert p.assigned_cell_id == -1
    assert p.count_state == "excluded_border"


def test_associate_auto_assignment_clears_manual_flag_but_keeps_explicit_links():
    n1 = make_host(1, 100.0, 100.0, 1256, 20.0, 1.0, 50.0)
    n2 = make_host(2, 300.0, 100.0, 1256, 20.0, 1.0, 50.0)
    cfg = make_config(
        max_cytoplasm_distance_px=10.0, require_near_nucleus_for_infection=True
    )

    locked = make_target(
        1, 180.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=2, manual=True,
    )
    unlinked_near = make_target(
        2, 95.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=None, manual=True,
    )
    unlinked_far = make_target(
        3, 200.0, 220.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=None, manual=True,
    )
    deleted_owner = make_target(
        4, 125.0, 100.0, "amastigote", 40, 200.0, 5.0, 1.0, 0.95,
        assigned_cell_id=99, manual=True,
    )

    associate_parasites_to_cells(
        [n1, n2], [locked, unlinked_near, unlinked_far, deleted_owner], cfg
    )

    assert locked.kind == "amastigote"
    assert locked.assigned_cell_id == 2
    assert locked.manual is True

    assert unlinked_near.kind == "amastigote"
    assert unlinked_near.assigned_cell_id == 1
    assert unlinked_near.manual is False

    assert unlinked_far.kind == "amastigote"
    assert unlinked_far.flagellated is False
    assert unlinked_far.assigned_cell_id is None
    assert unlinked_far.manual is False

    assert deleted_owner.kind == "amastigote"
    assert deleted_owner.assigned_cell_id == 1
    assert deleted_owner.manual is False


# ---------------------------------------------------------------------------
# Ticket 11: image discovery must preserve full condition names
# ---------------------------------------------------------------------------


def test_discover_image_sets_keeps_full_condition_name(tmp_path: Path):
    folder = tmp_path / "VeryLongConditionName_ABCDEFGHIJKLMNOPQRSTUVWXYZ" / "MOI10" / "New"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "4hpi_1_CH1.tif").write_bytes(b"")
    (folder / "4hpi_1_CH2.tif").write_bytes(b"")

    sets = discover_image_sets(tmp_path)
    assert len(sets) == 1
    expected = "VeryLongConditionName_ABCDEFGHIJKLMNOPQRSTUVWXYZ-MOI10-New-4hpi"
    assert len(expected) > 31
    assert sets[0].condition == expected


# ---------------------------------------------------------------------------
# Ticket 14: shared palette + overlay visual contract
# ---------------------------------------------------------------------------


def _sample_white_ring(canvas: np.ndarray, cx: int, cy: int, r: int = 11) -> list[bool]:
    hits: list[bool] = []
    h, w = canvas.shape[:2]
    for deg in range(0, 360, 3):
        a = np.deg2rad(deg)
        x = int(round(cx + r * np.cos(a)))
        y = int(round(cy + r * np.sin(a)))
        y0, y1 = max(0, y - 1), min(h, y + 2)
        x0, x1 = max(0, x - 1), min(w, x + 2)
        patch = canvas[y0:y1, x0:x1]
        hits.append(bool(np.any(np.all(patch >= 200, axis=-1))))
    return hits


def test_palette_contract_and_helpers():
    # Shared style spec covers uninfected, infected, amastigote, tripo, extracellular, uncertain.
    assert palette.NUCLEUS_UNINFECTED_COLOR == (90, 175, 255)
    assert palette.NUCLEUS_INFECTED_COLOR == (255, 65, 65)
    assert palette.NUCLEUS_INFECTED_ALPHA == 240
    assert palette.NUCLEUS_INFECTED_WIDTH == pytest.approx(2.4)
    assert not hasattr(palette, "NUCLEUS_INFECTED_1_COLOR")
    assert not hasattr(palette, "NUCLEUS_INFECTED_2PLUS_COLOR")
    assert palette.AMASTIGOTE_COLOR == (255, 55, 55)
    assert palette.AMASTIGOTE_RADIUS == pytest.approx(5.5)
    assert palette.TRYPOMASTIGOTE_COLOR == (255, 230, 0)
    assert palette.TRYPOMASTIGOTE_LABEL_OFFSET == (8, -12)
    assert palette.EXTRACELLULAR_COLOR == (255, 165, 45)
    assert palette.UNCERTAIN_RING_COLOR == (255, 255, 255)
    assert palette.UNCERTAIN_RING_RADIUS == pytest.approx(11.0)
    assert format_nucleus_label(1, 0) == "1"
    assert format_nucleus_label(1, 1) == "1 (1)"
    assert format_nucleus_label(1, 2) == "1 (2)"

    assert LABEL_UNINFECTED_COLOR == (180, 220, 255)
    assert LABEL_INFECTED_COLOR == (255, 110, 110)
    assert format_nucleus_label(3, 0) == "3"
    assert format_nucleus_label(3, 2) == "3 (2)"
    assert format_nucleus_label(12, 1) == "12 (1)"

    p = make_target(1, 30.0, 30.0, "extracellular", 40, 200.0, 5.0, 1.0, 0.95, uncertain=True)
    assert should_show_uncertain_ring(p) is True
    p.manual = True
    assert should_show_uncertain_ring(p) is False
    p.manual = False
    p.uncertain = False
    assert should_show_uncertain_ring(p) is False


def test_overlay_uses_single_infected_ring_for_one_and_many():
    from dataclasses import fields
    from biocounter.core.overlay import OverlayStyle

    style_fields = {field.name for field in fields(OverlayStyle)}
    assert "nucleus_infected_color" in style_fields
    assert "nucleus_infected_width" in style_fields
    assert not any(
        name.startswith(("nucleus_infected_1", "nucleus_infected_2plus"))
        for name in style_fields
    )

    from dataclasses import replace

    base = np.zeros((80, 100, 3), dtype=np.uint8)
    host = make_host(1, 50.0, 40.0, 1256, 20.0, 0.95, 180.0)
    style = replace(TCRUZI_OVERLAY_STYLE, nucleus_uninfected_width=3.0)
    infected = []
    for count in (1, 2):
        stats = compute_stats([host], [])
        stats.per_host_counts[1] = count
        infected.append(
            render_overlay(
                base,
                [host],
                [],
                stats,
                style=style,
                labels=TCRUZI_OVERLAY_LABELS,
                show_links=False,
                show_numbers=False,
                show_hud=False,
            )
        )
    assert np.array_equal(infected[0], infected[1])
    infected_rgb = np.array(style.nucleus_infected_color, dtype=np.uint8)
    assert np.any(np.all(infected[0] == infected_rgb, axis=-1))

    stats0 = compute_stats([host], [])
    uninfected = render_overlay(
        base,
        [host],
        [],
        stats0,
        style=style,
        labels=TCRUZI_OVERLAY_LABELS,
        show_links=False,
        show_numbers=False,
        show_hud=False,
    )
    uninfected_rgb = np.array(style.nucleus_uninfected_color, dtype=np.uint8)
    assert style.nucleus_uninfected_color == (90, 175, 255)
    assert np.any(np.all(uninfected == uninfected_rgb, axis=-1))
    assert not np.array_equal(uninfected, infected[0])


def test_hud_and_sidebar_use_single_infected_count():
    from types import SimpleNamespace

    stats = SimpleNamespace(
        n_cells_total=10,
        n_cells_infected=4,
        pct_infected=40.0,
        n_amas=7,
        n_tripos=2,
        n_cells_1_ama=3,
        n_cells_2plus_ama=1,
    )
    hud = format_hud(stats)
    assert hud == "Cells: 10 | Inf: 4 (40.0%) | Amas: 7 | Tripos: 2"
    assert "1ama" not in hud and "2+" not in hud

    labels = palette.TCRUZI_SIDEBAR_LABELS
    assert labels["hosts_infected"] == "Infected:"
    assert "hosts_1" not in labels and "hosts_2plus" not in labels
    rows = palette.TCRUZI_STATS_ROWS
    attrs = [row.attr for row in rows]
    assert "lbl_inf" in attrs
    assert "lbl_1ama" not in attrs and "lbl_2ama" not in attrs
    assert attrs.index("lbl_uninf") < attrs.index("lbl_inf") < attrs.index("lbl_cel_tot")
    infected_row = next(row for row in rows if row.attr == "lbl_inf")
    assert infected_row.count_id == "n_cells_infected"
    assert infected_row.label == "Infected:"


def test_overlay_uncertain_ring_is_dashed_and_skips_manual():
    base = np.zeros((60, 60, 3), dtype=np.uint8)
    p = make_target(1, 30.0, 30.0, "extracellular", 40, 200.0, 5.0, 1.0, 0.95, uncertain=True)
    stats = compute_stats([], [p])
    canvas = render_overlay(
        base,
        [],
        [p],
        stats,
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
        show_links=False,
        show_numbers=False,
        show_hud=False,
    )
    hits = _sample_white_ring(canvas, 30, 30)
    coverage = sum(hits) / len(hits)
    assert 0.15 < coverage < 0.85, f"expected dashed ring coverage, got {coverage:.2f}"

    p.manual = True
    canvas_manual = render_overlay(
        base,
        [],
        [p],
        stats,
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
        show_links=False,
        show_numbers=False,
        show_hud=False,
    )
    hits_manual = _sample_white_ring(canvas_manual, 30, 30)
    assert not any(hits_manual), "manual parasites must not get an uncertain ring"


def test_overlay_nucleus_labels_use_palette_colors_and_format():
    base = np.zeros((80, 160, 3), dtype=np.uint8)
    n_uninf = make_host(1, 40.0, 40.0, 314, 10.0, 1.0, 50.0)
    n_inf = make_host(2, 120.0, 40.0, 314, 10.0, 1.0, 50.0)
    stats = compute_stats([n_uninf, n_inf], [])
    stats.per_host_counts[2] = 2
    canvas = render_overlay(
        base,
        [n_uninf, n_inf],
        [],
        stats,
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
        show_links=False,
        show_numbers=True,
        show_hud=False,
    )
    assert np.any(np.all(canvas == LABEL_UNINFECTED_COLOR, axis=-1))
    assert np.any(np.all(canvas == LABEL_INFECTED_COLOR, axis=-1))


# ---------------------------------------------------------------------------
# Ticket 16: 16-bit/12-bit/float TIFF loading and shape validation
# ---------------------------------------------------------------------------


def _paint_gray_disk(arr: np.ndarray, cx: float, cy: float, r: float, value: float) -> None:
    h, w = arr.shape
    yy, xx = np.ogrid[:h, :w]
    arr[(xx - cx) ** 2 + (yy - cy) ** 2 <= r * r] = value


def test_load_rgb_image_preserves_8bit_and_scales_high_bit_depths(tmp_path: Path):
    rng = np.random.default_rng(0)
    rgb8 = rng.integers(0, 256, size=(16, 20, 3), dtype=np.uint8)
    p8 = tmp_path / "rgb8.tif"
    Image.fromarray(rgb8).save(p8)
    loaded8 = load_rgb_image(p8)
    assert loaded8.dtype == np.uint8
    assert np.array_equal(loaded8, rgb8)

    arr16 = np.array([[0, 32768, 65535]], dtype=np.uint16)
    p16 = tmp_path / "gray16.tif"
    Image.fromarray(arr16).save(p16)
    loaded16 = load_rgb_image(p16)
    assert loaded16.shape == (1, 3, 3)
    assert loaded16.dtype == np.uint8
    expected16 = np.array([0, 128, 255], dtype=np.uint8)
    for c in range(3):
        assert np.array_equal(loaded16[0, :, c], expected16)

    arr12 = np.array([[0, 2048, 4095]], dtype=np.uint16)
    p12 = tmp_path / "gray12.tif"
    Image.fromarray(arr12).save(p12)
    loaded12 = load_rgb_image(p12, max_value=4095)
    expected12 = np.array([0, 128, 255], dtype=np.uint8)
    for c in range(3):
        assert np.array_equal(loaded12[0, :, c], expected12)

    pf = tmp_path / "gray_f.tif"
    imf = Image.new("F", (3, 1))
    imf.putdata([0.0, 0.5, 1.0])
    imf.save(pf, format="TIFF")
    loadedf = load_rgb_image(pf)
    expectedf = np.array([0, 128, 255], dtype=np.uint8)
    for c in range(3):
        assert np.array_equal(loadedf[0, :, c], expectedf)


def test_8bit_and_16bit_equivalent_images_give_matching_counts(tmp_path: Path):
    gray1_8 = np.zeros((120, 160), dtype=np.uint8)
    gray2_8 = np.zeros((120, 160), dtype=np.uint8)
    _paint_gray_disk(gray1_8, 80, 60, 18, 180)
    _paint_gray_disk(gray2_8, 105, 60, 5, 200)

    p1_8 = tmp_path / "a_CH1_8.tif"
    p2_8 = tmp_path / "a_CH2_8.tif"
    Image.fromarray(gray1_8).save(p1_8)
    Image.fromarray(gray2_8).save(p2_8)

    p1_16 = tmp_path / "a_CH1_16.tif"
    p2_16 = tmp_path / "a_CH2_16.tif"
    Image.fromarray(gray1_8.astype(np.uint16) * 257).save(p1_16)
    Image.fromarray(gray2_8.astype(np.uint16) * 257).save(p2_16)

    cfg = make_config()
    nuc8, _ = segment_nuclei(load_rgb_image(p1_8), cfg)
    nuc16, _ = segment_nuclei(load_rgb_image(p1_16), cfg)
    par8 = detect_parasites(load_rgb_image(p2_8), cfg)
    par16 = detect_parasites(load_rgb_image(p2_16), cfg)

    assert len(nuc8) == len(nuc16) == 1
    assert [n.kind for n in par8] == [n.kind for n in par16] == ["amastigote"]


def test_validate_image_shapes_and_pipeline_mismatch(tmp_path: Path):
    ch1 = np.zeros((30, 40, 3), dtype=np.uint8)
    ch2 = np.zeros((30, 41, 3), dtype=np.uint8)
    ch4_bad = np.zeros((31, 40, 3), dtype=np.uint8)

    with pytest.raises(ValueError) as ei:
        validate_image_shapes(ch1, ch2)
    msg = str(ei.value)
    assert "(30, 40, 3)" in msg and "(30, 41, 3)" in msg

    validate_image_shapes(ch1, ch1)
    with pytest.raises(ValueError) as ei4:
        validate_image_shapes(ch1, ch1, ch4_bad)
    assert "(31, 40, 3)" in str(ei4.value)

    with pytest.raises(ValueError):
        make_merged_rgb(ch1, ch2)
    with pytest.raises(ValueError):
        make_merged_rgb(ch1, ch1, ch4_bad)

    folder = tmp_path / "cond"
    folder.mkdir()
    Image.fromarray(ch1).save(folder / "4hpi_1_CH1.tif")
    Image.fromarray(ch2).save(folder / "4hpi_1_CH2.tif")
    img_set = discover_image_sets(tmp_path)[0]
    with pytest.raises(ValueError) as ei_pipe:
        analyze_image_set(img_set, TCRUZI_PROFILE, make_config())
    pipeline_msg = str(ei_pipe.value)
    assert str(img_set.channels["ch1"]) in pipeline_msg
    assert str(img_set.channels["ch2"]) in pipeline_msg
    assert "(30, 40, 3)" in pipeline_msg and "(30, 41, 3)" in pipeline_msg


def test_analyze_image_set_ignores_mismatched_ch4(tmp_path: Path):
    folder = tmp_path / "cond"
    folder.mkdir()
    Image.fromarray(np.zeros((30, 40, 3), dtype=np.uint8)).save(folder / "4hpi_1_CH1.tif")
    Image.fromarray(np.zeros((30, 40, 3), dtype=np.uint8)).save(folder / "4hpi_1_CH2.tif")
    Image.fromarray(np.zeros((30, 41, 3), dtype=np.uint8)).save(folder / "4hpi_1_CH4.tif")
    img_set = discover_image_sets(tmp_path)[0]
    assert "ch4" not in img_set.channels
    result = analyze_image_set(img_set, TCRUZI_PROFILE, make_config())
    assert result is not None


# ---------------------------------------------------------------------------
# Ticket 17: optional overlays, safe filenames, unique sample IDs
# ---------------------------------------------------------------------------


def test_safe_overlay_filename_sanitizes_and_avoids_collisions():
    a = safe_overlay_filename("A/B_C/4hpi_1")
    b = safe_overlay_filename("A_B/C/4hpi_1")
    assert a != b
    assert a.endswith(".png") and b.endswith(".png")
    assert "/" not in a and "\\" not in a

    bad = safe_overlay_filename('cond<>:"|?*\x01/4hpi_1')
    assert bad.endswith(".png")
    assert not any(ch in bad for ch in '<>:"|?*/\\\x01')


def test_discover_dedupes_sample_id_for_duplicate_timestamp_subdirs(tmp_path: Path):
    for ts in ("20030417015427", "20030417015428"):
        folder = tmp_path / "MOI20" / "New" / ts
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "24hpi_1_CH1.tif").write_bytes(b"")
        (folder / "24hpi_1_CH2.tif").write_bytes(b"")

    sets = discover_image_sets(tmp_path)
    ids = sorted(s.sample_id for s in sets)
    assert ids == ["MOI20/New/24hpi_1", "MOI20/New/24hpi_1_2"]
    assert all(s.condition == "MOI20-New-24hpi" for s in sets)


def test_cli_overlays_optional_and_collision_free(tmp_path: Path, monkeypatch, capsys):
    root = tmp_path / "data"
    for rel in ("A/B_C", "A_B/C"):
        folder = root / rel
        folder.mkdir(parents=True, exist_ok=True)
        Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8)).save(folder / "4hpi_1_CH1.tif")
        Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8)).save(folder / "4hpi_1_CH2.tif")

    monkeypatch.chdir(tmp_path)
    out1 = tmp_path / "out1.json"
    rc1 = engine_main(["analyze", str(root), "--output", str(out1)])
    capsys.readouterr()
    assert rc1 == 0
    assert out1.exists()
    assert not (tmp_path / "visualizations" / "overlays").exists()

    overlays_dir = tmp_path / "ov"
    out2 = tmp_path / "out2.json"
    rc2 = engine_main(
        [
            "analyze",
            str(root),
            "--output",
            str(out2),
            "--overlays-dir",
            str(overlays_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc2 == 0
    pngs = sorted(p.name for p in overlays_dir.glob("*.png"))
    assert len(pngs) == 2 and len(set(pngs)) == 2
    assert "Saved 2 overlay PNGs" in captured.err


# ---------------------------------------------------------------------------
# Ticket 04: batch error isolation and cancellation
# ---------------------------------------------------------------------------


def _write_blank_pair(folder: Path, prefix: str, corrupt: bool = False) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    if corrupt:
        (folder / f"{prefix}_CH1.tif").write_bytes(b"not a tiff")
        (folder / f"{prefix}_CH2.tif").write_bytes(b"not a tiff")
    else:
        blank = np.zeros((40, 60, 3), dtype=np.uint8)
        Image.fromarray(blank).save(folder / f"{prefix}_CH1.tif")
        Image.fromarray(blank).save(folder / f"{prefix}_CH2.tif")


def test_run_batch_isolates_per_image_errors(tmp_path: Path):
    folder = tmp_path / "data" / "cond"
    _write_blank_pair(folder, "4hpi_1")
    _write_blank_pair(folder, "4hpi_2", corrupt=True)
    _write_blank_pair(folder, "4hpi_3")

    sets = discover_image_sets(tmp_path / "data")
    batch = run_batch(sets, TCRUZI_PROFILE)
    assert len(batch.results) == 2
    assert [r.image_set.sample_id for r in batch.results] == ["cond/4hpi_1", "cond/4hpi_3"]
    assert batch.cancelled is False
    assert len(batch.errors) == 1
    err = batch.errors[0]
    assert err.sample_id == "cond/4hpi_2"
    assert isinstance(err.message, str) and err.message

    session = SessionData(
        root_dir=str(tmp_path / "data"),
        config=make_config(),
        results=[wrap_result(r) for r in batch.results],
        errors=[(e.sample_id, f"{e.error_type}: {e.message}") for e in batch.errors],
        cancelled=batch.cancelled,
    )
    sess_path = tmp_path / "session.json"
    save_session(session, sess_path, TCRUZI_PROFILE)
    loaded = load_session(sess_path, TCRUZI_PROFILE)
    assert loaded.errors == session.errors
    assert loaded.cancelled is False

def test_run_batch_cancel_preserves_partial_results(tmp_path: Path):
    folder = tmp_path / "data" / "cond"
    for i in range(1, 4):
        _write_blank_pair(folder, f"4hpi_{i}")

    checks = {"n": 0}

    def cancel_check() -> bool:
        checks["n"] += 1
        return checks["n"] > 1  # allow first image, cancel before second

    progress: list[tuple[int, int, str]] = []
    sets = discover_image_sets(tmp_path / "data")
    batch = run_batch(
        sets,
        TCRUZI_PROFILE,
        progress_cb=lambda p: progress.append((p.done, p.total, p.sample_id)),
        cancel_check=cancel_check,
    )
    assert batch.cancelled is True
    assert len(batch.results) == 1
    assert len(progress) == 1
    assert batch.errors == []

    session = SessionData(
        root_dir=str(tmp_path / "data"),
        config=make_config(),
        results=[wrap_result(r) for r in batch.results],
        errors=[(e.sample_id, f"{e.error_type}: {e.message}") for e in batch.errors],
        cancelled=batch.cancelled,
    )
    sess_path = tmp_path / "cancelled.json"
    save_session(session, sess_path, TCRUZI_PROFILE)
    loaded = load_session(sess_path, TCRUZI_PROFILE)
    assert loaded.cancelled is True
    assert loaded.errors == []

# ---------------------------------------------------------------------------
# Ticket 18: session validation and config typo detection
# ---------------------------------------------------------------------------


def test_session_load_rejects_invalid_payloads(tmp_path: Path):
    p = tmp_path / "sess.json"

    p.write_text("[1, 2, 3]", encoding="utf-8")
    with pytest.raises(ValueError, match="object"):
        load_session(p, TCRUZI_PROFILE)

    p.write_text(json.dumps({"root_dir": ".", "config": {}, "results": []}), encoding="utf-8")
    with pytest.raises(ValueError, match="version"):
        load_session(p, TCRUZI_PROFILE)

    p.write_text(
        json.dumps({"version": 99, "root_dir": ".", "config": {}, "results": []}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError) as ei_ver:
        load_session(p, TCRUZI_PROFILE)
    assert "99" in str(ei_ver.value) and "1" in str(ei_ver.value)

    bad_result = {
        "version": 1,
        "root_dir": ".",
        "config": {},
        "results": [
            {"condition": "c", "field_label": "N1", "ch1_path": "a", "ch2_path": "b"}
        ],
    }
    p.write_text(json.dumps(bad_result), encoding="utf-8")
    with pytest.raises(ValueError) as ei_res:
        load_session(p, TCRUZI_PROFILE)
    res_msg = str(ei_res.value)
    assert "sample_id" in res_msg and "0" in res_msg

    bad_cfg = {
        "version": 1,
        "root_dir": ".",
        "config": {"nuclei_snr_treshold": 9.0},
        "results": [],
    }
    p.write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises(ValueError, match="nuclei_snr_treshold"):
        load_session(p, TCRUZI_PROFILE)

    good = {"version": 1, "root_dir": ".", "config": {}, "results": []}
    p.write_text(json.dumps(good), encoding="utf-8")
    loaded = load_session(p, TCRUZI_PROFILE)
    assert loaded.results == []
    assert loaded.config == make_config()


def test_legacy_result_payload_names_missing_required_keys():
    base = {
        "sample_id": "x",
        "condition": "c",
        "field_label": "N1",
        "ch1_path": "a.tif",
        "ch2_path": "b.tif",
    }
    res = session_from_dict(
        legacy_session_payload([base], version=1), TCRUZI_PROFILE
    ).results[0]
    assert res.sample_id == "x"

    missing = {k: v for k, v in base.items() if k not in ("sample_id", "ch2_path")}
    with pytest.raises(ValueError) as ei:
        session_from_dict(
            legacy_session_payload([missing], version=1), TCRUZI_PROFILE
        )
    msg = str(ei.value)
    assert "sample_id" in msg and "ch2_path" in msg


def test_parasite_from_dict_preserves_or_validates_class_field():
    base = {"id": 1, "x": 1.0, "y": 2.0, "kind": "amastigote"}
    for kind in ("amastigote", "trypomastigote", "extracellular"):
        base["kind"] = kind
        assert TargetObject.from_dict(base).kind == kind

    base["kind"] = "amasitote"
    assert TargetObject.from_dict(base).class_id == "amasitote"
    base["kind"] = 123
    with pytest.raises(ValueError, match="Invalid target class"):
        TargetObject.from_dict(base)


def test_config_roundtrip_unknown_keys_and_atomic_save(tmp_path: Path):
    cfg = make_config(nuclei_snr_threshold=4.5, max_cytoplasm_distance_px=77.0)
    assert config_from_dict(cfg.to_dict()) == cfg

    with pytest.raises(ValueError) as ei:
        config_from_dict(
            {"nuclei_snr_treshold": 4.0, "zzz_bogus": 1, "aaa_bogus": 2}
        )
    msg = str(ei.value)
    assert "nuclei_snr_treshold" in msg
    assert msg.index("aaa_bogus") < msg.index("nuclei_snr_treshold") < msg.index("zzz_bogus")

    with pytest.raises(ValueError):
        config_from_dict(["not", "a", "dict"])  # type: ignore[arg-type]

    target = tmp_path / "nested" / "deeper" / "cfg.json"
    save_config(cfg, target)
    assert target.exists()
    assert not target.with_suffix(target.suffix + ".tmp").exists()
    assert load_config(target) == cfg
