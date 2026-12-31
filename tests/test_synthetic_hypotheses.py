"""Deterministic synthetic fixtures for structural CV hypotheses.

These tests intentionally stay small and independent from the lab dataset and from
`tests/gt_counts.json`. Tests whose hypothesis is not satisfied by the current CV
implementation are marked as strict expected failures tied to their follow-up ticket.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from biocounter.profiles.tcruzi.association import associate_parasites_to_cells
from _config_helpers import make_config
from biocounter.profiles.tcruzi.detection.nuclei import (
    extract_border_nuclei,
    segment_nuclei,
)
from biocounter.profiles.tcruzi.detection.parasites import detect_parasites
from tests._field_helpers import make_field


# ---------------------------------------------------------------------------
# Small deterministic drawing helpers
# ---------------------------------------------------------------------------


def _blank(height: int = 320, width: int = 420) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _paint_disk(
    image: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    channel: int,
    value: int = 180,
) -> None:
    h, w = image.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    image[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius, channel] = value


def _paint_ellipse(
    image: np.ndarray,
    cx: float,
    cy: float,
    semi_x: float,
    semi_y: float,
    channel: int,
    value: int = 180,
) -> None:
    h, w = image.shape[:2]
    yy, xx = np.ogrid[:h, :w]
    image[((xx - cx) / semi_x) ** 2 + ((yy - cy) / semi_y) ** 2 <= 1.0, channel] = value


def _paint_polyline(
    image: np.ndarray,
    points: list[tuple[int, int]],
    thickness: int,
    channel: int,
    value: int = 140,
) -> None:
    mask = np.zeros(image.shape[:2], dtype=np.uint8)
    cv2.polylines(mask, [np.asarray(points, dtype=np.int32)], False, 255, thickness)
    image[mask > 0, channel] = value


# ---------------------------------------------------------------------------
# 1. Noise / exposure fixtures (follow-up ticket 05)
# ---------------------------------------------------------------------------


def _noise_exposure_scene() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(1234)
    h, w = 320, 420
    ch1 = np.zeros((h, w, 3), dtype=np.float64)
    ch2 = np.zeros((h, w, 3), dtype=np.float64)
    yy, xx = np.ogrid[:h, :w]
    for cx, cy in ((120, 160), (300, 160)):
        ch1[(xx - cx) ** 2 + (yy - cy) ** 2 <= 25 * 25, 2] = 180.0
    for cx, cy in ((155, 160), (300, 205), (250, 120), (200, 230), (90, 250)):
        ch2[(xx - cx) ** 2 + (yy - cy) ** 2 <= 5 * 5, 1] = 220.0
    ch1 += rng.normal(0.0, 2.0, ch1.shape)
    ch2 += rng.normal(0.0, 2.0, ch2.shape)
    return np.clip(ch1, 0, 255).astype(np.uint8), np.clip(ch2, 0, 255).astype(np.uint8)


def _perturb(image: np.ndarray, mode: str) -> np.ndarray:
    if mode == "x0.5":
        return np.clip(image.astype(np.float64) * 0.5, 0, 255).astype(np.uint8)
    if mode == "x1.5":
        return np.clip(image.astype(np.float64) * 1.5, 0, 255).astype(np.uint8)
    if mode == "gamma":
        return np.clip(255.0 * (image.astype(np.float64) / 255.0) ** 0.6, 0, 255).astype(np.uint8)
    if mode == "noise":
        rng = np.random.default_rng(99)
        noisy = image.astype(np.float64) + rng.normal(0.0, 8.0, image.shape)
        return np.clip(noisy, 0, 255).astype(np.uint8)
    raise ValueError(f"unknown perturbation mode: {mode}")


@pytest.mark.parametrize("mode", ["x0.5", "x1.5", "gamma", "noise"])
def test_noise_exposure_keeps_counts_invariant(mode: str):
    cfg = make_config()
    base_ch1, base_ch2 = _noise_exposure_scene()
    base_nuclei, _ = segment_nuclei(base_ch1, cfg)
    base_parasites = detect_parasites(base_ch2, cfg)

    ch1 = _perturb(base_ch1, mode)
    ch2 = _perturb(base_ch2, mode)
    nuclei, _ = segment_nuclei(ch1, cfg)
    parasites = detect_parasites(ch2, cfg)

    assert len(nuclei) == len(base_nuclei)
    assert len(parasites) == len(base_parasites)
    assert sorted(p.kind for p in parasites) == sorted(p.kind for p in base_parasites)


@pytest.mark.xfail(
    strict=True,
    reason="Ticket 05: CH2 sigma_noise is clamped to 0.5 and thresholds stay fixed at 22/6",
)
def test_noise_exposure_thresholds_are_live():
    cfg = make_config()
    base_ch1, base_ch2 = _noise_exposure_scene()
    _, base_diag = detect_parasites(base_ch2, cfg, return_diagnostics=True)
    assert base_diag.sigma_noise > 0.0
    assert base_diag.core_threshold > 0.0

    threaded = {}
    for mode in ("x0.5", "x1.5", "gamma", "noise"):
        ch2 = _perturb(base_ch2, mode)
        _, diag = detect_parasites(ch2, cfg, return_diagnostics=True)
        threaded[mode] = (diag.sigma_noise, diag.core_threshold, diag.tail_threshold)

    # A live estimator must react to stronger noise and exposure changes instead of
    # returning the same frozen 0.5 / 22.0 / 6.0 thresholds on every scene.
    assert threaded["noise"][0] > base_diag.sigma_noise * 1.05
    assert len({round(v[1], 4) for v in threaded.values()}) > 1
    assert threaded["x0.5"][1] < threaded["x1.5"][1]


# ---------------------------------------------------------------------------
# 2. Flagellum / oval fixtures (follow-up ticket 06)
# ---------------------------------------------------------------------------


def test_halo_attached_to_body_is_amastigote():
    cfg = make_config()
    ch2 = _blank()
    _paint_disk(ch2, 200, 160, 15, channel=1, value=45)
    _paint_disk(ch2, 200, 160, 6, channel=1, value=230)

    detections = detect_parasites(ch2, cfg)
    assert len(detections) == 1
    assert detections[0].kind == "amastigote"


def test_round_body_with_straight_thin_filament_is_trypomastigote():
    cfg = make_config()
    ch2 = _blank()
    _paint_disk(ch2, 200, 160, 5, channel=1, value=230)
    _paint_polyline(ch2, [(205, 160), (240, 160)], thickness=2, channel=1, value=140)

    detections = detect_parasites(ch2, cfg)
    assert len(detections) == 1
    assert detections[0].kind == "amastigote"
    assert detections[0].flagellated is True


def test_two_touching_amastigotes_are_not_collapsed():
    cfg = make_config()
    ch2 = _blank()
    _paint_disk(ch2, 190, 160, 5, channel=1, value=230)
    _paint_disk(ch2, 201, 160, 5, channel=1, value=230)

    detections = detect_parasites(ch2, cfg)
    assert len(detections) == 2
    assert all(p.kind == "amastigote" for p in detections)


@pytest.mark.xfail(
    strict=True,
    reason="Known detector bug: elongated oval without a thin protrusion is classified as flagellated",
)
def test_elongated_oval_without_filament_is_not_trypomastigote():
    cfg = make_config()
    ch2 = _blank()
    _paint_ellipse(ch2, 200, 160, semi_x=30, semi_y=9, channel=1, value=200)

    detections = detect_parasites(ch2, cfg)
    assert len(detections) == 1
    assert detections[0].kind == "amastigote"
    assert detections[0].flagellated is False


@pytest.mark.xfail(
    strict=True,
    reason="Ticket 06: curved 2-3 px filament is split into a round body plus an extra amastigote",
)
def test_round_body_with_curved_thin_filament_is_trypomastigote():
    cfg = make_config()
    ch2 = _blank()
    _paint_disk(ch2, 200, 160, 5, channel=1, value=230)
    points = []
    for step in range(0, 36, 2):
        angle = step / 35.0 * np.pi * 0.9
        points.append((int(round(205 + step * np.cos(angle))), int(round(160 + step * np.sin(angle)))))
    _paint_polyline(ch2, points, thickness=2, channel=1, value=120)

    detections = detect_parasites(ch2, cfg)
    assert len(detections) == 1
    assert detections[0].kind == "amastigote"
    assert detections[0].flagellated is True


# ---------------------------------------------------------------------------
# 3. Border association fixtures (follow-up ticket 07)
# ---------------------------------------------------------------------------


def _border_nucleus_scene() -> tuple[np.ndarray, np.ndarray]:
    ch1 = _blank(400, 520)
    ch2 = _blank(400, 520)
    _paint_disk(ch1, 10, 200, 25, channel=2, value=180)  # clipped at left border
    _paint_disk(ch1, 320, 200, 25, channel=2, value=180)  # interior host
    _paint_disk(ch2, 48, 200, 5, channel=1, value=220)  # near the border nucleus
    return ch1, ch2


def test_border_owned_amastigote_is_not_assigned_to_interior_cell():
    cfg = make_config()
    ch1, ch2 = _border_nucleus_scene()
    nuclei, labels = segment_nuclei(ch1, cfg)
    parasites = detect_parasites(ch2, cfg)
    stats, diag = associate_parasites_to_cells(
        nuclei,
        parasites,
        cfg,
        nuclei_labels=labels,
        border_nuclei=extract_border_nuclei(labels),
        return_diagnostics=True,
    )

    assert len(parasites) == 1
    # No infected accepted cells exist -> geometric 2 px fallback; the clipped border
    # nucleus centroid is >= 2 px from the edge, so it is revived as a valid cell and owns
    # its parasite instead of letting the interior nucleus steal it.
    assert stats.n_amas == 1
    assert parasites[0].assigned_cell_id == -1
    assert parasites[0].kind == "amastigote"
    assert diag.n_border_owned == 1
    assert diag.reference_info["mode"] == "geometric_2px_no_reference"
    assert diag.border_eval_state == "fallback_geometric_2px_unknown"


def test_border_owned_amastigote_is_not_classified_as_extracellular():
    cfg = make_config()
    ch1, ch2 = _border_nucleus_scene()
    nuclei, labels = segment_nuclei(ch1, cfg)
    parasites = detect_parasites(ch2, cfg)
    stats, diag = associate_parasites_to_cells(
        nuclei,
        parasites,
        cfg,
        nuclei_labels=labels,
        border_nuclei=extract_border_nuclei(labels),
        return_diagnostics=True,
    )

    assert diag.n_border_owned == 1
    assert stats.n_extracellular == 0
    assert parasites[0].kind == "amastigote"
    assert parasites[0].flagellated is False
    assert parasites[0].assigned_cell_id == -1


def _object_at_111px_scene() -> tuple[np.ndarray, np.ndarray]:
    cfg = make_config()
    ch1 = _blank(400, 520)
    _paint_disk(ch1, 160, 200, 25, channel=2, value=180)
    nuclei, labels = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 1
    nucleus = nuclei[0]
    row = int(round(nucleus.y))
    xs = np.nonzero(labels[row] == nucleus.id)[0]
    edge_x = int(xs.max())
    ch2 = _blank(400, 520)
    _paint_disk(ch2, edge_x + 111, row, 5, channel=1, value=220)
    return ch1, ch2


def test_object_at_111px_is_out_of_range_and_extracellular():
    cfg = make_config()
    ch1, ch2 = _object_at_111px_scene()
    nuclei, labels = segment_nuclei(ch1, cfg)
    parasites = detect_parasites(ch2, cfg)
    stats, diag = associate_parasites_to_cells(
        nuclei,
        parasites,
        cfg,
        nuclei_labels=labels,
        border_nuclei=extract_border_nuclei(labels),
        return_diagnostics=True,
    )

    assert len(parasites) == 1
    assert stats.n_amas == 0
    assert parasites[0].kind == "amastigote"
    assert parasites[0].flagellated is False
    assert parasites[0].assigned_cell_id is None
    assert abs((parasites[0].distance_to_nucleus or 0.0) - 111.0) <= 1.5
    assert diag.n_out_of_range == 1


def test_recompute_association_matches_initial_assignment():
    cfg = make_config()
    ch1 = _blank(400, 520)
    ch2 = _blank(400, 520)
    _paint_ellipse(ch1, 260, 200, semi_x=55, semi_y=22, channel=2, value=180)
    _paint_disk(ch2, 315, 200, 5, channel=1, value=220)

    nuclei, labels = segment_nuclei(ch1, cfg)
    border_nuclei = extract_border_nuclei(labels)
    parasites = detect_parasites(ch2, cfg)
    stats = associate_parasites_to_cells(
        nuclei,
        parasites,
        cfg,
        nuclei_labels=labels,
        border_nuclei=border_nuclei,
    )
    initial = [(p.kind, p.assigned_cell_id, p.distance_to_nucleus) for p in parasites]

    result = make_field(
        sample_id="synthetic/elongated",
        condition="synthetic",
        field_label="N1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=Path("ch1.tif"),
        ch2_path=Path("ch2.tif"),
        hosts=nuclei,
        border_hosts=border_nuclei,
        targets=parasites,
        stats=stats,
        host_labels=labels,
        image_width=520,
        image_height=400,
    )
    result.recompute_association(cfg)
    first = [(p.kind, p.assigned_cell_id, p.distance_to_nucleus) for p in result.parasites]
    result.recompute_association(cfg)
    second = [(p.kind, p.assigned_cell_id, p.distance_to_nucleus) for p in result.parasites]

    assert first == initial
    assert second == initial


def test_repeated_recompute_after_first_pass_is_stable():
    cfg = make_config()
    ch1 = _blank(400, 520)
    ch2 = _blank(400, 520)
    _paint_ellipse(ch1, 260, 200, semi_x=55, semi_y=22, channel=2, value=180)
    _paint_disk(ch2, 315, 200, 5, channel=1, value=220)
    nuclei, labels = segment_nuclei(ch1, cfg)
    border_nuclei = extract_border_nuclei(labels)
    parasites = detect_parasites(ch2, cfg)
    stats = associate_parasites_to_cells(
        nuclei, parasites, cfg, nuclei_labels=labels, border_nuclei=border_nuclei
    )
    result = make_field(
        sample_id="synthetic/repeat",
        condition="synthetic",
        field_label="N1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=Path("ch1.tif"),
        ch2_path=Path("ch2.tif"),
        hosts=nuclei,
        border_hosts=border_nuclei,
        targets=parasites,
        stats=stats,
        host_labels=labels,
        image_width=520,
        image_height=400,
    )
    result.recompute_association(cfg)
    snapshot = [(p.kind, p.assigned_cell_id, p.distance_to_nucleus) for p in result.parasites]
    result.recompute_association(cfg)
    assert [(p.kind, p.assigned_cell_id, p.distance_to_nucleus) for p in result.parasites] == snapshot


# ---------------------------------------------------------------------------
# 4. Nuclei fixtures (follow-up ticket 08)
# ---------------------------------------------------------------------------


def test_touching_pair_with_controlled_neck_splits_into_two_nuclei():
    cfg = make_config()
    ch1 = _blank(400, 480)
    _paint_disk(ch1, 190, 200, 25, channel=2, value=180)
    _paint_disk(ch1, 250, 200, 25, channel=2, value=180)
    yy, xx = np.ogrid[:400, :480]
    bridge = (np.abs(yy - 200) <= 4) & (xx >= 190) & (xx <= 250)
    ch1[bridge, 2] = 180

    nuclei, _ = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 2


@pytest.mark.xfail(
    strict=True,
    reason="Ticket 08: peak_local_max(min_distance=17) over-splits a single lobulated nucleus",
)
def test_single_lobulated_nucleus_is_not_split():
    cfg = make_config()
    ch1 = _blank(400, 480)
    _paint_disk(ch1, 220, 200, 22, channel=2, value=180)
    _paint_disk(ch1, 248, 200, 22, channel=2, value=180)

    nuclei, _ = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 1


# ---------------------------------------------------------------------------
# 5. Dense cluster fixtures (follow-up ticket 09)
# ---------------------------------------------------------------------------


def _cluster_scene(body_count: int, spacing: int) -> np.ndarray:
    ch2 = _blank(240, 480)
    x0 = 160
    for idx in range(body_count):
        _paint_disk(ch2, x0 + idx * spacing, 120, 5, channel=1, value=220)
    return ch2


@pytest.mark.parametrize("body_count", range(2, 9))
def test_sparse_cluster_series_counts_every_body(body_count: int):
    cfg = make_config()
    ch2 = _cluster_scene(body_count, spacing=11)
    detections = detect_parasites(ch2, cfg)
    assert len(detections) == body_count
    assert all(p.kind == "amastigote" for p in detections)


@pytest.mark.xfail(
    strict=True,
    reason="Ticket 09: dense cluster series collapses multiple bodies into one trypomastigote",
)
def test_dense_cluster_series_keeps_body_counts():
    cfg = make_config()
    for body_count in range(2, 9):
        ch2 = _cluster_scene(body_count, spacing=9)
        detections = detect_parasites(ch2, cfg)
        assert len(detections) == body_count, f"expected {body_count}, got {len(detections)}"
