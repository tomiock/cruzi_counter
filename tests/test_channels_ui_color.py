"""Channel UI metadata, derived labels/config groups, and canonical color tests."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from biocounter.composition import engine as engine_module
from biocounter.core.api import ChannelSpec, apply_channel_color
from biocounter.core.models import FieldStats
from biocounter.profiles.tcruzi import evaluation as evaluation_module
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA
from biocounter.profiles.tcruzi.io import channel_display_label, channel_tooltip_text
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.profiles.tcruzi.review import ReviewSettings
from biocounter.profiles.tcruzi.ui import (
    PROVENANCE_TEXT,
    TCRUZI_CHANNEL_KEYS,
    TCRUZI_CHANNEL_LABELS,
    TCRUZI_CHANNEL_ROLES,
    TCRUZI_CHANNEL_TOOLTIPS,
    UI_METADATA,
)
from biocounter.review.export import _load_base_rgb


def test_tcruzi_channel_views_and_metadata_are_spec_derived() -> None:
    assert TCRUZI_CHANNEL_KEYS == (
        ("1", "ch1"),
        ("2", "ch2"),
        ("3", "combined"),
    )
    assert dict(TCRUZI_CHANNEL_LABELS) == {
        "ch1": "Nuclei (CH1)",
        "ch2": "Parasites (CH2)",
        "combined": "Combinado",
    }
    assert dict(TCRUZI_CHANNEL_ROLES) == {
        "ch1": "host",
        "ch2": "target",
        "combined": "combined",
    }
    assert UI_METADATA.channel_keys == TCRUZI_CHANNEL_KEYS
    assert UI_METADATA.channel_labels == TCRUZI_CHANNEL_LABELS
    assert UI_METADATA.channel_roles == TCRUZI_CHANNEL_ROLES
    assert UI_METADATA.channel_tooltips == TCRUZI_CHANNEL_TOOLTIPS
    assert "CH4" not in PROVENANCE_TEXT
    assert PROVENANCE_TEXT.startswith("Nuclei (CH1) shows")
    assert "id: ch1" in TCRUZI_CHANNEL_TOOLTIPS["ch1"]
    assert "role: host" in TCRUZI_CHANNEL_TOOLTIPS["ch1"]
    assert "id: ch2" in TCRUZI_CHANNEL_TOOLTIPS["ch2"]
    assert "role: target" in TCRUZI_CHANNEL_TOOLTIPS["ch2"]
    assert "Nuclei (CH1)" in TCRUZI_CHANNEL_TOOLTIPS["combined"]
    assert "Parasites (CH2)" in TCRUZI_CHANNEL_TOOLTIPS["combined"]
    assert (
        ReviewSettings(85, 0.22, 1.8, 6.0, 3.8).channel_label
        == "Nuclei (CH1)"
    )
    assert len(UI_METADATA.channel_keys) == 3


def test_config_groups_are_derived_while_parameter_keys_stay_stable() -> None:
    groups = {group.id: group for group in CONFIG_SCHEMA.groups}
    assert groups["ch1"].label == "Nuclei (CH1)"
    assert groups["ch2"].label == "Parasites (CH2) & Flagella"
    fields = {field.key: field for field in CONFIG_SCHEMA.fields}
    assert fields["nuclei_illum_floor"].ui_group == "ch1"
    assert fields["nuclei_illum_floor"].stage == "host_detection"
    assert fields["parasite_illumination_compensation"].ui_group == "ch2"
    assert fields["parasite_illumination_compensation"].stage == "target_detection"
    assert fields["flagellum_max_tail_length"].ui_group == "ch2"
    assert fields["flagellum_max_tail_length"].stage == "target_classification"
    assert fields["cluster_max_gap_px"].ui_group == "ASSOC"
    assert fields["cluster_max_gap_px"].stage == "association"


def test_channel_labels_and_tooltips_use_optical_metadata() -> None:
    spec = ChannelSpec(
        "ch3",
        "Signal",
        3,
        role="target",
        aliases=("TRITC", "R"),
        fluorophore="TRITC",
        color=(255, 0, 0),
    )
    assert channel_display_label(spec) == "Signal (rojo · TRITC)"
    tooltip = channel_tooltip_text(spec)
    assert "Signal (rojo · TRITC)" in tooltip
    assert "id: ch3" in tooltip
    assert "role: target" in tooltip
    assert "fluorophore: TRITC" in tooltip
    assert "color: RGB(255, 0, 0)" in tooltip


def test_apply_channel_color_is_deterministic_and_respects_existing_rgb() -> None:
    gray = np.full((2, 3, 3), 100, dtype=np.uint8)
    assert apply_channel_color(gray, None) is gray
    colored = np.zeros((2, 3, 3), dtype=np.uint8)
    colored[..., 0] = 100
    assert apply_channel_color(colored, (0, 255, 0)) is colored

    tinted = apply_channel_color(gray, (255, 128, 0))
    expected = np.rint(100.0 * np.array([255, 128, 0]) / 255.0).astype(np.uint8)
    np.testing.assert_array_equal(tinted, np.broadcast_to(expected, tinted.shape))
    assert tinted.dtype == np.uint8

    with pytest.raises(ValueError):
        apply_channel_color(gray, (-1, 0, 0))
    with pytest.raises(ValueError):
        apply_channel_color(gray[:, :, 0], (1, 2, 3))


def test_export_base_uses_declared_channel_colors_and_combined_max(
    tmp_path: Path,
) -> None:
    host_path = tmp_path / "host.tif"
    target_path = tmp_path / "target.tif"
    Image.fromarray(np.full((4, 5, 3), 100, dtype=np.uint8), "RGB").save(host_path)
    Image.fromarray(np.full((4, 5, 3), 200, dtype=np.uint8), "RGB").save(
        target_path
    )
    host_spec = ChannelSpec(
        "nuclei_custom",
        "Nuclei",
        0,
        role="host",
        aliases=("Nuclei",),
        color=(0, 255, 0),
    )
    target_spec = ChannelSpec(
        "parasites_custom",
        "Parasites",
        1,
        role="target",
        aliases=("Parasites",),
        color=(255, 0, 0),
    )
    profile = SimpleNamespace(channels=(host_spec, target_spec))
    image_set = SimpleNamespace(
        channels={
            "nuclei_custom": host_path,
            "parasites_custom": target_path,
        }
    )
    item = SimpleNamespace(result=SimpleNamespace(image_set=image_set))

    base = _load_base_rgb(item, profile)
    host_expected = np.rint(100.0 * np.array([0, 255, 0]) / 255.0).astype(np.uint8)
    target_expected = np.rint(
        200.0 * np.array([255, 0, 0]) / 255.0
    ).astype(np.uint8)
    expected = np.maximum(host_expected, target_expected)
    np.testing.assert_array_equal(
        base, np.broadcast_to(expected, (4, 5, 3))
    )


def _write_colored_pair(tmp_path: Path) -> tuple[Path, Path, ChannelSpec, ChannelSpec]:
    host_path = tmp_path / "host.tif"
    target_path = tmp_path / "target.tif"
    Image.fromarray(np.full((6, 7, 3), 100, dtype=np.uint8), "RGB").save(host_path)
    Image.fromarray(np.full((6, 7, 3), 200, dtype=np.uint8), "RGB").save(
        target_path
    )
    host_spec = ChannelSpec(
        "custom_host",
        "Nuclei",
        0,
        role="host",
        aliases=("Nuclei",),
        color=(0, 255, 0),
    )
    target_spec = ChannelSpec(
        "custom_target",
        "Parasites",
        1,
        role="target",
        aliases=("Parasites",),
        color=(255, 0, 0),
    )
    return host_path, target_path, host_spec, target_spec


def test_engine_overlay_writer_uses_declared_channel_colors(
    tmp_path: Path,
) -> None:
    host_path, target_path, host_spec, target_spec = _write_colored_pair(tmp_path)
    profile = SimpleNamespace(
        ui=TCRUZI_PROFILE.ui,
        channels=(host_spec, target_spec),
    )
    image_set = SimpleNamespace(
        sample_id="field-color",
        channels={
            "custom_host": host_path,
            "custom_target": target_path,
        },
    )
    empty_stats = FieldStats(
        values={
            "n_cells_total": 0,
            "n_cells_infected": 0,
            "pct_infected": 0.0,
            "n_amas": 0,
            "n_tripos": 0,
        },
        per_host_counts={},
    )
    result = SimpleNamespace(
        image_set=image_set,
        hosts=(),
        targets=(),
        stats=empty_stats,
    )
    overlays_dir = tmp_path / "overlays"
    written = engine_module._write_overlays([result], overlays_dir, profile)
    assert written == 1
    overlay_path = next(overlays_dir.glob("field-color*.png"))
    overlay = np.asarray(Image.open(overlay_path).convert("RGB"))
    np.testing.assert_array_equal(overlay[0, 0], np.array([200, 100, 0], dtype=np.uint8))


def test_evaluation_visuals_use_declared_channel_colors(
    tmp_path: Path, monkeypatch
) -> None:
    host_path, target_path, host_spec, target_spec = _write_colored_pair(tmp_path)
    monkeypatch.setattr(
        evaluation_module, "CHANNELS", (host_spec, target_spec)
    )
    image_set = SimpleNamespace(
        sample_id="field-color",
        channels={
            "custom_host": host_path,
            "custom_target": target_path,
        },
        reference_paths={},
    )
    empty_stats = FieldStats(
        values={
            "n_cells_total": 0,
            "n_cells_infected": 0,
            "pct_infected": 0.0,
            "n_amas": 0,
            "n_tripos": 0,
        },
        per_host_counts={},
    )
    result = SimpleNamespace(
        image_set=image_set,
        hosts=(),
        targets=(),
        stats=empty_stats,
        timings_ms={},
    )
    evaluation_module.render_benchmark_visuals(
        [result],
        {},
        vis_root=tmp_path / "vis",
        extra_targets=("field-color",),
    )
    overlay_path = next((tmp_path / "vis" / "overlays").glob("field-color*.png"))
    overlay = np.asarray(Image.open(overlay_path).convert("RGB"))
    np.testing.assert_array_equal(overlay[0, 0], np.array([200, 100, 0], dtype=np.uint8))
