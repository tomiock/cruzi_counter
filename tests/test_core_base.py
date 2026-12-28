"""Contract tests for the generic Phase 2A core base."""

from __future__ import annotations

import copy
from types import SimpleNamespace

import numpy as np
import pytest

from biocounter.core.config import (
    ConfigFieldSpec,
    ConfigGroupSpec,
    ConfigSchema,
    ConfigValues,
)
from biocounter.core.errors import ConfigError, InputError
from biocounter.core.geometry import (
    center_in_region,
    compact_polygon,
    edge_distance,
    field_shape,
    mask_to_runs,
    point_in_polygon,
    polygon_area,
    rasterize_host_labels,
    rasterize_nuclei_labels,
    rasterize_polygon_crop,
    signed_polygon_area,
)
from biocounter.core.models import (
    FieldStats,
    Geometry,
    HostObject,
    StageDiagnostics,
    TargetObject,
)
from biocounter.core.storage import pack_label_map, unpack_label_map
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA, DEFAULT_CONFIG


def _host(host_id: int, x: float, y: float, area: int = 100) -> HostObject:
    return HostObject(
        id=host_id,
        geometry=Geometry(
            x=x,
            y=y,
            area=area,
            solidity=0.9,
            equiv_radius=float(np.sqrt(area / np.pi)),
            contour_xy=[(x - 2, y - 2), (x + 2, y - 2), (x + 2, y + 2), (x - 2, y + 2)],
        ),
    )


def test_config_schema_and_values_validation_and_stage_diff() -> None:
    schema = ConfigSchema(
        fields=(
            ConfigFieldSpec("count", "int", 3, "detect", "main", "Count", min=0, max=10),
            ConfigFieldSpec("gain", "float", 1.5, "detect", "main", "Gain", min=0.0),
            ConfigFieldSpec("enabled", "bool", True, "classify", "main", "Enabled"),
            ConfigFieldSpec("mode", "enum", "a", "classify", "main", "Mode", choices=("a", "b")),
        ),
        groups=(ConfigGroupSpec("main", "Main", 0),),
    )
    values = ConfigValues.defaults(schema)
    assert values.get_int("count") == 3
    assert values.get_float("gain") == 1.5
    assert values.get_bool("enabled") is True
    assert values.get_enum("mode") == "a"
    assert copy.deepcopy(schema) is schema

    changed = values.with_values({"count": 4, "mode": "b"})
    assert values.get_int("count") == 3
    assert schema.changed_stages(values, changed) == {
        "detect": True,
        "classify": True,
    }
    partial = ConfigValues.from_partial(schema, {"gain": 2.0})
    assert partial.get_float("gain") == 2.0
    assert partial.get_int("count") == 3

    with pytest.raises(ConfigError):
        ConfigValues.from_partial(schema, {"unknown": 1})
    with pytest.raises(ConfigError):
        ConfigValues.from_partial(schema, {"count": 11})
    with pytest.raises(ConfigError):
        ConfigValues.from_partial(schema, {"count": True})
    with pytest.raises(ConfigError):
        ConfigValues.from_partial(schema, {"gain": -1.0})
    with pytest.raises(ConfigError):
        values.get_int("gain")


def test_tcruzi_profile_config_has_expected_defaults_partition_and_stages() -> None:
    assert len(CONFIG_SCHEMA.fields) == 37
    assert {k: len(v) for k, v in CONFIG_SCHEMA.fields_by_stage.items()} == {
        "host_detection": 14,
        "target_detection": 10,
        "target_classification": 6,
        "association": 7,
    }
    assert DEFAULT_CONFIG.to_dict()["nuclei_min_area"] == 420
    assert DEFAULT_CONFIG.to_dict()["max_cytoplasm_distance_px"] == 95.0
    assert not any(
        CONFIG_SCHEMA.changed_stages(DEFAULT_CONFIG, DEFAULT_CONFIG).values()
    )
    changed = DEFAULT_CONFIG.with_values({"parasite_min_area": 11, "nuclei_min_area": 430})
    assert CONFIG_SCHEMA.changed_stages(DEFAULT_CONFIG, changed) == {
        "host_detection": True,
        "target_detection": True,
        "target_classification": False,
        "association": False,
    }
    with pytest.raises(ConfigError):
        DEFAULT_CONFIG.with_values({"unknown_field": 1})


def test_models_field_stats_and_diagnostics_helpers() -> None:
    host = _host(4, 10.0, 12.0)
    target = TargetObject(
        id=7,
        geometry=Geometry(x=20.0, y=18.0, area=12, solidity=0.85),
        class_id="kind",
        host_id=4,
        measurements={"tail": 3.5},
    )
    assert host.x == 10.0 and host.area == 100
    assert target.x == 20.0 and target.measurements["tail"] == 3.5
    host.move_to(11.0, 13.0)
    host.resize_radius(5.0)
    assert host.x == 11.0 and host.area == int(round(np.pi * 25))
    stats = FieldStats(values={"total": 2, "ratio": 0.5}, per_host_counts={4: 2})
    assert stats.total == 2
    assert stats.ratio == 0.5
    assert stats.per_cell_ama_counts == {4: 2}
    diag = StageDiagnostics(stage_id="stage", counts={"n": 3}, metrics={"m": 1.0}, warnings=["w"])
    assert diag.n == 3 and diag.m == 1.0
    assert diag.to_dict()["stage_id"] == "stage"


def test_geometry_helpers_and_rasters() -> None:
    square = [(0.0, 0.0), (4.0, 0.0), (4.0, 3.0), (0.0, 3.0)]
    assert signed_polygon_area(square) == 12.0
    assert signed_polygon_area(list(reversed(square))) == -12.0
    assert polygon_area(square) == 12.0
    assert point_in_polygon(2.0, 1.0, square)
    assert point_in_polygon(0.0, 0.0, square)
    assert not point_in_polygon(5.0, 1.0, square)
    assert edge_distance(2.0, 3.0, 10, 20) == 2.0
    region = np.zeros((8, 8), dtype=bool)
    region[2, 3] = True
    assert center_in_region(region, 3.0, 2.0, 8, 8)
    assert not center_in_region(region, 2.0, 2.0, 8, 8)
    assert center_in_region(None, 99.0, 99.0, 8, 8)

    crop = rasterize_polygon_crop(square, (8, 8))
    assert crop is not None
    mask, x0, y0 = crop
    assert (x0, y0) == (0, 0) and mask.shape == (4, 5) and mask.sum() > 0
    assert rasterize_polygon_crop([(0, 0), (1, 1)], (8, 8)) is None

    runs = mask_to_runs(np.array([[False, True, True], [False, False, False]]))
    assert runs == ((0, 1, 3),)
    contour = np.array([[[0, 0]], [[4, 0]], [[4, 4]], [[0, 4]]], dtype=np.float32)
    poly = compact_polygon(contour, max_vertices=4)
    assert poly.shape[0] <= 4 and poly.shape[1:] == (1, 2)

    host = _host(1, 3.0, 3.0, area=100)
    blocker = _host(-1, 6.0, 3.0, area=1200)
    labels = rasterize_host_labels([host], [blocker], (9, 9), min_border_area=1000)
    assert labels is not None and labels[3, 3] == 1 and labels[3, 6] == -1
    unfiltered = rasterize_host_labels([host], [blocker], (9, 9), min_border_area=5000)
    assert unfiltered is not None and unfiltered[3, 6] == 0
    legacy = rasterize_nuclei_labels([host], [blocker], (9, 9), DEFAULT_CONFIG)
    assert legacy is not None and legacy[3, 6] == -1
    assert field_shape(SimpleNamespace(image_shape=(9, 9))) == (9, 9)
    assert field_shape(SimpleNamespace(host_labels=np.zeros((4, 5)))) == (4, 5)


def test_label_map_storage_roundtrip_and_errors() -> None:
    labels = np.array([[0, -1, 5], [5, 5, 0], [2, 2, 2]], dtype=np.int32)
    payload = pack_label_map(labels)
    assert payload["shape"] == [3, 3]
    assert np.array_equal(unpack_label_map(payload), labels)
    empty = np.zeros((0, 4), dtype=np.int32)
    assert unpack_label_map(pack_label_map(empty)).shape == (0, 4)
    with pytest.raises(InputError):
        pack_label_map(np.zeros((2, 2, 2), dtype=np.int32))
    with pytest.raises(InputError):
        unpack_label_map({"shape": [2, 2], "data": "not-valid"})
    with pytest.raises(InputError):
        unpack_label_map({"shape": [2, 3], "encoding": "rle-zlib-b64", "data": pack_label_map(labels)["data"]})
