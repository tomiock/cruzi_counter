"""Tests for opt-in CH2 illumination compensation and CH1 floor safe range."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from biocounter.core.api import ConfigError, detect_targets, segment_nuclei
from biocounter.core.config import ConfigValues, load_config_file
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA, DEFAULT_CONFIG
from biocounter.profiles.tcruzi.detection import parasites as target_module
from biocounter.profiles.tcruzi.detection.nuclei import nuclei_params
from biocounter.profiles.tcruzi.detection.parasites import (
    TcruziTargetDetector,
    detect_parasites,
    target_detection_params,
)
from tests._config_helpers import make_config

_FIELD_HEIGHT = 320
_FIELD_WIDTH = 480
_DARK_X = 0.92 * _FIELD_WIDTH
_BRIGHT_X = 0.08 * _FIELD_WIDTH


def _gradient_parasite_field() -> np.ndarray:
    """Return a CH2 field with bright/dim Gaussian targets under a 1.0→0.20 ramp."""
    rng = np.random.default_rng(20261231)
    ys, xs = np.mgrid[0:_FIELD_HEIGHT, 0:_FIELD_WIDTH]
    illumination = 1.0 - 0.80 * (xs / float(_FIELD_WIDTH - 1))
    base = np.full((_FIELD_HEIGHT, _FIELD_WIDTH), 8.0, dtype=np.float32)
    base += rng.normal(0.0, 0.35, base.shape).astype(np.float32)
    for cx in (_BRIGHT_X, _DARK_X):
        r2 = (xs - cx) ** 2 + (ys - _FIELD_HEIGHT / 2.0) ** 2
        base += 120.0 * np.exp(-r2 / (2.0 * 2.2**2))
    return (base * illumination).astype(np.float32)


def _near(targets, cx: float, tol: float = 14.0) -> int:
    cy = _FIELD_HEIGHT / 2.0
    return sum(
        1
        for target in targets
        if abs(float(target.x) - cx) <= tol and abs(float(target.y) - cy) <= tol
    )


def test_illumination_config_ranges_defaults_help_and_legacy_config_file(
    tmp_path: Path,
) -> None:
    ch1 = CONFIG_SCHEMA.field("nuclei_illum_floor")
    assert ch1.default == pytest.approx(0.22)
    assert (ch1.min, ch1.max) == (0.10, 0.50)
    for bad in (0.09, 0.51):
        with pytest.raises(ConfigError):
            ConfigValues.from_partial(CONFIG_SCHEMA, {"nuclei_illum_floor": bad})

    enabled = CONFIG_SCHEMA.field("parasite_illumination_compensation")
    floor = CONFIG_SCHEMA.field("parasite_illum_floor")
    assert enabled.kind == "bool" and enabled.default is False
    assert floor.default == pytest.approx(0.50)
    assert (floor.min, floor.max) == (0.22, 0.50)
    assert "counts" in enabled.help.lower()
    assert "baseline" in enabled.help.lower()
    for bad in (0.21, 0.51):
        with pytest.raises(ConfigError):
            ConfigValues.from_partial(CONFIG_SCHEMA, {"parasite_illum_floor": bad})

    legacy = DEFAULT_CONFIG.to_dict()
    legacy.pop("parasite_illumination_compensation")
    legacy.pop("parasite_illum_floor")
    path = tmp_path / "legacy-config.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    loaded = load_config_file(path, CONFIG_SCHEMA)
    assert loaded.get_bool("parasite_illumination_compensation") is False
    assert loaded.get_float("parasite_illum_floor") == pytest.approx(0.50)


def test_ch2_compensation_off_skips_helper_and_preserves_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    image = _gradient_parasite_field()
    config = make_config(parasite_illumination_compensation=False)
    calls: list[object] = []

    def _forbidden(*args, **kwargs):
        calls.append((args, kwargs))
        raise AssertionError("CH2 compensation must not run when disabled")

    monkeypatch.setattr(target_module, "compensate_target_illumination", _forbidden)
    targets = detect_parasites(image, config)
    assert calls == []

    expected = detect_targets(
        image,
        target_detection_params(config),
    )
    assert [(round(t.x, 6), round(t.y, 6)) for t in targets] == [
        (round(t.x, 6), round(t.y, 6)) for t in expected
    ]

    detector = TcruziTargetDetector()
    result = detector.detect(
        SimpleNamespace(channels={"ch2": image}), None, config
    )
    assert calls == []
    assert [(round(t.x, 6), round(t.y, 6)) for t in result.targets] == [
        (round(t.x, 6), round(t.y, 6)) for t in targets
    ]


def test_ch2_compensation_opt_in_recovers_dim_side_without_losing_bright_side() -> None:
    image = _gradient_parasite_field()
    off_cfg = make_config(parasite_illumination_compensation=False)
    on_cfg = make_config(
        parasite_illumination_compensation=True,
        parasite_illum_floor=0.50,
    )

    off = detect_parasites(image, off_cfg)
    on = detect_parasites(image, on_cfg)
    assert _near(off, _BRIGHT_X) >= 1
    assert _near(off, _DARK_X) == 0
    assert _near(on, _BRIGHT_X) >= 1
    assert _near(on, _DARK_X) >= 1
    assert len(on) > len(off)

    detector = TcruziTargetDetector()
    strategy_on = detector.detect(
        SimpleNamespace(channels={"ch2": image}), None, on_cfg
    )
    assert _near(strategy_on.targets, _DARK_X) >= 1


def test_ch1_floor_safe_range_is_deterministic() -> None:
    ys, xs = np.mgrid[0:160, 0:160]
    image = np.full((160, 160), 20.0, dtype=np.float32)
    image += 180.0 * np.exp(
        -((xs - 80.0) ** 2 + (ys - 80.0) ** 2) / (2.0 * 18.0**2)
    )
    for floor in (0.10, 0.50):
        params = replace(nuclei_params(), illum_floor=floor)
        first, labels_a = segment_nuclei(image, params)
        second, labels_b = segment_nuclei(image, params)
        assert len(first) >= 1
        assert np.array_equal(labels_a, labels_b)
        assert [
            (round(h.x, 6), round(h.y, 6), round(h.area, 6)) for h in first
        ] == [
            (round(h.x, 6), round(h.y, 6), round(h.area, 6)) for h in second
        ]


def test_legacy_result_applied_config_fills_new_illumination_defaults() -> None:
    from biocounter.core.storage import config_from_dict

    legacy_config = DEFAULT_CONFIG.to_dict()
    legacy_config.pop("parasite_illumination_compensation")
    legacy_config.pop("parasite_illum_floor")
    parsed = config_from_dict(
        CONFIG_SCHEMA, legacy_config, allow_partial=True
    )
    assert parsed.get_bool("parasite_illumination_compensation") is False
    assert parsed.get_float("parasite_illum_floor") == pytest.approx(0.50)
