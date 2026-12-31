"""Tests for ticket 06: per-channel visual display enhancement pipeline, popovers, and session persistence."""

from __future__ import annotations

import math
from pathlib import Path
from types import MappingProxyType

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QDoubleSpinBox, QSlider, QStatusBar

from biocounter.core.api import (
    FieldStats,
    ImageAnalysisResult,
    ImageSet,
    make_merged_rgb,
)
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from tests._config_helpers import make_config
from biocounter.review.api import (
    ReviewedField,
    ReviewState,
    SessionData,
    load_session,
    save_session,
)
from biocounter.review.storage import session_from_dict, session_to_dict
from biocounter.ui.display import (
    BLACK_POINT_MAX,
    GAIN_MAX,
    GAIN_MIN,
    GAMMA_MAX,
    GAMMA_MIN,
    ILLUM_CLIP_MAX,
    ILLUM_FLOOR,
    ILLUM_MAX,
    SHARPEN_MAX,
    UNSHARP_SIGMA,
    ChannelDisplaySettings,
    IlluminationCache,
    apply_display_pipeline,
    estimate_illumination_field,
)
from biocounter.ui.editor import ReviewEditor, _apply_gain
from biocounter.ui.gui import BiocounterMainWindow


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    app = QApplication.instance()
    if app is None:
        app = QApplication([])
    return app


def _make_rgb_image(h: int = 128, w: int = 128, seed: int = 42) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(10, 220, size=(h, w, 3), dtype=np.uint8)


def _make_gradient_rgb(h: int = 256, w: int = 256) -> np.ndarray:
    x = np.linspace(0.2, 1.0, w, dtype=np.float32)[None, :]
    y = np.linspace(0.5, 1.0, h, dtype=np.float32)[:, None]
    plane = np.clip(160.0 * x * y, 0, 255).astype(np.uint8)
    return np.stack([plane, plane, plane], axis=-1)


def _write_rgb_png(path: Path, image: np.ndarray) -> str:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    assert cv2.imwrite(str(path), bgr)
    return str(path)


def _make_field(tmp_path: Path, name: str = "f1", *, excluded: bool = False) -> ReviewedField:
    ch1_img = _make_gradient_rgb(64, 64)
    ch2_img = _make_rgb_image(64, 64, seed=7)
    p1 = _write_rgb_png(tmp_path / f"{name}_CH1.png", ch1_img)
    p2 = _write_rgb_png(tmp_path / f"{name}_CH2.png", ch2_img)
    img_set = ImageSet(
        sample_id=name,
        channels={"ch1": p1, "ch2": p2},
        metadata={"condition": "ctrl", "field_label": name},
    )
    cfg = make_config()
    result = ImageAnalysisResult(
        image_set=img_set,
        hosts=[],
        border_hosts=[],
        targets=[],
        stats=FieldStats(
            values={
                "n_cells_total": 0,
                "n_cells_uninfected": 0,
                "n_cells_1_ama": 0,
                "n_cells_2plus_ama": 0,
                "n_cells_infected": 0,
                "n_amas": 0,
                "n_tripos": 0,
                "n_extracellular": 0,
                "n_total_parasites": 0,
                "pct_infected": 0.0,
                "uncertain_targets": 0,
            },
            per_host_counts={},
        ),
        host_labels=np.zeros((64, 64), dtype=np.int32),
        image_shape=(64, 64),
        applied_config=cfg,
    )
    state = ReviewState(TCRUZI_PROFILE)
    return ReviewedField(result, state, reviewed=False, excluded=excluded)


# ---------------------------------------------------------------------------
# Pipeline tests
# ---------------------------------------------------------------------------


def test_neutral_is_bit_identical_to_apply_gain() -> None:
    img = _make_rgb_image(96, 96)
    neutral = ChannelDisplaySettings()
    assert neutral.is_neutral()
    out = apply_display_pipeline(img, neutral)
    assert out is img
    assert np.array_equal(out, _apply_gain(img, 1.0))


def test_gain_matches_apply_gain_and_order() -> None:
    img = _make_rgb_image(64, 64)
    s_gain = ChannelDisplaySettings(gain=1.75)
    assert np.array_equal(apply_display_pipeline(img, s_gain), _apply_gain(img, 1.75))

    # Order: black_point -> gain -> gamma -> sharpen
    s = ChannelDisplaySettings(
        black_point=20.0,
        gain=1.5,
        gamma=1.3,
        sharpen=0.4,
        illumination=0.0,
    )
    x = img.astype(np.float32)
    x = np.clip(x - 20.0, 0.0, 255.0)
    x = np.clip(x * 1.5, 0.0, 255.0)
    x = 255.0 * np.power(x / 255.0, 1.3)
    blur = cv2.GaussianBlur(x, (0, 0), sigmaX=UNSHARP_SIGMA, sigmaY=UNSHARP_SIGMA)
    x = x + 0.4 * (x - blur)
    expected = np.clip(x, 0.0, 255.0).astype(np.uint8)
    actual = apply_display_pipeline(img, s)
    assert np.array_equal(actual, expected)


def test_gamma_direction_and_rgb_coherence() -> None:
    img = np.full((32, 32, 3), 128, dtype=np.uint8)
    darker = apply_display_pipeline(img, ChannelDisplaySettings(gamma=1.5))
    brighter = apply_display_pipeline(img, ChannelDisplaySettings(gamma=0.7))
    assert int(darker[0, 0, 0]) < 128
    assert int(brighter[0, 0, 0]) > 128
    # All RGB planes treated identically
    assert np.array_equal(darker[..., 0], darker[..., 1])
    assert np.array_equal(darker[..., 1], darker[..., 2])


def test_illumination_gradient_and_bounds() -> None:
    grad = _make_gradient_rgb(256, 256)
    field = estimate_illumination_field(grad)
    assert field.dtype == np.float32
    assert float(field.min()) >= ILLUM_FLOOR
    assert float(field.max()) <= ILLUM_CLIP_MAX

    # Strength 0 leaves image untouched (even if non-neutral via black_point=0)
    s0 = ChannelDisplaySettings(illumination=0.0)
    assert np.array_equal(apply_display_pipeline(grad, s0), grad)

    # Strength 1 reduces left-right shading variance across the gradient
    s1 = ChannelDisplaySettings(illumination=1.0)
    corrected = apply_display_pipeline(grad, s1)
    assert corrected.std() < grad.std()
    assert np.array_equal(corrected[..., 0], corrected[..., 1])
    assert np.array_equal(corrected[..., 1], corrected[..., 2])


def test_illumination_cache_hit_and_invalidation() -> None:
    grad = _make_gradient_rgb(128, 128)
    cache = IlluminationCache()
    f1 = cache.get_or_compute((0, "ch1"), grad)
    f2 = cache.get_or_compute((0, "ch1"), grad)
    assert f1 is f2
    cache.invalidate((0, "ch1"))
    f3 = cache.get_or_compute((0, "ch1"), grad)
    assert f3 is not f1
    # Different shape forces recompute
    small = grad[:64, :64]
    f4 = cache.get_or_compute((0, "ch1"), small)
    assert f4.shape == (64, 64)
    cache.clear()


def test_settings_from_dict_clamps_and_rejects_corrupt() -> None:
    s = ChannelDisplaySettings.from_dict(
        {
            "gain": 99.0,
            "black_point": -10.0,
            "gamma": float("nan"),
            "sharpen": "bad",
            "illumination": True,
        }
    )
    assert s.gain == GAIN_MAX
    assert s.black_point == 0.0
    assert s.gamma == 1.0
    assert s.sharpen == 0.0
    assert s.illumination == 0.0

    low = ChannelDisplaySettings.from_dict(
        {"gain": 0.01, "black_point": 999.0, "gamma": 0.01, "sharpen": 5.0, "illumination": 5.0}
    )
    assert low.gain == GAIN_MIN
    assert low.black_point == BLACK_POINT_MAX
    assert low.gamma == GAMMA_MIN
    assert low.sharpen == SHARPEN_MAX
    assert low.illumination == ILLUM_MAX

    assert ChannelDisplaySettings.from_dict("corrupt").is_neutral()
    proxy = MappingProxyType({"gain": 1.5, "gamma": 1.25})
    assert ChannelDisplaySettings.from_dict(proxy).gain == pytest.approx(1.5)
    assert ChannelDisplaySettings.from_dict(proxy).gamma == pytest.approx(1.25)


# ---------------------------------------------------------------------------
# Persistence tests
# ---------------------------------------------------------------------------


def test_session_display_settings_roundtrip_and_fallbacks(tmp_path: Path) -> None:
    field = _make_field(tmp_path)
    cfg = make_config()
    session = SessionData(
        root_dir=str(tmp_path),
        config=cfg,
        results=[field],
        display_settings={
            "ch1": {"gain": 1.8, "black_point": 12.0, "gamma": 1.2, "sharpen": 0.3, "illumination": 0.5},
            "ch2": {"gain": 2.0, "black_point": 4.0, "gamma": 0.9, "sharpen": 0.1, "illumination": 0.25},
        },
    )
    path = tmp_path / "sess.json"
    save_session(session, path, TCRUZI_PROFILE)
    loaded = load_session(path, TCRUZI_PROFILE)
    assert loaded.display_settings["ch1"]["gain"] == pytest.approx(1.8)
    assert loaded.display_settings["ch1"]["black_point"] == pytest.approx(12.0)
    assert loaded.display_settings["ch2"]["illumination"] == pytest.approx(0.25)

    # Corrupt/missing display_settings in v6 falls back safely to neutral/empty
    raw = session_to_dict(session, TCRUZI_PROFILE)
    raw["display_settings"] = {"ch1": "corrupt", "bad": 123}
    loaded_corrupt = session_from_dict(raw, TCRUZI_PROFILE)
    assert loaded_corrupt.display_settings == {}

    del raw["display_settings"]
    loaded_missing = session_from_dict(raw, TCRUZI_PROFILE)
    assert loaded_missing.display_settings == {}

    # v4 ignores display_settings
    raw_v4 = session_to_dict(session, TCRUZI_PROFILE)
    raw_v4["version"] = 4
    loaded_v4 = session_from_dict(raw_v4, TCRUZI_PROFILE)
    assert loaded_v4.display_settings == {}


# ---------------------------------------------------------------------------
# UI offscreen tests
# ---------------------------------------------------------------------------


def test_editor_display_buttons_popover_sync_reset_pin_and_excluded(
    qapp: QApplication, tmp_path: Path
) -> None:
    field = _make_field(tmp_path, excluded=True)
    session = SessionData(root_dir=str(tmp_path), config=make_config(), results=[field])
    editor = ReviewEditor(QStatusBar(), profile=TCRUZI_PROFILE)
    editor.resize(900, 650)
    editor.show()
    QApplication.processEvents()

    # Old fixed gain sliders removed
    assert editor.findChild(QSlider, "review_gain_ch1") is None
    assert editor.findChild(QSlider, "review_gain_ch2") is None

    # Only two bottom-left display icon buttons (ch1, ch2), no combined button
    btn1 = editor._display_buttons["ch1"]
    btn2 = editor._display_buttons["ch2"]
    assert set(editor._display_buttons.keys()) == {"ch1", "ch2"}
    assert btn1.objectName() == "review_display_btn_ch1"
    assert btn2.objectName() == "review_display_btn_ch2"
    assert not btn1.is_modified

    editor.load_session(session)
    assert editor.select_field(0)
    QApplication.processEvents()

    # Pin popover via click
    pop1 = editor._display_popovers["ch1"]
    assert not pop1.isVisible()
    QTest.mouseClick(btn1, Qt.LeftButton)
    QApplication.processEvents()
    assert pop1.isVisible()
    assert pop1.pinned

    # Slider and spin sync + modified indicator on excluded read-only photo
    sld_gain = pop1.findChild(QSlider, "review_display_slider_ch1_gain")
    spin_gain = pop1.findChild(QDoubleSpinBox, "review_display_spin_ch1_gain")
    assert sld_gain is not None and spin_gain is not None
    sld_gain.setValue(180)
    QApplication.processEvents()
    assert spin_gain.value() == pytest.approx(180.0)
    assert btn1.is_modified
    assert math.isclose(editor.get_display_settings("ch1").gain, 1.8)

    # Excluded field stays read-only for edit commands
    assert editor._field_excluded is True

    # Reset restores neutral and clears modified indicator
    pop1.btn_reset.click()
    QApplication.processEvents()
    assert editor.get_display_settings("ch1").is_neutral()
    assert not btn1.is_modified

    # Esc closes and unpins
    esc = QKeyEvent(QEvent.KeyPress, Qt.Key_Escape, Qt.NoModifier)
    QApplication.sendEvent(pop1, esc)
    QApplication.processEvents()
    assert not pop1.isVisible()
    assert not pop1.pinned

    # Opening the other channel's popover closes and unpins the first.
    QTest.mouseClick(btn1, Qt.LeftButton)
    QApplication.processEvents()
    assert pop1.isVisible() and pop1.pinned
    pop2 = editor._display_popovers["ch2"]
    QTest.mouseClick(btn2, Qt.LeftButton)
    QApplication.processEvents()
    assert pop2.isVisible() and pop2.pinned
    assert not pop1.isVisible()
    assert not pop1.pinned

    editor.stop()
    editor.close()


def test_visual_change_does_not_mark_window_dirty(
    qapp: QApplication, tmp_path: Path
) -> None:
    field = _make_field(tmp_path, excluded=False)
    session = SessionData(root_dir=str(tmp_path), config=make_config(), results=[field])
    win = BiocounterMainWindow(
        autosave_dir=tmp_path / "autosave",
        profile=TCRUZI_PROFILE,
        discover_fn=lambda _p: (),
    )
    win.resize(1100, 750)
    win._load_session_object(session, dirty=False)
    QApplication.processEvents()

    assert win._dirty is False
    win.editor.set_display_settings("ch1", ChannelDisplaySettings(gain=2.0, black_point=10.0))
    QApplication.processEvents()
    assert win._dirty is False

    # Saving captures current display_settings without losing them
    target = tmp_path / "manual_save.json"
    win.session.display_settings = win.editor.display_settings_dict()
    save_session(win.session, target, TCRUZI_PROFILE)
    reloaded = load_session(target, TCRUZI_PROFILE)
    assert reloaded.display_settings["ch1"]["gain"] == pytest.approx(2.0)

    win.editor.stop()
    win.close()
