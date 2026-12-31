"""Tests for ticket 09: persistent per-field zoom/pan, quick save, and autosave."""

from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import pytest
from PySide6.QtCore import QPointF, QSettings, Qt
from PySide6.QtGui import QKeySequence
from PySide6.QtWidgets import QApplication, QFileDialog, QMessageBox

from biocounter.core.api import (
    ConfigValues,
    FieldStats,
    Geometry,
    HostObject,
    ImageAnalysisResult,
    TargetObject,
)
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.profiles.tcruzi.io import discover_image_sets
from biocounter.review.api import ReviewedField, ReviewState, SessionData
from biocounter.review.session import field_view_key
from biocounter.review.storage import (
    SESSION_VERSION,
    load_session,
    save_session,
    session_from_dict,
    session_to_dict,
)
from biocounter.ui.gui import BiocounterMainWindow
from _field_helpers import make_field


def _make_config() -> ConfigValues:
    return ConfigValues.defaults(TCRUZI_PROFILE.config_schema)


def _write_png(path: Path, value: int, shape: tuple[int, int] = (80, 100)) -> None:
    arr = np.full((*shape, 3), value, dtype=np.uint8)
    assert cv2.imwrite(str(path), arr)


def _make_field(
    tmp_path: Path,
    sample_id: str,
    *,
    shape: tuple[int, int] = (80, 100),
    excluded: bool = False,
) -> ReviewedField:
    folder = tmp_path / sample_id
    folder.mkdir(parents=True, exist_ok=True)
    ch1 = folder / f"{sample_id}_CH1.png"
    ch2 = folder / f"{sample_id}_CH2.png"
    ch4 = folder / f"{sample_id}_CH4.png"
    _write_png(ch1, 40, shape)
    _write_png(ch2, 80, shape)
    _write_png(ch4, 120, shape)
    host = HostObject(
        id=1,
        geometry=Geometry(x=20.0, y=20.0, area=400, solidity=1.0),
    )
    target = TargetObject(
        id=1,
        geometry=Geometry(x=22.0, y=22.0, area=12, solidity=1.0),
        host_id=1,
        count_state="counted",
    )
    field = make_field(
        sample_id=sample_id,
        condition="CTL",
        field_label=sample_id,
        ch1_path=ch1,
        ch2_path=ch2,
        hosts=[host],
        targets=[target],
        stats=FieldStats(values={"n_cells_total": 1, "n_cells_infected": 1, "n_parasites": 1, "n_amas": 1, "n_tripos": 0, "pct_infected": 100.0}),
        image_shape=shape,
        applied_config=_make_config(),
    )
    field.excluded = excluded
    return field


@pytest.fixture
def qapp():
    return QApplication.instance() or QApplication([])


@pytest.fixture
def window(tmp_path: Path, qapp):
    settings = QSettings(str(tmp_path / "settings.ini"), QSettings.IniFormat)
    win = BiocounterMainWindow(
        settings=settings,
        autosave_dir=tmp_path / "autosave",
        profile=TCRUZI_PROFILE,
        discover_fn=discover_image_sets,
    )
    win._autosave_timer.stop()
    win.resize(900, 700)
    win.show()
    qapp.processEvents()
    yield win
    win._autosave_timer.stop()
    win.editor.stop()
    win.close()


def test_field_views_v6_roundtrip_and_fallbacks(tmp_path: Path):
    f1 = _make_field(tmp_path, "field_a")
    f2 = _make_field(tmp_path, "field_b")
    sess = SessionData(
        root_dir=str(tmp_path),
        config=_make_config(),
        results=[f1, f2],
        field_views={
            field_view_key(f1): {"zoom": 2.5, "cx": 0.35, "cy": 0.65},
            "bad_nan": {"zoom": float("nan"), "cx": 0.5, "cy": 0.5},
            "bad_zero": {"zoom": 0.0, "cx": 0.5, "cy": 0.5},
            "bad_type": "not-a-dict",  # type: ignore[dict-item]
            123: {"zoom": 2.0, "cx": 0.5, "cy": 0.5},  # type: ignore[dict-item]
        },
    )
    payload = session_to_dict(sess, TCRUZI_PROFILE)
    assert payload["version"] == SESSION_VERSION == 6
    assert payload["field_views"] == {
        field_view_key(f1): {"zoom": 2.5, "cx": 0.35, "cy": 0.65}
    }

    loaded = session_from_dict(payload, TCRUZI_PROFILE)
    assert loaded.field_views == {
        field_view_key(f1): {"zoom": 2.5, "cx": 0.35, "cy": 0.65}
    }

    # Missing field_views -> empty dict
    no_views_payload = copy.deepcopy(payload)
    no_views_payload.pop("field_views", None)
    assert session_from_dict(no_views_payload, TCRUZI_PROFILE).field_views == {}

    # Corrupt field_views -> empty dict
    corrupt_payload = copy.deepcopy(payload)
    corrupt_payload["field_views"] = ["not", "a", "mapping"]
    assert session_from_dict(corrupt_payload, TCRUZI_PROFILE).field_views == {}

    # v4 payload ignores field_views
    v4_payload = copy.deepcopy(payload)
    v4_payload["version"] = 4
    for entry in v4_payload["results"]:
        entry.pop("excluded", None)
    assert session_from_dict(v4_payload, TCRUZI_PROFILE).field_views == {}


def test_save_session_cleans_tmp_on_replace_failure(tmp_path: Path, monkeypatch):
    f1 = _make_field(tmp_path, "field_a")
    sess = SessionData(root_dir=str(tmp_path), config=_make_config(), results=[f1])
    target = tmp_path / "session.json"
    tmp_path_file = target.with_suffix(target.suffix + ".tmp")

    def _boom(self, _dst):
        raise OSError("disk full")

    monkeypatch.setattr(Path, "replace", _boom)
    with pytest.raises(OSError, match="disk full"):
        save_session(sess, target, TCRUZI_PROFILE)
    assert not tmp_path_file.exists()


def test_per_field_view_restore_and_fit_shortcuts(window, qapp, tmp_path: Path):
    fa = _make_field(tmp_path, "field_a")
    fb = _make_field(tmp_path, "field_b")
    sess = SessionData(root_dir=str(tmp_path), config=_make_config(), results=[fa, fb])
    window._load_session_object(sess, session_path=tmp_path / "s.json", dirty=False)
    qapp.processEvents()

    canvas = window.editor.canvas
    assert canvas.apply_view_state({"zoom": 3.0, "cx": 0.25, "cy": 0.75})
    qapp.processEvents()
    saved_a = canvas.view_state()
    assert saved_a is not None
    assert saved_a["zoom"] == pytest.approx(3.0, rel=1e-3)

    # Switch to B -> first visit fits (different from A's 3.0x zoom)
    window.list_images.setCurrentRow(1)
    qapp.processEvents()
    fit_b = canvas.view_state()
    assert fit_b is not None
    assert fit_b["zoom"] != pytest.approx(3.0, rel=1e-2)

    # Shift+F sets 1:1 on B only, preserving visible center
    center_before = canvas.view_state()
    window.editor.one_to_one()
    qapp.processEvents()
    one_b = canvas.view_state()
    assert one_b is not None and center_before is not None
    assert one_b["zoom"] == pytest.approx(1.0, rel=1e-3)
    assert one_b["cx"] == pytest.approx(center_before["cx"], abs=0.05)
    assert one_b["cy"] == pytest.approx(center_before["cy"], abs=0.05)

    # Return to A -> restores A's exact zoom/center
    window.list_images.setCurrentRow(0)
    qapp.processEvents()
    restored_a = canvas.view_state()
    assert restored_a is not None
    assert restored_a["zoom"] == pytest.approx(saved_a["zoom"], rel=1e-2)
    assert restored_a["cx"] == pytest.approx(saved_a["cx"], abs=0.05)
    assert restored_a["cy"] == pytest.approx(saved_a["cy"], abs=0.05)

    # View changes alone never mark the session dirty
    assert window._dirty is False


def test_save_actions_shortcuts_and_sidecar_lifecycle(window, qapp, tmp_path: Path, monkeypatch):
    # No session loaded -> disabled
    assert window.act_save.isEnabled() is False
    assert window.act_save_as.isEnabled() is False
    assert window.act_save.shortcut() == QKeySequence("Ctrl+S")
    assert window.act_save_as.shortcut() == QKeySequence("Ctrl+Shift+S")

    fa = _make_field(tmp_path, "field_a")
    sess = SessionData(root_dir=str(tmp_path), config=_make_config(), results=[fa])
    session_path = tmp_path / "named.json"
    save_as_path = tmp_path / "renamed.json"

    # Unnamed dirty session -> autosave writes unnamed sidecar
    window._load_session_object(sess, session_path=None, dirty=True)
    assert window.act_save.isEnabled() is True
    assert window.act_save_as.isEnabled() is True
    assert "*" in window.windowTitle()

    window.editor.canvas.apply_view_state({"zoom": 2.25, "cx": 0.4, "cy": 0.6})
    unnamed_sidecar = window._on_autosave()
    assert unnamed_sidecar is not None and unnamed_sidecar.exists()
    autosaved_data = load_session(unnamed_sidecar, TCRUZI_PROFILE)
    assert autosaved_data.field_views[field_view_key(fa)]["zoom"] == pytest.approx(2.25, rel=1e-2)

    # Quick save without path opens Save As dialog and cleans unnamed sidecar
    dialog_calls: list[str] = []
    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (dialog_calls.append("called") or str(session_path), "JSON Files (*.json)"),
    )
    window._on_save_session()
    assert len(dialog_calls) == 1
    assert session_path.exists()
    assert not unnamed_sidecar.exists()
    assert window._dirty is False
    assert "Sesión guardada:" in window.status_bar.currentMessage()
    assert not window.windowTitle().startswith("*")

    # Quick save with existing path overwrites WITHOUT dialog even when clean
    window.editor.canvas.apply_view_state({"zoom": 4.0, "cx": 0.3, "cy": 0.7})
    assert window._dirty is False
    window._on_save_session()
    assert len(dialog_calls) == 1  # no dialog opened
    reloaded = load_session(session_path, TCRUZI_PROFILE)
    assert reloaded.field_views[field_view_key(fa)]["zoom"] == pytest.approx(4.0, rel=1e-2)

    # Save As creates new path, redirects autosave, and cleans old sidecar
    old_sidecar = window._get_autosave_path()
    window._mark_dirty()
    assert window._on_autosave() == old_sidecar
    assert old_sidecar.exists()

    monkeypatch.setattr(
        QFileDialog,
        "getSaveFileName",
        lambda *_args, **_kwargs: (str(save_as_path), "JSON Files (*.json)"),
    )
    window._on_save_session_as()
    assert save_as_path.exists()
    assert window._session_path == save_as_path
    assert not old_sidecar.exists()
    assert window._get_autosave_path() == save_as_path.with_name("renamed.autosave.json")


def test_excluded_field_view_persists_and_save_blocked_during_worker(
    window, qapp, tmp_path: Path, monkeypatch
):
    fa = _make_field(tmp_path, "field_excl", excluded=True)
    sess = SessionData(root_dir=str(tmp_path), config=_make_config(), results=[fa])
    target = tmp_path / "excl.json"
    window._load_session_object(sess, session_path=target, dirty=False)
    qapp.processEvents()

    assert window.editor.canvas.apply_view_state({"zoom": 2.0, "cx": 0.3, "cy": 0.4})
    assert window._dirty is False
    window._on_save_session()
    loaded = load_session(target, TCRUZI_PROFILE)
    assert loaded.field_views[field_view_key(fa)]["zoom"] == pytest.approx(2.0, rel=1e-2)

    # Active worker blocks save with info dialog
    info_calls: list[str] = []
    monkeypatch.setattr(window, "_worker_is_active", lambda: True)
    monkeypatch.setattr(
        QMessageBox, "information", lambda *_args, **_kwargs: info_calls.append(_args[2])
    )
    assert window._save_session_to(target) is False
    assert info_calls


def test_save_while_auto_recalc_pending_preserves_timer_and_view(
    window, qapp, tmp_path: Path
):
    fa = _make_field(tmp_path, "field_recalc")
    sess = SessionData(root_dir=str(tmp_path), config=_make_config(), results=[fa])
    target = tmp_path / "recalc.json"
    window._load_session_object(sess, session_path=target, dirty=True)
    qapp.processEvents()

    window.editor.canvas.apply_view_state({"zoom": 3.5, "cx": 0.5, "cy": 0.5})
    window.editor._auto_timer.start(60_000)
    assert window.editor._auto_timer.isActive()

    window._on_save_session()
    assert target.exists()
    assert window.editor._auto_timer.isActive()
    view_after = window.editor.canvas.view_state()
    assert view_after is not None
    assert view_after["zoom"] == pytest.approx(3.5, rel=1e-2)
