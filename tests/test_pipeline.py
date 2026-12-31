"""Unit & smoke tests for the Trypanosoma cruzi counting pipeline."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtCore import QPointF, QRectF, QSettings, Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QGraphicsPixmapItem, QPushButton

from biocounter.profiles.tcruzi.association import associate_parasites_to_cells
from _config_helpers import make_config
from biocounter.profiles.tcruzi.config import CONFIG_SCHEMA
from biocounter.review.export import export_to_excel
from biocounter.ui.gui import BiocounterMainWindow
from biocounter.profiles.tcruzi.io import discover_image_sets
from _model_helpers import make_host
from biocounter.profiles.tcruzi.detection.nuclei import segment_nuclei
from biocounter.profiles.tcruzi.detection.parasites import detect_parasites
from biocounter.core.io import make_merged_rgb
from biocounter.core.storage import unpack_label_map
from biocounter.core.api import analyze_image_set, detect_image_stages
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.api import ReviewState
from biocounter.review.session import SessionData
from biocounter.review.storage import load_session, save_session
from tests._field_helpers import make_field, wrap_result


def _has_tiff_images(directory: Path) -> bool:
    if not directory.is_dir():
        return False
    return any(
        path.is_file() and path.suffix.lower() in {".tif", ".tiff"}
        for path in directory.rglob("*")
    )


def _lab_data_dir() -> Path:
    """Return the standardized image root, else processed data with images, else the legacy root."""
    root = Path(__file__).resolve().parent.parent
    standardized = root / "data" / "standardized" / "images" / "keyence_moi"
    if _has_tiff_images(standardized):
        return standardized
    processed = root / "data" / "processed"
    if _has_tiff_images(processed):
        return processed
    return root / "data"


def test_discover_image_sets_handles_messy_names():
    data_dir = _lab_data_dir()
    if not data_dir.exists():
        pytest.skip("requires real lab data/ folder")
    sets = discover_image_sets(data_dir)
    # 2 MOIs x 2 (New/Old) x 2 (4hpi/24hpi) x 15 fields = 120
    assert len(sets) == 120
    sample_ids = {s.sample_id for s in sets}
    assert "MOI10/New/24hpi_11" in sample_ids  # normalized from 24_11
    assert "MOI20/New/24hpi_3" in sample_ids   # normalized from 24hì_3
    assert "MOI20/Old/24hpi_1" in sample_ids   # discovered inside timestamp subfolder


def test_discover_standardized_timepoint_folder_matches_legacy_layout(tmp_path: Path):
    legacy_root = tmp_path / "legacy"
    standardized_root = tmp_path / "standardized"
    for root, rel_dir, prefix in [
        (legacy_root, "MOI10/New", "4hpi_1"),
        (legacy_root, "MOI20/Old", "24_11"),
    ]:
        folder = root / rel_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{prefix}_CH1.tif").write_bytes(b"")
        (folder / f"{prefix}_CH2.tif").write_bytes(b"")
    for rel_group, image_id in [
        ("MOI10/New/4HPI", "4hpi_1"),
        ("MOI20/Old/24hpi", "24_11"),
    ]:
        folder = standardized_root / rel_group / image_id
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "CH1.tif").write_bytes(b"")
        (folder / "CH2.tif").write_bytes(b"")
    (standardized_root / "CH1.tif").write_bytes(b"")
    assert (standardized_root / "MOI10/New/4HPI/4hpi_1").is_dir()
    assert not (standardized_root / "MOI20/Old/24hpi/24_11" / "extra").exists()

    legacy = discover_image_sets(legacy_root)
    standardized = discover_image_sets(standardized_root)
    fields = ("sample_id", "condition", "timepoint", "field_number")
    assert [{f: getattr(s, f) for f in fields} for s in standardized] == [
        {f: getattr(s, f) for f in fields} for s in legacy
    ]
    by_id = {s.sample_id: s for s in standardized}
    assert by_id["MOI10/New/4hpi_1"].condition == "MOI10-New-4hpi"
    assert by_id["MOI10/New/4hpi_1"].timepoint == "4hpi"
    assert by_id["MOI10/New/4hpi_1"].field_number == 1
    assert by_id["MOI20/Old/24hpi_11"].condition == "MOI20-Old-24hpi"


def test_discover_image_sets_synthetic_messy_names_and_timestamp_dedup(tmp_path: Path):
    pairs = [
        ("MOI10/New", "24_11"),
        ("MOI20/New", "24hì_3"),
        ("MOI20/Old/20030417015427", "24hpi_1"),
        ("MOI20/Old/20030417015428", "24hpi_1"),
    ]
    for rel_dir, prefix in pairs:
        folder = tmp_path / rel_dir
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{prefix}_CH1.tif").write_bytes(b"")
        (folder / f"{prefix}_CH2.tif").write_bytes(b"")

    sets = discover_image_sets(tmp_path)
    by_id = {s.sample_id: s for s in sets}
    assert set(by_id) == {
        "MOI10/New/24hpi_11",
        "MOI20/New/24hpi_3",
        "MOI20/Old/24hpi_1",
        "MOI20/Old/24hpi_1_2",
    }
    assert by_id["MOI10/New/24hpi_11"].condition == "MOI10-New-24hpi"
    assert by_id["MOI10/New/24hpi_11"].field_number == 11
    assert by_id["MOI20/New/24hpi_3"].timepoint == "24hpi"
    assert by_id["MOI20/New/24hpi_3"].field_number == 3
    assert by_id["MOI20/Old/24hpi_1"].condition == "MOI20-Old-24hpi"
    assert len({s.sample_id for s in sets}) == len(sets) == 4


def test_synthetic_nuclei_and_parasite_classification():
    # Create a clean synthetic CH1 (blue nuclei) + CH2 (green round amastigote + flagellated tripo)
    ch1 = np.zeros((300, 400, 3), dtype=np.uint8)
    ch2 = np.zeros((300, 400, 3), dtype=np.uint8)

    yy, xx = np.ogrid[:300, :400]
    # Nucleus 1 at (120, 150), radius 25 (interior)
    ch1[(xx - 120) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    # Nucleus 2 at (280, 150), radius 25 (interior)
    ch1[(xx - 280) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    # Border nucleus touching x=0 -> must be excluded
    ch1[(xx - 5) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180

    # Round amastigote next to nucleus 1 at (155, 150), radius 5
    ch2[(xx - 155) ** 2 + (yy - 150) ** 2 <= 5**2, 1] = 200

    # Flagellated trypomastigote near nucleus 2: body at (280, 210) + 40px thin tail to (320, 210)
    ch2[(xx - 280) ** 2 + (yy - 210) ** 2 <= 5**2, 1] = 200
    ch2[209:212, 280:322, 1] = 90

    cfg = make_config()
    nuclei, labels = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 2  # border nucleus excluded

    parasites = detect_parasites(ch2, cfg)
    assert len(parasites) == 2
    flags = sorted(bool(p.flagellated) for p in parasites)
    assert all(p.kind == "amastigote" for p in parasites)
    assert flags == [False, True]

    stats = associate_parasites_to_cells(nuclei, parasites, cfg, nuclei_labels=labels)
    assert stats.n_cells_total == 2
    assert stats.n_cells_1_ama == 1
    assert stats.n_cells_2plus_ama == 0
    assert stats.n_cells_uninfected == 1
    assert stats.n_amas == 1
    assert stats.n_tripos == 1


def _make_synthetic_image_set(tmp_path: Path):
    """Create a synthetic CH1/CH2 TIFF pair on disk so tests run with or without lab data/."""
    ch1 = np.zeros((300, 400, 3), dtype=np.uint8)
    ch2 = np.zeros((300, 400, 3), dtype=np.uint8)
    yy, xx = np.ogrid[:300, :400]
    ch1[(xx - 120) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    ch1[(xx - 280) ** 2 + (yy - 150) ** 2 <= 25**2, 2] = 180
    ch2[(xx - 155) ** 2 + (yy - 150) ** 2 <= 5**2, 1] = 200
    ch2[(xx - 280) ** 2 + (yy - 210) ** 2 <= 5**2, 1] = 200
    ch2[209:212, 280:322, 1] = 90

    folder = tmp_path / "MOI10" / "New"
    folder.mkdir(parents=True, exist_ok=True)
    Image.fromarray(ch1).save(folder / "4hpi_1_CH1.tif")
    Image.fromarray(ch2).save(folder / "4hpi_1_CH2.tif")
    return discover_image_sets(tmp_path)[0]


def test_session_roundtrip_and_excel_export(tmp_path: Path):
    data_dir = _lab_data_dir()
    if data_dir.exists():
        sets = discover_image_sets(data_dir)
        sample = next(s for s in sets if s.sample_id == "MOI10/New/4hpi_2")
        root_str = str(data_dir)
    else:
        sample = _make_synthetic_image_set(tmp_path / "synth")
        root_str = str(tmp_path / "synth")

    cfg = make_config()
    res = wrap_result(analyze_image_set(sample, TCRUZI_PROFILE, cfg))
    session = SessionData(root_dir=root_str, config=cfg, results=[res])

    sess_path = tmp_path / "session.json"
    save_session(session, sess_path, TCRUZI_PROFILE)
    loaded = load_session(sess_path, TCRUZI_PROFILE)
    assert len(loaded.results) == 1
    assert loaded.results[0].stats.n_cells_total == res.stats.n_cells_total
    assert loaded.results[0].stats.n_amas == res.stats.n_amas

    xlsx_path = tmp_path / "out.xlsx"
    export_to_excel(
        loaded.results,
        xlsx_path,
        profile=TCRUZI_PROFILE,
        embed_images=True,
    )
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 5_000


@pytest.mark.parametrize("run_ch1,run_ch2", [(True, False), (False, True)])
def test_single_stage_detect_ignores_mismatched_ch4(
    tmp_path: Path, run_ch1: bool, run_ch2: bool
):
    folder = tmp_path / "MOI10" / "New"
    folder.mkdir(parents=True)
    ch1 = np.zeros((30, 40, 3), dtype=np.uint8)
    ch2 = np.zeros((30, 40, 3), dtype=np.uint8)
    ch4 = np.zeros((30, 41, 3), dtype=np.uint8)
    Image.fromarray(ch1).save(folder / "4hpi_1_CH1.tif")
    Image.fromarray(ch2).save(folder / "4hpi_1_CH2.tif")
    Image.fromarray(ch4).save(folder / "4hpi_1_CH4.tif")
    img_set = discover_image_sets(tmp_path)[0]
    assert "ch4" not in img_set.channels

    stages = ("host_detection",) if run_ch1 else ("target_detection",)
    detections = detect_image_stages(
        img_set, TCRUZI_PROFILE, make_config(), stages=stages
    )
    assert detections is not None


def test_session_roundtrip_preserves_applied_config_and_review_recompute(
    tmp_path: Path,
):
    img_set = _make_synthetic_image_set(tmp_path / "synth")
    field_cfg = make_config()
    session_cfg = make_config(max_cytoplasm_distance_px=1.0)
    assert CONFIG_SCHEMA.changed_stages(field_cfg, session_cfg) == {
        "host_detection": False,
        "target_detection": False,
        "target_classification": False,
        "association": True,
    }

    res = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, field_cfg))
    plain = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, field_cfg))
    assert res.stats.n_amas == 1

    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, res.parasites)
    host_id = next(
        int(p.assigned_cell_id)
        for p in res.parasites
        if p.kind == "amastigote" and p.assigned_cell_id is not None
    )
    other_id = next(int(n.id) for n in res.nuclei if int(n.id) != host_id)
    assert state.apply(res, "exclude", ("nucleus", other_id))
    state.update_stats(res)
    res.review_state = state
    res.reviewed = True

    expected_reviewed = res.stats.to_dict()
    expected_plain = plain.stats.to_dict()
    session_path = tmp_path / "session.json"
    save_session(
        SessionData(
            root_dir=str(tmp_path), config=session_cfg, results=[res, plain]
        ),
        session_path,
        TCRUZI_PROFILE,
    )

    loaded = load_session(session_path, TCRUZI_PROFILE)
    loaded_reviewed, loaded_plain = loaded.results
    for loaded_result in (loaded_reviewed, loaded_plain):
        assert loaded_result.applied_config == field_cfg
        assert not any(
            CONFIG_SCHEMA.changed_stages(
                loaded_result.applied_config, field_cfg
            ).values()
        )
        assert CONFIG_SCHEMA.changed_stages(
            loaded_result.applied_config, session_cfg
        ) == {
            "host_detection": False,
            "target_detection": False,
            "target_classification": False,
            "association": True,
        }

    assert loaded_reviewed.stats.to_dict() == expected_reviewed
    assert loaded_reviewed.review_state is not None
    assert loaded_reviewed.result.applied_config == field_cfg
    assert other_id in loaded_reviewed.review_state.excluded_hosts
    loaded_reviewed.review_state.recalculate(loaded_reviewed)
    assert loaded_reviewed.result.applied_config == field_cfg
    assert loaded_reviewed.stats.to_dict() == expected_reviewed
    amastigote = next(
        p
        for p in loaded_reviewed.parasites
        if p.kind == "amastigote" and p.assigned_cell_id is not None
    )
    assert int(amastigote.assigned_cell_id) == host_id

    assert loaded_plain.stats.to_dict() == expected_plain
    assert loaded_plain.review_state is not None
    assert loaded_plain.review_state.is_empty()
    loaded_plain.recompute_association(loaded_plain.applied_config)
    assert loaded_plain.stats.to_dict() == expected_plain


def test_session_save_uses_field_applied_config_for_invalidated_labels(
    tmp_path: Path,
):
    field_cfg = make_config(border_blocker_min_area=1000)
    session_cfg = make_config(border_blocker_min_area=5000)
    result = make_field(
        sample_id="MOI10/New/4hpi_1",
        condition="MOI10-New-4hpi",
        field_label="1",
        field_number=1,
        timepoint="4hpi",
        ch1_path=tmp_path / "ch1.tif",
        ch2_path=tmp_path / "ch2.tif",
        hosts=[
            make_host(
                id=1,
                x=30.0,
                y=30.0,
                area=500,
                equiv_radius=12.0,
                solidity=0.95,
                mean_intensity=180.0,
            )
        ],
        border_hosts=[
            make_host(
                id=-1,
                x=5.0,
                y=5.0,
                area=2000,
                equiv_radius=10.0,
                solidity=0.9,
                mean_intensity=0.0,
                touches_border=True,
                border_state="out",
            )
        ],
        image_width=60,
        image_height=60,
        applied_config=field_cfg,
    )
    result.invalidate_nuclei_labels()
    session_path = tmp_path / "session.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=session_cfg, results=[result]),
        session_path,
        TCRUZI_PROFILE,
    )

    payload = json.loads(session_path.read_text(encoding="utf-8"))
    labels = unpack_label_map(payload["results"][0]["result"]["host_labels"])
    assert np.any(labels == -1)
    assert np.any(labels == 1)


def test_session_load_legacy_result_without_applied_config_uses_session_config(
    tmp_path: Path,
):
    img_set = _make_synthetic_image_set(tmp_path / "legacy")
    session_cfg = make_config(max_cytoplasm_distance_px=1.0)
    res = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, make_config()))
    session_path = tmp_path / "legacy.json"
    save_session(
        SessionData(root_dir=str(tmp_path), config=session_cfg, results=[res]),
        session_path,
        TCRUZI_PROFILE,
    )
    payload = json.loads(session_path.read_text(encoding="utf-8"))
    assert "applied_config" in payload["results"][0]["result"]
    payload["results"][0]["result"].pop("applied_config")
    session_path.write_text(json.dumps(payload), encoding="utf-8")

    loaded_session = load_session(session_path, TCRUZI_PROFILE)
    loaded = loaded_session.results[0]
    assert loaded.applied_config == session_cfg
    assert loaded.applied_config is not loaded_session.config
    assert not any(
        CONFIG_SCHEMA.changed_stages(
            loaded.applied_config, session_cfg
        ).values()
    )

    loaded.recompute_association(loaded.applied_config)
    expected = analyze_image_set(img_set, TCRUZI_PROFILE, session_cfg)
    assert loaded.stats.to_dict() == expected.stats.to_dict()


def test_gui_offscreen_smoke(tmp_path: Path):
    real_settings = QSettings("Biocounter", "Biocounter")
    real_theme_before = real_settings.value("theme")
    app = QApplication.instance() or QApplication([])
    data_dir = _lab_data_dir()
    if data_dir.exists():
        sets = discover_image_sets(data_dir)
        sample = next(s for s in sets if s.sample_id == "MOI10/New/4hpi_2")
        root_str = str(data_dir)
    else:
        sample = _make_synthetic_image_set(tmp_path / "synth_gui")
        root_str = str(tmp_path / "synth_gui")

    res = wrap_result(analyze_image_set(sample, TCRUZI_PROFILE, make_config()))
    sess = SessionData(root_dir=root_str, config=make_config(), results=[res])

    temp_settings = QSettings(str(tmp_path / "gui_settings.ini"), QSettings.IniFormat)
    win = BiocounterMainWindow(
        settings=temp_settings,
        autosave_dir=tmp_path / "autosave",
        profile=TCRUZI_PROFILE,
        discover_fn=discover_image_sets,
    )
    autosave_target = tmp_path / "autosave_test.json"
    autosave_sidecar = autosave_target.with_name("autosave_test.autosave.json")

    def click_visible(name: str) -> None:
        button = next(
            (b for b in win.findChildren(QPushButton, name) if b.isVisible()), None
        )
        assert button is not None, f"visible radial control {name!r} not found"
        QTest.mouseClick(button, Qt.LeftButton)
        app.processEvents()

    def scene_click(x: float, y: float, *, button=Qt.LeftButton, modifier=Qt.NoModifier) -> None:
        canvas = win.editor.canvas
        pos = canvas.mapFromScene(QPointF(float(x), float(y)))
        QTest.mouseClick(canvas.viewport(), button, modifier, pos)
        app.processEvents()

    try:
        win.resize(1400, 900)
        win.show()
        app.processEvents()
        win._load_session_object(sess, session_path=autosave_target, dirty=True)
        app.processEvents()

        editor = win.editor
        canvas = editor.canvas
        assert win.list_images.count() == 1
        assert editor.current_result() is res
        assert res.sample_id in editor.lbl_field.text()
        assert res.condition in editor.lbl_field.text()
        assert res.field_label in editor.lbl_field.text()
        assert int(win.lbl_cel_tot.text()) == res.stats.n_cells_total
        assert win.lbl_queue.text() == "Images (0 / 1 reviewed)"

        auto_btn = win.findChild(QPushButton, "review_auto")
        assert auto_btn is not None
        if auto_btn.isChecked():
            QTest.mouseClick(auto_btn, Qt.LeftButton)
            app.processEvents()

        # Displayed channels are real pixmaps and switching channels updates them.
        px_items = [
            item
            for item in canvas.scene().items()
            if isinstance(item, QGraphicsPixmapItem) and item.isVisible()
        ]
        assert px_items and not px_items[0].pixmap().isNull()
        combined_key = px_items[0].pixmap().cacheKey()
        assert (
            editor.cmb_channel.currentText() == "Combinado"
            and canvas.scope == "combined"
        )
        assert np.array_equal(
            editor._channels["combined"],
            make_merged_rgb(editor._channels["ch1"], editor._channels["ch2"]),
        )

        editor.cmb_channel.setCurrentIndex(editor.cmb_channel.findData("ch1"))
        app.processEvents()
        assert canvas.scope == "ch1"
        assert editor.cmb_channel.currentText() == "Nuclei (CH1)"
        assert px_items[0].pixmap().cacheKey() != combined_key

        editor.cmb_channel.setCurrentIndex(editor.cmb_channel.findData("ch2"))
        app.processEvents()
        assert canvas.scope == "ch2"
        assert editor.cmb_channel.currentText() == "Parasites (CH2)"
        ch2_key = px_items[0].pixmap().cacheKey()

        editor.cmb_channel.setCurrentIndex(
            editor.cmb_channel.findData("combined")
        )
        app.processEvents()
        assert canvas.scope == "combined"
        assert px_items[0].pixmap().cacheKey() != ch2_key

        # Fit keeps the image inside the viewport; 1:1 resets to unit scale.
        editor.fit_view()
        app.processEvents()
        viewport_rect = QRectF(canvas.viewport().rect())
        mapped = QRectF(
            canvas.mapFromScene(px_items[0].sceneBoundingRect()).boundingRect()
        )
        # Qt QRect/QGraphicsView rounding can overshoot by a pixel; tolerate a
        # small outward margin on the viewport, never an expanded mapped rect.
        assert viewport_rect.adjusted(-2.0, -2.0, 2.0, 2.0).contains(mapped)
        editor.one_to_one()
        app.processEvents()
        assert canvas.transform().m11() == pytest.approx(1.0)

        # Real click selection updates the shared editor selection state and label.
        nucleus = res.nuclei[0]
        scene_click(nucleus.x, nucleus.y, modifier=Qt.ShiftModifier)
        if next(
            (b for b in win.findChildren(QPushButton, "review_radial_choose_nucleus") if b.isVisible()),
            None,
        ):
            click_visible("review_radial_choose_nucleus")
        assert canvas.selection == ("nucleus", nucleus.id)
        assert f"Nucleus #{nucleus.id}" in editor.lbl_selection.text()

        # Mark reviewed, then perform a real radial edit and verify the review-aware
        # queue/count panels and undo restore both the stats and reviewed state.
        win.chk_reviewed.setChecked(True)
        app.processEvents()
        assert res.reviewed is True
        assert win.lbl_queue.text() == "Images (1 / 1 reviewed)"
        assert win.list_images.item(0).text().startswith("✓")

        parasites = [p for p in res.parasites if not p.count_state]
        assert parasites, "expected at least one counted parasite in the sample field"
        parasite = next(
            (p for p in parasites if p.kind != "extracellular"), parasites[0]
        )
        old_state = parasite.count_state
        old_stats = res.stats.to_dict()

        scene_click(parasite.x, parasite.y, button=Qt.RightButton)
        if next(
            (b for b in win.findChildren(QPushButton, "review_radial_choose_parasite") if b.isVisible()),
            None,
        ):
            click_visible("review_radial_choose_parasite")
        assert canvas.selection == ("parasite", parasite.id)
        click_visible("review_radial_discard")
        assert res.reviewed is False
        assert res.review_state is not None and res.review_state.pending_edits >= 1
        assert next(p for p in res.parasites if p.id == parasite.id).count_state != old_state
        assert res.stats.to_dict() != old_stats
        assert win.lbl_queue.text() == "Images (0 / 1 reviewed)"
        assert win.list_images.item(0).text().startswith("○")
        assert int(win.lbl_par_tot.text()) == res.stats.n_total_parasites
        assert int(win.lbl_extra.text()) == res.stats.n_extracellular

        QTest.mouseClick(editor.btn_undo, Qt.LeftButton)
        app.processEvents()
        assert next(p for p in res.parasites if p.id == parasite.id).count_state == old_state
        assert res.stats.to_dict() == old_stats
        assert res.reviewed is True
        assert win.lbl_queue.text() == "Images (1 / 1 reviewed)"
        assert win.list_images.item(0).text().startswith("✓")

        # Named-session autosave writes the sidecar (not the named file) and the
        # saved labels/reviewed state roundtrip through SessionData.
        assert win._autosave_timer.interval() == 10 * 60 * 1000
        saved = win._on_autosave()
        assert saved == autosave_sidecar
        assert autosave_sidecar.exists()
        assert not autosave_target.exists()
        loaded = load_session(autosave_sidecar, TCRUZI_PROFILE)
        loaded_res = loaded.results[0]
        assert loaded_res.sample_id == res.sample_id
        assert loaded_res.condition == res.condition
        assert loaded_res.field_label == res.field_label
        assert loaded_res.reviewed is True
        assert loaded_res.stats.n_cells_total == res.stats.n_cells_total
        assert int(win.lbl_cel_tot.text()) == loaded_res.stats.n_cells_total

        # Test light/dark theme toggle through isolated settings only
        initial_theme = win._theme
        win._on_toggle_theme()
        assert win._theme != initial_theme
        win._on_toggle_theme()
        assert win._theme == initial_theme
        temp_settings.sync()
        assert (tmp_path / "gui_settings.ini").exists()
    finally:
        win._dirty = False
        win.close()
        app.processEvents()

    assert real_settings.value("theme") == real_theme_before
