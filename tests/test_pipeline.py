"""Unit & smoke tests for the Trypanosoma cruzi counting pipeline."""

from __future__ import annotations

from pathlib import Path
import numpy as np

from cruzi_counter.associate import associate_parasites_to_cells
from cruzi_counter.config import DetectionConfig
from cruzi_counter.export_excel import export_to_excel
from cruzi_counter.io_utils import discover_image_sets, load_rgb_image
from cruzi_counter.nuclei import NucleusDetection, segment_nuclei
from cruzi_counter.parasites import ParasiteDetection, detect_parasites
from cruzi_counter.pipeline import ImageAnalysisResult, SessionData, analyze_image_set


def test_discover_image_sets_handles_messy_names():
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if not data_dir.exists():
        return
    sets = discover_image_sets(data_dir)
    # 2 MOIs x 2 (New/Old) x 2 (4hpi/24hpi) x 15 fields = 120
    assert len(sets) == 120
    sample_ids = {s.sample_id for s in sets}
    assert "MOI10/New/24hpi_11" in sample_ids  # normalized from 24_11
    assert "MOI20/New/24hpi_3" in sample_ids   # normalized from 24hì_3
    assert "MOI20/Old/24hpi_1" in sample_ids   # discovered inside timestamp subfolder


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

    cfg = DetectionConfig()
    nuclei, labels = segment_nuclei(ch1, cfg)
    assert len(nuclei) == 2  # border nucleus excluded

    parasites = detect_parasites(ch2, cfg)
    assert len(parasites) == 2
    kinds = sorted(p.kind for p in parasites)
    assert kinds == ["amastigote", "trypomastigote"]

    stats = associate_parasites_to_cells(nuclei, parasites, cfg, nuclei_labels=labels)
    assert stats.n_cells_total == 2
    assert stats.n_cells_1_ama == 1
    assert stats.n_cells_2plus_ama == 0
    assert stats.n_cells_uninfected == 1
    assert stats.n_amas == 1
    assert stats.n_tripos == 1


def _make_synthetic_image_set(tmp_path: Path):
    """Create a synthetic CH1/CH2 TIFF pair on disk so tests run with or without lab data/."""
    from PIL import Image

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
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if data_dir.exists():
        sets = discover_image_sets(data_dir)
        sample = next(s for s in sets if s.sample_id == "MOI10/New/4hpi_2")
        root_str = str(data_dir)
    else:
        sample = _make_synthetic_image_set(tmp_path / "synth")
        root_str = str(tmp_path / "synth")

    cfg = DetectionConfig()
    res = analyze_image_set(sample, cfg)
    session = SessionData(root_dir=root_str, config=cfg, results=[res])

    sess_path = tmp_path / "session.json"
    session.save(sess_path)
    loaded = SessionData.load(sess_path)
    assert len(loaded.results) == 1
    assert loaded.results[0].stats.n_cells_total == res.stats.n_cells_total
    assert loaded.results[0].stats.n_amas == res.stats.n_amas

    xlsx_path = tmp_path / "out.xlsx"
    export_to_excel(loaded.results, xlsx_path, embed_images=True)
    assert xlsx_path.exists() and xlsx_path.stat().st_size > 5_000


def test_gui_offscreen_smoke(tmp_path: Path):
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication
    from cruzi_counter.gui import CruziMainWindow

    app = QApplication.instance() or QApplication([])
    data_dir = Path(__file__).resolve().parent.parent / "data"
    if data_dir.exists():
        sets = discover_image_sets(data_dir)
        sample = next(s for s in sets if s.sample_id == "MOI10/New/4hpi_2")
        root_str = str(data_dir)
    else:
        sample = _make_synthetic_image_set(tmp_path / "synth_gui")
        root_str = str(tmp_path / "synth_gui")

    res = analyze_image_set(sample, DetectionConfig())
    sess = SessionData(root_dir=root_str, config=DetectionConfig(), results=[res])

    win = CruziMainWindow()
    win._load_session_object(sess)
    assert win.list_images.count() == 1
    assert int(win.lbl_cel_tot.text()) == res.stats.n_cells_total

    # Simulate clicking first parasite to cycle kind, then undo
    if res.parasites:
        p0 = res.parasites[0]
        old_kind = p0.kind
        win._on_canvas_left_click(p0.x, p0.y)
        assert p0.kind != old_kind
        win._on_undo()
        assert win._current_result().parasites[0].kind == old_kind

    win.close()
    app.processEvents()
