"""CH1/CH2/CH4 isolation through the real ``analyze_image_set`` pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from _config_helpers import make_config
from biocounter.core.models import ImageSet
from biocounter.core.storage import (
    image_set_from_dict,
    image_set_to_dict,
    result_to_dict,
)
from biocounter.core.api import analyze_image_set
from biocounter.profiles.tcruzi.io import discover_image_sets
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from tests._field_helpers import wrap_result

HEIGHT, WIDTH = 300, 400


def _blank() -> np.ndarray:
    return np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)


def _disc(img: np.ndarray, cx: int, cy: int, radius: int, channel: int, value: int) -> None:
    yy, xx = np.ogrid[:HEIGHT, :WIDTH]
    img[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2, channel] = value


def _ch1(cells: list[tuple[int, int]]) -> np.ndarray:
    img = _blank()
    for cx, cy in cells:
        _disc(img, cx, cy, 25, 2, 180)
    return img


def _ch2(with_trypo: bool) -> np.ndarray:
    img = _blank()
    _disc(img, 155, 150, 5, 1, 200)
    if with_trypo:
        _disc(img, 280, 210, 5, 1, 200)
        img[209:212, 280:322, 1] = 90
    return img


def _ch4_decoy() -> np.ndarray:
    img = _blank()
    _disc(img, 60, 240, 25, 2, 220)
    _disc(img, 350, 60, 5, 1, 230)
    return img


def _write(path: Path, img: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(img).save(path)


def _nuclei(res) -> list[tuple[float, float]]:
    return [(round(float(n.x), 6), round(float(n.y), 6)) for n in res.nuclei]


def _parasites(res) -> list[tuple[str, float, float]]:
    return [(p.kind, round(float(p.x), 6), round(float(p.y), 6)) for p in res.parasites]


def test_analyze_image_set_isolates_ch1_ch2_and_ch4_metadata(tmp_path: Path):
    root = tmp_path / "MOI10" / "New"
    folder = root / "4hpi_1"
    ch1_path, ch2_path, ch4_path = (
        folder / "4hpi_1_CH1.tif",
        folder / "4hpi_1_CH2.tif",
        folder / "4hpi_1_CH4.tif",
    )
    base_ch1, base_ch2, decoy_ch4 = (
        _ch1([(120, 150), (280, 150)]),
        _ch2(with_trypo=True),
        _ch4_decoy(),
    )
    for path, img in ((ch1_path, base_ch1), (ch2_path, base_ch2), (ch4_path, decoy_ch4)):
        _write(path, img)
    sets = discover_image_sets(root)
    assert len(sets) == 1
    img_set = sets[0]
    assert "ch4" not in img_set.channels
    cfg = make_config()

    base = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    assert base.nuclei and base.parasites
    assert base.ch1_path == ch1_path and base.ch2_path == ch2_path
    base_nuclei, base_parasites = _nuclei(base), _parasites(base)
    assert base_nuclei and base_parasites

    # Same CH2 file, CH1 replaced: nuclei move, parasite detections are unchanged.
    _write(ch1_path, _ch1([(120, 220), (280, 220)]))
    moved_ch1 = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    assert moved_ch1.nuclei and moved_ch1.parasites
    assert _nuclei(moved_ch1) != base_nuclei
    assert _parasites(moved_ch1) == base_parasites

    # Restore CH1, replace CH2: nuclei are unchanged, parasites change and stay non-empty.
    _write(ch1_path, base_ch1)
    _write(ch2_path, _ch2(with_trypo=False))
    reduced_ch2 = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    assert reduced_ch2.nuclei and reduced_ch2.parasites
    assert _nuclei(reduced_ch2) == base_nuclei
    assert _parasites(reduced_ch2) != base_parasites
    assert {kind for kind, _, _ in _parasites(reduced_ch2)} == {"amastigote"}

    # Restore both; swap CH4 blank/composite: CH4 is ignored, so no result,
    # detection position, or statistic may change.
    _write(ch2_path, base_ch2)
    _write(ch4_path, _blank())
    blank_ch4 = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    composite = np.clip(
        decoy_ch4.astype(np.int16) + base_ch1.astype(np.int16) + base_ch2.astype(np.int16),
        0,
        255,
    ).astype(np.uint8)
    _write(ch4_path, composite)
    composite_ch4 = wrap_result(analyze_image_set(img_set, TCRUZI_PROFILE, cfg))
    for result in (blank_ch4, composite_ch4):
        assert "ch4" not in result.result.image_set.channels
        assert _nuclei(result) == base_nuclei
        assert _parasites(result) == base_parasites
        assert result.stats.to_dict() == base.stats.to_dict()
    blank_payload = result_to_dict(blank_ch4.result)
    composite_payload = result_to_dict(composite_ch4.result)
    for result_payload in (blank_payload, composite_payload):
        result_payload.pop("diagnostics")
    assert blank_payload == composite_payload


def test_image_set_storage_drops_legacy_ch4_channel(tmp_path: Path):
    image_set = ImageSet(
        sample_id="legacy-ch4",
        metadata={},
        channels={
            "ch1": tmp_path / "CH1.tif",
            "ch2": tmp_path / "CH2.tif",
            "ch4": tmp_path / "CH4.tif",
        },
    )
    data = image_set_to_dict(image_set)
    assert set(data["channels"]) == {"ch1", "ch2"}

    data["channels"]["ch4"] = "legacy_CH4.tif"
    loaded = image_set_from_dict(data)
    assert set(loaded.channels) == {"ch1", "ch2"}
