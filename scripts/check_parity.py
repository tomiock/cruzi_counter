"""Deterministic parity harness for biocounter.

Compares canonical numeric snapshots and a semantic Excel workbook snapshot
against versioned JSON baselines.  Run from the repository root:

    python scripts/check_parity.py
    python scripts/check_parity.py --update-baseline
    python scripts/check_parity.py --real-data C:/path/to/keyence_moi
    python scripts/check_parity.py --real-data C:/path/to/standardized --update-baseline
"""

from __future__ import annotations

import argparse
from dataclasses import fields as dataclass_fields
import hashlib
import json
import math
import os
import posixpath
import re
import sys
import tempfile
import zipfile
from io import BytesIO
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

import numpy as np
import openpyxl
from openpyxl.utils import get_column_letter
from PIL import Image

from biocounter.composition.registry import get_profile
from biocounter.core.api import (
    ConfigValues,
    FieldStats,
    HostObject,
    ImageSet,
    TargetObject,
    analyze_image_set,
)
from biocounter.review.api import ReviewedField, ReviewState, export_to_excel

TCRUZI_PROFILE = get_profile()
DEFAULT_CONFIG = ConfigValues.defaults(TCRUZI_PROFILE.config_schema)


def _analyze_field(image_set: ImageSet, config: ConfigValues) -> ReviewedField:
    result = analyze_image_set(image_set, TCRUZI_PROFILE, config)
    state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.targets)
    field = ReviewedField(result, state, reviewed=False)
    if result.host_labels is None:
        field.ensure_host_labels(config)
    return field


SCHEMA_VERSION = 2
_DEFAULT_GOLDENS_DIR = _REPO_ROOT / "tests" / "parity" / "goldens"
_REAL_FIELDS = (
    "MOI10/Old/4hpi/4hpi_1",
    "MOI10/Old/4hpi/4hpi_2",
    "MOI20/Old/24hpi/24hpi_1",
)
_MAX_DIFFS = 25


class ParityError(Exception):
    """User-facing input, fixture, or baseline error (exit code 2)."""


# ---------------------------------------------------------------------------
# Canonical JSON helpers
# ---------------------------------------------------------------------------


def _json_safe(value: Any) -> Any:
    if isinstance(value, np.generic):
        value = value.item()
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ParityError(f"Non-finite numeric value in canonical snapshot: {value!r}")
        return value
    if isinstance(value, dict):
        return {
            str(key): _json_safe(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    raise ParityError(f"Unsupported value type in canonical snapshot: {type(value).__name__}")


def _canon_dataclass(obj: Any) -> dict:
    return _json_safe(
        {field.name: getattr(obj, field.name) for field in dataclass_fields(obj)}
    )


def _canon_stats(obj: Any) -> dict:
    if isinstance(obj, FieldStats):
        flat = dict(obj.values)
        flat["per_cell_ama_counts"] = {
            str(key): value for key, value in obj.per_host_counts.items()
        }
        return _json_safe(flat)
    return _canon_dataclass(obj)


def _canon_host(obj: Any) -> dict:
    if not isinstance(obj, HostObject):
        return _canon_dataclass(obj)
    return _json_safe(
        {
            "id": obj.id,
            "x": obj.geometry.x,
            "y": obj.geometry.y,
            "area": obj.geometry.area,
            "equiv_radius": obj.equiv_radius,
            "solidity": obj.geometry.solidity,
            "mean_intensity": obj.mean_intensity,
            "contour_xy": obj.geometry.contour_xy,
            "touches_border": bool(obj.touches_border),
            "border_state": obj.border_state,
            "manual": bool(obj.manual),
            "membrane_unknown": obj.membrane_unknown,
            "border_uncertain_reason": obj.uncertainty_reason,
        }
    )


def _canon_target(obj: Any) -> dict:
    if not isinstance(obj, TargetObject):
        return _canon_dataclass(obj)
    return _json_safe(
        {
            "id": obj.id,
            "x": obj.geometry.x,
            "y": obj.geometry.y,
            "kind": obj.class_id,
            "flagellated": bool(obj.flagellated),
            "core_area": obj.geometry.area,
            "peak_intensity": obj.peak_intensity,
            "tail_length": float(obj.measurements.get("tail_length", 0.0)),
            "aspect_ratio": float(obj.measurements.get("aspect_ratio", 0.0)),
            "solidity": obj.geometry.solidity,
            "in_cluster": bool(obj.measurements.get("in_cluster", 0.0)),
            "assigned_cell_id": obj.host_id,
            "distance_to_nucleus": obj.distance_to_host,
            "uncertain": bool(obj.uncertain),
            "manual": bool(obj.manual),
            "count_state": obj.count_state,
            "border_uncertain_reason": obj.uncertainty_reason,
            "membrane_unknown": obj.membrane_unknown,
        }
    )


def _labels_digest(result: ReviewedField) -> dict | None:
    cfg = result.applied_config if result.applied_config is not None else DEFAULT_CONFIG
    labels = result.ensure_nuclei_labels(cfg)
    if labels is None:
        return None
    arr = np.ascontiguousarray(labels, dtype="<i4")
    return {
        "shape": [int(arr.shape[0]), int(arr.shape[1])],
        "dtype": "int32",
        "sha256": hashlib.sha256(arr.tobytes(order="C")).hexdigest(),
    }


def _canonical_result(result: ReviewedField) -> dict:
    payload = {
        "metadata": {
            "sample_id": result.sample_id,
            "condition": result.condition,
            "field_label": result.field_label,
            "field_number": int(result.field_number),
            "timepoint": result.timepoint,
        },
        "nuclei": [_canon_host(n) for n in result.nuclei],
        "border_nuclei": [_canon_host(n) for n in result.border_nuclei],
        "parasites": [_canon_target(p) for p in result.parasites],
        "stats": _canon_stats(result.stats),
        "reviewed": bool(result.reviewed),
        "r_mem_px": float(result.r_mem_px),
        "reference_info": _json_safe(dict(result.reference_info)),
        "border_eval_state": str(result.border_eval_state),
        "membrane_unknown": bool(result.membrane_unknown),
        "border_warning": result.border_warning,
        "image_width": int(result.image_width),
        "image_height": int(result.image_height),
        "applied_config": _json_safe(result.applied_config.to_dict())
        if result.applied_config is not None
        else None,
        "nuclei_labels": _labels_digest(result),
    }
    if result.review_state is not None and not result.review_state.is_empty():
        policy = TCRUZI_PROFILE.review_policy
        payload["review_state"] = _json_safe(
            policy.to_legacy_review_payload(result.review_state.to_dict())
        )
    return payload


def _pdump(value: Any) -> str:
    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False)


def _write_json_atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = _pdump(payload) + "\n"
    tmp = path.with_name(path.name + ".tmp")
    try:
        tmp.write_text(text, encoding="utf-8")
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


# ---------------------------------------------------------------------------
# Deterministic synthetic fixtures
# ---------------------------------------------------------------------------


def _blank(height: int, width: int) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def _paint_disk(
    image: np.ndarray,
    cx: float,
    cy: float,
    radius: float,
    channel: int = 2,
    value: int = 180,
) -> None:
    height, width = image.shape[:2]
    yy, xx = np.ogrid[:height, :width]
    image[(xx - cx) ** 2 + (yy - cy) ** 2 <= radius * radius, channel] = value


def _paint_tail(
    image: np.ndarray,
    row_start: int,
    row_end: int,
    col_start: int,
    col_end: int,
    channel: int = 1,
    value: int = 90,
) -> None:
    image[row_start:row_end, col_start:col_end, channel] = value


def _write_tiff(path: Path, image: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)
    return path


def _sparse_mixed_arrays() -> tuple[np.ndarray, np.ndarray]:
    ch1 = _blank(300, 400)
    ch2 = _blank(300, 400)
    _paint_disk(ch1, 120, 150, 15, channel=2, value=180)
    _paint_disk(ch1, 280, 150, 25, channel=2, value=180)
    _paint_disk(ch2, 155, 150, 5, channel=1, value=200)
    _paint_disk(ch2, 280, 210, 5, channel=1, value=200)
    _paint_tail(ch2, 209, 212, 280, 322, channel=1, value=90)
    return ch1, ch2


def _dense_border_arrays() -> tuple[np.ndarray, np.ndarray]:
    ch1 = _blank(300, 420)
    ch2 = _blank(300, 420)
    _paint_disk(ch1, 10, 150, 25, channel=2, value=180)  # clipped border nucleus
    _paint_disk(ch1, 240, 150, 25, channel=2, value=180)  # interior nucleus
    _paint_disk(ch2, 48, 150, 5, channel=1, value=210)  # border-owned amastigote
    _paint_disk(ch2, 200, 130, 5, channel=1, value=210)  # 2+ amas on interior cell
    _paint_disk(ch2, 205, 175, 5, channel=1, value=210)
    _paint_disk(ch2, 260, 240, 5, channel=1, value=200)  # flagellated trypomastigote
    _paint_tail(ch2, 239, 242, 260, 302, channel=1, value=90)
    return ch1, ch2


def _empty_ch4_arrays() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ch1 = _blank(80, 100)
    ch2 = _blank(80, 100)
    ch4 = _blank(80, 100)
    ch4[:, :, 0] = 220
    ch4[0, 0, 1] = 200
    return ch1, ch2, ch4


def _review_scene_arrays() -> tuple[np.ndarray, np.ndarray]:
    ch1 = _blank(360, 440)
    ch2 = _blank(360, 440)
    for cx, cy in ((90, 140), (230, 140), (340, 260)):
        _paint_disk(ch1, cx, cy, 22, channel=2, value=180)
    _paint_disk(ch2, 125, 140, 5, channel=1, value=210)
    _paint_disk(ch2, 265, 140, 5, channel=1, value=210)
    _paint_disk(ch2, 345, 220, 5, channel=1, value=210)
    _paint_disk(ch2, 230, 250, 5, channel=1, value=200)
    _paint_tail(ch2, 249, 252, 230, 272, channel=1, value=90)
    return ch1, ch2


def _build_fixtures(root: Path) -> dict[str, dict[str, Path]]:
    fixtures: dict[str, dict[str, Path]] = {}
    for name, arrays in (
        ("sparse_mixed", _sparse_mixed_arrays()),
        ("dense_border", _dense_border_arrays()),
        ("review_scene", _review_scene_arrays()),
    ):
        folder = root / name
        fixtures[name] = {
            "ch1": _write_tiff(folder / "CH1.tif", arrays[0]),
            "ch2": _write_tiff(folder / "CH2.tif", arrays[1]),
        }
    ch1, ch2, ch4 = _empty_ch4_arrays()
    folder = root / "empty_ch4"
    fixtures["empty_ch4"] = {
        "ch1": _write_tiff(folder / "CH1.tif", ch1),
        "ch2": _write_tiff(folder / "CH2.tif", ch2),
        "ch4": _write_tiff(folder / "CH4.tif", ch4),
    }
    return fixtures


def _image_set(
    fixtures: dict[str, dict[str, Path]],
    fixture: str,
    *,
    sample_id: str,
    condition: str,
    field_label: str,
    field_number: int,
    timepoint: str,
) -> ImageSet:
    paths = fixtures[fixture]
    channels = {"ch1": paths["ch1"], "ch2": paths["ch2"]}
    if paths.get("ch4") is not None:
        channels["ch4"] = paths["ch4"]
    return ImageSet(
        sample_id=sample_id,
        metadata={
            "condition": condition,
            "field_label": field_label,
            "field_number": field_number,
            "timepoint": timepoint,
        },
        channels=channels,
    )


_REVIEW_EDITS = (
    ("exclude", ("nucleus", 1), None),
    ("discard", ("nucleus", 2), None),
    ("discard", ("parasite", 3), None),
    ("add_amastigote", None, (360, 270)),
    ("assign", ("parasite", 5), 3),
    ("lock", ("nucleus", 3), None),
)


def _apply_review_edits(field: ReviewedField, config: ConfigValues) -> None:
    state = field.review_state
    if state is None:
        raise ParityError("Reviewed field has no review state")
    for command, selection, payload in _REVIEW_EDITS:
        state.apply(field, command, selection, payload)
    state.recalculate(field, config)
    field.reviewed = True


# ---------------------------------------------------------------------------
# Excel semantic snapshot
# ---------------------------------------------------------------------------

_A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
_R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"


def _style_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ParityError(f"Non-finite style float: {value!r}")
        return value
    if isinstance(value, (list, tuple)):
        return [_style_value(item) for item in value]
    if hasattr(value, "__dict__"):
        return {
            key: _style_value(item)
            for key, item in sorted(vars(value).items())
        }
    return str(value)


def _cell_style(cell: Any) -> dict:
    return {
        "font": _style_value(cell.font),
        "fill": _style_value(cell.fill),
        "border": _style_value(cell.border),
        "alignment": _style_value(cell.alignment),
        "protection": _style_value(cell.protection),
    }


def _rels_map(archive: zipfile.ZipFile, rels_path: str) -> dict[str, str]:
    if rels_path not in archive.namelist():
        return {}
    root = ET.fromstring(archive.read(rels_path))
    return {
        rel.attrib["Id"]: rel.attrib["Target"]
        for rel in root
        if "Id" in rel.attrib and "Target" in rel.attrib
    }


def _resolve_part(base_part: str, target: str) -> str:
    if target.startswith("/"):
        return target.lstrip("/")
    return posixpath.normpath(posixpath.join(posixpath.dirname(base_part), target))


def _local_name(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _sheet_name_to_part(archive: zipfile.ZipFile) -> dict[str, str]:
    wb_root = ET.fromstring(archive.read("xl/workbook.xml"))
    wb_rels = _rels_map(archive, "xl/_rels/workbook.xml.rels")
    mapping: dict[str, str] = {}
    for sheet in wb_root.iter():
        if _local_name(sheet.tag) != "sheet":
            continue
        rid = sheet.attrib.get(f"{{{_R_NS}}}id")
        target = wb_rels.get(rid)
        if target is not None:
            mapping[sheet.attrib["name"]] = _resolve_part("xl/workbook.xml", target)
    return mapping


def _sheet_images(
    archive: zipfile.ZipFile, sheet_part: str, sheet_rels: dict[str, str]
) -> list[dict]:
    sheet_root = ET.fromstring(archive.read(sheet_part))
    drawing_ids = []
    for element in sheet_root.iter():
        if _local_name(element.tag) == "drawing":
            rid = element.attrib.get(f"{{{_R_NS}}}id")
            if rid:
                drawing_ids.append(rid)

    images: list[dict] = []
    for drawing_rid in drawing_ids:
        drawing_target = sheet_rels.get(drawing_rid)
        if drawing_target is None:
            continue
        drawing_part = _resolve_part(sheet_part, drawing_target)
        drawing_rels_path = posixpath.join(
            posixpath.dirname(drawing_part),
            "_rels",
            posixpath.basename(drawing_part) + ".rels",
        )
        drawing_rels = _rels_map(archive, drawing_rels_path)
        drawing_root = ET.fromstring(archive.read(drawing_part))
        for anchor in drawing_root:
            anchor_type = _local_name(anchor.tag)
            if anchor_type not in ("oneCellAnchor", "twoCellAnchor", "absoluteAnchor"):
                continue
            from_info = None
            ext_info = None
            blip_rid = None
            for child in anchor.iter():
                local = _local_name(child.tag)
                if local == "from" and from_info is None:
                    values = {
                        _local_name(item.tag): int(item.text or 0)
                        for item in child
                    }
                    from_info = {
                        "col": values.get("col", 0),
                        "col_off": values.get("colOff", 0),
                        "row": values.get("row", 0),
                        "row_off": values.get("rowOff", 0),
                    }
                elif local == "ext" and ext_info is None:
                    ext_info = {
                        "cx": int(child.attrib.get("cx", 0)),
                        "cy": int(child.attrib.get("cy", 0)),
                    }
                elif local == "blip" and blip_rid is None:
                    blip_rid = child.attrib.get(f"{{{_R_NS}}}embed")
            if blip_rid is None:
                continue
            media_target = drawing_rels.get(blip_rid)
            if media_target is None:
                raise ParityError(
                    f"Embedded image relationship {blip_rid!r} missing from {drawing_part}"
                )
            media_part = _resolve_part(drawing_part, media_target)
            try:
                raw = archive.read(media_part)
            except KeyError as exc:
                raise ParityError(f"Embedded media part missing: {media_part}") from exc
            with Image.open(BytesIO(raw)) as image:
                image.load()
                width, height = image.size
                pixel_sha = hashlib.sha256(image.convert("RGB").tobytes()).hexdigest()
            if from_info is None:
                raise ParityError(f"Image anchor without <from> in {drawing_part}")
            images.append(
                {
                    "anchor_type": anchor_type,
                    "anchor_cell": f"{get_column_letter(from_info['col'] + 1)}{from_info['row'] + 1}",
                    "col": from_info["col"],
                    "col_off": from_info["col_off"],
                    "row": from_info["row"],
                    "row_off": from_info["row_off"],
                    "display_ext": ext_info,
                    "pixel_width": int(width),
                    "pixel_height": int(height),
                    "pixel_sha256": pixel_sha,
                }
            )
    return images


def _sheet_snapshot(
    ws: Any, archive: zipfile.ZipFile, sheet_part: str
) -> dict:
    max_row = int(ws.max_row or 0)
    max_col = int(ws.max_column or 0)
    cells: dict[str, dict] = {}
    if max_row > 0 and max_col > 0:
        for row in ws.iter_rows(min_row=1, max_row=max_row, min_col=1, max_col=max_col):
            for cell in row:
                has_style = bool(getattr(cell, "has_style", False))
                if cell.value is None and not has_style:
                    continue
                value = _json_safe(cell.value)
                data_type = str(cell.data_type)
                cells[cell.coordinate] = {
                    "value": value,
                    "formula": value if data_type == "f" else None,
                    "data_type": data_type,
                    "quotePrefix": bool(cell.quotePrefix),
                    "number_format": str(cell.number_format),
                    **_cell_style(cell),
                }

    column_dimensions = {}
    for key in sorted(ws.column_dimensions):
        dim = ws.column_dimensions[key]
        column_dimensions[str(key)] = {
            "width": float(dim.width) if dim.width is not None else None,
            "bestFit": bool(dim.bestFit),
            "hidden": bool(dim.hidden),
            "collapsed": bool(dim.collapsed),
            "outlineLevel": int(dim.outlineLevel),
            "min": dim.min,
            "max": dim.max,
        }

    row_dimensions = {}
    for key in sorted(ws.row_dimensions):
        dim = ws.row_dimensions[key]
        row_dimensions[str(int(key))] = {
            "height": float(dim.ht) if dim.ht is not None else None,
            "thickBot": bool(dim.thickBot),
            "thickTop": bool(dim.thickTop),
            "hidden": bool(dim.hidden),
            "collapsed": bool(dim.collapsed),
            "outlineLevel": int(dim.outlineLevel),
        }

    sheet_rels_path = posixpath.join(
        posixpath.dirname(sheet_part),
        "_rels",
        posixpath.basename(sheet_part) + ".rels",
    )
    sheet_rels = _rels_map(archive, sheet_rels_path)
    images = _sheet_images(archive, sheet_part, sheet_rels)
    return {
        "name": str(ws.title),
        "dimensions": str(ws.calculate_dimension()),
        "cells": cells,
        "merged_ranges": sorted(str(rng) for rng in ws.merged_cells.ranges),
        "column_dimensions": column_dimensions,
        "row_dimensions": row_dimensions,
        "images": {"count": len(images), "anchors": images},
    }


def _workbook_snapshot(xlsx_path: Path) -> dict:
    workbook = openpyxl.load_workbook(xlsx_path, data_only=False)
    try:
        with zipfile.ZipFile(xlsx_path) as archive:
            sheet_parts = _sheet_name_to_part(archive)
            sheets = []
            for name in workbook.sheetnames:
                part = sheet_parts.get(name)
                if part is None:
                    raise ParityError(f"Sheet {name!r} has no worksheet part in workbook")
                sheets.append(_sheet_snapshot(workbook[name], archive, part))
        return {"sheets": sheets}
    finally:
        workbook.close()


def _verify_workbook_snapshot(snapshot: dict) -> None:
    sheets = snapshot.get("sheets", [])
    names = [sheet["name"] for sheet in sheets]
    if len(sheets) < 3 or names[0] != "Summary":
        raise ParityError(
            f"Expected Summary plus >=2 condition sheets, got sheets {names!r}"
        )
    all_cells = [
        cell
        for sheet in sheets
        for cell in sheet["cells"].values()
    ]
    if not any(
        isinstance(cell["value"], str) and cell["value"].startswith("=")
        for cell in all_cells
    ):
        raise ParityError("Workbook snapshot contains no formulas")
    if not any(
        cell["font"].get("b") is True
        or cell["fill"].get("patternType") == "solid"
        for cell in all_cells
    ):
        raise ParityError("Workbook snapshot contains no styled cells")
    condition_sheets = sheets[1:]
    for sheet in condition_sheets:
        merged = set(sheet["merged_ranges"])
        if not {"B30:E30", "G30:J30"}.issubset(merged):
            raise ParityError(
                f"Condition sheet {sheet['name']!r} is missing merged image headers"
            )
        if sheet["images"]["count"] < 2:
            raise ParityError(
                f"Condition sheet {sheet['name']!r} has fewer than 2 anchored images"
            )
        for anchor in sheet["images"]["anchors"]:
            if not anchor["anchor_cell"] or anchor["display_ext"] is None:
                raise ParityError(
                    f"Condition sheet {sheet['name']!r} has an image without anchor ext"
                )
            if not anchor["pixel_sha256"] or anchor["pixel_width"] <= 0:
                raise ParityError(
                    f"Condition sheet {sheet['name']!r} has an undecodable image"
                )


def _excel_payload(results: list[ReviewedField], descriptor: dict) -> dict:
    with tempfile.TemporaryDirectory(prefix="biocounter_parity_xlsx_") as tmp_dir:
        out = export_to_excel(
            results,
            Path(tmp_dir) / "parity_workbook.xlsx",
            profile=TCRUZI_PROFILE,
            embed_images=True,
        )
        workbook = _workbook_snapshot(out)
    _verify_workbook_snapshot(workbook)
    return {"descriptor": descriptor, "workbook": workbook}


# ---------------------------------------------------------------------------
# Controlled suite
# ---------------------------------------------------------------------------


def _cfg(overrides: dict) -> ConfigValues:
    try:
        return DEFAULT_CONFIG.with_values(overrides)
    except (TypeError, ValueError) as exc:
        raise ParityError(f"Invalid synthetic fixture config: {exc}") from exc


def _controlled_case(
    case_id: str,
    descriptor: dict,
    result: ReviewedField,
) -> dict:
    return {
        "id": case_id,
        "descriptor": descriptor,
        "output": _canonical_result(result),
    }


def build_controlled_suite() -> dict:
    CH2_DISABLE_FLAGELLUM = {
        "flagellum_max_tail_length": 100.0,
        "flagellum_max_aspect_ratio": 100.0,
        "flagellum_max_major_axis": 200.0,
        "flagellum_tail_area_ratio": 100.0,
        "flagellum_min_solidity": 0.0,
        "flagellum_max_enclosing_fill": 1.0,
    }
    with tempfile.TemporaryDirectory(prefix="biocounter_parity_controlled_") as tmp_dir:
        fixtures = _build_fixtures(Path(tmp_dir))
        sparse_set = _image_set(
            fixtures,
            "sparse_mixed",
            sample_id="MOI10/New/4hpi_1",
            condition="MOI10-New-4hpi",
            field_label="N1",
            field_number=1,
            timepoint="4hpi",
        )
        dense_set = _image_set(
            fixtures,
            "dense_border",
            sample_id="MOI10/New/4hpi_2",
            condition="MOI10-New-4hpi",
            field_label="N2",
            field_number=2,
            timepoint="4hpi",
        )
        empty_set = _image_set(
            fixtures,
            "empty_ch4",
            sample_id="controlled/empty_ch4",
            condition="controlled-empty",
            field_label="N1",
            field_number=1,
            timepoint="4hpi",
        )
        review_set = _image_set(
            fixtures,
            "review_scene",
            sample_id="MOI20/Old/24hpi_1",
            condition="MOI20-Old-24hpi",
            field_label="N1",
            field_number=1,
            timepoint="24hpi",
        )

        default_cfg = DEFAULT_CONFIG
        sparse_default = _analyze_field(sparse_set, default_cfg)
        sparse_ch1_cfg = _cfg({"nuclei_min_area": 1500})
        sparse_ch1 = _analyze_field(sparse_set, sparse_ch1_cfg)
        sparse_ch2_cfg = _cfg(CH2_DISABLE_FLAGELLUM)
        sparse_ch2 = _analyze_field(sparse_set, sparse_ch2_cfg)
        dense_default = _analyze_field(dense_set, default_cfg)
        dense_policy_cfg = _cfg({"exclude_border_nuclei": False})
        dense_policy = _analyze_field(dense_set, dense_policy_cfg)
        empty_result = _analyze_field(empty_set, default_cfg)
        review_result = _analyze_field(review_set, default_cfg)
        _apply_review_edits(review_result, default_cfg)

        cases = [
            _controlled_case(
                "sparse_default",
                {
                    "fixture": "sparse_mixed",
                    "fixture_description": (
                        "300x400: 2 interior CH1 nuclei (r15, r25), 1 CH2 amastigote "
                        "near nucleus 1, 1 CH2 trypomastigote near nucleus 2"
                    ),
                    "config_overrides": {},
                    "metadata": {
                        "sample_id": "MOI10/New/4hpi_1",
                        "condition": "MOI10-New-4hpi",
                        "field_label": "N1",
                        "field_number": 1,
                        "timepoint": "4hpi",
                    },
                },
                sparse_default,
            ),
            _controlled_case(
                "sparse_ch1_config",
                {
                    "fixture": "sparse_mixed",
                    "fixture_description": "same sparse image, changed CH1 threshold",
                    "config_overrides": {"nuclei_min_area": 1500},
                    "metadata": {
                        "sample_id": "MOI10/New/4hpi_1",
                        "condition": "MOI10-New-4hpi",
                        "field_label": "N1",
                        "field_number": 1,
                        "timepoint": "4hpi",
                    },
                },
                sparse_ch1,
            ),
            _controlled_case(
                "sparse_ch2_config",
                {
                    "fixture": "sparse_mixed",
                    "fixture_description": "same sparse image, changed CH2 flagellum config",
                    "config_overrides": CH2_DISABLE_FLAGELLUM,
                    "metadata": {
                        "sample_id": "MOI10/New/4hpi_1",
                        "condition": "MOI10-New-4hpi",
                        "field_label": "N1",
                        "field_number": 1,
                        "timepoint": "4hpi",
                    },
                },
                sparse_ch2,
            ),
            _controlled_case(
                "dense_border_default",
                {
                    "fixture": "dense_border",
                    "fixture_description": (
                        "300x420: clipped left CH1 border nucleus + interior nucleus; "
                        "CH2 border-owned amastigote, 2 amastigotes on interior cell, "
                        "1 trypomastigote"
                    ),
                    "config_overrides": {},
                    "metadata": {
                        "sample_id": "MOI10/New/4hpi_2",
                        "condition": "MOI10-New-4hpi",
                        "field_label": "N2",
                        "field_number": 2,
                        "timepoint": "4hpi",
                    },
                },
                dense_default,
            ),
            _controlled_case(
                "dense_border_policy",
                {
                    "fixture": "dense_border",
                    "fixture_description": "same dense/border image, border exclusion disabled",
                    "config_overrides": {"exclude_border_nuclei": False},
                    "metadata": {
                        "sample_id": "MOI10/New/4hpi_2",
                        "condition": "MOI10-New-4hpi",
                        "field_label": "N2",
                        "field_number": 2,
                        "timepoint": "4hpi",
                    },
                },
                dense_policy,
            ),
            _controlled_case(
                "empty_ch4_edge",
                {
                    "fixture": "empty_ch4",
                    "fixture_description": (
                        "80x100 stretch with no nuclei/parasites and a pixel-drawn CH4 "
                        "(red plane 220, single green pixel at (0,0))"
                    ),
                    "config_overrides": {},
                    "metadata": {
                        "sample_id": "controlled/empty_ch4",
                        "condition": "controlled-empty",
                        "field_label": "N1",
                        "field_number": 1,
                        "timepoint": "4hpi",
                    },
                },
                empty_result,
            ),
            _controlled_case(
                "review_state",
                {
                    "fixture": "review_scene",
                    "fixture_description": (
                        "360x440: 3 CH1 nuclei; CH2 2 amastigotes on nuclei 1/2, "
                        "1 amastigote on nucleus 3, 1 trypomastigote"
                    ),
                    "config_overrides": {},
                    "edits": [
                        {"command": cmd, "selection": sel, "payload": pay}
                        for cmd, sel, pay in _REVIEW_EDITS
                    ],
                    "metadata": {
                        "sample_id": "MOI20/Old/24hpi_1",
                        "condition": "MOI20-Old-24hpi",
                        "field_label": "N1",
                        "field_number": 1,
                        "timepoint": "24hpi",
                    },
                },
                review_result,
            ),
        ]

        excel_descriptor = {
            "embed_images": True,
            "fields": [
                {
                    "fixture": "sparse_mixed",
                    "sample_id": sparse_default.sample_id,
                    "condition": sparse_default.condition,
                    "field_label": sparse_default.field_label,
                    "field_number": sparse_default.field_number,
                    "reviewed": False,
                },
                {
                    "fixture": "dense_border",
                    "sample_id": dense_default.sample_id,
                    "condition": dense_default.condition,
                    "field_label": dense_default.field_label,
                    "field_number": dense_default.field_number,
                    "reviewed": False,
                },
                {
                    "fixture": "review_scene",
                    "sample_id": review_result.sample_id,
                    "condition": review_result.condition,
                    "field_label": review_result.field_label,
                    "field_number": review_result.field_number,
                    "reviewed": True,
                    "edits": [
                        {"command": cmd, "selection": sel, "payload": pay}
                        for cmd, sel, pay in _REVIEW_EDITS
                    ],
                },
            ],
        }
        excel = _excel_payload(
            [sparse_default, dense_default, review_result], excel_descriptor
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "suite": "controlled",
        "cases": cases,
        "excel": excel,
    }


# ---------------------------------------------------------------------------
# Real suite
# ---------------------------------------------------------------------------


def _resolve_real_root(path: Path) -> Path:
    candidate = path
    direct = candidate / _REAL_FIELDS[0] / "CH1.tif"
    if direct.is_file():
        root = candidate
    else:
        nested = candidate / "images" / "keyence_moi"
        if (nested / _REAL_FIELDS[0] / "CH1.tif").is_file():
            root = nested
        else:
            raise ParityError(
                f"Real dataset root not found at {path} or {path / 'images' / 'keyence_moi'}; "
                "expected standardized keyence_moi images"
            )
    missing = [
        rel
        for rel in _REAL_FIELDS
        if not (
            (root / rel / "CH1.tif").is_file()
            and (root / rel / "CH2.tif").is_file()
        )
    ]
    if missing:
        raise ParityError(
            "Real dataset is missing required field(s): " + ", ".join(missing)
        )
    return root


def _real_image_set(root: Path, rel: str) -> ImageSet:
    field_dir = root / rel
    leaf = field_dir.name
    match = re.match(r"^(\d+)hpi_(\d+)$", leaf)
    if match is None:
        raise ParityError(f"Unexpected real field directory name: {leaf!r}")
    timepoint = f"{match.group(1)}hpi"
    field_number = int(match.group(2))
    parent_parts = list(Path(rel).parent.parts)
    cond_parts = (
        parent_parts[:-1]
        if parent_parts and parent_parts[-1].casefold() == timepoint.casefold()
        else parent_parts
    )
    condition = "-".join(cond_parts + [timepoint]) if cond_parts else timepoint
    sample_id = "/".join(cond_parts + [f"{timepoint}_{field_number}"])
    channels = {
        "ch1": field_dir / "CH1.tif",
        "ch2": field_dir / "CH2.tif",
    }
    ch4_path = field_dir / "CH4.tif"
    if ch4_path.is_file():
        channels["ch4"] = ch4_path
    return ImageSet(
        sample_id=sample_id,
        metadata={
            "condition": condition,
            "field_label": f"N{field_number}",
            "field_number": field_number,
            "timepoint": timepoint,
        },
        channels=channels,
    )


def build_real_suite(root: Path) -> dict:
    cfg = DEFAULT_CONFIG
    results: list[ReviewedField] = []
    cases: list[dict] = []
    for rel in _REAL_FIELDS:
        image_set = _real_image_set(root, rel)
        result = _analyze_field(image_set, cfg)
        results.append(result)
        cases.append(
            {
                "id": rel,
                "descriptor": {
                    "dataset": "standardized/images/keyence_moi",
                    "field": rel,
                    "channels": ["CH1.tif", "CH2.tif"],
                    "config_overrides": {},
                    "metadata": {
                        "sample_id": result.sample_id,
                        "condition": result.condition,
                        "field_label": result.field_label,
                        "field_number": int(result.field_number),
                        "timepoint": result.timepoint,
                    },
                },
                "output": _canonical_result(result),
            }
        )
    excel_descriptor = {
        "embed_images": True,
        "fields": [
            {
                "field": rel,
                "sample_id": result.sample_id,
                "condition": result.condition,
                "field_label": result.field_label,
                "field_number": int(result.field_number),
            }
            for rel, result in zip(_REAL_FIELDS, results, strict=True)
        ],
    }
    excel = _excel_payload(results, excel_descriptor)
    return {
        "schema_version": SCHEMA_VERSION,
        "suite": "real_keyence_moi",
        "cases": cases,
        "excel": excel,
    }


# ---------------------------------------------------------------------------
# Diffing and CLI
# ---------------------------------------------------------------------------


def _path_key(path: str, key: str) -> str:
    if re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", key):
        return f"{path}.{key}" if path else key
    return f"{path}[{json.dumps(key, ensure_ascii=False)}]"


def _short(value: Any, limit: int = 180) -> str:
    text = json.dumps(value, sort_keys=True, ensure_ascii=False)
    if len(text) > limit:
        return text[: limit - 3] + "..."
    return text


def _collect_diffs(
    expected: Any,
    actual: Any,
    path: str,
    out: list[str],
) -> None:
    if len(out) > _MAX_DIFFS:
        return
    if type(expected) is not type(actual):
        out.append(
            f"{path or '$'}: expected {_short(expected)} actual {_short(actual)}"
        )
        return
    if isinstance(expected, dict):
        for key in sorted(set(expected) | set(actual)):
            child_path = _path_key(path, str(key))
            if key not in expected:
                out.append(f"{child_path}: expected <missing> actual {_short(actual[key])}")
            elif key not in actual:
                out.append(f"{child_path}: expected {_short(expected[key])} actual <missing>")
            else:
                _collect_diffs(expected[key], actual[key], child_path, out)
            if len(out) > _MAX_DIFFS:
                return
        return
    if isinstance(expected, list):
        if len(expected) != len(actual):
            out.append(
                f"{path}.length: expected {len(expected)} actual {len(actual)}"
            )
        for index in range(min(len(expected), len(actual))):
            _collect_diffs(
                expected[index],
                actual[index],
                f"{path}[{index}]",
                out,
            )
            if len(out) > _MAX_DIFFS:
                return
        return
    if expected != actual:
        out.append(
            f"{path or '$'}: expected {_short(expected)} actual {_short(actual)}"
        )


def compute_diff(expected: Any, actual: Any) -> tuple[list[str], int]:
    diffs: list[str] = []
    _collect_diffs(expected, actual, "", diffs)
    total = len(diffs)
    if total > _MAX_DIFFS:
        diffs = diffs[: _MAX_DIFFS + 1]
        total_extra = len(diffs) - (_MAX_DIFFS + 1)
        # _collect_diffs stops at the first overflow; report a stable cap marker.
        return diffs[: _MAX_DIFFS] + ["..."], total_extra + 1
    return diffs, total


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Deterministic parity harness for biocounter: compares canonical "
            "numeric snapshots and a semantic Excel workbook snapshot against "
            "versioned JSON baselines."
        ),
        epilog=(
            "Default run compares the controlled suite with "
            "tests/parity/goldens/controlled.json and never writes baselines. "
            "Exit codes: 0 exact match, 1 mismatch, 2 usage/input error."
        ),
    )
    parser.add_argument(
        "--goldens-dir",
        type=Path,
        default=_DEFAULT_GOLDENS_DIR,
        metavar="PATH",
        help=(
            "Directory containing controlled.json and real_keyence_moi.json "
            f"(default: {_DEFAULT_GOLDENS_DIR})"
        ),
    )
    parser.add_argument(
        "--update-baseline",
        action="store_true",
        help=(
            "Atomically rewrite the selected baseline: controlled.json by default, "
            "or real_keyence_moi.json when --real-data is supplied"
        ),
    )
    parser.add_argument(
        "--real-data",
        type=Path,
        default=None,
        metavar="PATH",
        help=(
            "Run the real 3-field keyence_moi suite (accepts .../keyence_moi or "
            ".../standardized root); compares with real_keyence_moi.json"
        ),
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        if args.real_data is not None:
            real_root = _resolve_real_root(args.real_data)
            target = args.goldens_dir / "real_keyence_moi.json"
            if not args.update_baseline and not target.is_file():
                raise ParityError(
                    f"Real baseline not found: {target} "
                    "(run with --update-baseline to create it)"
                )
            payload = build_real_suite(real_root)
        else:
            target = args.goldens_dir / "controlled.json"
            if not args.update_baseline and not target.is_file():
                raise ParityError(
                    f"Controlled baseline not found: {target} "
                    "(run with --update-baseline to create it)"
                )
            payload = build_controlled_suite()
        payload = _json_safe(payload)

        if args.update_baseline:
            _write_json_atomic(target, payload)
            print(f"Updated baseline: {target}")
            return 0

        try:
            expected = json.loads(target.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ParityError(f"Cannot read baseline {target}: {exc}") from exc

        diffs, _ = compute_diff(expected, payload)
        if diffs:
            print(f"Parity mismatch against {target}:")
            for line in diffs:
                print(f"  {line}")
            return 1
        print(f"Parity OK: {target}")
        return 0
    except ParityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
