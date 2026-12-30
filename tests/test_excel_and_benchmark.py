"""Behavioral tests for Excel export safety and benchmark_gt script."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import openpyxl
from openpyxl.utils.cell import (
    column_index_from_string,
    coordinate_from_string,
    get_column_letter,
)
from PIL import Image

from biocounter.core.models import FieldStats
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE
from biocounter.review.export import _safe_sheet_name, export_to_excel

_BENCHMARK_PATH = Path(__file__).resolve().parent.parent / "scripts" / "benchmark_gt.py"
_spec = importlib.util.spec_from_file_location("benchmark_gt", _BENCHMARK_PATH)
assert _spec is not None and _spec.loader is not None
benchmark_gt = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(benchmark_gt)


def _stats(**overrides) -> FieldStats:
    values = dict(
        n_amas=3,
        n_tripos=1,
        n_extracellular=0,
        n_total_parasites=4,
        n_cells_total=10,
        n_cells_uninfected=7,
        n_cells_1_ama=2,
        n_cells_2plus_ama=1,
        n_cells_infected=3,
        pct_infected=30.0,
        amas_per_infected_cell=1.0,
    )
    per_host = overrides.pop("per_host_counts", {})
    values.update(overrides)
    return FieldStats(values=values, per_host_counts=dict(per_host))


def _write_rgb(path: Path, size: tuple[int, int] = (80, 60), color=(20, 120, 200)) -> Path:
    """Write a synthetic RGB TIFF with the given (width, height)."""
    width, height = size
    rgb = np.zeros((height, width, 3), dtype=np.uint8)
    rgb[:, :] = color
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)
    return path


def _result(
    tmp_path: Path,
    condition: str,
    field_label: str = "N1",
    field_number: int = 1,
    image_size: tuple[int, int] = (80, 60),
    stats: FieldStats | None = None,
):
    name = f"{abs(hash((condition, field_label)))}"
    ch1 = _write_rgb(tmp_path / f"ch1_{name}.tif", image_size, (10, 20, 200))
    ch2 = _write_rgb(tmp_path / f"ch2_{name}.tif", image_size, (10, 200, 20))
    return SimpleNamespace(
        condition=condition,
        field_label=field_label,
        field_number=field_number,
        ch1_path=ch1,
        ch2_path=ch2,
        ch4_path=None,
        nuclei=[],
        parasites=[],
        stats=stats or _stats(),
    )


# ---------------------------------------------------------------------------
# Ticket 11: Excel sheet names and formula escaping
# ---------------------------------------------------------------------------


def test_safe_sheet_name_sanitizes_control_apostrophes_fallback_and_dedup():
    existing: set[str] = set()
    assert _safe_sheet_name("Ana's\\Bad/[?]*:Name'", existing) == "Ana'sBadName"

    control = _safe_sheet_name("A\x00B\nC\tD", existing)
    assert control == "ABCD"

    assert _safe_sheet_name("///", existing) == "Sheet"
    assert _safe_sheet_name("'''", existing) == "Sheet_2"

    first = _safe_sheet_name("MOI10-New", existing)
    second = _safe_sheet_name("moi10-new", existing)
    assert first == "MOI10-New"
    assert second.casefold() != first.casefold()
    assert len(second) <= 31

    long_name = "A" * 31
    first_long = _safe_sheet_name(long_name, existing)
    second_long = _safe_sheet_name(long_name, existing)
    assert first_long == "A" * 31
    assert second_long != first_long
    assert len(second_long) <= 31
    assert second_long.endswith("_2")


def test_export_long_shared_prefix_conditions_get_separate_sheets(tmp_path: Path):
    prefix = "MOI10-New-4hpi-long-condition--"
    assert len(prefix) >= 31
    cond_a = prefix + "A"
    cond_b = prefix + "B"
    assert cond_a[:31] == cond_b[:31]

    res_a = _result(tmp_path, cond_a, "N1", 1)
    res_a.stats = _stats(n_cells_total=11)
    res_b = _result(tmp_path, cond_b, "N2", 2)
    res_b.stats = _stats(n_cells_total=22)

    out = export_to_excel(
        [res_a, res_b],
        tmp_path / "long.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=False,
    )
    wb = openpyxl.load_workbook(out, data_only=False)

    assert len(wb.sheetnames) == 3
    assert "Summary" in wb.sheetnames
    assert len({n.casefold() for n in wb.sheetnames}) == 3
    assert all(len(n) <= 31 for n in wb.sheetnames)

    ws_sum = wb["Summary"]
    assert ws_sum["A2"].value == cond_a
    assert ws_sum["A3"].value == cond_b


def test_export_case_differing_conditions_get_distinct_sheets(tmp_path: Path):
    res_a = _result(tmp_path, "MOI10-New-4hpi", "N1", 1)
    res_b = _result(tmp_path, "moi10-new-4hpi", "N1", 1)

    out = export_to_excel(
        [res_a, res_b],
        tmp_path / "case.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=False,
    )
    wb = openpyxl.load_workbook(out, data_only=False)

    assert len(wb.sheetnames) == 3
    assert len({n.casefold() for n in wb.sheetnames}) == 3
    assert wb["Summary"]["A2"].value == "MOI10-New-4hpi"
    assert wb["Summary"]["A3"].value == "moi10-new-4hpi"
    assert "MOI10-New-4hpi" in wb.sheetnames
    assert "moi10-new-4hpi_2" in wb.sheetnames


def test_export_escapes_apostrophes_in_formula_refs_and_strips_edge_apostrophes(tmp_path: Path):
    cond = "'Ana's-4hpi'"
    res = _result(tmp_path, cond, "N1", 1)

    out = export_to_excel(
        [res],
        tmp_path / "apostrophe.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=False,
    )
    wb = openpyxl.load_workbook(out, data_only=False)

    assert "Ana's-4hpi" in wb.sheetnames
    assert "'Ana''s-4hpi'" in str(wb["Summary"]["C2"].value)
    assert wb["Summary"]["C2"].value == "='Ana''s-4hpi'!C26"


def test_export_writes_equals_prefixed_condition_and_labels_as_literals(tmp_path: Path):
    cond = "=SUM(1,1)"
    label = "=cmd|' /C calc'!A0"
    res = _result(tmp_path, cond, label, 1)

    out = export_to_excel(
        [res],
        tmp_path / "literal.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=True,
    )
    wb = openpyxl.load_workbook(out, data_only=False)

    ws_sum = wb["Summary"]
    assert ws_sum["A2"].value == cond
    assert ws_sum["A2"].data_type == "s"

    ws = wb[cond]
    for coord in ("B1", "B9"):
        cell = ws[coord]
        assert cell.value == label
        assert cell.data_type == "s"

    # Embedded image block labels must be literal text too (not formulas).
    label_cells = [
        ws.cell(row=r, column=1)
        for r in range(30, ws.max_row + 1)
        if ws.cell(row=r, column=1).value == label
    ]
    assert label_cells, "embedded image field_label cell not found in column A"
    assert all(c.data_type == "s" for c in label_cells)


# ---------------------------------------------------------------------------
# Ticket 19: Embedded image row layout adapts to actual scaled height
# ---------------------------------------------------------------------------


def _anchor_row_col(anchor) -> tuple[int, int]:
    """Return (1-based row, 1-based col) for an openpyxl image anchor."""
    if isinstance(anchor, str):
        col_letter, row = coordinate_from_string(anchor)
        return row, column_index_from_string(col_letter)
    return anchor._from.row + 1, anchor._from.col + 1


def _row_px(ws, row: int) -> float:
    height_pt = ws.row_dimensions[row].height
    return (height_pt if height_pt is not None else 15.0) * 96.0 / 72.0


def _col_px(ws, col_idx: int) -> float:
    """Conservative pixel width of a column (default Excel width 8.43 chars)."""
    width = ws.column_dimensions[get_column_letter(col_idx)].width
    if width is None:
        width = 8.43
    return float(width) * 7.0


def _assert_image_blocks_non_overlapping(ws, image_width_px: int) -> None:
    images = ws._images
    assert len(images) > 0
    # Horizontal: original image spans B..E (cols 2..5), gap is F (col 6),
    # overlay image spans G..J (cols 7..10). Both image spans must cover the
    # image width and the gap column must have positive width.
    orig_span_px = sum(_col_px(ws, c) for c in range(2, 6))
    assert orig_span_px >= image_width_px, (
        f"original image columns B..E span {orig_span_px}px < image width {image_width_px}px"
    )
    assert _col_px(ws, 6) > 0, "gap column F has non-positive width"
    overlay_span_px = sum(_col_px(ws, c) for c in range(7, 11))
    assert overlay_span_px >= image_width_px, (
        f"overlay image columns G..J span {overlay_span_px}px < image width {image_width_px}px"
    )
    # Group images by anchor row; each block has exactly 2 images at cols B (2) and G (7).
    blocks: dict[int, list] = {}
    for img in images:
        row, col = _anchor_row_col(img.anchor)
        assert img.width == image_width_px
        blocks.setdefault(row, []).append((col, img))
    ordered_rows = sorted(blocks)
    for idx, start_row in enumerate(ordered_rows):
        entries = blocks[start_row]
        assert sorted(col for col, _ in entries) == [2, 7]
        next_row = ordered_rows[idx + 1] if idx + 1 < len(ordered_rows) else None
        max_img_height = max(img.height for _, img in entries)
        if next_row is not None:
            # Rows between consecutive image blocks must provide at least image height pixels.
            span_px = sum(_row_px(ws, r) for r in range(start_row, next_row))
            assert span_px >= max_img_height, (
                f"block at row {start_row} height {max_img_height}px overlaps next block at "
                f"row {next_row} (available {span_px}px)"
            )
        else:
            # Last block: its own fixed rows must cover the image height.
            last_row = max(ws.max_row, max(ws.row_dimensions.keys(), default=0))
            span_px = sum(_row_px(ws, r) for r in range(start_row, last_row + 1))
            assert span_px >= max_img_height
        # Labels appear in column A at the start row of their block.
        assert ws.cell(row=start_row, column=1).value is not None


def test_export_image_blocks_do_not_overlap_across_aspect_ratios(tmp_path: Path):
    sizes = [
        ("N1", (400, 300)),  # 4:3
        ("N2", (400, 400)),  # 1:1
        ("N3", (200, 600)),  # 1:3 portrait
        ("N4", (640, 360)),  # 16:9
    ]
    results = [
        _result(tmp_path / f"b{i}", "Ratio-Test", label, i, image_size=size)
        for i, (label, size) in enumerate(sizes, start=1)
    ]

    out = export_to_excel(
        results,
        tmp_path / "ratios.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=True,
        image_width_px=380,
    )
    wb = openpyxl.load_workbook(out)
    ws = wb["Ratio-Test"]
    _assert_image_blocks_non_overlapping(ws, image_width_px=380)

    # Labels N1..N4 each start their own block in column A.
    block_rows = sorted({_anchor_row_col(img.anchor)[0] for img in ws._images})
    assert len(block_rows) == 4
    for row, expected_label in zip(block_rows, ["N1", "N2", "N3", "N4"], strict=True):
        assert ws.cell(row=row, column=1).value == expected_label


def test_export_single_image_columns_cover_default_width(tmp_path: Path):
    res = _result(tmp_path / "one", "Single-Test", "N1", 1, image_size=(400, 300))
    out = export_to_excel(
        [res],
        tmp_path / "single.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=True,
    )
    wb = openpyxl.load_workbook(out)
    ws = wb["Single-Test"]
    _assert_image_blocks_non_overlapping(ws, image_width_px=380)


def test_export_image_blocks_respect_custom_image_width(tmp_path: Path):
    results = [
        _result(tmp_path / "w1", "Wide-Test", "N1", 1, image_size=(400, 400)),
        _result(tmp_path / "w2", "Wide-Test", "N2", 2, image_size=(200, 500)),
    ]
    out = export_to_excel(
        results,
        tmp_path / "wide.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=True,
        image_width_px=500,
    )
    wb = openpyxl.load_workbook(out)
    ws = wb["Wide-Test"]
    _assert_image_blocks_non_overlapping(ws, image_width_px=500)


# ---------------------------------------------------------------------------
# Ticket 03: exact per-cell amastigote bins in detail and Summary
# ---------------------------------------------------------------------------


def test_export_writes_exact_amastigote_bins_in_detail_and_summary(tmp_path: Path):
    fields = [
        _result(
            tmp_path / "f1",
            "Bins",
            "N1",
            1,
            stats=_stats(
                n_amas=32,
                n_tripos=1,
                n_total_parasites=33,
                n_cells_total=5,
                per_host_counts={1: 0, 2: 1, 3: 2, 4: 14, 5: 15},
            ),
        ),
        _result(
            tmp_path / "f2",
            "Bins",
            "N2",
            2,
            stats=_stats(
                n_amas=31,
                n_tripos=0,
                n_total_parasites=31,
                n_cells_total=2,
                per_host_counts={1: 15, 2: 16},
            ),
        ),
    ]
    out = export_to_excel(
        fields,
        tmp_path / "bins.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=False,
    )
    wb = openpyxl.load_workbook(out, data_only=False)
    ws = wb["Bins"]

    labels = [
        "Uninfected",
        *[f"With {count} ama" for count in range(1, 15)],
        "With 15+ ama",
        "Total",
        "% Infected",
        "Amas / Inf. Cell",
    ]
    assert [ws.cell(row=row, column=1).value for row in range(10, 29)] == labels

    # Bins come from per_host_counts, not the aggregate stat fields.
    assert ws["B11"].value == 1
    assert ws["B12"].value == 1
    assert ws["B13"].value == 0
    assert ws["B24"].value == 1
    assert ws["B25"].value == 1
    assert ws["C24"].value == 0
    assert ws["C25"].value == 2
    assert ws["D25"].value == "=SUM(B25:C25)"

    assert ws["B10"].value == "=B26-SUM(B11:B25)"
    assert ws["C10"].value == "=C26-SUM(C11:C25)"
    assert ws["D10"].value == "=SUM(B10:C10)"
    assert ws["B26"].value == 5
    assert ws["C26"].value == 2
    assert ws["D26"].value == "=SUM(B26:C26)"
    assert ws["B27"].value == "=IF(B26>0,(B26-B10)/B26,0)"
    assert ws["D27"].value == "=IF(D26>0,(D26-D10)/D26,0)"
    assert ws["B28"].value == "=IF((B26-B10)>0,B2/(B26-B10),0)"
    assert ws["D28"].value == "=IF((D26-D10)>0,D2/(D26-D10),0)"

    summary = wb["Summary"]
    expected_headers = [
        "Condition",
        "Images",
        "Total Cells",
        "Uninfected",
        *[f"With {count} ama" for count in range(1, 15)],
        "With 15+ ama",
        "Infected Cells",
        "% Infected",
        "Nº amas",
        "Nº tripos",
        "Total Parasites",
        "Amas / Inf. Cell",
    ]
    assert [summary.cell(row=1, column=i).value for i in range(1, 26)] == expected_headers
    assert summary.max_column == 25
    assert summary["C2"].value == "='Bins'!D26"
    assert summary["D2"].value == "='Bins'!D10"
    assert summary["E2"].value == "='Bins'!D11"
    assert summary["S2"].value == "='Bins'!D25"
    assert summary["T2"].value == "=SUM(E2:S2)"
    assert summary["U2"].value == "='Bins'!D27"
    assert summary["V2"].value == "='Bins'!D2"
    assert summary["W2"].value == "='Bins'!D3"
    assert summary["X2"].value == "='Bins'!D4"
    assert summary["Y2"].value == "='Bins'!D28"
    assert summary["A2"].font.bold is True
    assert summary["U2"].font.bold is True
    assert summary["T2"].font.bold is not True


def test_export_empty_cells_and_image_block_below_bins(tmp_path: Path):
    empty = _result(
        tmp_path / "empty",
        "Empty-Bins",
        "N1",
        1,
        stats=_stats(
            n_amas=0,
            n_tripos=0,
            n_total_parasites=0,
            n_cells_total=0,
            n_cells_uninfected=0,
            n_cells_1_ama=0,
            n_cells_2plus_ama=0,
            n_cells_infected=0,
            pct_infected=0.0,
            amas_per_infected_cell=0.0,
            per_host_counts={},
        ),
    )
    out = export_to_excel(
        [empty],
        tmp_path / "empty.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=True,
    )
    wb = openpyxl.load_workbook(out, data_only=False)
    ws = wb["Empty-Bins"]

    for row in range(11, 26):
        assert ws.cell(row=row, column=2).value == 0
    assert ws["B26"].value == 0
    assert ws["B10"].value == "=B26-SUM(B11:B25)"
    assert ws["B27"].value == "=IF(B26>0,(B26-B10)/B26,0)"
    assert ws["B28"].value == "=IF((B26-B10)>0,B2/(B26-B10),0)"
    assert ws["B30"].value == "Foto original"
    assert ws["G30"].value == "Conteo"
    merged = {str(rng) for rng in ws.merged_cells.ranges}
    assert {"B30:E30", "G30:J30"} <= merged
    assert "B17:E17" not in merged and "G17:J17" not in merged
    assert min(_anchor_row_col(img.anchor)[0] for img in ws._images) == 32

    out_no_images = export_to_excel(
        [empty],
        tmp_path / "empty_no_images.xlsx",
        profile=TCRUZI_PROFILE,
        embed_images=False,
    )
    wb_no_images = openpyxl.load_workbook(out_no_images, data_only=False)
    ws_no_images = wb_no_images["Empty-Bins"]
    assert not ws_no_images._images
    assert not {str(rng) for rng in ws_no_images.merged_cells.ranges}


# ---------------------------------------------------------------------------
# Ticket 20: benchmark_gt handles empty/unmatched GT data and lazily creates dirs
# ---------------------------------------------------------------------------


def _write_gt(path: Path, data: dict) -> Path:
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def _make_image_pair(folder: Path, prefix: str = "4hpi_1") -> None:
    folder.mkdir(parents=True, exist_ok=True)
    _write_rgb(folder / f"{prefix}_CH1.tif", (96, 80), (10, 20, 200))
    _write_rgb(folder / f"{prefix}_CH2.tif", (96, 80), (10, 200, 20))


def test_benchmark_missing_and_empty_data_error_and_unmatched_gt_runs_without_gt(
    tmp_path: Path, capsys
):
    gt_path = _write_gt(
        tmp_path / "gt.json",
        {"other_sample": {"cells": 1, "amas": 1, "tripos": 0, "infected_cells": 1}},
    )

    # 1) Missing data/ directory
    vis_root = tmp_path / "vis_missing"
    code = benchmark_gt.main(
        data_dir=tmp_path / "does_not_exist", gt_path=gt_path, vis_root=vis_root
    )
    out = capsys.readouterr().out
    assert code != 0
    assert "No image sets" in out
    assert not vis_root.exists()

    # 2) Empty data/ directory
    empty_data = tmp_path / "empty_data"
    empty_data.mkdir()
    vis_root = tmp_path / "vis_empty"
    code = benchmark_gt.main(data_dir=empty_data, gt_path=gt_path, vis_root=vis_root)
    out = capsys.readouterr().out
    assert code != 0
    assert "No image sets" in out
    assert not vis_root.exists()

    # 3) data/ has discoverable images, but none match any GT key: still analyze all as no GT
    unmatched_data = tmp_path / "unmatched_data"
    _make_image_pair(unmatched_data, "4hpi_1")
    vis_root = tmp_path / "vis_unmatched"
    code = benchmark_gt.main(data_dir=unmatched_data, gt_path=gt_path, vis_root=vis_root)
    out = capsys.readouterr().out
    assert code == 0
    assert "no GT" in out
    assert "MAE%: Cells=N/A | Amas=N/A | Tripos=N/A | InfCells=N/A" in out
    assert not (vis_root / "overlays").exists()
    assert not (vis_root / "comparisons").exists()


def test_benchmark_zero_denominator_reports_na_and_succeeds(tmp_path: Path, capsys):
    data_dir = tmp_path / "data"
    _make_image_pair(data_dir, "4hpi_1")
    gt_path = _write_gt(
        tmp_path / "gt.json",
        {"4hpi_1": {"cells": 1, "amas": 0, "tripos": 0, "infected_cells": 0}},
    )
    vis_root = tmp_path / "visualizations"

    code = benchmark_gt.main(data_dir=data_dir, gt_path=gt_path, vis_root=vis_root)
    out = capsys.readouterr().out

    assert code == 0
    assert "Cells=100.0%" in out
    assert "Amas=N/A" in out
    assert "Tripos=N/A" in out
    assert "InfCells=N/A" in out
    assert (vis_root / "overlays").is_dir()
    assert (vis_root / "comparisons").is_dir()
