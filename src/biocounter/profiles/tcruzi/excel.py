"""T. cruzi Excel workbook layout hooks; no openpyxl or Qt imports."""

from __future__ import annotations

from types import MappingProxyType
import math
from typing import Any, Sequence

from ...review.contracts import (
    CellStyle,
    ExcelExportContext,
    ExcelExportGroup,
    ExcelExportItem,
    ExcelSpec,
    SheetWriter,
    column_letter,
)

# Colors matched to ejemplo_contar_ana.xlsx
_FILL_BLUE_HDR = "156082"
_FILL_BLUE_BAND1 = "CCD2D8"
_FILL_BLUE_BAND2 = "E7EAED"
_FILL_ORANGE_HDR = "E97132"
_FILL_ORANGE_BAND1 = "F7D5CD"
_FILL_ORANGE_BAND2 = "FBEBE8"
_FILL_SUMMARY_HDR = "243B53"
_FILL_SUMMARY_ALT = "F0F4F8"

_IMAGE_ROW_HEIGHT_PT = 15.0
_IMAGE_ROW_PX = _IMAGE_ROW_HEIGHT_PT * 96.0 / 72.0
_IMAGE_GAP_ROWS = 2

_BIN_LABELS: tuple[str, ...] = tuple(
    f"With {count} ama" for count in range(1, 15)
) + ("With 15+ ama",)
_DETAIL_UNINFECTED_ROW = 10
_DETAIL_BIN_START_ROW = 11
_DETAIL_BIN_END_ROW = _DETAIL_BIN_START_ROW + len(_BIN_LABELS) - 1
_DETAIL_TOTAL_ROW = _DETAIL_BIN_END_ROW + 1
_DETAIL_PCT_ROW = _DETAIL_TOTAL_ROW + 1
_DETAIL_LOAD_ROW = _DETAIL_PCT_ROW + 1
_DETAIL_IMAGE_HEADER_ROW = _DETAIL_LOAD_ROW + 2
_DETAIL_IMAGE_START_ROW = _DETAIL_IMAGE_HEADER_ROW + 2


def _cell_bin_counts(stats: Any) -> tuple[int, ...]:
    """Count included hosts per amastigote-per-cell bin (1..14, 15+)."""
    per_host = getattr(stats, "per_host_counts", {}) or {}
    counts = [int(value) for value in per_host.values()]
    return tuple(
        sum(1 for value in counts if value == count) for count in range(1, 15)
    ) + (sum(1 for value in counts if value >= 15),)


def _style(
    *,
    fill_color: str | None = None,
    bold: bool = False,
    font_size: float = 11,
    font_color: str = "000000",
    border: bool = True,
    horizontal: str = "center",
    number_format: str | None = None,
) -> CellStyle:
    return CellStyle(
        font_name="Calibri",
        font_size=font_size,
        bold=bold,
        font_color=font_color,
        fill_color=fill_color,
        border_style="thin" if border else None,
        border_color="BFBFBF" if border else None,
        horizontal=horizontal,
        vertical="center",
        number_format=number_format,
    )


def _stat(stats: Any, key: str) -> Any:
    getter = getattr(stats, "__getitem__", None)
    if getter is not None:
        try:
            return getter(key)
        except (KeyError, TypeError):
            pass
    return getattr(stats, key, 0)


def _header_style(fill: str, *, horizontal: str = "center") -> CellStyle:
    return _style(
        fill_color=fill,
        bold=True,
        font_color="FFFFFF",
        border=True,
        horizontal=horizontal,
    )


def _write_detail(
    writer: SheetWriter,
    context: ExcelExportContext,
    sheet_name: str,
    items: Sequence[ExcelExportItem],
) -> None:
    del sheet_name
    items = tuple(items)
    n_images = len(items)
    last_col = 1 + n_images
    total_col = last_col + 1
    last_letter = column_letter(last_col)
    total_letter = column_letter(total_col)

    writer.write(1, 1, "")
    blue_header = _header_style(_FILL_BLUE_HDR)
    for idx, item in enumerate(items, start=2):
        writer.write(1, idx, item.field_label, style=blue_header)
    writer.write(1, total_col, "Total", style=blue_header)

    parasite_rows = (
        (2, "No. amas", _FILL_BLUE_BAND1, False),
        (3, "No. tripos", _FILL_BLUE_BAND2, False),
        (4, "Total", _FILL_BLUE_BAND1, True),
    )
    for row_num, label, fill, bold in parasite_rows:
        writer.write(
            row_num,
            1,
            label,
            style=_style(fill_color=fill, bold=bold, horizontal="left"),
        )
        data_style = _style(fill_color=fill, bold=bold)
        total_style = _style(fill_color=fill, bold=True)
        for idx, item in enumerate(items, start=2):
            col_l = column_letter(idx)
            if row_num == 2:
                writer.write(row_num, idx, _stat(item.stats, "n_amas"), style=data_style)
            elif row_num == 3:
                writer.write(row_num, idx, _stat(item.stats, "n_tripos"), style=data_style)
            else:
                writer.write_formula(
                    row_num,
                    idx,
                    f"=SUM({col_l}2:{col_l}3)",
                    style=data_style,
                )
        writer.write_formula(
            row_num,
            total_col,
            f"=SUM(B{row_num}:{last_letter}{row_num})",
            style=total_style,
        )

    writer.write(
        9,
        1,
        "Cells",
        style=_header_style(_FILL_ORANGE_HDR, horizontal="left"),
    )
    orange_header = _header_style(_FILL_ORANGE_HDR)
    for idx, item in enumerate(items, start=2):
        writer.write(9, idx, item.field_label, style=orange_header)
    writer.write(9, total_col, "Total", style=orange_header)

    cell_rows: list[tuple[int, str, str, bool, bool, str | None]] = []
    for row_num in range(_DETAIL_UNINFECTED_ROW, _DETAIL_LOAD_ROW + 1):
        fill = (
            _FILL_ORANGE_BAND1
            if (row_num - _DETAIL_UNINFECTED_ROW) % 2 == 0
            else _FILL_ORANGE_BAND2
        )
        if row_num == _DETAIL_UNINFECTED_ROW:
            cell_rows.append((row_num, "Uninfected", fill, False, False, None))
        elif row_num <= _DETAIL_BIN_END_ROW:
            label = _BIN_LABELS[row_num - _DETAIL_BIN_START_ROW]
            cell_rows.append((row_num, label, fill, False, False, None))
        elif row_num == _DETAIL_TOTAL_ROW:
            cell_rows.append((row_num, "Total", fill, True, True, None))
        elif row_num == _DETAIL_PCT_ROW:
            cell_rows.append((row_num, "% Infected", fill, True, True, "0.0%"))
        else:
            cell_rows.append((row_num, "Amas / Inf. Cell", fill, False, False, "0.00"))
    bins_by_col = {
        idx: _cell_bin_counts(item.stats)
        for idx, item in enumerate(items, start=2)
    }
    for row_num, label, fill, label_bold, data_bold, num_fmt in cell_rows:
        writer.write(
            row_num,
            1,
            label,
            style=_style(
                fill_color=fill,
                bold=label_bold,
                horizontal="left",
            ),
        )
        data_style = _style(
            fill_color=fill,
            bold=data_bold,
            number_format=num_fmt,
        )
        total_style = _style(
            fill_color=fill,
            bold=True,
            number_format=num_fmt,
        )
        for idx, item in enumerate(items, start=2):
            col_l = column_letter(idx)
            infected = f"({col_l}{_DETAIL_TOTAL_ROW}-{col_l}{_DETAIL_UNINFECTED_ROW})"
            if row_num == _DETAIL_UNINFECTED_ROW:
                writer.write_formula(
                    row_num,
                    idx,
                    f"={col_l}{_DETAIL_TOTAL_ROW}"
                    f"-SUM({col_l}{_DETAIL_BIN_START_ROW}:{col_l}{_DETAIL_BIN_END_ROW})",
                    style=data_style,
                )
            elif row_num <= _DETAIL_BIN_END_ROW:
                writer.write(
                    row_num,
                    idx,
                    bins_by_col[idx][row_num - _DETAIL_BIN_START_ROW],
                    style=data_style,
                )
            elif row_num == _DETAIL_TOTAL_ROW:
                writer.write(
                    row_num,
                    idx,
                    _stat(item.stats, "n_cells_total"),
                    style=data_style,
                )
            elif row_num == _DETAIL_PCT_ROW:
                writer.write_formula(
                    row_num,
                    idx,
                    f"=IF({col_l}{_DETAIL_TOTAL_ROW}>0,"
                    f"{infected}/{col_l}{_DETAIL_TOTAL_ROW},0)",
                    style=data_style,
                )
            else:
                writer.write_formula(
                    row_num,
                    idx,
                    f"=IF({infected}>0,{col_l}2/{infected},0)",
                    style=data_style,
                )
        if row_num <= _DETAIL_TOTAL_ROW:
            total_value = f"=SUM(B{row_num}:{last_letter}{row_num})"
        else:
            infected_total = (
                f"({total_letter}{_DETAIL_TOTAL_ROW}"
                f"-{total_letter}{_DETAIL_UNINFECTED_ROW})"
            )
            if row_num == _DETAIL_PCT_ROW:
                total_value = (
                    f"=IF({total_letter}{_DETAIL_TOTAL_ROW}>0,"
                    f"{infected_total}/{total_letter}{_DETAIL_TOTAL_ROW},0)"
                )
            else:
                total_value = (
                    f"=IF({infected_total}>0,{total_letter}2/{infected_total},0)"
                )
        writer.write_formula(row_num, total_col, total_value, style=total_style)

    writer.set_column_width(1, 22)
    for col_i in range(2, total_col + 1):
        writer.set_column_width(col_i, 12)

    if context.embed_images:
        img_col_width = max(
            12.0,
            float(math.ceil((context.image_width_px / 4.0) / 7.0)),
        )
        for col_i in (2, 3, 4, 5, 7, 8, 9, 10):
            writer.set_column_width(col_i, img_col_width)
        # Keep openpyxl's 13-char default when the header loop did not size F.
        gap_width = 12.0 if total_col >= 6 else 13.0
        writer.set_column_width(6, gap_width)

        writer.merge(
            _DETAIL_IMAGE_HEADER_ROW,
            2,
            _DETAIL_IMAGE_HEADER_ROW,
            5,
        )
        writer.write(
            _DETAIL_IMAGE_HEADER_ROW,
            2,
            "Original photo",
            style=_style(
                bold=True,
                font_size=12,
                border=False,
                horizontal="center",
            ),
        )
        writer.merge(
            _DETAIL_IMAGE_HEADER_ROW,
            7,
            _DETAIL_IMAGE_HEADER_ROW,
            10,
        )
        writer.write(
            _DETAIL_IMAGE_HEADER_ROW,
            7,
            "Count",
            style=_style(
                bold=True,
                font_size=12,
                border=False,
                horizontal="center",
            ),
        )

        cur_row = _DETAIL_IMAGE_START_ROW
        for item in items:
            original = item.original_image
            overlay = item.overlay_image
            if original is None or overlay is None:
                raise ValueError(
                    "Image export requested but field images were not prepared"
                )
            writer.write(
                cur_row,
                1,
                item.field_label,
                style=_style(bold=True, border=False),
            )
            writer.add_image(cur_row, 2, original)
            writer.add_image(cur_row, 7, overlay)
            max_img_px = max(original.height_px, overlay.height_px)
            row_span = max(1, math.ceil(max_img_px / _IMAGE_ROW_PX))
            for row in range(cur_row, cur_row + row_span + _IMAGE_GAP_ROWS):
                writer.set_row_height(row, _IMAGE_ROW_HEIGHT_PT)
            cur_row += row_span + _IMAGE_GAP_ROWS


def _write_summary(
    writer: SheetWriter,
    context: ExcelExportContext,
    groups: Sequence[ExcelExportGroup],
) -> None:
    del context
    headers = [
        "Condition",
        "Images",
        "Total Cells",
        "Uninfected",
        *_BIN_LABELS,
        "Infected Cells",
        "% Infected",
        "No. amas",
        "No. tripos",
        "Total Parasites",
        "Amas / Inf. Cell",
    ]
    header_style = _header_style(_FILL_SUMMARY_HDR)
    for col_i, title in enumerate(headers, start=1):
        writer.write(1, col_i, title, style=header_style)

    formats = (
        [None, "0", "0", "0"]
        + ["0"] * len(_BIN_LABELS)
        + ["0", "0.0%", "0", "0", "0", "0.00"]
    )
    last_bin_letter = column_letter(4 + len(_BIN_LABELS))
    pct_col = 4 + len(_BIN_LABELS) + 2
    for row_idx, group in enumerate(groups, start=2):
        sref = "'" + group.sheet_name.replace("'", "''") + "'"
        tot = group.total_letter
        values = [
            group.key,
            len(group.items),
            f"={sref}!{tot}{_DETAIL_TOTAL_ROW}",
            f"={sref}!{tot}{_DETAIL_UNINFECTED_ROW}",
            *[
                f"={sref}!{tot}{_DETAIL_BIN_START_ROW + offset}"
                for offset in range(len(_BIN_LABELS))
            ],
            f"=SUM(E{row_idx}:{last_bin_letter}{row_idx})",
            f"={sref}!{tot}{_DETAIL_PCT_ROW}",
            f"={sref}!{tot}2",
            f"={sref}!{tot}3",
            f"={sref}!{tot}4",
            f"={sref}!{tot}{_DETAIL_LOAD_ROW}",
        ]
        row_fill = _FILL_SUMMARY_ALT if row_idx % 2 == 1 else None
        for col_i, (value, fmt) in enumerate(
            zip(values, formats, strict=True),
            start=1,
        ):
            style = _style(
                fill_color=row_fill,
                bold=col_i in (1, pct_col),
                horizontal="left" if col_i == 1 else "center",
                number_format=fmt,
            )
            if col_i == 1:
                writer.write(row_idx, col_i, value, style=style)
            elif isinstance(value, str) and value.startswith("="):
                writer.write_formula(row_idx, col_i, value, style=style)
            else:
                writer.write(row_idx, col_i, value, style=style)

    for col_i, title in enumerate(headers, start=1):
        writer.set_column_width(col_i, max(14, len(title) + 4))
    writer.set_column_width(1, 24)


TCRUZI_EXCEL_SPEC = ExcelSpec(
    summary_sheet_name="Summary",
    group_key="condition",
    sort_keys=("field_number", "field_label"),
    brand_strings=MappingProxyType({}),
    summary_hook=_write_summary,
    detail_hook=_write_detail,
)
