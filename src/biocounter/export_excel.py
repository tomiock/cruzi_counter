"""Phase 2b: Export results to an Excel workbook matching ejemplo_contar_ana.xlsx."""

from __future__ import annotations

from collections import defaultdict
import copy
from io import BytesIO
import math
from pathlib import Path
from typing import Iterable

import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image

from .core.io import load_rgb_image, make_merged_rgb
from .overlay import render_overlay


# Colors matched to ejemplo_contar_ana.xlsx
_FILL_BLUE_HDR = PatternFill("solid", fgColor="156082")
_FILL_BLUE_BAND1 = PatternFill("solid", fgColor="CCD2D8")
_FILL_BLUE_BAND2 = PatternFill("solid", fgColor="E7EAED")

_FILL_ORANGE_HDR = PatternFill("solid", fgColor="E97132")
_FILL_ORANGE_BAND1 = PatternFill("solid", fgColor="F7D5CD")
_FILL_ORANGE_BAND2 = PatternFill("solid", fgColor="FBEBE8")

_FILL_SUMMARY_HDR = PatternFill("solid", fgColor="243B53")
_FILL_SUMMARY_ALT = PatternFill("solid", fgColor="F0F4F8")

_FONT_WHITE_BOLD = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
_FONT_BOLD = Font(name="Calibri", size=11, bold=True, color="000000")
_FONT_NORMAL = Font(name="Calibri", size=11, bold=False, color="000000")
_FONT_SECTION = Font(name="Calibri", size=12, bold=True, color="000000")

_THIN = Side(border_style="thin", color="BFBFBF")
_BORDER = Border(left=_THIN, right=_THIN, top=_THIN, bottom=_THIN)
_CENTER = Alignment(horizontal="center", vertical="center")
_LEFT = Alignment(horizontal="left", vertical="center")


def _rgb_to_xl_image(rgb, width: int = 380) -> XLImage:
    im = Image.fromarray(rgb)
    h = max(1, int(round(im.height * (width / im.width))))
    im = im.resize((width, h), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="PNG", optimize=True)
    buf.seek(0)
    xl_img = XLImage(buf)
    xl_img.width = width
    xl_img.height = h
    return xl_img


_INVALID_SHEET_CHARS = set(r"\/*?:[]")
_MAX_SHEET_NAME_LEN = 31

# Fixed 15pt row height (= 20px at 96 DPI) for the embedded-image section so
# row spans can be derived precisely from each scaled image height.
_IMAGE_ROW_HEIGHT_PT = 15.0
_IMAGE_ROW_PX = _IMAGE_ROW_HEIGHT_PT * 96.0 / 72.0
_IMAGE_GAP_ROWS = 2


def _overlay_inputs(item):
    """Filter reviewed detections so the exported overlay cannot overstate counts."""
    state = getattr(item, "review_state", None)
    if state is None or (hasattr(state, "is_empty") and state.is_empty()):
        return item.nuclei, item.parasites
    discarded_nuclei = {int(v) for v in state.discarded_hosts}
    discarded_parasites = {int(v) for v in state.discarded_targets}
    unavailable_hosts = discarded_nuclei | {int(v) for v in state.excluded_hosts}
    nuclei = [n for n in item.nuclei if int(n.id) not in discarded_nuclei]
    parasites = []
    for parasite in item.parasites:
        if int(parasite.id) in discarded_parasites:
            continue
        non_counted = parasite.count_state is not None
        unavailable_host = (
            parasite.assigned_cell_id is not None
            and int(parasite.assigned_cell_id) in unavailable_hosts
        )
        if parasite.kind == "amastigote" and (non_counted or unavailable_host):
            parasite = copy.copy(parasite)
            parasite.assigned_cell_id = None
        parasites.append(parasite)
    return nuclei, parasites


def _write_text_cell(cell, value: str) -> None:
    """Store user-provided text literally, even when it starts with '='."""
    cell.value = value
    if isinstance(value, str) and value.startswith("="):
        cell.data_type = "s"
        cell.quotePrefix = True


def _safe_sheet_name(name: str, existing: set[str]) -> str:
    cleaned = "".join(
        c for c in name if c not in _INVALID_SHEET_CHARS and ord(c) >= 32
    )
    cleaned = cleaned.strip("'")[:_MAX_SHEET_NAME_LEN].strip("'") or "Sheet"
    base = cleaned
    existing_lower = {n.casefold() for n in existing}
    idx = 2
    while cleaned.casefold() in existing_lower:
        suffix = f"_{idx}"
        cleaned = base[: _MAX_SHEET_NAME_LEN - len(suffix)] + suffix
        idx += 1
    existing.add(cleaned)
    return cleaned


def export_to_excel(
    results: Iterable,
    output_path: str | Path,
    embed_images: bool = True,
    image_width_px: int = 380,
) -> Path:
    """Write an Excel workbook matching ejemplo_contar_ana.xlsx plus a Summary sheet.

    Each item in `results` must expose:
      - condition, field_label, field_number, ch1_path, ch2_path, ch4_path
      - nuclei: list[HostObject]
      - parasites: list[TargetObject]
      - stats: FieldStats
    """
    items = list(results)
    wb = openpyxl.Workbook()

    # 1. Summary sheet comparing all conditions
    ws_sum = wb.active
    ws_sum.title = "Summary"
    sum_headers = [
        "Condition",
        "Images",
        "Total Cells",
        "Uninfected",
        "With 1 ama",
        "With 2+ ama",
        "Infected Cells",
        "% Infected",
        "Nº amas",
        "Nº tripos",
        "Total Parasites",
        "Amas / Inf. Cell",
    ]
    for col_i, title in enumerate(sum_headers, start=1):
        cell = ws_sum.cell(row=1, column=col_i, value=title)
        cell.fill = _FILL_SUMMARY_HDR
        cell.font = _FONT_WHITE_BOLD
        cell.alignment = _CENTER
        cell.border = _BORDER

    by_cond: dict[str, list] = defaultdict(list)
    for r in items:
        by_cond[r.condition].append(r)

    used_names: set[str] = {"Summary"}
    sorted_conditions = sorted(by_cond.keys())

    for row_idx, cond in enumerate(sorted_conditions, start=2):
        cond_items = sorted(by_cond[cond], key=lambda r: (r.field_number, r.field_label))
        sheet_name = _safe_sheet_name(cond, used_names)
        ws = wb.create_sheet(title=sheet_name)

        n_imgs = len(cond_items)
        last_col = 1 + n_imgs  # column B is 2, ..., last image col is 1 + n_imgs
        tot_col = last_col + 1  # Total / Summary column
        last_letter = get_column_letter(last_col)
        tot_letter = get_column_letter(tot_col)

        # --- Parasite table (Rows 1..4) ---
        ws.cell(row=1, column=1, value="")
        for idx, item in enumerate(cond_items, start=2):
            c = ws.cell(row=1, column=idx)
            _write_text_cell(c, item.field_label)
            c.fill = _FILL_BLUE_HDR
            c.font = _FONT_WHITE_BOLD
            c.alignment = _CENTER
            c.border = _BORDER
        c_tot_hdr = ws.cell(row=1, column=tot_col, value="Total")
        c_tot_hdr.fill = _FILL_BLUE_HDR
        c_tot_hdr.font = _FONT_WHITE_BOLD
        c_tot_hdr.alignment = _CENTER
        c_tot_hdr.border = _BORDER

        parasite_rows = [
            (2, "Nº amas", _FILL_BLUE_BAND1, _FONT_NORMAL),
            (3, "Nº tripos", _FILL_BLUE_BAND2, _FONT_NORMAL),
            (4, "Total", _FILL_BLUE_BAND1, _FONT_BOLD),
        ]
        for r_num, label, fill, font in parasite_rows:
            lbl = ws.cell(row=r_num, column=1, value=label)
            lbl.fill = fill
            lbl.font = _FONT_BOLD if r_num == 4 else _FONT_NORMAL
            lbl.alignment = _LEFT
            lbl.border = _BORDER

            for idx, item in enumerate(cond_items, start=2):
                col_l = get_column_letter(idx)
                if r_num == 2:
                    val = item.stats.n_amas
                elif r_num == 3:
                    val = item.stats.n_tripos
                else:
                    val = f"=SUM({col_l}2:{col_l}3)"
                cell = ws.cell(row=r_num, column=idx, value=val)
                cell.fill = fill
                cell.font = font
                cell.alignment = _CENTER
                cell.border = _BORDER

            sum_cell = ws.cell(row=r_num, column=tot_col, value=f"=SUM(B{r_num}:{last_letter}{r_num})")
            sum_cell.fill = fill
            sum_cell.font = _FONT_BOLD
            sum_cell.alignment = _CENTER
            sum_cell.border = _BORDER

        # --- Cells table (Rows 9..15, matching Ana's exact row numbers 9..13 + 2 derived stats) ---
        c_hdr = ws.cell(row=9, column=1, value="Cels")
        c_hdr.fill = _FILL_ORANGE_HDR
        c_hdr.font = _FONT_WHITE_BOLD
        c_hdr.alignment = _LEFT
        c_hdr.border = _BORDER

        for idx, item in enumerate(cond_items, start=2):
            c = ws.cell(row=9, column=idx)
            _write_text_cell(c, item.field_label)
            c.fill = _FILL_ORANGE_HDR
            c.font = _FONT_WHITE_BOLD
            c.alignment = _CENTER
            c.border = _BORDER
        c_ctot = ws.cell(row=9, column=tot_col, value="Total")
        c_ctot.fill = _FILL_ORANGE_HDR
        c_ctot.font = _FONT_WHITE_BOLD
        c_ctot.alignment = _CENTER
        c_ctot.border = _BORDER

        cell_rows = [
            (10, "Uninfected", _FILL_ORANGE_BAND1, _FONT_NORMAL, None),
            (11, "With 1 ama", _FILL_ORANGE_BAND2, _FONT_NORMAL, None),
            (12, "With 2 or more ama", _FILL_ORANGE_BAND1, _FONT_NORMAL, None),
            (13, "Total", _FILL_ORANGE_BAND2, _FONT_BOLD, None),
            (14, "% Infected", _FILL_ORANGE_BAND1, _FONT_BOLD, "0.0%"),
            (15, "Amas / Inf. Cell", _FILL_ORANGE_BAND2, _FONT_NORMAL, "0.00"),
        ]
        for r_num, label, fill, font, num_fmt in cell_rows:
            lbl = ws.cell(row=r_num, column=1, value=label)
            lbl.fill = fill
            lbl.font = _FONT_BOLD if r_num in (13, 14) else _FONT_NORMAL
            lbl.alignment = _LEFT
            lbl.border = _BORDER

            for idx, item in enumerate(cond_items, start=2):
                col_l = get_column_letter(idx)
                if r_num == 10:
                    val = f"={col_l}13-{col_l}12-{col_l}11"
                elif r_num == 11:
                    val = item.stats.n_cells_1_ama
                elif r_num == 12:
                    val = item.stats.n_cells_2plus_ama
                elif r_num == 13:
                    val = item.stats.n_cells_total
                elif r_num == 14:
                    val = f"=IF({col_l}13>0,({col_l}11+{col_l}12)/{col_l}13,0)"
                else:
                    val = f"=IF(({col_l}11+{col_l}12)>0,{col_l}2/({col_l}11+{col_l}12),0)"
                cell = ws.cell(row=r_num, column=idx, value=val)
                cell.fill = fill
                cell.font = font
                cell.alignment = _CENTER
                cell.border = _BORDER
                if num_fmt:
                    cell.number_format = num_fmt

            if r_num in (10, 11, 12, 13):
                tot_val = f"=SUM(B{r_num}:{last_letter}{r_num})"
            elif r_num == 14:
                tot_val = f"=IF({tot_letter}13>0,({tot_letter}11+{tot_letter}12)/{tot_letter}13,0)"
            else:
                tot_val = f"=IF(({tot_letter}11+{tot_letter}12)>0,{tot_letter}2/({tot_letter}11+{tot_letter}12),0)"

            sc = ws.cell(row=r_num, column=tot_col, value=tot_val)
            sc.fill = fill
            sc.font = _FONT_BOLD
            sc.alignment = _CENTER
            sc.border = _BORDER
            if num_fmt:
                sc.number_format = num_fmt

        # Column widths
        ws.column_dimensions["A"].width = 22
        for col_i in range(2, tot_col + 1):
            ws.column_dimensions[get_column_letter(col_i)].width = 12

        # --- Embedded Original & Counted Images (Row 17+) ---
        if embed_images:
            # Each image spans 4 columns (B..E and G..J) and must fit within image_width_px.
            # Conservative 7px/char conversion; F is explicit gap column.
            img_col_width = max(12.0, float(math.ceil((image_width_px / 4.0) / 7.0)))
            for col_i in (2, 3, 4, 5, 7, 8, 9, 10):
                letter = get_column_letter(col_i)
                existing = ws.column_dimensions[letter].width or 0.0
                ws.column_dimensions[letter].width = max(existing, img_col_width)
            existing_gap = ws.column_dimensions["F"].width or 0.0
            ws.column_dimensions["F"].width = max(existing_gap, 12.0)

            ws.merge_cells("B17:E17")
            h1 = ws.cell(row=17, column=2, value="Foto original")
            h1.font = _FONT_SECTION
            h1.alignment = _CENTER

            ws.merge_cells("G17:J17")
            h2 = ws.cell(row=17, column=7, value="Conteo")
            h2.font = _FONT_SECTION
            h2.alignment = _CENTER

            cur_row = 19
            for item in cond_items:
                ch1 = load_rgb_image(item.ch1_path)
                ch2 = load_rgb_image(item.ch2_path)
                ch4 = load_rgb_image(item.ch4_path) if item.ch4_path else make_merged_rgb(ch1, ch2)
                overlay_nuclei, overlay_parasites = _overlay_inputs(item)
                overlay = render_overlay(
                    ch4, overlay_nuclei, overlay_parasites, item.stats
                )

                xl_orig = _rgb_to_xl_image(ch4, width=image_width_px)
                xl_overlay = _rgb_to_xl_image(overlay, width=image_width_px)

                lbl_cell = ws.cell(row=cur_row, column=1)
                _write_text_cell(lbl_cell, item.field_label)
                lbl_cell.font = _FONT_BOLD
                lbl_cell.alignment = _CENTER

                ws.add_image(xl_orig, f"B{cur_row}")
                ws.add_image(xl_overlay, f"G{cur_row}")

                max_img_px = max(xl_orig.height, xl_overlay.height)
                row_span = max(1, math.ceil(max_img_px / _IMAGE_ROW_PX))
                for r in range(cur_row, cur_row + row_span + _IMAGE_GAP_ROWS):
                    ws.row_dimensions[r].height = _IMAGE_ROW_HEIGHT_PT
                cur_row += row_span + _IMAGE_GAP_ROWS

        # --- Link condition totals into Summary sheet ---
        escaped_sheet_name = sheet_name.replace("'", "''")
        sref = f"'{escaped_sheet_name}'"
        sum_vals = [
            cond,
            n_imgs,
            f"={sref}!{tot_letter}13",
            f"={sref}!{tot_letter}10",
            f"={sref}!{tot_letter}11",
            f"={sref}!{tot_letter}12",
            f"={sref}!{tot_letter}11+{sref}!{tot_letter}12",
            f"={sref}!{tot_letter}14",
            f"={sref}!{tot_letter}2",
            f"={sref}!{tot_letter}3",
            f"={sref}!{tot_letter}4",
            f"={sref}!{tot_letter}15",
        ]
        sum_fmts = [None, "0", "0", "0", "0", "0", "0", "0.0%", "0", "0", "0", "0.00"]
        row_fill = _FILL_SUMMARY_ALT if row_idx % 2 == 1 else PatternFill(fill_type=None)
        for col_i, (val, fmt) in enumerate(zip(sum_vals, sum_fmts, strict=True), start=1):
            cell = ws_sum.cell(row=row_idx, column=col_i)
            if col_i == 1:
                _write_text_cell(cell, val)
            else:
                cell.value = val
            cell.font = _FONT_BOLD if col_i in (1, 8) else _FONT_NORMAL
            cell.alignment = _LEFT if col_i == 1 else _CENTER
            cell.border = _BORDER
            if row_fill.fill_type:
                cell.fill = row_fill
            if fmt:
                cell.number_format = fmt

    # Auto-width summary sheet
    for col_i, title in enumerate(sum_headers, start=1):
        ws_sum.column_dimensions[get_column_letter(col_i)].width = max(14, len(title) + 4)
    ws_sum.column_dimensions["A"].width = 24

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(out)
    return out
