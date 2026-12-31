"""Generic Excel export driven by profile-provided specs and hooks."""

from __future__ import annotations

from collections import defaultdict
import copy
from io import BytesIO
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

import numpy as np
import openpyxl
from openpyxl.drawing.image import Image as XLImage
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from PIL import Image

from ..core.api import (
    LinkAnchor,
    apply_channel_color,
    load_rgb_image,
    make_merged_rgb,
    render_overlay,
)
from .contracts import (
    CellStyle,
    ExcelExportContext,
    ExcelExportGroup,
    ExcelExportItem,
    ExcelImage,
    ReviewProfile,
    column_letter,
)

_INVALID_SHEET_CHARS = set(r"\/*?:[]")
_MAX_SHEET_NAME_LEN = 31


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


def _encode_image(rgb: np.ndarray, width: int = 380) -> ExcelImage:
    im = Image.fromarray(rgb)
    height = max(1, int(round(im.height * (width / im.width))))
    im = im.resize((width, height), Image.Resampling.LANCZOS)
    buf = BytesIO()
    im.save(buf, format="PNG", optimize=True)
    return ExcelImage(png=buf.getvalue(), width_px=width, height_px=height)


def _apply_style(cell: Any, style: Optional[CellStyle]) -> None:
    if style is None:
        return
    cell.font = Font(
        name=style.font_name,
        size=style.font_size,
        bold=style.bold,
        color=style.font_color,
    )
    if style.fill_color:
        cell.fill = PatternFill("solid", fgColor=style.fill_color)
    if style.border_style is not None or style.border_color is not None:
        side = Side(border_style=style.border_style, color=style.border_color)
        cell.border = Border(left=side, right=side, top=side, bottom=side)
    if style.horizontal is not None or style.vertical is not None:
        cell.alignment = Alignment(
            horizontal=style.horizontal,
            vertical=style.vertical,
        )
    if style.number_format:
        cell.number_format = style.number_format


class _OpenpyxlSheetWriter:
    def __init__(self, worksheet: Any) -> None:
        self._ws = worksheet

    def write(
        self,
        row: int,
        col: int,
        value: Any,
        *,
        style: Optional[CellStyle] = None,
    ) -> None:
        cell = self._ws.cell(row=row, column=col, value=value)
        if isinstance(value, str) and value.startswith("="):
            cell.data_type = "s"
            cell.quotePrefix = True
        _apply_style(cell, style)

    def write_formula(
        self,
        row: int,
        col: int,
        formula: str,
        *,
        style: Optional[CellStyle] = None,
    ) -> None:
        cell = self._ws.cell(row=row, column=col, value=formula)
        _apply_style(cell, style)

    def merge(self, r1: int, c1: int, r2: int, c2: int) -> None:
        self._ws.merge_cells(
            start_row=r1,
            start_column=c1,
            end_row=r2,
            end_column=c2,
        )

    def set_column_width(self, col: int, width: float) -> None:
        self._ws.column_dimensions[get_column_letter(col)].width = width

    def set_row_height(self, row: int, height: float) -> None:
        self._ws.row_dimensions[row].height = height

    def add_image(self, row: int, col: int, image: ExcelImage) -> None:
        xl_img = XLImage(BytesIO(image.png))
        xl_img.width = image.width_px
        xl_img.height = image.height_px
        self._ws.add_image(xl_img, f"{get_column_letter(col)}{row}")


class _OpenpyxlWorkbookWriter:
    def __init__(self) -> None:
        self._wb = openpyxl.Workbook()
        self._default_used = False

    def add_sheet(self, name: str, *, active: bool = False) -> _OpenpyxlSheetWriter:
        if (
            not self._default_used
            and len(self._wb.worksheets) == 1
            and self._wb.active.title == "Sheet"
        ):
            ws = self._wb.active
            ws.title = name
            self._default_used = True
            if active:
                self._wb.active = self._wb.worksheets.index(ws)
        else:
            ws = self._wb.create_sheet(title=name)
            if active:
                self._wb.active = self._wb.worksheets.index(ws)
        return _OpenpyxlSheetWriter(ws)

    def save(self, path: Path) -> None:
        self._wb.save(path)


def _field_hosts(item: Any) -> list[Any]:
    if hasattr(item, "hosts"):
        return list(item.hosts)
    return list(getattr(item, "nuclei", []))


def _field_targets(item: Any) -> list[Any]:
    if hasattr(item, "targets"):
        return list(item.targets)
    return list(getattr(item, "parasites", []))


def _class_id(target: Any) -> Optional[str]:
    value = getattr(target, "class_id", None)
    if value is None:
        value = getattr(target, "kind", None)
    return value


def _host_id(target: Any) -> Any:
    value = getattr(target, "host_id", None)
    if value is None:
        value = getattr(target, "assigned_cell_id", None)
    return value


def _clear_host_id(target: Any) -> None:
    if hasattr(target, "host_id"):
        target.host_id = None
    else:
        target.assigned_cell_id = None


def _profile_for_item(item: Any) -> Optional[ReviewProfile]:
    state = getattr(item, "review_state", None)
    return getattr(state, "profile", None) if state is not None else None


def _overlay_inputs(
    item: Any,
    profile: Optional[ReviewProfile] = None,
) -> tuple[list[Any], list[Any]]:
    """Filter reviewed detections so the exported overlay cannot overstate counts."""
    hosts = _field_hosts(item)
    targets = _field_targets(item)
    state = getattr(item, "review_state", None)
    if state is None or (hasattr(state, "is_empty") and state.is_empty()):
        return hosts, targets
    if profile is None:
        profile = getattr(state, "profile", None)
    if profile is None:
        return hosts, targets
    assignable_classes = {
        spec.id for spec in profile.classes if spec.assignable_to_host
    }
    discarded_hosts = {int(v) for v in state.discarded_hosts}
    discarded_targets = {int(v) for v in getattr(state, "discarded_targets", ())}
    excluded_hosts = {int(v) for v in getattr(state, "excluded_hosts", ())}
    unavailable_hosts = discarded_hosts | excluded_hosts
    filtered_hosts = [h for h in hosts if int(h.id) not in discarded_hosts]
    filtered_targets: list[Any] = []
    for target in targets:
        if int(target.id) in discarded_targets:
            continue
        non_counted = getattr(target, "count_state", None) is not None
        assigned = _host_id(target)
        unavailable_host = (
            assigned is not None and int(assigned) in unavailable_hosts
        )
        if _class_id(target) in assignable_classes and (
            non_counted or unavailable_host
        ):
            target = copy.copy(target)
            _clear_host_id(target)
        filtered_targets.append(target)
    return filtered_hosts, filtered_targets


def _cluster_groups_for_overlay(
    item: Any,
    profile: ReviewProfile,
    overlay_hosts: list[Any],
    overlay_targets: list[Any],
) -> list[list[Any]]:
    """Return truth-only cluster contours for exported overlays.

    Only members retained by ``_overlay_inputs`` that still have a valid
    non-excluded host are included; orphan clusters are canvas-only.
    """
    state = getattr(item, "review_state", None)
    result = getattr(item, "result", None) or item
    included_host_ids = {int(h.id) for h in overlay_hosts}
    if state is not None:
        excluded_hosts = {int(v) for v in getattr(state, "excluded_hosts", ())}
        included_host_ids -= excluded_hosts
    target_by_id = {int(t.id): t for t in overlay_targets}

    raw_groups: list[list[Any]] = []
    contour_fn = getattr(state, "cluster_contour_groups", None)
    if contour_fn is not None:
        raw_groups = list(contour_fn(result))
    else:
        associator = getattr(
            getattr(profile, "strategies", None), "associator", None
        )
        group_fn = getattr(associator, "cluster_groups", None)
        if group_fn is not None:
            cfg = getattr(result, "applied_config", None)
            raw_groups = list(
                group_fn(overlay_targets, overlay_hosts, cfg)
            )

    truth_groups: list[list[Any]] = []
    for group in raw_groups:
        kept: list[Any] = []
        for member in group:
            t = target_by_id.get(int(member.id))
            if t is None:
                continue
            hid = _host_id(t)
            if hid is None or int(hid) not in included_host_ids:
                continue
            kept.append(t)
        if len(kept) >= 2:
            truth_groups.append(kept)
    return truth_groups


def _link_anchors_for_overlay(
    item: Any,
    profile: ReviewProfile,
    overlay_hosts: list[Any],
    overlay_targets: list[Any],
) -> list[LinkAnchor]:
    """Return truth-only link anchors for exported overlays.

    Only assignment units retained by ``_overlay_inputs`` whose owning host
    is included (not discarded, excluded, or border-out) produce a link.
    """
    state = getattr(item, "review_state", None)
    result = getattr(item, "result", None) or item
    included_hosts = {int(h.id): h for h in overlay_hosts}
    if state is not None:
        excluded_hosts = {int(v) for v in getattr(state, "excluded_hosts", ())}
        for hid in excluded_hosts:
            included_hosts.pop(hid, None)
    # Filter out border-out hosts if present.
    border_out_ids = {
        hid
        for hid, h in included_hosts.items()
        if getattr(h, "border_state", None) == "out"
    }
    for hid in border_out_ids:
        included_hosts.pop(hid, None)
    if not included_hosts:
        return []
    target_by_id = {int(t.id): t for t in overlay_targets}

    anchor_fn = getattr(state, "cluster_link_anchors", None)
    if anchor_fn is not None:
        raw_anchors = list(anchor_fn(result))
        anchors: list[LinkAnchor] = []
        for a in raw_anchors:
            host = included_hosts.get(int(a.host_id))
            if host is None:
                continue
            kept = [
                target_by_id[int(mid)]
                for mid in a.member_ids
                if int(mid) in target_by_id
                and _host_id(target_by_id[int(mid)]) is not None
                and int(_host_id(target_by_id[int(mid)])) == int(a.host_id)
            ]
            if not kept:
                continue
            n = len(kept)
            sx = sum(float(m.x) for m in kept) / n
            sy = sum(float(m.y) for m in kept) / n
            anchors.append(
                LinkAnchor(
                    start_x=sx,
                    start_y=sy,
                    end_x=float(host.x),
                    end_y=float(host.y),
                    host_id=int(host.id),
                    member_ids=tuple(sorted(int(m.id) for m in kept)),
                )
            )
        anchors.sort(key=lambda a: (a.host_id, a.member_ids))
        return anchors

    # Fallback when no ReviewState exists: use profile associator + singletons.
    assignable_classes = {
        spec.id for spec in profile.classes if spec.assignable_to_host
    }
    anchors = []
    grouped_ids: set[int] = set()
    associator = getattr(
        getattr(profile, "strategies", None), "associator", None
    )
    group_fn = getattr(associator, "cluster_groups", None)
    if group_fn is not None:
        cfg = getattr(result, "applied_config", None)
        for group in group_fn(overlay_targets, list(included_hosts.values()), cfg):
            by_host: dict[int, list[Any]] = {}
            for m in group:
                grouped_ids.add(int(m.id))
                hid = _host_id(m)
                if hid is not None and int(hid) in included_hosts:
                    by_host.setdefault(int(hid), []).append(m)
            for hid_int, sub in by_host.items():
                host = included_hosts[hid_int]
                n = len(sub)
                anchors.append(
                    LinkAnchor(
                        start_x=sum(float(m.x) for m in sub) / n,
                        start_y=sum(float(m.y) for m in sub) / n,
                        end_x=float(host.x),
                        end_y=float(host.y),
                        host_id=hid_int,
                        member_ids=tuple(sorted(int(m.id) for m in sub)),
                    )
                )
    for t in overlay_targets:
        tid = int(t.id)
        if tid in grouped_ids:
            continue
        if _class_id(t) not in assignable_classes:
            continue
        hid = _host_id(t)
        if hid is None or int(hid) not in included_hosts:
            continue
        host = included_hosts[int(hid)]
        anchors.append(
            LinkAnchor(
                start_x=float(t.x),
                start_y=float(t.y),
                end_x=float(host.x),
                end_y=float(host.y),
                host_id=int(host.id),
                member_ids=(tid,),
            )
        )
    anchors.sort(key=lambda a: (a.host_id, a.member_ids))
    return anchors


def _metadata_for(
    item: Any,
    profile: ReviewProfile,
    spec: Any,
) -> dict[str, Any]:
    metadata: dict[str, Any] = {}
    result = getattr(item, "result", None)
    image_set = getattr(result, "image_set", None) if result is not None else None
    if image_set is not None:
        raw_metadata = getattr(image_set, "metadata", None)
        if isinstance(raw_metadata, Mapping):
            metadata.update(raw_metadata)
        sample_id = getattr(image_set, "sample_id", None)
        if sample_id is not None:
            metadata.setdefault("sample_id", sample_id)
    keys: set[str] = {spec.group_key, *spec.sort_keys}
    for field_spec in getattr(profile, "metadata_fields", ()) or ():
        key = getattr(field_spec, "key", None)
        if key:
            keys.add(str(key))
    keys.update({"field_label", "field_number", "condition", "sample_id", "timepoint"})
    sources = [item]
    if result is not None:
        sources.append(result)
    if image_set is not None:
        sources.append(image_set)
    for key in keys:
        if key in metadata and metadata[key] is not None:
            continue
        for source in sources:
            if hasattr(source, key):
                value = getattr(source, key)
                if value is not None:
                    metadata[key] = value
                    break
    return metadata


def _sort_value(value: Any) -> Any:
    return "" if value is None else value


def _sort_key(item: ExcelExportItem, keys: tuple[str, ...]) -> tuple[Any, ...]:
    return tuple(_sort_value(item.metadata.get(key)) for key in keys)


def _channel_path(item: Any, image_set: Any, channel_id: str) -> Any:
    prop = f"{channel_id}_path"
    value = getattr(item, prop, None)
    if value:
        return value
    if image_set is not None:
        channels = getattr(image_set, "channels", None)
        if isinstance(channels, Mapping):
            value = channels.get(channel_id)
            if value:
                return value
    return None


def _load_base_rgb(item: Any, profile: Any = None) -> np.ndarray:
    result = getattr(item, "result", None)
    image_set = getattr(result, "image_set", None) if result is not None else None
    host_id: Optional[str] = None
    target_id: Optional[str] = None
    host_color: Optional[tuple[int, int, int]] = None
    target_color: Optional[tuple[int, int, int]] = None
    if profile is not None:
        for spec in getattr(profile, "channels", ()):
            if getattr(spec, "role", None) == "host" and host_id is None:
                host_id = str(spec.id)
                host_color = getattr(spec, "color", None)
            elif getattr(spec, "role", None) == "target" and target_id is None:
                target_id = str(spec.id)
                target_color = getattr(spec, "color", None)
    if (host_id is None or target_id is None) and image_set is not None:
        keys = list(getattr(image_set, "channels", {}).keys())
        if len(keys) >= 2:
            host_id = host_id or keys[0]
            target_id = target_id or keys[1]
    ch1_path = _channel_path(item, image_set, host_id) if host_id else None
    ch2_path = _channel_path(item, image_set, target_id) if target_id else None
    if not ch1_path or not ch2_path:
        raise ValueError("Field is missing channel paths for image export")
    return make_merged_rgb(
        apply_channel_color(load_rgb_image(ch1_path), host_color),
        apply_channel_color(load_rgb_image(ch2_path), target_color),
    )


def _prepare_item(
    raw: Any,
    profile: ReviewProfile,
    spec: Any,
    *,
    embed_images: bool,
    image_width_px: int,
) -> ExcelExportItem:
    metadata = _metadata_for(raw, profile, spec)
    stats = getattr(raw, "stats", None)
    if stats is None:
        result = getattr(raw, "result", None)
        stats = getattr(result, "stats", None)
    original_image: Optional[ExcelImage] = None
    overlay_image: Optional[ExcelImage] = None
    if embed_images:
        base = _load_base_rgb(raw, profile=profile)
        overlay_hosts, overlay_targets = _overlay_inputs(raw, profile)
        overlay = profile.ui.overlay
        cluster_groups = _cluster_groups_for_overlay(
            raw, profile, overlay_hosts, overlay_targets
        )
        link_anchors = _link_anchors_for_overlay(
            raw, profile, overlay_hosts, overlay_targets
        )
        rendered = render_overlay(
            base,
            overlay_hosts,
            overlay_targets,
            stats,
            style=overlay.style,
            labels=overlay.labels,
            cluster_groups=cluster_groups,
            link_anchors=link_anchors,
        )
        original_image = _encode_image(base, image_width_px)
        overlay_image = _encode_image(rendered, image_width_px)
    return ExcelExportItem(
        field=raw,
        metadata=metadata,
        stats=stats,
        original_image=original_image,
        overlay_image=overlay_image,
    )


def _resolve_profile(
    items: list[Any],
    profile: Optional[ReviewProfile],
) -> ReviewProfile:
    if profile is not None:
        return profile
    inferred = {
        id(candidate): candidate
        for candidate in (_profile_for_item(item) for item in items)
        if candidate is not None
    }
    if len(inferred) == 1:
        return next(iter(inferred.values()))
    if not items:
        raise ValueError("A review profile is required to export an empty result set")
    raise ValueError("Cannot infer a unique review profile for export")


def export_to_excel(
    results: Iterable[Any],
    output_path: str | Path,
    *,
    profile: Optional[ReviewProfile] = None,
    embed_images: bool = True,
    image_width_px: int = 380,
) -> Path:
    """Write the profile-configured workbook for reviewed fields."""
    raw_items = list(results)
    resolved_profile = _resolve_profile(raw_items, profile)
    spec = resolved_profile.excel_spec
    if spec is None:
        raise ValueError(
            f"Profile {getattr(resolved_profile, 'profile_id', '?')} has no excel_spec"
        )
    items = [
        _prepare_item(
            raw,
            resolved_profile,
            spec,
            embed_images=embed_images,
            image_width_px=image_width_px,
        )
        for raw in raw_items
    ]
    by_group: dict[str, list[ExcelExportItem]] = defaultdict(list)
    for item in items:
        key = item.metadata.get(spec.group_key)
        by_group["" if key is None else str(key)].append(item)

    wb_writer = _OpenpyxlWorkbookWriter()
    summary_writer = wb_writer.add_sheet(spec.summary_sheet_name, active=True)
    used_names: set[str] = {spec.summary_sheet_name}
    context = ExcelExportContext(
        profile=resolved_profile,
        spec=spec,
        embed_images=embed_images,
        image_width_px=image_width_px,
    )
    groups: list[ExcelExportGroup] = []
    for key in sorted(by_group.keys()):
        group_items = tuple(
            sorted(
                by_group[key],
                key=lambda item: _sort_key(item, spec.sort_keys),
            )
        )
        sheet_name = _safe_sheet_name(key, used_names)
        detail_writer = wb_writer.add_sheet(sheet_name)
        n_images = len(group_items)
        last_col = 1 + n_images
        total_col = last_col + 1
        group = ExcelExportGroup(
            key=key,
            sheet_name=sheet_name,
            items=group_items,
            last_col=last_col,
            total_col=total_col,
            last_letter=column_letter(last_col),
            total_letter=column_letter(total_col),
        )
        groups.append(group)
        spec.detail_hook(detail_writer, context, sheet_name, group_items)
    spec.summary_hook(summary_writer, context, groups)
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    wb_writer.save(out)
    return out
