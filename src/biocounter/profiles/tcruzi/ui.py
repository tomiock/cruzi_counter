"""T. cruzi visual styles and labels, without Qt or export dependencies."""

from __future__ import annotations
import math

from types import MappingProxyType

from ...core.api import OverlayClassVisual, OverlayLabels, OverlayStyle
from ...review.contracts import (
    OverlaySpec,
    UiCanvasPalette,
    UiClassStyle,
    UiMetadata,
    UiRadialSpec,
    UiStatRow,
    UiToolLabel,
)
from .io import CHANNELS, channel_display_label, channel_tooltip_text

RGB = tuple[int, int, int]

# Parasite -> nucleus association links
LINK_COLOR: RGB = (235, 70, 70)
LINK_ALPHA: int = 190
LINK_WIDTH: float = 1.3

# Host nuclei
NUCLEUS_UNINFECTED_COLOR: RGB = (90, 175, 255)
NUCLEUS_UNINFECTED_ALPHA: int = 200
NUCLEUS_UNINFECTED_WIDTH: float = 1.4
NUCLEUS_INFECTED_COLOR: RGB = (255, 65, 65)
NUCLEUS_INFECTED_ALPHA: int = 240
NUCLEUS_INFECTED_WIDTH: float = 2.4
NUCLEUS_RING_GAP: float = 4.0
NUCLEUS_MIN_RADIUS: float = 12.0

NUCLEUS_LABEL_OFFSET: tuple[int, int] = (-10, 5)
NUCLEUS_LABEL_FONT_SCALE: float = 0.45
LABEL_UNINFECTED_COLOR: RGB = (180, 220, 255)
LABEL_INFECTED_COLOR: RGB = (255, 110, 110)

# Parasites
AMASTIGOTE_COLOR: RGB = (255, 55, 55)
AMASTIGOTE_WIDTH: float = 2.0
AMASTIGOTE_RADIUS: float = 5.5
AMASTIGOTE_CENTER_COLOR: RGB = (255, 255, 255)
AMASTIGOTE_CENTER_RADIUS: float = 1.5

TRYPOMASTIGOTE_COLOR: RGB = (255, 230, 0)
TRYPOMASTIGOTE_WIDTH: float = 2.2
TRYPOMASTIGOTE_ARM: float = 6.5
TRYPOMASTIGOTE_LABEL_OFFSET: tuple[int, int] = (8, -12)
TRYPOMASTIGOTE_LABEL_FONT_SCALE: float = 0.45

EXTRACELLULAR_COLOR: RGB = (255, 165, 45)
EXTRACELLULAR_WIDTH: float = 2.0
EXTRACELLULAR_RADIUS: float = 5.5

# Uncertain-parasite dashed ring
UNCERTAIN_RING_COLOR: RGB = (255, 255, 255)
UNCERTAIN_RING_ALPHA: int = 210
UNCERTAIN_RING_WIDTH: float = 1.3
UNCERTAIN_RING_RADIUS: float = 11.0
UNCERTAIN_RING_SEGMENTS: int = 12
UNCERTAIN_RING_GAP_FRACTION: float = 0.4


def format_nucleus_label(nucleus_id: int, ama_count: int) -> str:
    """Format a nucleus label as `id` when uninfected, or `id (count)` when infected."""
    return f"{nucleus_id}" if ama_count == 0 else f"{nucleus_id} ({ama_count})"


def should_show_uncertain_ring(parasite: object) -> bool:
    """Uncertain rings only mark algorithm-flagged, non-manual parasites."""
    return bool(
        getattr(parasite, "uncertain", False)
        and not getattr(parasite, "manual", False)
    )


def target_control_key(parasite: object) -> str:
    """Map a target to its manual UI control kind (flagellated or base)."""
    return "trypomastigote" if bool(getattr(parasite, "flagellated", False)) else "amastigote"


def target_visual_key(parasite: object) -> str:
    """Map a target to its overlay visual class (resolved per field)."""
    if bool(getattr(parasite, "flagellated", False)):
        return "trypomastigote"
    if getattr(parasite, "host_id", None) is None:
        return "extracellular"
    return str(getattr(parasite, "class_id", None) or "amastigote")


def format_hud(stats: object) -> str:
    """Render the compact overlay HUD banner text."""
    return (
        f"Cells: {stats.n_cells_total} | Inf: {stats.n_cells_infected} "
        f"({stats.pct_infected:.1f}%) | "
        f"Amas: {stats.n_amas} | Tripos: {stats.n_tripos}"
    )


TCRUZI_OVERLAY_STYLE = OverlayStyle(
    link_color=LINK_COLOR,
    link_width=LINK_WIDTH,
    nucleus_uninfected_color=NUCLEUS_UNINFECTED_COLOR,
    nucleus_uninfected_width=NUCLEUS_UNINFECTED_WIDTH,
    nucleus_infected_color=NUCLEUS_INFECTED_COLOR,
    nucleus_infected_width=NUCLEUS_INFECTED_WIDTH,
    nucleus_ring_gap=NUCLEUS_RING_GAP,
    nucleus_min_radius=NUCLEUS_MIN_RADIUS,
    nucleus_label_offset=NUCLEUS_LABEL_OFFSET,
    nucleus_label_font_scale=NUCLEUS_LABEL_FONT_SCALE,
    label_uninfected_color=LABEL_UNINFECTED_COLOR,
    label_infected_color=LABEL_INFECTED_COLOR,
    class_visuals=MappingProxyType(
        {
            "amastigote": OverlayClassVisual(
                shape="ring_dot",
                color=AMASTIGOTE_COLOR,
                width=AMASTIGOTE_WIDTH,
                radius=AMASTIGOTE_RADIUS,
                center_color=AMASTIGOTE_CENTER_COLOR,
                center_radius=AMASTIGOTE_CENTER_RADIUS,
                draw_link=True,
            ),
            "trypomastigote": OverlayClassVisual(
                shape="cross",
                color=TRYPOMASTIGOTE_COLOR,
                width=TRYPOMASTIGOTE_WIDTH,
                arm=TRYPOMASTIGOTE_ARM,
                label_offset=TRYPOMASTIGOTE_LABEL_OFFSET,
                label_font_scale=TRYPOMASTIGOTE_LABEL_FONT_SCALE,
                label_template="T{index}",
            ),
            "extracellular": OverlayClassVisual(
                shape="ring",
                color=EXTRACELLULAR_COLOR,
                width=EXTRACELLULAR_WIDTH,
                radius=EXTRACELLULAR_RADIUS,
            ),
        }
    ),
    uncertain_ring_color=UNCERTAIN_RING_COLOR,
    uncertain_ring_width=UNCERTAIN_RING_WIDTH,
    uncertain_ring_radius=UNCERTAIN_RING_RADIUS,
    uncertain_ring_segments=UNCERTAIN_RING_SEGMENTS,
    uncertain_ring_gap_fraction=UNCERTAIN_RING_GAP_FRACTION,
    target_visual_key=target_visual_key,
)

TCRUZI_OVERLAY_LABELS = OverlayLabels(
    format_nucleus_label=format_nucleus_label,
    should_show_uncertain_ring=should_show_uncertain_ring,
    format_hud=format_hud,
)

RGBA = tuple[int, int, int, int]

CANVAS_SELECT_COLOR: RGBA = (80, 240, 255, 255)
CANVAS_LASSO_COLOR: RGBA = (80, 240, 255, 240)
CANVAS_GROUP_HIGHLIGHT_COLOR: RGBA = (112, 236, 255, 235)
CANVAS_DISCARDED_COLOR: RGBA = (135, 145, 155, 150)
CANVAS_EXCLUDED_COLOR: RGBA = (255, 170, 60, 235)
CANVAS_BORDER_OUT_COLOR: RGBA = (120, 235, 170, 235)
CANVAS_TERRITORY_COLOR: RGBA = (190, 130, 255, 235)
CANVAS_TERRITORY_REPAIR_COLOR: RGBA = (255, 166, 76, 240)
CANVAS_RAW_CONTOUR_COLOR: RGBA = (255, 255, 255, 170)
CANVAS_REVIEW_COLOR: RGBA = (255, 198, 92, 240)
CANVAS_REVIEW_LABEL_COLOR: RGBA = (255, 214, 130, 255)

TCRUZI_CANVAS_PALETTE = UiCanvasPalette(
    select=CANVAS_SELECT_COLOR,
    lasso=CANVAS_LASSO_COLOR,
    group_highlight=CANVAS_GROUP_HIGHLIGHT_COLOR,
    discarded=CANVAS_DISCARDED_COLOR,
    excluded=CANVAS_EXCLUDED_COLOR,
    border_out=CANVAS_BORDER_OUT_COLOR,
    territory=CANVAS_TERRITORY_COLOR,
    territory_repair=CANVAS_TERRITORY_REPAIR_COLOR,
    raw_contour=CANVAS_RAW_CONTOUR_COLOR,
    review=CANVAS_REVIEW_COLOR,
    review_label=CANVAS_REVIEW_LABEL_COLOR,
)

PARASITE_HIT_RADII: MappingProxyType[str, float] = MappingProxyType(
    {
        "amastigote": AMASTIGOTE_RADIUS + AMASTIGOTE_WIDTH / 2,
        "trypomastigote": math.sqrt(2) * TRYPOMASTIGOTE_ARM + TRYPOMASTIGOTE_WIDTH / 2,
        "extracellular": EXTRACELLULAR_RADIUS + EXTRACELLULAR_WIDTH / 2,
    }
)
UNCERTAIN_HIT_RADIUS: float = UNCERTAIN_RING_RADIUS + UNCERTAIN_RING_WIDTH / 2

RADIAL_GLYPHS: MappingProxyType[str, str] = MappingProxyType(
    {
        "amastigote": '<circle cx="11.1" cy="12.5" r="5.3"/><circle cx="11.1" cy="12.5" r="1.35" fill="{c}" stroke="none"/>',
        "trypomastigote": (
            '<path d="M3.3 14.5C4.8 10.1 8.7 8.6 12.8 10.1C14.3 10.7 14.6 12 13.3 12.9'
            'C9.6 15.3 6.1 16.3 3.3 14.5Z"/>'
            '<circle cx="8.5" cy="12.6" r="1.25" fill="{c}" stroke="none"/>'
            '<path d="M13.3 12.9C15.9 11.8 16.3 16.9 18.7 18S21.8 18 22 15.3"/>'
        ),
        "extracellular": '<path d="M4.2 4.4C9.3 5.4 11.2 8.2 10.6 12C11.2 15.8 9.3 18.6 4.2 19.6"/><circle cx="17.4" cy="12" r="3.7"/><circle cx="17.4" cy="12" r="1.1" fill="{c}" stroke="none"/>',
        "nucleus": '<circle cx="12" cy="12" r="7.4"/><circle cx="12" cy="12" r="2.9" fill="{c}" stroke="none"/>',
        "territory": '<polygon points="4.6,8.6 10,4.4 19,7.2 18.4,16.6 9.6,19.4 4.4,14.4" fill="{c}" fill-opacity="0.2"/><circle cx="11.8" cy="12" r="1.5" fill="{c}" stroke="none"/>',
        "contour": '<polygon points="5,7 13,4.4 19.6,10 17,18.6 8,19.6 4.4,12.6"/><circle cx="5" cy="7" r="1.7" fill="{c}" stroke="none"/><circle cx="19.6" cy="10" r="1.7" fill="{c}" stroke="none"/><circle cx="8" cy="19.6" r="1.7" fill="{c}" stroke="none"/>',
        "fit": '<path d="M4.2 9.4V4.2H9.4M14.6 4.2H19.8V9.4M19.8 14.6V19.8H14.6M9.4 19.8H4.2V14.6"/><circle cx="12" cy="12" r="1.6" fill="{c}" stroke="none"/>',
        "exclude": '<circle cx="12" cy="12" r="7.6"/><path d="M6.8 17.2L17.2 6.8"/>',
        "discard": '<path d="M4.6 10.6V19.4H19.4V10.6M12 4.2V13.6M8.4 10.2L12 13.8L15.6 10.2M4.6 10.6H7.6M16.4 10.6H19.4"/>',
        "restore": '<path d="M18.8 9.4A7 7 0 1 0 18.6 15"/><path d="M15.4 6.2L18.8 9.4L15.2 12.4"/>',
        "lock_closed": '<rect x="6.4" y="10.6" width="11.2" height="9" rx="2"/><path d="M9 10.6C9 5.4 15 5.4 15 10.6"/><circle cx="12" cy="14.2" r="1.3" fill="{c}" stroke="none"/><path d="M12 15.3V17.4"/>',
        "lock_open": '<rect x="6.4" y="10.6" width="11.2" height="9" rx="2"/><path d="M9 10.6V8.6C9 4.6 14.2 4.2 15.4 7.4"/><circle cx="12" cy="14.2" r="1.3" fill="{c}" stroke="none"/><path d="M12 15.3V17.4"/>',
        "delete": '<path d="M5 7.2H19M9.4 7.2V4.6H14.6V7.2M6.8 7.2L7.9 20H16.1L17.2 7.2M10.4 10.2L10.9 17.4M13.6 10.2L13.1 17.4"/>',
        "delete_territory": '<polygon points="4.6,8.6 10,4.4 19,7.2 18.4,16.6 9.6,19.4 4.4,14.4"/><path d="M8.2 12H15.8"/>',
        "move": '<path d="M12 4.2V19.8M4.2 12H19.8M9.6 6.8L12 4.2L14.4 6.8M9.6 17.2L12 19.8L14.4 17.2M6.8 9.6L4.2 12L6.8 14.4M17.2 9.6L19.8 12L17.2 14.4"/>',
        "assign": '<g transform="rotate(-35 12 12)"><rect x="1.8" y="8.8" width="12.2" height="6.4" rx="3.2"/><rect x="10" y="8.8" width="12.2" height="6.4" rx="3.2"/></g>',
        "unassign": '<g transform="rotate(-35 12 12)"><rect x="1.6" y="8.8" width="8.2" height="6.4" rx="3.2"/><rect x="14.2" y="8.8" width="8.2" height="6.4" rx="3.2"/></g><path d="M5.2 18.8L18.8 5.2"/>',
        "next_target": '<circle cx="12" cy="12" r="7.4"/><circle cx="12" cy="12" r="2.6" fill="{c}" stroke="none"/><path d="M12 2.6V6M12 18V21.4M2.6 12H6M18 12H21.4"/>',
        "recalculate": '<path d="M19 8.4A7.6 7.6 0 1 0 19.4 15"/><path d="M19.2 4.4V8.8H14.8"/>',
        "redetect": '<path d="M4.4 9.2V4.4H9.2M14.8 4.4H19.6V9.2M19.6 14.8V19.6H14.8M9.2 19.6H4.4V14.8"/><circle cx="12" cy="12" r="2.2" fill="{c}" stroke="none"/>',
        "dot": '<circle cx="12" cy="12" r="7"/><circle cx="12" cy="12" r="2.2" fill="{c}" stroke="none"/>',
    }
)

RADIAL_BADGES: MappingProxyType[str, str] = MappingProxyType(
    {
        "add": '<circle cx="18.6" cy="5.4" r="4.7" fill="#16222e" stroke="none"/><path d="M16.3 5.4H20.9M18.6 3.1V7.7" stroke="#74e8ff" stroke-width="1.9"/>',
        "swap": '<circle cx="18.6" cy="5.4" r="4.7" fill="#16222e" stroke="none"/><path d="M16.4 4H19.9L18.9 2.9M20.8 6.8H17.3L18.3 7.9" stroke="#ffd080" stroke-width="1.7"/>',
    }
)

RADIAL_RING_SLOTS: MappingProxyType[str, int] = MappingProxyType(
    {
        "amastigote": 0,
        "trypomastigote": 1,
        "extracellular": 2,
        "unassign": 3,
        "exclude": 3,
        "assign": 4,
        "draw_territory": 4,
        "fit": 4,
        "contour": 5,
        "draw_nucleus": 5,
        "move_parasite": 5,
        "lock": 6,
        "discard": 7,
    }
)

RADIAL_HOVER_SHORTCUTS: MappingProxyType[str, str] = MappingProxyType(
    {
        "fit": "F",
        "contour": "N",
        "draw_nucleus": "N",
        "exclude": "E",
        "discard": "D",
        "lock": "K",
        "assign": "A",
        "unassign": "Shift+A",
        "split_cluster": "S",
        "merge_clusters": "Shift+S",
        "delete": "Del",
        "add_amastigote": "4",
        "add_trypomastigote": "5",
        "reclassify_amastigote": "4",
        "reclassify_trypomastigote": "5",
    }
)

TCRUZI_CLASS_UI: MappingProxyType[str, UiClassStyle] = MappingProxyType(
    {
        "amastigote": UiClassStyle(
            label="Amastigote (sin flagelo)",
            plural="amastigotes",
            short_label="A",
            color=AMASTIGOTE_COLOR,
            hit_radius=PARASITE_HIT_RADII["amastigote"],
            glyph=RADIAL_GLYPHS["amastigote"],
            add_shortcut="4",
            add_label="Mark amastigote (4)",
            add_hint="Click empty to add; click another kind to replace it.",
            ring_slot=RADIAL_RING_SLOTS["amastigote"],
        ),
        "trypomastigote": UiClassStyle(
            label="Trypomastigote (con flagelo)",
            plural="trypomastigotes",
            short_label="T",
            color=TRYPOMASTIGOTE_COLOR,
            hit_radius=PARASITE_HIT_RADII["trypomastigote"],
            glyph=RADIAL_GLYPHS["trypomastigote"],
            add_shortcut="5",
            add_label="Mark trypomastigote (5)",
            add_hint="Click empty to add; click another kind to replace it.",
            ring_slot=RADIAL_RING_SLOTS["trypomastigote"],
        ),
    }
)

TCRUZI_TOOL_LABELS: MappingProxyType[str, UiToolLabel] = MappingProxyType(
    {
        "review": UiToolLabel("Review (Shift+R)", ""),
        "edit": UiToolLabel(
            "Nuclei (N)",
            "Click inside: edit; outside: draw. Click an edge: insert vertex. Drag to merge.",
        ),
        "add_amastigote": UiToolLabel(
            "Mark amastigote (4)",
            "Click empty to add; click another kind to replace it.",
        ),
        "add_trypomastigote": UiToolLabel(
            "Mark trypomastigote (5)",
            "Click empty to add; click another kind to replace it.",
        ),
        "draw_territory": UiToolLabel(
            "Estimated territory",
            "Click empty to draw or edit vertices to adjust; not a measured boundary.",
        ),
        "move_parasite": UiToolLabel(
            "Move parasite",
            "Click the new center of the selected parasite.",
        ),
        "assign": UiToolLabel("Assign amastigote (A)", "Click the target nucleus."),
    }
)

TCRUZI_ARMED_LABELS: MappingProxyType[str, UiToolLabel] = MappingProxyType(
    {
        "exclude": UiToolLabel("Exclude (E)", "Click a nucleus to exclude or restore it."),
        "discard": UiToolLabel("Discard / restore (D)", "Click a mark to discard or restore it."),
        "lock": UiToolLabel("Lock / unlock (K)", "Click a mark to lock or unlock it."),
        "unassign": UiToolLabel("Unassign (Shift+A)", "Click an amastigote to unassign it."),
        "delete": UiToolLabel("Delete added mark (Del)", "Click a mark you added to delete it."),
    }
)

_HOST_CHANNEL = next(spec for spec in CHANNELS if spec.role == "host")
_TARGET_CHANNEL = next(spec for spec in CHANNELS if spec.role == "target")
_COMBINED_SCOPE = "combined"

TCRUZI_CHANNEL_KEYS: tuple[tuple[str, str], ...] = (
    ("1", _HOST_CHANNEL.id),
    ("2", _TARGET_CHANNEL.id),
    ("3", _COMBINED_SCOPE),
)
TCRUZI_CHANNEL_LABELS: MappingProxyType[str, str] = MappingProxyType(
    {
        _HOST_CHANNEL.id: channel_display_label(_HOST_CHANNEL),
        _TARGET_CHANNEL.id: channel_display_label(_TARGET_CHANNEL),
        _COMBINED_SCOPE: "Combinado",
    }
)
TCRUZI_CHANNEL_ROLES: MappingProxyType[str, str] = MappingProxyType(
    {
        _HOST_CHANNEL.id: "host",
        _TARGET_CHANNEL.id: "target",
        _COMBINED_SCOPE: "combined",
    }
)
TCRUZI_CHANNEL_TOOLTIPS: MappingProxyType[str, str] = MappingProxyType(
    {
        _HOST_CHANNEL.id: channel_tooltip_text(_HOST_CHANNEL),
        _TARGET_CHANNEL.id: channel_tooltip_text(_TARGET_CHANNEL),
        _COMBINED_SCOPE: (
            f"Combinado (max de {channel_display_label(_HOST_CHANNEL)} y "
            f"{channel_display_label(_TARGET_CHANNEL)})"
        ),
    }
)

TCRUZI_SIDEBAR_LABELS: MappingProxyType[str, str] = MappingProxyType(
    {
        "targets_group": "Parasites (Counts)",
        "hosts_group": "Cells (Counts)",
        "amastigote": "Nº amas (red):",
        "trypomastigote": "Nº tripos (yellow X):",
        "extracellular": "Extracellular (orange):",
        "targets_total": "Total (amas+tripos):",
        "uncertain": "Uncertain (dashed white):",
        "hosts_uninfected": "Uninfected:",
        "hosts_infected": "Infected:",
        "hosts_total": "Total Cells:",
        "pct_infected": "% Infected:",
        "load": "Amas / Inf. Cell:",
        "reviewed": "Image Reviewed",
    }
)

TCRUZI_STATS_ROWS: tuple[UiStatRow, ...] = (
    UiStatRow(
        attr="lbl_amas",
        label=TCRUZI_SIDEBAR_LABELS["amastigote"],
        count_id="n_amas",
        group=TCRUZI_SIDEBAR_LABELS["targets_group"],
    ),
    UiStatRow(
        attr="lbl_tripos",
        label=TCRUZI_SIDEBAR_LABELS["trypomastigote"],
        count_id="n_tripos",
        group=TCRUZI_SIDEBAR_LABELS["targets_group"],
    ),
    UiStatRow(
        attr="lbl_extra",
        label=TCRUZI_SIDEBAR_LABELS["extracellular"],
        count_id="n_extracellular",
        group=TCRUZI_SIDEBAR_LABELS["targets_group"],
    ),
    UiStatRow(
        attr="lbl_par_tot",
        label=TCRUZI_SIDEBAR_LABELS["targets_total"],
        count_id="n_total_parasites",
        group=TCRUZI_SIDEBAR_LABELS["targets_group"],
    ),
    UiStatRow(
        attr="lbl_uncertain",
        label=TCRUZI_SIDEBAR_LABELS["uncertain"],
        count_id="uncertain_targets",
        source="uncertain_targets",
        group=TCRUZI_SIDEBAR_LABELS["targets_group"],
    ),
    UiStatRow(
        attr="lbl_uninf",
        label=TCRUZI_SIDEBAR_LABELS["hosts_uninfected"],
        count_id="n_cells_uninfected",
        group=TCRUZI_SIDEBAR_LABELS["hosts_group"],
    ),
    UiStatRow(
        attr="lbl_inf",
        label=TCRUZI_SIDEBAR_LABELS["hosts_infected"],
        count_id="n_cells_infected",
        group=TCRUZI_SIDEBAR_LABELS["hosts_group"],
    ),
    UiStatRow(
        attr="lbl_cel_tot",
        label=TCRUZI_SIDEBAR_LABELS["hosts_total"],
        count_id="n_cells_total",
        group=TCRUZI_SIDEBAR_LABELS["hosts_group"],
    ),
    UiStatRow(
        attr="lbl_pct",
        label=TCRUZI_SIDEBAR_LABELS["pct_infected"],
        count_id="pct_infected",
        group=TCRUZI_SIDEBAR_LABELS["hosts_group"],
        format_template="{:.1f}%",
        style="font-size: 15px; font-weight: bold; color: #ff7b72;",
    ),
    UiStatRow(
        attr="lbl_load",
        label=TCRUZI_SIDEBAR_LABELS["load"],
        count_id="amas_per_infected_cell",
        group=TCRUZI_SIDEBAR_LABELS["hosts_group"],
        format_template="{:.2f}",
    ),
)

PROVENANCE_TEXT = (
    f"{channel_display_label(_HOST_CHANNEL)} shows the nucleus. "
    "The drawn cell territory is a separate estimate."
)
HINT_TEXT = (
    "<b>Right-click</b> actions (stays armed) · <b>Left-click</b> applies · "
    "<b>Esc</b> Review · <b>Wheel</b> zoom · <b>Space+drag</b> pan · <b>V</b> marks · "
    "<b>Shift+drag</b> lasso"
)


def format_list_row(result: object) -> str:
    """Format one reviewed field row for the sidebar image list."""
    mark = "✓" if getattr(result, "reviewed", False) else "○"
    stats = result.stats
    return (
        f"{mark} {result.condition} / {result.field_label}  "
        f"[C:{stats.n_cells_total} A:{stats.n_amas} "
        f"T:{stats.n_tripos} {stats.pct_infected:.0f}%]"
    )


def format_list_tooltip(result: object) -> str:
    """Format the hover tooltip for one reviewed field row."""
    stats = result.stats
    lines = [
        f"{result.sample_id} ({result.condition} / {result.field_label})",
        (
            f"Cells: {stats.n_cells_total} | "
            f"Amas: {stats.n_amas} | Tripos: {stats.n_tripos} | "
            f"Infected: {stats.pct_infected:.1f}%"
        ),
    ]
    state = getattr(result, "review_state", None)
    if state is not None:
        if state.pending_edits:
            lines.append(f"{state.pending_edits} pending review edit(s)")
        if state.excluded_hosts:
            lines.append(f"Excluded hosts: {len(state.excluded_hosts)}")
        if state.discarded_targets:
            lines.append(f"Discarded targets: {len(state.discarded_targets)}")
    lines.append(f"Reviewed: {'yes' if getattr(result, 'reviewed', False) else 'no'}")
    return "\n".join(lines)


UI_METADATA = UiMetadata(
    overlay=OverlaySpec(
        style=TCRUZI_OVERLAY_STYLE,
        labels=TCRUZI_OVERLAY_LABELS,
    ),
    branding=MappingProxyType(
        {
            "app_name": "Biocounter",
            "window_title": "Biocounter — T. cruzi Infection Analyzer",
            "settings_organization": "Biocounter",
            "settings_application": "Biocounter",
            "session_file": "biocounter_session.json",
            "autosave_file": "biocounter_autosave.json",
            "config_file": "biocounter_config.json",
            "excel_file": "biocounter_results.xlsx",
        }
    ),
    classes=TCRUZI_CLASS_UI,
    manual_assign_classes=("amastigote",),
    canvas_palette=TCRUZI_CANVAS_PALETTE,
    radial=UiRadialSpec(
        glyphs=RADIAL_GLYPHS,
        badges=RADIAL_BADGES,
        ring_slots=RADIAL_RING_SLOTS,
        hover_shortcuts=RADIAL_HOVER_SHORTCUTS,
    ),
    tool_labels=TCRUZI_TOOL_LABELS,
    armed_labels=TCRUZI_ARMED_LABELS,
    channel_labels=TCRUZI_CHANNEL_LABELS,
    channel_keys=TCRUZI_CHANNEL_KEYS,
    channel_roles=TCRUZI_CHANNEL_ROLES,
    channel_tooltips=TCRUZI_CHANNEL_TOOLTIPS,
    host_label="Nucleus",
    target_label="Parasite",
    host_ref="nucleus",
    target_ref="parasite",
    parameter_widget_names=MappingProxyType(
        {
            "sp_nuc_snr": "nuclei_snr_threshold",
            "sp_nuc_min_area": "nuclei_min_area",
            "sp_nuc_split_dist": "nuclei_split_min_distance",
            "chk_border": "exclude_border_nuclei",
            "sp_par_core": "parasite_core_min_intensity",
            "sp_par_peak": "parasite_min_peak_intensity",
            "sp_par_split": "parasite_split_min_distance",
            "sp_flag_tail": "flagellum_max_tail_length",
            "sp_flag_aspect": "flagellum_max_aspect_ratio",
            "sp_cyto_dist": "max_cytoplasm_distance_px",
            "chk_near_nuc": "require_near_nucleus_for_infection",
        }
    ),
    sidebar_labels=TCRUZI_SIDEBAR_LABELS,
    stats_rows=TCRUZI_STATS_ROWS,
    provenance_text=PROVENANCE_TEXT,
    hint_text=HINT_TEXT,
    uncertain_hit_radius=UNCERTAIN_HIT_RADIUS,
    format_list_row=format_list_row,
    format_list_tooltip=format_list_tooltip,
    target_control_key=target_control_key,
)
