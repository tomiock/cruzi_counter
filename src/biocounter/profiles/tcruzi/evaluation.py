"""T. cruzi evaluation declarations and profile-specific visual gallery hook."""

from __future__ import annotations

from pathlib import Path
import re
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PIL import Image

from ...core.api import (
    EvaluationCountSpec,
    EvaluationGroupSpec,
    EvaluationSpec,
    GroundTruthRecord,
    ImageAnalysisResult,
    apply_channel_color,
    load_rgb_image,
    make_merged_rgb,
    render_overlay,
)
from .io import CHANNELS, resolve_channel_id, safe_overlay_filename
from .ui import UI_METADATA

LEGACY_GT_KEYS: dict[str, str] = {
    "cells": "n_cells_total",
    "amas": "n_amas",
    "tripos": "n_tripos",
    "infected_cells": "n_cells_infected",
    "uninfected_cells": "n_cells_uninfected",
    "cells_1_ama": "n_cells_1_ama",
    "cells_2plus_ama": "n_cells_2plus_ama",
    "total_parasites": "n_total_parasites",
}

EXTRA_VISUAL_TARGETS: tuple[str, ...] = (
    "MOI10/New/24hpi_1",
    "MOI10/Old/24hpi_1",
    "MOI20/New/4hpi_1",
    "MOI20/New/24hpi_1",
    "MOI20/Old/24hpi_2",
)

_COUNTS: tuple[EvaluationCountSpec, ...] = (
    EvaluationCountSpec(
        count_id="n_cells_total",
        report_key="cells",
        label="Cells",
    ),
    EvaluationCountSpec(
        count_id="n_amas",
        report_key="amas",
        label="Amastigotes",
    ),
    EvaluationCountSpec(
        count_id="n_tripos",
        report_key="tripos",
        label="Trypomastigotes",
    ),
    EvaluationCountSpec(
        count_id="n_cells_infected",
        report_key="infected_cells",
        label="Infected cells",
        aliases=("infected", "infcells"),
    ),
)


def _tokens(metadata: Mapping[str, Any]) -> list[str]:
    text = f"{metadata.get('sample_id', '')} {metadata.get('condition', '')}"
    return [tok for tok in re.split(r"[^A-Za-z0-9]+", text) if tok]


def _resolve_condition(metadata: Mapping[str, Any]) -> str:
    return str(metadata.get("condition") or "unknown")


def _resolve_timepoint(metadata: Mapping[str, Any]) -> str:
    timepoint = metadata.get("timepoint") or ""
    if timepoint:
        return str(timepoint)
    return next(
        (tok.lower() for tok in _tokens(metadata) if re.fullmatch(r"\d+hpi", tok, re.IGNORECASE)),
        "unknown",
    )


def _resolve_moi(metadata: Mapping[str, Any]) -> str:
    return next(
        (tok.upper() for tok in _tokens(metadata) if re.fullmatch(r"MOI\d+", tok, re.IGNORECASE)),
        "unknown",
    )


def _resolve_population(metadata: Mapping[str, Any]) -> str:
    return next(
        (tok.capitalize() for tok in _tokens(metadata) if tok.lower() in ("new", "old")),
        "unknown",
    )


_GROUPS: tuple[EvaluationGroupSpec, ...] = (
    EvaluationGroupSpec(key="condition", label="Condition", resolver=_resolve_condition),
    EvaluationGroupSpec(key="timepoint", label="Timepoint", resolver=_resolve_timepoint),
    EvaluationGroupSpec(key="moi", label="MOI", resolver=_resolve_moi),
    EvaluationGroupSpec(key="population", label="Population", resolver=_resolve_population),
)

TCRUZI_EVALUATION_SPEC = EvaluationSpec(
    counts=_COUNTS,
    groups=_GROUPS,
    legacy_gt_keys=dict(LEGACY_GT_KEYS),
)


def _add_title_banner(rgb: np.ndarray, title: str) -> np.ndarray:
    h, w, _ = rgb.shape
    banner_h = 44
    out = np.zeros((h + banner_h, w, 3), dtype=np.uint8)
    out[:banner_h, :] = (24, 28, 36)
    out[banner_h:, :] = rgb
    cv2.putText(
        out,
        title,
        (16, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.9,
        (240, 245, 255),
        thickness=2,
        lineType=cv2.LINE_AA,
    )
    return out


def _make_side_by_side(
    panels: list[tuple[str, np.ndarray]],
    max_panel_width: int = 900,
) -> np.ndarray:
    rendered = []
    for title, img in panels:
        h, w, _ = img.shape
        if w > max_panel_width:
            new_h = int(round(h * (max_panel_width / w)))
            img = cv2.resize(img, (max_panel_width, new_h), interpolation=cv2.INTER_AREA)
        rendered.append(_add_title_banner(img, title))
    max_h = max(p.shape[0] for p in rendered)
    sep = np.full((max_h, 6, 3), 60, dtype=np.uint8)
    padded = []
    for idx, p in enumerate(rendered):
        if p.shape[0] < max_h:
            pad = np.zeros((max_h - p.shape[0], p.shape[1], 3), dtype=np.uint8)
            p = np.vstack([p, pad])
        if idx > 0:
            padded.append(sep)
        padded.append(p)
    return np.hstack(padded)


def _save_png(path: Path, rgb: np.ndarray) -> None:
    """Create the destination directory only when an image is actually written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(path)


def render_benchmark_visuals(
    results: Sequence[ImageAnalysisResult],
    ground_truth: Sequence[GroundTruthRecord] | Mapping[str, Mapping[str, int | None]],
    *,
    vis_root: str | Path,
    overlay_style: Any | None = None,
    overlay_labels: Any | None = None,
    extra_targets: Sequence[str] = EXTRA_VISUAL_TARGETS,
) -> list[dict[str, Any]]:
    """Render T. cruzi overlay and side-by-side comparison PNGs for GT and extra targets."""
    root = Path(vis_root)
    overlays_dir = root / "overlays"
    comp_dir = root / "comparisons"
    extra_target_set = set(extra_targets)

    if isinstance(ground_truth, Mapping):
        gt_by_id: dict[str, Mapping[str, int | None]] = dict(ground_truth)
    else:
        gt_by_id = {rec.sample_id: rec.counts for rec in ground_truth}

    if overlay_style is None or overlay_labels is None:
        overlay_meta = UI_METADATA.overlay
        overlay_style = overlay_style or overlay_meta.style
        overlay_labels = overlay_labels or overlay_meta.labels

    extra_summaries: list[dict[str, Any]] = []
    for result in results:
        img_set = result.image_set
        sample_id = img_set.sample_id
        gt = gt_by_id.get(sample_id)
        is_gt = gt is not None
        is_extra = sample_id in extra_target_set
        if not (is_gt or is_extra):
            continue

        host_id = resolve_channel_id(CHANNELS, "host")
        target_id = resolve_channel_id(CHANNELS, "target")
        host_spec = next(spec for spec in CHANNELS if spec.id == host_id)
        target_spec = next(spec for spec in CHANNELS if spec.id == target_id)
        host_color = getattr(host_spec, "color", None)
        target_color = getattr(target_spec, "color", None)
        ch1 = apply_channel_color(
            load_rgb_image(img_set.channels[host_id]), host_color
        )
        ch2 = apply_channel_color(
            load_rgb_image(img_set.channels[target_id]), target_color
        )
        ch4 = make_merged_rgb(ch1, ch2)
        combined_label = (
            f"Combined ({host_spec.label} + {target_spec.label})"
        )
        overlay = render_overlay(
            ch4,
            result.hosts,
            result.targets,
            result.stats,
            style=overlay_style,
            labels=overlay_labels,
        )
        safe_name = safe_overlay_filename(sample_id)
        _save_png(overlays_dir / safe_name, overlay)

        panels: list[tuple[str, np.ndarray]] = []
        if gt is not None:
            contar_path = img_set.reference_paths.get("contar")
            if contar_path and contar_path.exists():
                gt_rgb = load_rgb_image(contar_path)
                gt_cells = gt.get("n_cells_total", gt.get("cells", 0)) or 0
                gt_inf = gt.get("n_cells_infected", gt.get("infected_cells", 0)) or 0
                gt_amas = gt.get("n_amas", gt.get("amas", 0)) or 0
                gt_tripos = gt.get("n_tripos", gt.get("tripos", 0)) or 0
                panels.append(
                    (
                        f"Human GT: Cells={gt_cells} | Inf={gt_inf} | "
                        f"Amas={gt_amas} | Tripos={gt_tripos}",
                        gt_rgb,
                    )
                )
            else:
                panels.append((combined_label, ch4))
        else:
            panels.append((f"{combined_label} ({sample_id})", ch4))

        stats_vals = result.stats.values
        pred_cells = int(stats_vals.get("n_cells_total", 0))
        pred_inf = int(stats_vals.get("n_cells_infected", 0))
        pred_amas = int(stats_vals.get("n_amas", 0))
        pred_tripos = int(stats_vals.get("n_tripos", 0))
        panels.append(
            (
                f"CV Output: Cells={pred_cells} | Inf={pred_inf} | "
                f"Amas={pred_amas} | Tripos={pred_tripos}",
                overlay,
            )
        )
        comp = _make_side_by_side(panels)
        _save_png(comp_dir / safe_name, comp)

        if is_extra:
            extra_summaries.append(
                {
                    "target": sample_id,
                    "summary": {
                        "cells": pred_cells,
                        "amas": pred_amas,
                        "tripos": pred_tripos,
                        "infected": pred_inf,
                        "extracellular": int(stats_vals.get("n_extracellular", 0)),
                        "pct_infected": float(stats_vals.get("pct_infected", 0.0)),
                        "cells_1_ama": int(stats_vals.get("n_cells_1_ama", 0)),
                        "cells_2plus_ama": int(stats_vals.get("n_cells_2plus_ama", 0)),
                    },
                    "timings_ms": dict(result.timings_ms),
                }
            )

    return extra_summaries
