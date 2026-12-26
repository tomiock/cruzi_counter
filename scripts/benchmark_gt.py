"""Benchmark Phase 1 & Phase 2 CV pipeline against the 9 contar GT images + 24hpi samples.

Always writes annotated overlay PNGs and side-by-side comparison PNGs under `visualizations/`.
"""

from __future__ import annotations

import json
from pathlib import Path
import time

import cv2
import numpy as np
from PIL import Image

from cruzi_counter.associate import associate_parasites_to_cells
from cruzi_counter.config import DetectionConfig
from cruzi_counter.io_utils import (
    discover_image_sets,
    load_rgb_image,
    make_merged_rgb,
    safe_overlay_filename,
)
from cruzi_counter.nuclei import extract_border_nuclei, segment_nuclei
from cruzi_counter.overlay import render_overlay
from cruzi_counter.parasites import detect_parasites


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


def _make_side_by_side(panels: list[tuple[str, np.ndarray]], max_panel_width: int = 900) -> np.ndarray:
    rendered = []
    for title, img in panels:
        h, w, _ = img.shape
        if w > max_panel_width:
            new_h = int(round(h * (max_panel_width / w)))
            img = cv2.resize(img, (max_panel_width, new_h), interpolation=cv2.INTER_AREA)
        rendered.append(_add_title_banner(img, title))
    # Pad heights if needed and join horizontally with a 6px separator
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


def _mae_pct(err: int, gt: int) -> str:
    return "N/A" if gt == 0 else f"{100 * err / gt:.1f}%"


def main(
    data_dir: str | Path | None = None,
    gt_path: str | Path | None = None,
    vis_root: str | Path | None = None,
) -> int:
    root = Path(__file__).resolve().parent.parent
    default_data_dir = root / "data" / "processed"
    if not default_data_dir.exists():
        default_data_dir = root / "data"
    data_dir = Path(data_dir) if data_dir is not None else default_data_dir
    gt_path = Path(gt_path) if gt_path is not None else root / "tests" / "gt_counts.json"
    vis_root = Path(vis_root) if vis_root is not None else root / "visualizations"

    gt_map = json.loads(gt_path.read_text(encoding="utf-8"))

    sets = discover_image_sets(data_dir)
    print(f"Discovered {len(sets)} total image sets under {data_dir}")

    matched_sets = [s for s in sets if s.sample_id in gt_map]
    if not matched_sets:
        print(
            f"No GT images matched under {data_dir}: discovered {len(sets)} image sets, "
            f"GT keys in {gt_path}: {len(gt_map)}."
        )
        return 1

    cfg = DetectionConfig()
    overlays_dir = vis_root / "overlays"
    comp_dir = vis_root / "comparisons"

    header = (
        f"{'Sample':<20} | {'Cells (P/GT)':<12} | {'Amas (P/GT)':<11} | "
        f"{'Tripo (P/GT)':<12} | {'InfC (P/GT)':<11} | {'Extra':>5} | {'ms':>5}"
    )
    print(header)
    print("-" * len(header))

    tot_cell_err = tot_cell_gt = 0
    tot_ama_err = tot_ama_gt = 0
    tot_tripo_err = tot_tripo_gt = 0
    tot_inf_err = tot_inf_gt = 0

    for img_set in matched_sets:
        gt = gt_map[img_set.sample_id]

        t0 = time.perf_counter()
        ch1 = load_rgb_image(img_set.ch1_path)
        ch2 = load_rgb_image(img_set.ch2_path)
        ch4 = load_rgb_image(img_set.ch4_path) if img_set.ch4_path else make_merged_rgb(ch1, ch2)

        nuclei, nuc_labels = segment_nuclei(ch1, cfg)
        parasites = detect_parasites(ch2, cfg)
        stats = associate_parasites_to_cells(
            nuclei,
            parasites,
            cfg,
            nuclei_labels=nuc_labels,
            border_nuclei=extract_border_nuclei(nuc_labels),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0

        print(
            f"{img_set.sample_id:<20} | "
            f"{stats.n_cells_total:>4}/{gt['cells']:<7} | "
            f"{stats.n_amas:>4}/{gt['amas']:<6} | "
            f"{stats.n_tripos:>4}/{gt['tripos']:<7} | "
            f"{stats.n_cells_infected:>4}/{gt['infected_cells']:<6} | "
            f"{stats.n_extracellular:>5} | {dt_ms:>5.0f}"
        )

        tot_cell_err += abs(stats.n_cells_total - gt["cells"])
        tot_cell_gt += gt["cells"]
        tot_ama_err += abs(stats.n_amas - gt["amas"])
        tot_ama_gt += gt["amas"]
        tot_tripo_err += abs(stats.n_tripos - gt["tripos"])
        tot_tripo_gt += gt["tripos"]
        tot_inf_err += abs(stats.n_cells_infected - gt["infected_cells"])
        tot_inf_gt += gt["infected_cells"]

        overlay = render_overlay(ch4, nuclei, parasites, stats)
        safe_name = safe_overlay_filename(img_set.sample_id)
        _save_png(overlays_dir / safe_name, overlay)

        panels = []
        if img_set.contar_path and img_set.contar_path.exists():
            gt_rgb = load_rgb_image(img_set.contar_path)
            panels.append(
                (
                    f"Human GT: Cells={gt['cells']} | Inf={gt['infected_cells']} | "
                    f"Amas={gt['amas']} | Tripos={gt['tripos']}",
                    gt_rgb,
                )
            )
        else:
            panels.append(("Original CH4", ch4))
        panels.append(
            (
                f"CV Output: Cells={stats.n_cells_total} | Inf={stats.n_cells_infected} | "
                f"Amas={stats.n_amas} | Tripos={stats.n_tripos}",
                overlay,
            )
        )
        comp = _make_side_by_side(panels)
        _save_png(comp_dir / safe_name, comp)

    print("-" * len(header))
    print(f"Evaluated {len(matched_sets)} matched GT samples")
    print(
        f"MAE%: Cells={_mae_pct(tot_cell_err, tot_cell_gt)} | "
        f"Amas={_mae_pct(tot_ama_err, tot_ama_gt)} | "
        f"Tripos={_mae_pct(tot_tripo_err, tot_tripo_gt)} | "
        f"InfCells={_mae_pct(tot_inf_err, tot_inf_gt)}"
    )

    # Also visualize representative 4hpi/24hpi samples across MOI10/MOI20 and New/Old
    print("\n--- Additional Condition Visualizations ---")
    extra_targets = (
        "MOI10/New/24hpi_1",
        "MOI10/Old/24hpi_1",
        "MOI20/New/4hpi_1",
        "MOI20/New/24hpi_1",
        "MOI20/Old/24hpi_2",
    )
    for target in extra_targets:
        match = next((s for s in sets if s.sample_id == target), None)
        if not match:
            continue
        t0 = time.perf_counter()
        ch1 = load_rgb_image(match.ch1_path)
        ch2 = load_rgb_image(match.ch2_path)
        ch4 = load_rgb_image(match.ch4_path) if match.ch4_path else make_merged_rgb(ch1, ch2)
        nuclei, nuc_labels = segment_nuclei(ch1, cfg)
        parasites = detect_parasites(ch2, cfg)
        stats = associate_parasites_to_cells(
            nuclei,
            parasites,
            cfg,
            nuclei_labels=nuc_labels,
            border_nuclei=extract_border_nuclei(nuc_labels),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        print(
            f"{target:<20} | Cells={stats.n_cells_total} | Inf={stats.n_cells_infected} "
            f"({stats.pct_infected:.1f}%, 1ama={stats.n_cells_1_ama}, 2+={stats.n_cells_2plus_ama}) | "
            f"Amas={stats.n_amas} | Tripos={stats.n_tripos} | Extra={stats.n_extracellular} | {dt_ms:.0f}ms"
        )
        overlay = render_overlay(ch4, nuclei, parasites, stats)
        safe_name = safe_overlay_filename(target)
        _save_png(overlays_dir / safe_name, overlay)
        comp = _make_side_by_side(
            [
                (f"Original CH4 ({target})", ch4),
                (
                    f"CV Output: Cells={stats.n_cells_total} | Inf={stats.n_cells_infected} ({stats.pct_infected:.1f}%) | "
                    f"Amas={stats.n_amas} | Tripos={stats.n_tripos}",
                    overlay,
                ),
            ]
        )
        _save_png(comp_dir / safe_name, comp)

    print(f"\nSaved full overlays to:      {overlays_dir}")
    print(f"Saved side-by-side PNGs to:  {comp_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
