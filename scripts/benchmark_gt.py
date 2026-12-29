"""Benchmark Phase 1 & Phase 2 CV pipeline against contar GT images and all available fields.

The benchmark reports GT metrics observationally and also emits subgroup aggregates and
per-stage timings for every discoverable field, including fields with no GT ("no GT").
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
import os
from pathlib import Path
import re
import time

import cv2
import numpy as np
from PIL import Image

from biocounter.profiles.tcruzi.association import associate_parasites_to_cells
from biocounter.core.config import ConfigValues
from biocounter.profiles.tcruzi.config import DEFAULT_CONFIG
from biocounter.core.io import load_rgb_image, make_merged_rgb
from biocounter.profiles.tcruzi.io import discover_image_sets, safe_overlay_filename
from biocounter.profiles.tcruzi.detection.nuclei import (
    extract_border_nuclei,
    segment_nuclei,
)
from biocounter.core.api import render_overlay
from biocounter.profiles.tcruzi.detection.parasites import detect_parasites
from biocounter.profiles.tcruzi.profile import TCRUZI_PROFILE


_GT_FIELDS = ("cells", "amas", "tripos", "infected_cells")
_METRIC_ALIASES = {
    "cells": ("cells",),
    "amas": ("amas",),
    "tripos": ("tripos",),
    "infected_cells": ("infected", "infected_cells", "infcells"),
}
_PREDICTED_COUNTS = (
    "cells",
    "amas",
    "tripos",
    "extracellular",
    "total_parasites",
    "infected_cells",
    "uninfected_cells",
    "cells_1_ama",
    "cells_2plus_ama",
)
_STAGE_KEYS = ("load", "nuclei", "parasites", "association", "total")
_GROUP_DIMENSIONS = ("condition", "timepoint", "moi", "population")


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


def _fmt_metric(value: float | None) -> str:
    return "N/A" if value is None else f"{value:.1f}%"


def _derive_groups(img_set) -> dict[str, str]:
    text = f"{getattr(img_set, 'sample_id', '')} {getattr(img_set, 'condition', '')}"
    tokens = [tok for tok in re.split(r"[^A-Za-z0-9]+", text) if tok]
    moi = next((tok.upper() for tok in tokens if re.fullmatch(r"MOI\d+", tok, re.IGNORECASE)), "unknown")
    population = next((tok.capitalize() for tok in tokens if tok.lower() in ("new", "old")), "unknown")
    timepoint = getattr(img_set, "timepoint", "") or ""
    if not timepoint:
        timepoint = next((tok.lower() for tok in tokens if re.fullmatch(r"\d+hpi", tok, re.IGNORECASE)), "unknown")
    condition = getattr(img_set, "condition", "") or "unknown"
    return {
        "condition": condition,
        "timepoint": timepoint,
        "moi": moi,
        "population": population,
    }


def _predicted_dict(stats) -> dict:
    return {
        "cells": int(stats.n_cells_total),
        "amas": int(stats.n_amas),
        "tripos": int(stats.n_tripos),
        "extracellular": int(stats.n_extracellular),
        "total_parasites": int(stats.n_total_parasites),
        "infected_cells": int(stats.n_cells_infected),
        "uninfected_cells": int(stats.n_cells_uninfected),
        "cells_1_ama": int(stats.n_cells_1_ama),
        "cells_2plus_ama": int(stats.n_cells_2plus_ama),
        "pct_infected": round(float(stats.pct_infected), 2),
        "amas_per_infected_cell": round(float(stats.amas_per_infected_cell), 2),
    }


def _metric_names(key: str) -> tuple[str, ...]:
    return _METRIC_ALIASES[key]


def _field_metrics(record: dict) -> dict:
    timings = record["timings_ms"]
    metrics: dict[str, float | int | None] = {
        "load_ms": timings["load"],
        "nuclei_ms": timings["nuclei"],
        "parasites_ms": timings["parasites"],
        "association_ms": timings["association"],
        "total_ms": timings["total"],
    }
    if record["has_gt"]:
        gt = record["gt"]
        errors = record["errors"]
        for key in _GT_FIELDS:
            err = int(errors[key])
            gt_value = int(gt[key])
            pct = None if gt_value == 0 else 100.0 * err / gt_value
            for alias in _metric_names(key):
                metrics[f"{alias}_mae"] = err
                metrics[f"{alias}_mae_pct"] = pct
    return metrics


def _aggregate_records(records: list[dict]) -> dict:
    n_fields = len(records)
    n_gt_fields = sum(1 for record in records if record["has_gt"])
    predicted = {
        key: int(sum(record["predicted"][key] for record in records))
        for key in _PREDICTED_COUNTS
    }
    gt_totals = {key: 0 for key in _GT_FIELDS}
    abs_errors = {key: 0 for key in _GT_FIELDS}
    for record in records:
        if not record["has_gt"]:
            continue
        for key in _GT_FIELDS:
            gt_totals[key] += int(record["gt"][key])
            abs_errors[key] += int(record["errors"][key])

    metrics: dict[str, float | int | None] = {}
    for key in _GT_FIELDS:
        err = abs_errors[key]
        gt_total = gt_totals[key]
        pct = None if gt_total == 0 else 100.0 * err / gt_total
        for alias in _metric_names(key):
            metrics[f"{alias}_mae"] = err if n_gt_fields > 0 else None
            metrics[f"{alias}_mae_pct"] = pct

    timing_values: dict[str, list[float]] = {key: [] for key in _STAGE_KEYS}
    for record in records:
        for key in _STAGE_KEYS:
            timing_values[key].append(float(record["timings_ms"][key]))
    timings_ms = {
        f"mean_{key}_ms": (sum(values) / len(values) if values else 0.0)
        for key, values in timing_values.items()
    }
    timings_ms["max_total_ms"] = max(timing_values["total"]) if timing_values["total"] else 0.0
    metrics.update(timings_ms)

    return {
        "n_fields": n_fields,
        "n_gt_fields": n_gt_fields,
        "n_fields_sin_gt": n_fields - n_gt_fields,
        "predicted": predicted,
        "gt_totals": gt_totals,
        "abs_errors": abs_errors,
        "metrics": metrics,
        "timings_ms": timings_ms,
    }


def _run_stages(
    ch1: np.ndarray,
    ch2: np.ndarray,
    cfg: ConfigValues,
    segment_fn,
    detect_fn,
    associate_fn,
):
    """Run the three production stages at their public seams and time each stage."""
    t0 = time.perf_counter()
    nuclei, nuc_labels = segment_fn(ch1, cfg)
    t1 = time.perf_counter()
    border_nuclei = extract_border_nuclei(nuc_labels)
    parasites = detect_fn(ch2, cfg)
    t2 = time.perf_counter()
    stats = associate_fn(
        nuclei,
        parasites,
        cfg,
        nuclei_labels=nuc_labels,
        border_nuclei=border_nuclei,
    )
    t3 = time.perf_counter()
    timings_ms = {
        "nuclei": (t1 - t0) * 1000.0,
        "parasites": (t2 - t1) * 1000.0,
        "association": (t3 - t2) * 1000.0,
        "cv_total": (t3 - t0) * 1000.0,
    }
    return nuclei, parasites, stats, timings_ms


def _build_field_record(
    img_set,
    groups: dict[str, str],
    gt: dict | None,
    stats,
    timings_ms: dict[str, float],
) -> dict:
    predicted = _predicted_dict(stats)
    has_gt = gt is not None
    gt_norm = None
    errors = None
    if gt is not None:
        gt_norm = {key: int(gt.get(key, 0)) for key in _GT_FIELDS}
        errors = {key: abs(int(predicted[key]) - gt_norm[key]) for key in _GT_FIELDS}
    record = {
        "sample_id": img_set.sample_id,
        **groups,
        "has_gt": has_gt,
        "gt_status": "with GT" if has_gt else "no GT",
        "gt": gt_norm,
        "predicted": predicted,
        "errors": errors,
        "timings_ms": {key: float(timings_ms[key]) for key in _STAGE_KEYS},
    }
    record["metrics"] = _field_metrics(record)
    return record


def _analyze_field(
    task,
    *,
    cfg: ConfigValues,
    overlays_dir: Path,
    comp_dir: Path,
    segment_fn,
    detect_fn,
    associate_fn,
) -> dict:
    """Analyze one field (and optionally render its visuals) in isolation."""
    img_set, gt, groups, need_vis, is_extra = task
    t_load0 = time.perf_counter()
    ch1 = load_rgb_image(img_set.ch1_path)
    ch2 = load_rgb_image(img_set.ch2_path)
    ch4 = None
    if need_vis:
        ch4 = load_rgb_image(img_set.ch4_path) if img_set.ch4_path else make_merged_rgb(ch1, ch2)
    load_ms = (time.perf_counter() - t_load0) * 1000.0

    nuclei, parasites, stats, stage_timings = _run_stages(
        ch1, ch2, cfg, segment_fn, detect_fn, associate_fn
    )
    total_ms = load_ms + stage_timings["cv_total"]
    timings_ms = {
        "load": load_ms,
        "nuclei": stage_timings["nuclei"],
        "parasites": stage_timings["parasites"],
        "association": stage_timings["association"],
        "total": total_ms,
    }
    record = _build_field_record(img_set, groups, gt, stats, timings_ms)

    if need_vis:
        assert ch4 is not None
        overlay_meta = TCRUZI_PROFILE.ui.overlay
        overlay = render_overlay(
            ch4,
            nuclei,
            parasites,
            stats,
            style=overlay_meta.style,
            labels=overlay_meta.labels,
        )
        safe_name = safe_overlay_filename(img_set.sample_id)
        _save_png(overlays_dir / safe_name, overlay)

        panels = []
        if gt is not None:
            if img_set.contar_path and img_set.contar_path.exists():
                gt_rgb = load_rgb_image(img_set.contar_path)
                panels.append(
                    (
                        f"Human GT: Cells={gt.get('cells', 0)} | Inf={gt.get('infected_cells', 0)} | "
                        f"Amas={gt.get('amas', 0)} | Tripos={gt.get('tripos', 0)}",
                        gt_rgb,
                    )
                )
            else:
                panels.append(("Original CH4", ch4))
        else:
            panels.append((f"Original CH4 ({img_set.sample_id})", ch4))
        panels.append(
            (
                f"CV Output: Cells={stats.n_cells_total} | Inf={stats.n_cells_infected} | "
                f"Amas={stats.n_amas} | Tripos={stats.n_tripos}",
                overlay,
            )
        )
        comp = _make_side_by_side(panels)
        _save_png(comp_dir / safe_name, comp)

    summary = {
        "cells": int(stats.n_cells_total),
        "amas": int(stats.n_amas),
        "tripos": int(stats.n_tripos),
        "infected": int(stats.n_cells_infected),
        "extracellular": int(stats.n_extracellular),
        "pct_infected": float(stats.pct_infected),
        "cells_1_ama": int(stats.n_cells_1_ama),
        "cells_2plus_ama": int(stats.n_cells_2plus_ama),
    }
    extra = (
        {"target": img_set.sample_id, "summary": summary, "timings_ms": timings_ms}
        if is_extra
        else None
    )
    return {"record": record, "summary": summary, "extra": extra}


def _lookup_metric(report: dict, name: str) -> float | int | None:
    parts = [part for part in name.strip().split(".") if part]
    if not parts:
        raise KeyError(name)
    if len(parts) == 1:
        return report["metrics"].get(parts[0])
    if parts[0] == "global":
        container = report["global"]["metrics"]
        key = ".".join(parts[1:])
        if key.startswith("metrics."):
            key = key[len("metrics.") :]
        return container.get(key)
    if parts[0] in _GROUP_DIMENSIONS:
        if len(parts) < 3:
            raise KeyError(name)
        dimension = parts[0]
        metric = parts[-1]
        group_key = ".".join(parts[1:-1])
        group = report["subgroups"].get(dimension, {}).get(group_key)
        if group is None:
            raise KeyError(name)
        return group["metrics"].get(metric)
    if parts[0] in ("field", "fields"):
        if len(parts) < 3:
            raise KeyError(name)
        metric = parts[-1]
        sample_id = ".".join(parts[1:-1])
        record = next((item for item in report["fields"] if item["sample_id"] == sample_id), None)
        if record is None:
            raise KeyError(name)
        return record["metrics"].get(metric)
    raise KeyError(name)


def _parse_fail_over_specs(fail_over: str | list[str] | tuple[str, ...] | None) -> list[tuple[str, float]]:
    if fail_over is None:
        return []
    specs = [fail_over] if isinstance(fail_over, str) else list(fail_over)
    parsed: list[tuple[str, float]] = []
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"expected <metric>=<threshold>, got {spec!r}")
        metric, raw_threshold = spec.split("=", 1)
        metric = metric.strip()
        if not metric:
            raise ValueError(f"empty metric in {spec!r}")
        try:
            threshold = float(raw_threshold)
        except ValueError as exc:
            raise ValueError(f"invalid threshold in {spec!r}") from exc
        parsed.append((metric, threshold))
    return parsed


def _evaluate_fail_over(report: dict, specs: list[tuple[str, float]]) -> None:
    checks: list[dict] = []
    violations: list[dict] = []
    for metric, threshold in specs:
        try:
            value = _lookup_metric(report, metric)
        except KeyError:
            value = None
        entry: dict = {
            "metric": metric,
            "threshold": threshold,
            "value": value,
            "passed": value is not None and float(value) <= threshold,
        }
        if value is None:
            entry["reason"] = "metric missing or no GT denominator"
        checks.append(entry)
        if not entry["passed"]:
            violations.append(entry)
    report["fail_over"] = {
        "checks": checks,
        "passed": not violations,
        "violations": violations,
    }


def _print_gate_results(checks: list[dict]) -> None:
    for check in checks:
        value = check["value"]
        value_text = "N/A" if value is None else f"{float(value):.2f}"
        status = "PASS" if check["passed"] else "FAIL"
        print(f"GATE {status}: {check['metric']}={value_text} (threshold <= {check['threshold']})")
        if not check["passed"] and check.get("reason"):
            print(f"  reason: {check['reason']}")


def _default_data_dir(root: Path) -> Path:
    standardized = root / "data" / "standardized" / "images" / "keyence_moi"
    if standardized.exists():
        return standardized
    processed = root / "data" / "processed"
    if processed.exists():
        return processed
    return root / "data"


def _default_gt_path(root: Path) -> Path:
    standardized = root / "data" / "standardized" / "solutions" / "keyence_moi"
    if standardized.exists():
        return standardized
    return root / "tests" / "gt_counts.json"


def _load_solution_dir_gt(gt_dir: Path) -> dict:
    gt_map: dict = {}
    for path in sorted(gt_dir.rglob("*.json")):
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"{path}: expected a JSON object")
        sample_id = payload.get("sample_id")
        counts = payload.get("counts")
        if not isinstance(sample_id, str) or not sample_id:
            raise ValueError(f"{path}: expected non-empty string 'sample_id'")
        if not isinstance(counts, dict):
            raise ValueError(f"{path}: expected JSON object 'counts'")
        for key in _GT_FIELDS:
            value = counts.get(key)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(
                    f"{path}: counts[{key!r}] must be an integer for benchmark GT"
                )
        if sample_id in gt_map:
            raise ValueError(f"{path}: duplicate sample_id {sample_id!r}")
        gt_map[sample_id] = counts
    if not gt_map:
        raise ValueError("no solution *.json files found")
    return gt_map


def _load_gt_map(gt_path: Path) -> dict:
    if gt_path.is_dir():
        return _load_solution_dir_gt(gt_path)
    payload = json.loads(gt_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("expected a JSON object")
    return payload


def main(
    data_dir: str | Path | None = None,
    gt_path: str | Path | None = None,
    vis_root: str | Path | None = None,
    json_out: str | Path | None = None,
    fail_over: str | list[str] | None = None,
    segment_fn=None,
    detect_fn=None,
    associate_fn=None,
    save_visuals: bool = True,
    jobs: int | None = None,
) -> int:
    root = Path(__file__).resolve().parent.parent
    data_dir = Path(data_dir) if data_dir is not None else _default_data_dir(root)
    gt_path = Path(gt_path) if gt_path is not None else _default_gt_path(root)
    vis_root = Path(vis_root) if vis_root is not None else root / "visualizations"

    try:
        gt_map = _load_gt_map(gt_path)
    except TypeError:
        print(f"Could not read GT file {gt_path}: expected a JSON object")
        return 1
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Could not read GT file {gt_path}: {exc}")
        return 1

    sets = discover_image_sets(data_dir)
    print(f"Discovered {len(sets)} total image sets under {data_dir}")
    if not sets:
        print(
            f"No image sets discovered under {data_dir}: discovered 0 image sets, "
            f"GT keys in {gt_path}: {len(gt_map)}."
        )
        return 1

    matched_count = sum(1 for img_set in sets if img_set.sample_id in gt_map)
    if matched_count == 0:
        print(
            f"No GT images matched under {data_dir}: discovered {len(sets)} image sets; "
            "reporting all fields as no GT."
        )

    try:
        fail_over_specs = _parse_fail_over_specs(fail_over)
    except ValueError as exc:
        print(f"Invalid --fail-over: {exc}")
        return 2

    cfg = DEFAULT_CONFIG
    injected_callables = segment_fn is not None or detect_fn is not None or associate_fn is not None
    segment_fn = segment_fn or segment_nuclei
    detect_fn = detect_fn or detect_parasites
    associate_fn = associate_fn or associate_parasites_to_cells
    if injected_callables:
        effective_jobs = 1
    elif jobs is None:
        effective_jobs = min(4, os.cpu_count() or 1)
    else:
        effective_jobs = max(1, int(jobs))
    effective_jobs = min(effective_jobs, len(sets))
    overlays_dir = vis_root / "overlays"
    comp_dir = vis_root / "comparisons"

    header = (
        f"{'Sample':<20} | {'Cells (P/GT)':<12} | {'Amas (P/GT)':<11} | "
        f"{'Tripo (P/GT)':<12} | {'InfC (P/GT)':<11} | {'Extra':>5} | {'ms':>5}"
    )
    print(header)
    print("-" * len(header))

    extra_targets = (
        "MOI10/New/24hpi_1",
        "MOI10/Old/24hpi_1",
        "MOI20/New/4hpi_1",
        "MOI20/New/24hpi_1",
        "MOI20/Old/24hpi_2",
    )
    extra_target_set = set(extra_targets)
    extra_summaries: list[dict] = []
    records: list[dict] = []

    tasks = []
    for img_set in sets:
        is_gt = img_set.sample_id in gt_map
        is_extra = img_set.sample_id in extra_target_set
        need_vis = bool(save_visuals and (is_gt or is_extra))
        gt = gt_map.get(img_set.sample_id)
        groups = _derive_groups(img_set)
        tasks.append((img_set, gt, groups, need_vis, is_extra))

    if any(task[3] for task in tasks):
        overlays_dir.mkdir(parents=True, exist_ok=True)
        comp_dir.mkdir(parents=True, exist_ok=True)

    worker = partial(
        _analyze_field,
        cfg=cfg,
        overlays_dir=overlays_dir,
        comp_dir=comp_dir,
        segment_fn=segment_fn,
        detect_fn=detect_fn,
        associate_fn=associate_fn,
    )
    if effective_jobs > 1:
        with ThreadPoolExecutor(max_workers=effective_jobs) as executor:
            results = list(executor.map(worker, tasks))
    else:
        results = [worker(task) for task in tasks]

    for img_set, result in zip(sets, results):
        record = result["record"]
        summary = result["summary"]
        records.append(record)
        total_ms = record["timings_ms"]["total"]
        gt = record["gt"]

        if gt is not None:
            print(
                f"{img_set.sample_id:<20} | "
                f"{summary['cells']:>4}/{gt.get('cells', 0):<7} | "
                f"{summary['amas']:>4}/{gt.get('amas', 0):<6} | "
                f"{summary['tripos']:>4}/{gt.get('tripos', 0):<7} | "
                f"{summary['infected']:>4}/{gt.get('infected_cells', 0):<6} | "
                f"{summary['extracellular']:>5} | {total_ms:>5.0f}"
            )
        else:
            print(
                f"{img_set.sample_id:<20} | "
                f"{summary['cells']:>4}/no GT    | "
                f"{summary['amas']:>4}/no GT   | "
                f"{summary['tripos']:>4}/no GT    | "
                f"{summary['infected']:>4}/no GT    | "
                f"{summary['extracellular']:>5} | {total_ms:>5.0f}"
            )

        if result["extra"] is not None:
            extra_summaries.append(result["extra"])

    global_agg = _aggregate_records(records)
    subgroups: dict[str, dict[str, dict]] = {dimension: {} for dimension in _GROUP_DIMENSIONS}
    for dimension in _GROUP_DIMENSIONS:
        values = sorted({record[dimension] for record in records})
        for value in values:
            group_records = [record for record in records if record[dimension] == value]
            subgroups[dimension][value] = _aggregate_records(group_records)

    report = {
        "data_dir": str(data_dir),
        "gt_path": str(gt_path),
        "n_fields": len(records),
        "n_gt_fields": global_agg["n_gt_fields"],
        "n_fields_sin_gt": global_agg["n_fields_sin_gt"],
        "metrics": global_agg["metrics"],
        "global": global_agg,
        "subgroups": subgroups,
        "fields": records,
    }
    _evaluate_fail_over(report, fail_over_specs)

    if json_out is not None:
        json_path = Path(json_out)
        json_path.parent.mkdir(parents=True, exist_ok=True)
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("-" * len(header))
    print(f"Evaluated {global_agg['n_gt_fields']} matched GT samples")
    print(
        f"Evaluated {len(records)} total fields "
        f"({global_agg['n_gt_fields']} with GT, {global_agg['n_fields_sin_gt']} no GT)"
    )
    metrics = global_agg["metrics"]
    tot_cell_err = global_agg["abs_errors"]["cells"]
    tot_cell_gt = global_agg["gt_totals"]["cells"]
    tot_ama_err = global_agg["abs_errors"]["amas"]
    tot_ama_gt = global_agg["gt_totals"]["amas"]
    tot_tripo_err = global_agg["abs_errors"]["tripos"]
    tot_tripo_gt = global_agg["gt_totals"]["tripos"]
    tot_inf_err = global_agg["abs_errors"]["infected_cells"]
    tot_inf_gt = global_agg["gt_totals"]["infected_cells"]
    print(
        f"MAE%: Cells={_mae_pct(tot_cell_err, tot_cell_gt)} | "
        f"Amas={_mae_pct(tot_ama_err, tot_ama_gt)} | "
        f"Tripos={_mae_pct(tot_tripo_err, tot_tripo_gt)} | "
        f"InfCells={_mae_pct(tot_inf_err, tot_inf_gt)}"
    )

    print("\n--- Subgroup breakdown ---")
    for dimension in _GROUP_DIMENSIONS:
        for value, agg in subgroups[dimension].items():
            group_metrics = agg["metrics"]
            print(
                f"{dimension}={value}: fields={agg['n_fields']} "
                f"(gt={agg['n_gt_fields']}, no GT={agg['n_fields_sin_gt']}) | "
                f"Cells MAE%={_fmt_metric(group_metrics['cells_mae_pct'])} | "
                f"Amas MAE%={_fmt_metric(group_metrics['amas_mae_pct'])} | "
                f"Tripos MAE%={_fmt_metric(group_metrics['tripos_mae_pct'])} | "
                f"InfCells MAE%={_fmt_metric(group_metrics['infected_mae_pct'])} | "
                f"mean_total_ms={group_metrics['mean_total_ms']:.1f}"
            )

    if extra_summaries:
        print("\n--- Additional Condition Visualizations ---")
        for item in extra_summaries:
            summary = item["summary"]
            timings_ms = item["timings_ms"]
            print(
                f"{item['target']:<20} | Cells={summary['cells']} | Inf={summary['infected']} "
                f"({summary['pct_infected']:.1f}%, 1ama={summary['cells_1_ama']}, "
                f"2+={summary['cells_2plus_ama']}) | "
                f"Amas={summary['amas']} | Tripos={summary['tripos']} | "
                f"Extra={summary['extracellular']} | {timings_ms['total']:.0f}ms"
            )

    if report["fail_over"]["checks"]:
        print("\n--- Fail-over gates ---")
        _print_gate_results(report["fail_over"]["checks"])

    if save_visuals:
        print(f"\nSaved full overlays to:      {overlays_dir}")
        print(f"Saved side-by-side PNGs to:  {comp_dir}")
    if json_out is not None:
        print(f"Saved JSON report to:        {Path(json_out)}")

    return 0 if report["fail_over"]["passed"] else 2


def _parse_cli_args(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=None, help="Directory with image sets")
    parser.add_argument(
        "--gt",
        type=Path,
        default=None,
        help=(
            "GT JSON file or directory of solution JSONs "
            "(default data/standardized/solutions/keyence_moi if present, else tests/gt_counts.json)"
        ),
    )
    parser.add_argument("--vis-root", type=Path, default=None, help="Root directory for visualizations")
    parser.add_argument("--json", dest="json_out", type=Path, default=None, help="Write JSON report to this path")
    parser.add_argument(
        "--fail-over",
        action="append",
        default=None,
        metavar="METRIC=THRESHOLD",
        help=(
            "Fail with non-zero exit if metric exceeds threshold; may be repeated. "
            "Examples: amas_mae_pct=10, timepoint.24hpi.cells_mae_pct=20"
        ),
    )
    parser.add_argument("--no-visuals", action="store_true", help="Skip overlay/comparison PNG rendering")
    parser.add_argument(
        "--jobs",
        type=int,
        default=None,
        help=(
            "Number of worker threads for field analysis (default: min(4, CPU count); "
            "use 1 for sequential). Injected detector callables always force sequential mode."
        ),
    )
    return parser.parse_args(argv)


def cli(argv: list[str] | None = None) -> int:
    args = _parse_cli_args(argv)
    return main(
        data_dir=args.data_dir,
        gt_path=args.gt,
        vis_root=args.vis_root,
        json_out=args.json_out,
        fail_over=args.fail_over,
        save_visuals=not args.no_visuals,
        jobs=args.jobs,
    )


if __name__ == "__main__":
    raise SystemExit(cli())
