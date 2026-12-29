"""Legacy analysis/batch/CLI adapter over generic core and review APIs."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .core.api import (
    ConfigValues,
    HostObject,
    ImageSet,
    TargetObject,
    load_config_file,
)
from .core.api import render_overlay
from .core.io import load_rgb_image, make_merged_rgb
from .core.pipeline import (
    analyze_image_set as _analyze_image_set_core,
    detect_image_stages as _detect_image_stages_core,
)
from .profiles.tcruzi.config import CONFIG_SCHEMA, DEFAULT_CONFIG
from .profiles.tcruzi.io import discover_image_sets, safe_overlay_filename
from .profiles.tcruzi.profile import TCRUZI_PROFILE
from .review.api import ReviewedField, ReviewState, SessionData, export_to_excel
from .review.storage import save_session


@dataclass
class StageDetections:
    """Raw per-stage CV outputs produced by :func:`detect_image_stages`."""

    nuclei: Optional[list[HostObject]] = None
    border_nuclei: Optional[list[HostObject]] = None
    nuclei_labels: Optional[np.ndarray] = None
    parasites: Optional[list[TargetObject]] = None
    image_shape: Optional[tuple[int, int]] = None


def _image_hw(path: Path) -> tuple[int, int]:
    with Image.open(path) as im:
        return (int(im.height), int(im.width))


def _legacy_shape_check(
    img_set: ImageSet,
    *,
    run_ch1: bool,
    run_ch2: bool,
    expected_shape: Optional[tuple[int, int]],
) -> Optional[tuple[int, int]]:
    shapes: dict[str, tuple[Path, tuple[int, int], tuple[int, int, int]]] = {}
    if run_ch1:
        hw = _image_hw(img_set.ch1_path)
        shapes["CH1"] = (img_set.ch1_path, hw, (hw[0], hw[1], 3))
    if run_ch2:
        hw = _image_hw(img_set.ch2_path)
        shapes["CH2"] = (img_set.ch2_path, hw, (hw[0], hw[1], 3))
    if run_ch1 and run_ch2:
        p1, s1, sh1 = shapes["CH1"]
        p2, s2, sh2 = shapes["CH2"]
        if s1 != s2:
            raise ValueError(
                f"Image shape mismatch for CH1 {p1} {sh1} vs CH2 {p2} {sh2}: "
                "expected all channels to share (height, width, 3)"
            )
    if expected_shape is not None:
        expected = (int(expected_shape[0]), int(expected_shape[1]))
        for label, (path, shape, shaped) in shapes.items():
            if shape != expected:
                raise ValueError(
                    f"Image shape mismatch for {label} {path} {shaped} "
                    f"vs existing field {expected}"
                )
        if not shapes:
            return expected
    if "CH1" in shapes:
        return shapes["CH1"][1]
    if "CH2" in shapes:
        return shapes["CH2"][1]
    return None


def _legacy_validate_ch4(
    img_set: ImageSet, image_shape: Optional[tuple[int, int]]
) -> None:
    if img_set.ch4_path is None or image_shape is None:
        return
    ch4_hw = _image_hw(img_set.ch4_path)
    if ch4_hw != image_shape:
        raise ValueError(
            f"Image shape mismatch for CH4 {img_set.ch4_path} "
            f"{(ch4_hw[0], ch4_hw[1], 3)} vs field shape {image_shape}"
        )


def detect_image_stages(
    img_set: ImageSet,
    config: ConfigValues | None = None,
    *,
    run_ch1: bool = True,
    run_ch2: bool = True,
    expected_shape: tuple[int, int] | None = None,
) -> StageDetections:
    """Legacy adapter over the generic core stage runner."""
    cfg = config or DEFAULT_CONFIG
    image_shape = _legacy_shape_check(
        img_set,
        run_ch1=run_ch1,
        run_ch2=run_ch2,
        expected_shape=expected_shape,
    )
    _legacy_validate_ch4(img_set, image_shape)
    stages: list[str] = []
    if run_ch1:
        stages.append("host_detection")
    if run_ch2:
        stages.extend(("target_detection", "target_classification"))
    core = _detect_image_stages_core(
        img_set,
        TCRUZI_PROFILE,
        cfg,
        stages=stages,
        expected_shape=expected_shape,
    )
    return StageDetections(
        nuclei=list(core.hosts) if run_ch1 else None,
        border_nuclei=list(core.border_hosts) if run_ch1 else None,
        nuclei_labels=core.host_labels if run_ch1 else None,
        parasites=list(core.targets) if run_ch2 else None,
        image_shape=core.image_shape,
    )


def analyze_image_set(
    img_set: ImageSet,
    config: ConfigValues | None = None,
) -> ReviewedField:
    """Analyze one field through core and wrap it with an empty review state."""
    cfg = config or DEFAULT_CONFIG
    image_shape = _legacy_shape_check(
        img_set, run_ch1=True, run_ch2=True, expected_shape=None
    )
    _legacy_validate_ch4(img_set, image_shape)
    result = _analyze_image_set_core(img_set, TCRUZI_PROFILE, cfg)
    review_state = ReviewState.from_unreviewed(TCRUZI_PROFILE, result.targets)
    field = ReviewedField(result, review_state, reviewed=False)
    if result.host_labels is None:
        field.ensure_host_labels(cfg)
    return field


def run_batch(
    root_dir: str | Path,
    config: ConfigValues | None = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_error: Optional[Callable[[str, Exception], None]] = None,
) -> SessionData:
    """Discover and analyze all CH1/CH2 image sets under root_dir."""
    cfg = config or DEFAULT_CONFIG
    sets = discover_image_sets(root_dir)
    results: list[ReviewedField] = []
    errors: list[tuple[str, str]] = []
    cancelled = False
    total = len(sets)
    for idx, img_set in enumerate(sets, start=1):
        if cancel_check is not None and cancel_check():
            cancelled = True
            break
        if progress_cb:
            progress_cb(idx, total, img_set.sample_id)
        try:
            results.append(analyze_image_set(img_set, cfg))
        except Exception as exc:
            errors.append((img_set.sample_id, str(exc)))
            if on_error is not None:
                on_error(img_set.sample_id, exc)
    return SessionData(
        root_dir=str(Path(root_dir).resolve()),
        config=cfg,
        results=results,
        errors=errors,
        cancelled=cancelled,
    )


def cli_main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch auto-count T. cruzi infections and export to Excel."
    )
    parser.add_argument("data_dir", type=Path, help="Folder containing CH1/CH2/CH4 TIFF images")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("biocounter_results.xlsx"),
        help="Output Excel file path (default: biocounter_results.xlsx)",
    )
    parser.add_argument(
        "--session",
        type=Path,
        default=None,
        help="Optional JSON session file path to save for later GUI review",
    )
    parser.add_argument("--config", type=Path, default=None, help="Optional JSON config file")
    parser.add_argument(
        "--no-images",
        action="store_true",
        help="Skip embedding original/overlay images in Excel (faster & smaller file)",
    )
    parser.add_argument(
        "--overlays-dir",
        type=Path,
        default=None,
        help="Optional directory to save annotated overlay PNGs (disabled unless provided)",
    )
    args = parser.parse_args()

    cfg = load_config_file(args.config, CONFIG_SCHEMA) if args.config else DEFAULT_CONFIG

    def _cb(i: int, n: int, sid: str) -> None:
        print(f"[{i}/{n}] {sid}")

    session = run_batch(args.data_dir, cfg, progress_cb=_cb)
    if args.session:
        save_session(session, args.session, TCRUZI_PROFILE)
        print(f"Saved session: {args.session}")

    if args.overlays_dir:
        args.overlays_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        for field in session.results:
            ch1 = load_rgb_image(field.ch1_path)
            ch2 = load_rgb_image(field.ch2_path)
            ch4 = (
                load_rgb_image(field.ch4_path)
                if field.ch4_path
                else make_merged_rgb(ch1, ch2)
            )
            overlay_meta = TCRUZI_PROFILE.ui.overlay
            ov = render_overlay(
                ch4,
                field.hosts,
                field.targets,
                field.stats,
                style=overlay_meta.style,
                labels=overlay_meta.labels,
            )
            filename = safe_overlay_filename(field.sample_id)
            if filename in used_names:
                stem = Path(filename).stem
                counter = 2
                while f"{stem}_{counter}.png" in used_names:
                    counter += 1
                filename = f"{stem}_{counter}.png"
            used_names.add(filename)
            Image.fromarray(ov).save(args.overlays_dir / filename)
        print(f"Saved {len(session.results)} overlay PNGs to: {args.overlays_dir}")

    out = export_to_excel(
        session.results,
        args.output,
        profile=TCRUZI_PROFILE,
        embed_images=not args.no_images,
    )
    print(f"Exported Excel workbook: {out} ({len(session.results)} images)")
