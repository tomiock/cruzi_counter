"""End-to-end analysis pipeline, batch runner, session JSON persistence, and CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Optional

from PIL import Image

from .associate import ImageStats, associate_parasites_to_cells, compute_stats
from .config import DetectionConfig
from .export_excel import export_to_excel
from .io_utils import (
    ImageSet,
    discover_image_sets,
    load_rgb_image,
    make_merged_rgb,
    safe_overlay_filename,
    validate_image_shapes,
)
from .nuclei import NucleusDetection, extract_border_nuclei, segment_nuclei
from .overlay import render_overlay
from .parasites import ParasiteDetection, detect_parasites


@dataclass
class ImageAnalysisResult:
    """Full detection state and statistics for one field-of-view."""

    sample_id: str
    condition: str
    field_label: str
    field_number: int
    timepoint: str
    ch1_path: Path
    ch2_path: Path
    ch4_path: Optional[Path]
    nuclei: list[NucleusDetection] = field(default_factory=list)
    parasites: list[ParasiteDetection] = field(default_factory=list)
    border_nuclei: list[NucleusDetection] = field(default_factory=list)
    stats: ImageStats = field(
        default_factory=lambda: compute_stats([], [])
    )
    reviewed: bool = False

    def recompute_association(self, config: DetectionConfig) -> ImageStats:
        """Re-assign amastigotes to nearest nuclei after manual edits & update stats."""
        self.stats = associate_parasites_to_cells(
            self.nuclei,
            self.parasites,
            config,
            border_nuclei=self.border_nuclei,
        )
        return self.stats

    def recompute_stats_only(self) -> ImageStats:
        """Recompute stats without altering existing assignments."""
        self.stats = compute_stats(self.nuclei, self.parasites)
        return self.stats

    def to_dict(self) -> dict:
        return {
            "sample_id": self.sample_id,
            "condition": self.condition,
            "field_label": self.field_label,
            "field_number": self.field_number,
            "timepoint": self.timepoint,
            "ch1_path": str(self.ch1_path),
            "ch2_path": str(self.ch2_path),
            "ch4_path": str(self.ch4_path) if self.ch4_path else None,
            "nuclei": [n.to_dict() for n in self.nuclei],
            "border_nuclei": [b.to_dict() for b in self.border_nuclei],
            "parasites": [p.to_dict() for p in self.parasites],
            "reviewed": self.reviewed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ImageAnalysisResult":
        if not isinstance(d, dict):
            raise ValueError(
                f"Image result payload must be a JSON object, got {type(d).__name__}"
            )
        required = ("sample_id", "condition", "field_label", "ch1_path", "ch2_path")
        missing = [key for key in required if key not in d]
        if missing:
            raise ValueError(
                f"Missing required field(s) in image result: {', '.join(missing)}"
            )
        nuclei = [NucleusDetection.from_dict(x) for x in d.get("nuclei", [])]
        border_nuclei = [NucleusDetection.from_dict(x) for x in d.get("border_nuclei", [])]
        parasites = [ParasiteDetection.from_dict(x) for x in d.get("parasites", [])]
        res = cls(
            sample_id=d["sample_id"],
            condition=d["condition"],
            field_label=d["field_label"],
            field_number=int(d.get("field_number", 0)),
            timepoint=d.get("timepoint", "unknown"),
            ch1_path=Path(d["ch1_path"]),
            ch2_path=Path(d["ch2_path"]),
            ch4_path=Path(d["ch4_path"]) if d.get("ch4_path") else None,
            nuclei=nuclei,
            border_nuclei=border_nuclei,
            parasites=parasites,
            reviewed=bool(d.get("reviewed", False)),
        )
        res.recompute_stats_only()
        return res


SESSION_VERSION = 1
SUPPORTED_SESSION_VERSIONS = (SESSION_VERSION,)


@dataclass
class SessionData:
    """A full batch analysis session that can be saved/reloaded in the desktop GUI."""

    root_dir: str
    config: DetectionConfig
    results: list[ImageAnalysisResult] = field(default_factory=list)
    errors: list[tuple[str, str]] = field(default_factory=list)
    cancelled: bool = False

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": SESSION_VERSION,
            "root_dir": self.root_dir,
            "config": self.config.to_dict(),
            "results": [r.to_dict() for r in self.results],
            "errors": [[sample_id, message] for sample_id, message in self.errors],
            "cancelled": bool(self.cancelled),
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "SessionData":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise ValueError(
                f"Session file must contain a JSON object, got {type(payload).__name__}"
            )
        if "version" not in payload:
            raise ValueError(
                "Session file is missing required 'version' field; "
                f"supported versions: {list(SUPPORTED_SESSION_VERSIONS)}"
            )
        version = payload["version"]
        if (
            not isinstance(version, int)
            or isinstance(version, bool)
            or version not in SUPPORTED_SESSION_VERSIONS
        ):
            raise ValueError(
                f"Unsupported session version {version!r}; "
                f"supported versions: {list(SUPPORTED_SESSION_VERSIONS)}"
            )

        root_dir = payload.get("root_dir", "")
        if not isinstance(root_dir, str):
            raise ValueError(
                f"Session 'root_dir' must be a string, got {type(root_dir).__name__}"
            )
        cfg_raw = payload.get("config", {})
        if not isinstance(cfg_raw, dict):
            raise ValueError(
                f"Session 'config' must be a JSON object, got {type(cfg_raw).__name__}"
            )
        results_raw = payload.get("results", [])
        if not isinstance(results_raw, list):
            raise ValueError(
                f"Session 'results' must be a list, got {type(results_raw).__name__}"
            )

        cfg = DetectionConfig.from_dict(cfg_raw)
        results: list[ImageAnalysisResult] = []
        for idx, raw_result in enumerate(results_raw):
            try:
                results.append(ImageAnalysisResult.from_dict(raw_result))
            except ValueError as exc:
                raise ValueError(f"Session result #{idx}: {exc}") from exc
        errors = [
            (str(entry[0]), str(entry[1]))
            for entry in payload.get("errors", [])
            if isinstance(entry, (list, tuple)) and len(entry) >= 2
        ]
        return cls(
            root_dir=root_dir,
            config=cfg,
            results=results,
            errors=errors,
            cancelled=bool(payload.get("cancelled", False)),
        )


def analyze_image_set(
    img_set: ImageSet,
    config: DetectionConfig | None = None,
) -> ImageAnalysisResult:
    """Run Phase 1 + Phase 2 CV pipeline on a single CH1/CH2 image set."""
    cfg = config or DetectionConfig()
    ch1 = load_rgb_image(img_set.ch1_path)
    ch2 = load_rgb_image(img_set.ch2_path)
    try:
        validate_image_shapes(ch1, ch2)
    except ValueError as exc:
        raise ValueError(
            f"Image shape mismatch for CH1 {img_set.ch1_path} {ch1.shape} vs "
            f"CH2 {img_set.ch2_path} {ch2.shape}: {exc}"
        ) from exc
    if img_set.ch4_path is not None:
        with Image.open(img_set.ch4_path) as ch4_im:
            ch4_hw = (ch4_im.height, ch4_im.width)
        if ch4_hw != ch1.shape[:2]:
            raise ValueError(
                f"Image shape mismatch for CH4 {img_set.ch4_path} "
                f"{(ch4_hw[0], ch4_hw[1], 3)} vs CH1 {img_set.ch1_path} {ch1.shape}"
            )

    nuclei, nuc_labels = segment_nuclei(ch1, cfg)
    border_nuclei = extract_border_nuclei(nuc_labels)
    parasites = detect_parasites(ch2, cfg)
    stats = associate_parasites_to_cells(
        nuclei,
        parasites,
        cfg,
        nuclei_labels=nuc_labels,
        border_nuclei=border_nuclei,
    )

    return ImageAnalysisResult(
        sample_id=img_set.sample_id,
        condition=img_set.condition,
        field_label=img_set.field_label,
        field_number=img_set.field_number,
        timepoint=img_set.timepoint,
        ch1_path=img_set.ch1_path,
        ch2_path=img_set.ch2_path,
        ch4_path=img_set.ch4_path,
        nuclei=nuclei,
        border_nuclei=border_nuclei,
        parasites=parasites,
        stats=stats,
        reviewed=False,
    )


def run_batch(
    root_dir: str | Path,
    config: DetectionConfig | None = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
    cancel_check: Optional[Callable[[], bool]] = None,
    on_error: Optional[Callable[[str, Exception], None]] = None,
) -> SessionData:
    """Discover and analyze all CH1/CH2 image sets under root_dir.

    Per-image failures are isolated into `SessionData.errors` (and reported through
    `on_error`) so the rest of the batch keeps running. `cancel_check` is polled before
    each image; when it returns True the partial session is returned with
    `cancelled=True`.
    """
    cfg = config or DetectionConfig()
    sets = discover_image_sets(root_dir)
    results: list[ImageAnalysisResult] = []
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
        default=Path("cruzi_results.xlsx"),
        help="Output Excel file path (default: cruzi_results.xlsx)",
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

    cfg = DetectionConfig.load(args.config) if args.config else DetectionConfig()

    def _cb(i: int, n: int, sid: str) -> None:
        print(f"[{i}/{n}] {sid}")

    session = run_batch(args.data_dir, cfg, progress_cb=_cb)
    if args.session:
        session.save(args.session)
        print(f"Saved session: {args.session}")

    if args.overlays_dir:
        args.overlays_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        for res in session.results:
            ch1 = load_rgb_image(res.ch1_path)
            ch2 = load_rgb_image(res.ch2_path)
            ch4 = load_rgb_image(res.ch4_path) if res.ch4_path else make_merged_rgb(ch1, ch2)
            ov = render_overlay(ch4, res.nuclei, res.parasites, res.stats)
            filename = safe_overlay_filename(res.sample_id)
            if filename in used_names:
                stem = Path(filename).stem
                counter = 2
                while f"{stem}_{counter}.png" in used_names:
                    counter += 1
                filename = f"{stem}_{counter}.png"
            used_names.add(filename)
            Image.fromarray(ov).save(args.overlays_dir / filename)
        print(f"Saved {len(session.results)} overlay PNGs to: {args.overlays_dir}")

    out = export_to_excel(session.results, args.output, embed_images=not args.no_images)
    print(f"Exported Excel workbook: {out} ({len(session.results)} images)")
