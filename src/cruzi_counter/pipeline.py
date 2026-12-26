"""End-to-end analysis pipeline, batch runner, session JSON persistence, and CLI."""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Optional

from .associate import ImageStats, associate_parasites_to_cells, compute_stats
from .config import DetectionConfig
from .export_excel import export_to_excel
from .io_utils import ImageSet, discover_image_sets, load_rgb_image, make_merged_rgb
from .nuclei import NucleusDetection, segment_nuclei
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
    stats: ImageStats = field(
        default_factory=lambda: compute_stats([], [])
    )
    reviewed: bool = False

    def recompute_association(self, config: DetectionConfig) -> ImageStats:
        """Re-assign amastigotes to nearest nuclei after manual edits & update stats."""
        self.stats = associate_parasites_to_cells(self.nuclei, self.parasites, config)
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
            "parasites": [p.to_dict() for p in self.parasites],
            "reviewed": self.reviewed,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "ImageAnalysisResult":
        nuclei = [NucleusDetection.from_dict(x) for x in d.get("nuclei", [])]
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
            parasites=parasites,
            reviewed=bool(d.get("reviewed", False)),
        )
        res.recompute_stats_only()
        return res


@dataclass
class SessionData:
    """A full batch analysis session that can be saved/reloaded in the desktop GUI."""

    root_dir: str
    config: DetectionConfig
    results: list[ImageAnalysisResult] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 1,
            "root_dir": self.root_dir,
            "config": self.config.to_dict(),
            "results": [r.to_dict() for r in self.results],
        }
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(target)

    @classmethod
    def load(cls, path: str | Path) -> "SessionData":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        cfg = DetectionConfig.from_dict(payload.get("config", {}))
        results = [ImageAnalysisResult.from_dict(r) for r in payload.get("results", [])]
        return cls(root_dir=payload.get("root_dir", ""), config=cfg, results=results)


def analyze_image_set(
    img_set: ImageSet,
    config: DetectionConfig | None = None,
) -> ImageAnalysisResult:
    """Run Phase 1 + Phase 2 CV pipeline on a single CH1/CH2 image set."""
    cfg = config or DetectionConfig()
    ch1 = load_rgb_image(img_set.ch1_path)
    ch2 = load_rgb_image(img_set.ch2_path)

    nuclei, nuc_labels = segment_nuclei(ch1, cfg)
    parasites = detect_parasites(ch2, cfg)
    stats = associate_parasites_to_cells(nuclei, parasites, cfg, nuclei_labels=nuc_labels)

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
        parasites=parasites,
        stats=stats,
        reviewed=False,
    )


def run_batch(
    root_dir: str | Path,
    config: DetectionConfig | None = None,
    progress_cb: Optional[Callable[[int, int, str], None]] = None,
) -> SessionData:
    """Discover and analyze all CH1/CH2 image sets under root_dir."""
    cfg = config or DetectionConfig()
    sets = discover_image_sets(root_dir)
    results: list[ImageAnalysisResult] = []
    total = len(sets)
    for idx, img_set in enumerate(sets, start=1):
        if progress_cb:
            progress_cb(idx, total, img_set.sample_id)
        results.append(analyze_image_set(img_set, cfg))
    return SessionData(root_dir=str(Path(root_dir).resolve()), config=cfg, results=results)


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
        default=Path("visualizations/overlays"),
        help="Directory to save annotated overlay PNGs (default: visualizations/overlays)",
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
        from PIL import Image

        args.overlays_dir.mkdir(parents=True, exist_ok=True)
        for res in session.results:
            ch1 = load_rgb_image(res.ch1_path)
            ch2 = load_rgb_image(res.ch2_path)
            ch4 = load_rgb_image(res.ch4_path) if res.ch4_path else make_merged_rgb(ch1, ch2)
            ov = render_overlay(ch4, res.nuclei, res.parasites, res.stats)
            safe = res.sample_id.replace("/", "_") + ".png"
            Image.fromarray(ov).save(args.overlays_dir / safe)
        print(f"Saved {len(session.results)} overlay PNGs to: {args.overlays_dir}")

    out = export_to_excel(session.results, args.output, embed_images=not args.no_images)
    print(f"Exported Excel workbook: {out} ({len(session.results)} images)")
