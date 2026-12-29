"""End-to-end analysis pipeline, batch runner, session JSON persistence, and CLI."""

from __future__ import annotations

import argparse
import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from PIL import Image

from .profiles.tcruzi.association import associate_parasites_to_cells, compute_stats
from .core.config import ConfigValues, load_config_file
from .core.pipeline import (
    analyze_image_set as _analyze_image_set_core,
    detect_image_stages as _detect_image_stages_core,
)
from .core.storage import pack_label_map, unpack_label_map
from .profiles.tcruzi.config import CONFIG_SCHEMA, DEFAULT_CONFIG
from .profiles.tcruzi.profile import TCRUZI_PROFILE
from .export_excel import export_to_excel
from .core.io import load_rgb_image, make_merged_rgb
from .core.models import FieldStats, HostObject, ImageSet, TargetObject
from .profiles.tcruzi.io import discover_image_sets, safe_overlay_filename
from .core.geometry import rasterize_nuclei_labels
from .overlay import render_overlay
from .profiles.tcruzi.profile import TCRUZI_PROFILE
from .review.api import ReviewState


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
    nuclei: list[HostObject] = field(default_factory=list)
    parasites: list[TargetObject] = field(default_factory=list)
    border_nuclei: list[HostObject] = field(default_factory=list)
    stats: FieldStats = field(
        default_factory=lambda: compute_stats([], [])
    )
    reviewed: bool = False
    nuclei_labels: Optional[np.ndarray] = None
    image_width: int = 0
    image_height: int = 0
    r_mem_px: float = 0.0
    reference_info: dict = field(default_factory=dict)
    border_eval_state: str = ""
    membrane_unknown: bool = False
    border_warning: Optional[str] = None
    # Lazy: unreviewed and legacy-v1 results keep None. Reviewed results own
    # the authoritative decisions and derived counts for this field.
    review_state: Optional[ReviewState] = None
    # Runtime-only baseline config last applied to this field (not serialized).
    applied_config: Optional[ConfigValues] = field(
        default=None, repr=False, compare=False
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "_labels_geometry_key",
            self._geometry_signature() if self.nuclei_labels is not None else None,
        )

    def __setattr__(self, name: str, value) -> None:
        object.__setattr__(self, name, value)
        if name == "nuclei_labels":
            object.__setattr__(
                self,
                "_labels_geometry_key",
                self._geometry_signature() if value is not None else None,
            )
        elif name in ("nuclei", "border_nuclei"):
            object.__setattr__(self, "nuclei_labels", None)
            object.__setattr__(self, "_labels_geometry_key", None)

    def _geometry_signature(self) -> tuple:
        def _item(item: HostObject) -> tuple:
            contour = None
            if item.contour_xy is not None:
                contour = tuple(
                    (round(float(px), 3), round(float(py), 3))
                    for px, py in item.contour_xy
                )
            return (
                int(item.id),
                round(float(item.x), 4),
                round(float(item.y), 4),
                int(item.area),
                round(float(item.equiv_radius), 4),
                round(float(item.solidity), 4),
                contour,
            )

        return (
            tuple(_item(n) for n in self.nuclei),
            tuple(_item(b) for b in self.border_nuclei),
        )

    def labels_conform_to_geometry(self) -> bool:
        """True when the cached label map (if any) matches current geometry."""
        if self.nuclei_labels is None:
            return True
        return getattr(self, "_labels_geometry_key", None) == self._geometry_signature()

    def invalidate_nuclei_labels(self) -> None:
        """Drop cached labels after a geometry mutation (None cache is conforming)."""
        self.nuclei_labels = None

    @property
    def hosts(self) -> list[HostObject]:
        return self.nuclei

    @hosts.setter
    def hosts(self, value: list[HostObject]) -> None:
        self.nuclei = value

    @property
    def border_hosts(self) -> list[HostObject]:
        return self.border_nuclei

    @border_hosts.setter
    def border_hosts(self, value: list[HostObject]) -> None:
        self.border_nuclei = value

    @property
    def targets(self) -> list[TargetObject]:
        return self.parasites

    @targets.setter
    def targets(self, value: list[TargetObject]) -> None:
        self.parasites = value

    @property
    def host_labels(self) -> Optional[np.ndarray]:
        return self.nuclei_labels

    @host_labels.setter
    def host_labels(self, value: Optional[np.ndarray]) -> None:
        self.nuclei_labels = value

    def ensure_host_labels(
        self, config: ConfigValues | None = None
    ) -> Optional[np.ndarray]:
        return self.ensure_nuclei_labels(config)

    def ensure_nuclei_labels(
        self, config: ConfigValues | None = None
    ) -> Optional[np.ndarray]:
        """Return geometry-conforming labels, re-rasterizing a stale/missing cache."""
        if self.nuclei_labels is not None and self.labels_conform_to_geometry():
            return self.nuclei_labels
        shape = self._image_shape()
        self.invalidate_nuclei_labels()
        if shape is None:
            return None
        nuclei, border_nuclei = self.nuclei, self.border_nuclei
        if self.review_state and self.review_state.discarded_host_runs:
            archived = self.review_state.discarded_host_runs
            nuclei = [n for n in nuclei if n.id not in archived]
            border_nuclei = [n for n in border_nuclei if n.id not in archived]
        labels = rasterize_nuclei_labels(nuclei, border_nuclei, shape, config)
        self.nuclei_labels = labels
        return labels

    def _image_shape(self) -> Optional[tuple[int, int]]:
        if self.image_height > 0 and self.image_width > 0:
            return (int(self.image_height), int(self.image_width))
        if self.nuclei_labels is not None:
            return (int(self.nuclei_labels.shape[0]), int(self.nuclei_labels.shape[1]))
        return None

    def image_set(self) -> ImageSet:
        channels = {"ch1": self.ch1_path, "ch2": self.ch2_path}
        if self.ch4_path is not None:
            channels["ch4"] = self.ch4_path
        return ImageSet(
            sample_id=self.sample_id,
            metadata={
                "condition": self.condition,
                "field_label": self.field_label,
                "field_number": self.field_number,
                "timepoint": self.timepoint,
            },
            channels=channels,
        )

    def _apply_association_diagnostics(self, diag) -> None:
        self.r_mem_px = float(diag.r_mem_px)
        self.reference_info = dict(diag.reference_info)
        self.border_eval_state = str(diag.border_eval_state)
        self.membrane_unknown = bool(diag.membrane_unknown)
        self.border_warning = diag.border_warning

    def recompute_association(self, config: ConfigValues) -> FieldStats:
        """Re-assign amastigotes while preserving any active review state."""
        if self.review_state is not None:
            return self.review_state.recalculate(self, config)
        shape = self._image_shape()
        labels = self.ensure_nuclei_labels(config)
        stats, diag = associate_parasites_to_cells(
            self.nuclei,
            self.parasites,
            config,
            nuclei_labels=labels,
            border_nuclei=self.border_nuclei,
            return_diagnostics=True,
            image_shape=shape,
        )
        self.stats = stats
        self._apply_association_diagnostics(diag)
        return self.stats

    def recompute_stats_only(
        self, config: ConfigValues | None = None
    ) -> FieldStats:
        """Recompute stats without altering assignments, syncing label geometry."""
        self.ensure_nuclei_labels(config)
        if self.review_state is not None:
            return self.review_state.update_stats(self)
        self.stats = compute_stats(
            self.nuclei, self.parasites, border_hosts=self.border_nuclei
        )
        return self.stats

    def to_dict(self, config: ConfigValues | None = None) -> dict:
        self.ensure_nuclei_labels(
            self.applied_config if self.applied_config is not None else config
        )
        payload = {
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
            "image_width": int(self.image_width),
            "image_height": int(self.image_height),
            "r_mem_px": float(self.r_mem_px),
            "reference_info": dict(self.reference_info),
            "border_eval_state": self.border_eval_state,
            "membrane_unknown": bool(self.membrane_unknown),
            "border_warning": self.border_warning,
        }
        if self.nuclei_labels is not None:
            payload["label_map"] = pack_label_map(self.nuclei_labels)
        if self.review_state is not None:
            payload["review"] = self.review_state.to_dict()
        if self.applied_config is not None and (
            config is None or self.applied_config != config
        ):
            payload["applied_config"] = self.applied_config.to_dict()
        return payload

    @classmethod
    def from_dict(
        cls, d: dict, config: ConfigValues | None = None
    ) -> "ImageAnalysisResult":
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
        nuclei = [HostObject.from_dict(x) for x in d.get("nuclei", [])]
        border_nuclei = [HostObject.from_dict(x) for x in d.get("border_nuclei", [])]
        parasites = [TargetObject.from_dict(x) for x in d.get("parasites", [])]
        label_map = d.get("label_map")
        nuclei_labels = unpack_label_map(label_map) if label_map is not None else None
        image_height = int(d.get("image_height", 0) or 0)
        image_width = int(d.get("image_width", 0) or 0)
        if nuclei_labels is not None:
            if image_height <= 0:
                image_height = int(nuclei_labels.shape[0])
            if image_width <= 0:
                image_width = int(nuclei_labels.shape[1])
        applied_raw = d.get("applied_config")
        applied_config = None
        if applied_raw is not None:
            if not isinstance(applied_raw, dict):
                raise ValueError(
                    f"Image result 'applied_config' must be a JSON object, got {type(applied_raw).__name__}"
                )
            applied_config = ConfigValues.from_partial(CONFIG_SCHEMA, applied_raw)
        # Legacy sessions omit applied_config; the session config is then the
        # field's effective baseline.  Otherwise the field's own config governs
        # label rasterization, review rebuild, and later stage-diff baselines.
        effective_config = applied_config if applied_config is not None else config
        review_payload = d.get("review")
        review_state = None
        if review_payload is not None:
            review_state = ReviewState.from_dict(review_payload, TCRUZI_PROFILE)
            review_state.config = copy.deepcopy(effective_config)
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
            nuclei_labels=nuclei_labels,
            image_width=image_width,
            image_height=image_height,
            r_mem_px=float(d.get("r_mem_px", 0.0) or 0.0),
            reference_info=dict(d.get("reference_info") or {}),
            border_eval_state=str(d.get("border_eval_state", "") or ""),
            membrane_unknown=bool(d.get("membrane_unknown", False)),
            border_warning=d.get("border_warning"),
            applied_config=copy.deepcopy(effective_config),
        )
        if review_state is not None:
            # Bind first so legacy territory repair checks rasterize labels
            # with archived discarded footprints skipped.
            res.review_state = review_state
            review_state.validate_against(res)
            review_state.update_stats(res)
        else:
            res.recompute_stats_only(effective_config)
        return res


# Version 2 readers would drop archived masks on save, losing exact restoration.
SESSION_VERSION = 3
SUPPORTED_SESSION_VERSIONS = (1, 2, SESSION_VERSION)


@dataclass
class SessionData:
    """A full batch analysis session that can be saved/reloaded in the desktop GUI."""

    root_dir: str
    config: ConfigValues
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
            "results": [r.to_dict(config=self.config) for r in self.results],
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

        cfg = ConfigValues.from_partial(CONFIG_SCHEMA, cfg_raw)
        results: list[ImageAnalysisResult] = []
        for idx, raw_result in enumerate(results_raw):
            try:
                results.append(ImageAnalysisResult.from_dict(raw_result, cfg))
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
) -> ImageAnalysisResult:
    """Legacy result adapter over the generic core analysis pipeline."""
    cfg = config or DEFAULT_CONFIG
    image_shape = _legacy_shape_check(
        img_set, run_ch1=True, run_ch2=True, expected_shape=None
    )
    _legacy_validate_ch4(img_set, image_shape)
    core = _analyze_image_set_core(img_set, TCRUZI_PROFILE, cfg)
    assoc_diag = core.diagnostics.get("association")
    metrics = assoc_diag.metrics if assoc_diag is not None else {}
    shape = core.image_shape or (0, 0)
    return ImageAnalysisResult(
        sample_id=img_set.sample_id,
        condition=img_set.condition,
        field_label=img_set.field_label,
        field_number=img_set.field_number,
        timepoint=img_set.timepoint,
        ch1_path=img_set.ch1_path,
        ch2_path=img_set.ch2_path,
        ch4_path=img_set.ch4_path,
        nuclei=list(core.hosts),
        border_nuclei=list(core.border_hosts),
        parasites=list(core.targets),
        stats=core.stats,
        reviewed=False,
        nuclei_labels=core.host_labels,
        image_width=int(shape[1]),
        image_height=int(shape[0]),
        r_mem_px=float(metrics.get("r_mem_px", 0.0)),
        reference_info=dict(metrics.get("reference_info") or {}),
        border_eval_state=str(metrics.get("border_eval_state", "")),
        membrane_unknown=bool(metrics.get("membrane_unknown", False)),
        border_warning=metrics.get("border_warning"),
        applied_config=copy.deepcopy(cfg),
    )


def run_batch(
    root_dir: str | Path,
    config: ConfigValues | None = None,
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
    cfg = config or DEFAULT_CONFIG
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
