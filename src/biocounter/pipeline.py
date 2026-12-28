"""End-to-end analysis pipeline, batch runner, session JSON persistence, and CLI."""

from __future__ import annotations

import argparse
import base64
import copy
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Callable, Optional
import zlib

import numpy as np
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
from .nuclei import (
    NucleusDetection,
    extract_border_nuclei,
    rasterize_nuclei_labels,
    segment_nuclei,
)
from .overlay import render_overlay
from .parasites import ParasiteDetection, detect_parasites
from .review_state import ReviewState


def _put_varint(value: int, out: bytearray) -> None:
    while True:
        byte = value & 0x7F
        value >>= 7
        if value:
            out.append(byte | 0x80)
        else:
            out.append(byte)
            return


def _read_varint(raw: bytes, pos: int) -> tuple[int, int]:
    value = 0
    shift = 0
    while True:
        if pos >= len(raw):
            raise ValueError("Truncated label_map RLE payload")
        byte = raw[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7


def _zigzag_encode(value: int) -> int:
    return (value << 1) if value >= 0 else ((-value << 1) - 1)


def _zigzag_decode(value: int) -> int:
    return (value >> 1) if not (value & 1) else -((value + 1) >> 1)


def pack_label_map(labels: np.ndarray) -> dict:
    """Encode a 2D integer label map as deterministic RLE + zlib + base64."""
    arr = np.asarray(labels, dtype=np.int32)
    if arr.ndim != 2:
        raise ValueError(f"labels must be 2D, got shape {arr.shape}")
    h, w = int(arr.shape[0]), int(arr.shape[1])
    flat = arr.ravel()
    if flat.size == 0:
        values = np.zeros(0, dtype=np.int32)
        lengths = np.zeros(0, dtype=np.int64)
    else:
        changes = np.flatnonzero(flat[1:] != flat[:-1]) + 1
        starts = np.concatenate(([0], changes))
        ends = np.concatenate((changes, [flat.size]))
        values = flat[starts]
        lengths = ends - starts
    out = bytearray()
    _put_varint(len(values), out)
    for value in values.tolist():
        _put_varint(_zigzag_encode(int(value)), out)
    for length in lengths.tolist():
        _put_varint(int(length), out)
    data = base64.b64encode(zlib.compress(bytes(out), 9)).decode("ascii")
    return {"shape": [h, w], "encoding": "rle-zlib-b64", "data": data}


def unpack_label_map(payload: dict) -> np.ndarray:
    """Decode a label_map produced by :func:`pack_label_map`."""
    if not isinstance(payload, dict):
        raise ValueError("label_map must be a JSON object")
    shape = payload.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 2:
        raise ValueError("label_map.shape must be [height, width]")
    h, w = int(shape[0]), int(shape[1])
    if h < 0 or w < 0:
        raise ValueError("label_map.shape cannot be negative")
    try:
        raw = zlib.decompress(base64.b64decode(str(payload.get("data", ""))))
        pos = 0
        n_runs, pos = _read_varint(raw, pos)
        values = np.empty(n_runs, dtype=np.int32)
        lengths = np.empty(n_runs, dtype=np.int64)
        for idx in range(n_runs):
            encoded, pos = _read_varint(raw, pos)
            values[idx] = _zigzag_decode(encoded)
        for idx in range(n_runs):
            length, pos = _read_varint(raw, pos)
            lengths[idx] = length
        if pos != len(raw):
            raise ValueError("Trailing bytes in label_map RLE payload")
        total = int(lengths.sum()) if n_runs else 0
        if total != h * w:
            raise ValueError(
                f"label_map RLE total {total} does not match shape ({h}, {w})"
            )
        flat = np.repeat(values, lengths) if n_runs else np.zeros(0, dtype=np.int32)
        return flat.reshape((h, w)).astype(np.int32, copy=False)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"Invalid label_map payload: {exc}") from exc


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
    applied_config: Optional[DetectionConfig] = field(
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
        def _item(item: NucleusDetection) -> tuple:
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

    def ensure_nuclei_labels(
        self, config: DetectionConfig | None = None
    ) -> Optional[np.ndarray]:
        """Return geometry-conforming labels, re-rasterizing a stale/missing cache."""
        if self.nuclei_labels is not None and self.labels_conform_to_geometry():
            return self.nuclei_labels
        shape = self._image_shape()
        self.invalidate_nuclei_labels()
        if shape is None:
            return None
        nuclei, border_nuclei = self.nuclei, self.border_nuclei
        if self.review_state and self.review_state.discarded_nucleus_runs:
            archived = self.review_state.discarded_nucleus_runs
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
        return ImageSet(
            sample_id=self.sample_id,
            condition=self.condition,
            field_label=self.field_label,
            field_number=self.field_number,
            timepoint=self.timepoint,
            ch1_path=self.ch1_path,
            ch2_path=self.ch2_path,
            ch4_path=self.ch4_path,
        )

    def _apply_association_diagnostics(self, diag) -> None:
        self.r_mem_px = float(diag.r_mem_px)
        self.reference_info = dict(diag.reference_info)
        self.border_eval_state = str(diag.border_eval_state)
        self.membrane_unknown = bool(diag.membrane_unknown)
        self.border_warning = diag.border_warning

    def recompute_association(self, config: DetectionConfig) -> ImageStats:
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
        self, config: DetectionConfig | None = None
    ) -> ImageStats:
        """Recompute stats without altering assignments, syncing label geometry."""
        self.ensure_nuclei_labels(config)
        if self.review_state is not None:
            return self.review_state.update_stats(self)
        self.stats = compute_stats(
            self.nuclei, self.parasites, border_nuclei=self.border_nuclei
        )
        return self.stats

    def to_dict(self, config: DetectionConfig | None = None) -> dict:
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
        cls, d: dict, config: DetectionConfig | None = None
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
        nuclei = [NucleusDetection.from_dict(x) for x in d.get("nuclei", [])]
        border_nuclei = [NucleusDetection.from_dict(x) for x in d.get("border_nuclei", [])]
        parasites = [ParasiteDetection.from_dict(x) for x in d.get("parasites", [])]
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
            applied_config = DetectionConfig.from_dict(applied_raw)
        # Legacy sessions omit applied_config; the session config is then the
        # field's effective baseline.  Otherwise the field's own config governs
        # label rasterization, review rebuild, and later stage-diff baselines.
        effective_config = applied_config if applied_config is not None else config
        review_payload = d.get("review")
        review_state = None
        if review_payload is not None:
            review_state = ReviewState.from_dict(
                review_payload, copy.deepcopy(effective_config)
            )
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

        cfg = DetectionConfig.from_dict(cfg_raw)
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

    nuclei: Optional[list[NucleusDetection]] = None
    border_nuclei: Optional[list[NucleusDetection]] = None
    nuclei_labels: Optional[np.ndarray] = None
    parasites: Optional[list[ParasiteDetection]] = None
    image_shape: Optional[tuple[int, int]] = None


def detect_image_stages(
    img_set: ImageSet,
    config: DetectionConfig | None = None,
    *,
    run_ch1: bool = True,
    run_ch2: bool = True,
    expected_shape: tuple[int, int] | None = None,
) -> StageDetections:
    """Load only the required channels and run the requested CV stages."""
    cfg = config or DetectionConfig()
    ch1 = load_rgb_image(img_set.ch1_path) if run_ch1 else None
    ch2 = load_rgb_image(img_set.ch2_path) if run_ch2 else None

    if ch1 is not None and ch2 is not None:
        try:
            validate_image_shapes(ch1, ch2)
        except ValueError as exc:
            raise ValueError(
                f"Image shape mismatch for CH1 {img_set.ch1_path} {ch1.shape} vs "
                f"CH2 {img_set.ch2_path} {ch2.shape}: {exc}"
            ) from exc

    ref = ch1 if ch1 is not None else ch2
    image_shape = (
        (int(ref.shape[0]), int(ref.shape[1])) if ref is not None else expected_shape
    )
    if (
        expected_shape is not None
        and ref is not None
        and (int(ref.shape[0]), int(ref.shape[1])) != expected_shape
    ):
        channel_label = "CH1" if ch1 is not None else "CH2"
        channel_path = img_set.ch1_path if ch1 is not None else img_set.ch2_path
        raise ValueError(
            f"Image shape mismatch for {channel_label} {channel_path} "
            f"{(int(ref.shape[0]), int(ref.shape[1]))} vs existing field {expected_shape}"
        )
    if img_set.ch4_path is not None and image_shape is not None:
        with Image.open(img_set.ch4_path) as ch4_im:
            ch4_hw = (ch4_im.height, ch4_im.width)
        if ch4_hw != image_shape:
            raise ValueError(
                f"Image shape mismatch for CH4 {img_set.ch4_path} "
                f"{(ch4_hw[0], ch4_hw[1], 3)} vs field shape {image_shape}"
            )

    nuclei: Optional[list[NucleusDetection]] = None
    border_nuclei: Optional[list[NucleusDetection]] = None
    assoc_labels: Optional[np.ndarray] = None
    if ch1 is not None:
        nuclei, nuc_labels = segment_nuclei(ch1, cfg)
        border_nuclei, assoc_labels = extract_border_nuclei(
            nuc_labels, cfg, return_label_map=True
        )
    parasites = detect_parasites(ch2, cfg) if ch2 is not None else None
    return StageDetections(
        nuclei=nuclei,
        border_nuclei=border_nuclei,
        nuclei_labels=assoc_labels,
        parasites=parasites,
        image_shape=image_shape,
    )


def analyze_image_set(
    img_set: ImageSet,
    config: DetectionConfig | None = None,
) -> ImageAnalysisResult:
    """Run Phase 1 + Phase 2 CV pipeline on a single CH1/CH2 image set."""
    cfg = config or DetectionConfig()
    stages = detect_image_stages(img_set, cfg, run_ch1=True, run_ch2=True)
    assert stages.nuclei is not None
    assert stages.border_nuclei is not None
    assert stages.parasites is not None
    assert stages.image_shape is not None
    stats, assoc_diag = associate_parasites_to_cells(
        stages.nuclei,
        stages.parasites,
        cfg,
        nuclei_labels=stages.nuclei_labels,
        border_nuclei=stages.border_nuclei,
        return_diagnostics=True,
        image_shape=stages.image_shape,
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
        nuclei=stages.nuclei,
        border_nuclei=stages.border_nuclei,
        parasites=stages.parasites,
        stats=stats,
        reviewed=False,
        nuclei_labels=stages.nuclei_labels,
        image_width=int(stages.image_shape[1]),
        image_height=int(stages.image_shape[0]),
        r_mem_px=float(assoc_diag.r_mem_px),
        reference_info=dict(assoc_diag.reference_info),
        border_eval_state=str(assoc_diag.border_eval_state),
        membrane_unknown=bool(assoc_diag.membrane_unknown),
        border_warning=assoc_diag.border_warning,
        applied_config=copy.deepcopy(cfg),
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
