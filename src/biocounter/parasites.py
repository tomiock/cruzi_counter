"""Phase 1b: Traditional CV detection & flagellum classification of Trypanosoma cruzi from CH2."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter
from typing import Literal, Optional

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.measure import regionprops
from skimage.segmentation import watershed

from .core.config import ConfigValues
from .profiles.tcruzi.config import DEFAULT_CONFIG
from .profiles.tcruzi.io import extract_dominant_channel


ParasiteKind = Literal["amastigote", "trypomastigote", "extracellular"]
VALID_PARASITE_KINDS: tuple[ParasiteKind, ...] = (
    "amastigote",
    "trypomastigote",
    "extracellular",
)


@dataclass
class ParasiteDetection:
    """Single detected Trypanosoma cruzi parasite."""

    id: int  # 1-based
    x: float
    y: float
    kind: ParasiteKind  # "amastigote" (infected), "trypomastigote" (flagellated), "extracellular" (no flagellum, far from cell)
    core_area: int
    peak_intensity: float
    tail_length: float  # max distance of hysteresis mask from peak centroid (px)
    aspect_ratio: float
    solidity: float
    in_cluster: bool = False  # True if part of a multi-amastigote cluster (typical at 24hpi)
    assigned_cell_id: Optional[int] = None
    distance_to_nucleus: Optional[float] = None
    uncertain: bool = False  # Flagged for quick human verification
    manual: bool = False
    # Explicit border-excluded state (distinct from extracellular); None = counted normally.
    count_state: Optional[str] = None
    border_uncertain_reason: Optional[str] = None
    membrane_unknown: bool = False

    def to_dict(self) -> dict:
        payload = {
            "id": self.id,
            "x": float(self.x),
            "y": float(self.y),
            "kind": self.kind,
            "core_area": int(self.core_area),
            "peak_intensity": float(self.peak_intensity),
            "tail_length": float(self.tail_length),
            "aspect_ratio": float(self.aspect_ratio),
            "solidity": float(self.solidity),
            "in_cluster": bool(self.in_cluster),
            "assigned_cell_id": self.assigned_cell_id,
            "distance_to_nucleus": (
                None if self.distance_to_nucleus is None else float(self.distance_to_nucleus)
            ),
            "uncertain": bool(self.uncertain),
            "manual": bool(self.manual),
        }
        if self.count_state is not None:
            payload["count_state"] = self.count_state
        if self.border_uncertain_reason is not None:
            payload["border_uncertain_reason"] = self.border_uncertain_reason
        if self.membrane_unknown:
            payload["membrane_unknown"] = True
        return payload

    @classmethod
    def from_dict(cls, d: dict) -> "ParasiteDetection":
        kind = d["kind"]
        if kind not in VALID_PARASITE_KINDS:
            raise ValueError(
                f"Invalid parasite kind {kind!r}; expected one of "
                f"{', '.join(VALID_PARASITE_KINDS)}"
            )
        return cls(
            id=int(d["id"]),
            x=float(d["x"]),
            y=float(d["y"]),
            kind=kind,
            core_area=int(d.get("core_area", 40)),
            peak_intensity=float(d.get("peak_intensity", 80.0)),
            tail_length=float(d.get("tail_length", 8.0)),
            aspect_ratio=float(d.get("aspect_ratio", 1.2)),
            solidity=float(d.get("solidity", 0.9)),
            in_cluster=bool(d.get("in_cluster", False)),
            assigned_cell_id=d.get("assigned_cell_id"),
            distance_to_nucleus=d.get("distance_to_nucleus"),
            uncertain=bool(d.get("uncertain", False)),
            manual=bool(d.get("manual", False)),
            count_state=d.get("count_state"),
            border_uncertain_reason=d.get("border_uncertain_reason"),
            membrane_unknown=bool(d.get("membrane_unknown", False)),
        )


@dataclass
class ParasiteDiagnostics:
    """Optional low-cost diagnostics for the parasite detection stage."""

    sigma_noise: float = 0.0
    core_threshold: float = 0.0
    tail_threshold: float = 0.0
    n_core_cc: int = 0
    n_peaks: int = 0
    n_multi_peak_cc: int = 0
    n_candidates: int = 0
    n_clusters: int = 0
    n_collapse: int = 0
    n_detections: int = 0
    ms: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


def detect_parasites(
    ch2_rgb: np.ndarray,
    config: ConfigValues | None = None,
    return_diagnostics: bool = False,
) -> list[ParasiteDetection] | tuple[list[ParasiteDetection], ParasiteDiagnostics]:
    """Detect T. cruzi bodies in CH2, split dense clusters, and classify flagella.

    Pipeline:
      1. Smooth background subtraction to remove autofluorescence/vignetting.
      2. Dual-threshold hysteresis:
         - High threshold (`core_mask`) isolates bright parasite bodies.
         - Low threshold (`tail_mask`, connected to `core_mask`) captures faint flagella/tails.
      3. Peak-local-max watershed on `core_mask` splits dense 24hpi amastigote halos into individuals.
      4. Isolated parasites (1 core peak in a tail component) are classified as flagellated
         (`trypomastigote`) vs round (`amastigote`) using tail reach, aspect ratio, major axis,
         and solidity—conservatively tuned to avoid false-positive infections.
    """
    t0 = perf_counter()
    cfg = config or DEFAULT_CONFIG
    gray = extract_dominant_channel(ch2_rgb)
    h, w = gray.shape

    # 1. Background subtraction
    bg = cv2.GaussianBlur(gray, (0, 0), sigmaX=cfg.parasite_bg_sigma, sigmaY=cfg.parasite_bg_sigma)
    fg = np.maximum(gray - bg, 0.0)
    fg_smooth = cv2.GaussianBlur(
        fg, (0, 0), sigmaX=cfg.parasite_split_smooth_sigma, sigmaY=cfg.parasite_split_smooth_sigma
    )

    # Robust noise estimate on lower 80% of pixels (CH2 is mostly dark background)
    low_vals = fg_smooth[fg_smooth <= np.percentile(fg_smooth, 80)]
    med = float(np.median(low_vals)) if low_vals.size else 0.0
    mad = float(np.median(np.abs(low_vals - med))) if low_vals.size else 0.5
    sigma_noise = max(1.4826 * mad, 0.5)

    core_thresh = max(cfg.parasite_core_min_intensity, med + cfg.parasite_core_snr * sigma_noise)
    tail_thresh = max(cfg.parasite_tail_min_intensity, med + cfg.parasite_tail_snr * sigma_noise)
    diag = ParasiteDiagnostics(
        sigma_noise=float(sigma_noise),
        core_threshold=float(core_thresh),
        tail_threshold=float(tail_thresh),
    )

    core_mask = fg_smooth > core_thresh
    if not np.any(core_mask):
        diag.ms = (perf_counter() - t0) * 1000.0
        if return_diagnostics:
            return [], diag
        return []

    # Clean tiny 1-2px hot pixels from core mask
    k3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    core_mask = cv2.morphologyEx(core_mask.astype(np.uint8), cv2.MORPH_OPEN, k3) > 0
    if not np.any(core_mask):
        diag.ms = (perf_counter() - t0) * 1000.0
        if return_diagnostics:
            return [], diag
        return []

    # Low-threshold mask for faint flagella/tails (gentle closing to bridge 1-2px gaps in thin tails)
    raw_tail_mask = fg_smooth > tail_thresh
    raw_tail_mask = cv2.morphologyEx(raw_tail_mask.astype(np.uint8), cv2.MORPH_CLOSE, k3) > 0
    raw_tail_mask = raw_tail_mask | core_mask

    # Keep only low-threshold connected components that touch at least one core pixel
    tail_labels, n_tail = ndi.label(raw_tail_mask, structure=np.ones((3, 3), dtype=int))
    touched_ids = np.unique(tail_labels[core_mask])
    touched_ids = touched_ids[touched_ids > 0]
    keep_lut = np.zeros(n_tail + 1, dtype=bool)
    keep_lut[touched_ids] = True
    tail_mask = keep_lut[tail_labels]
    tail_labels = np.where(tail_mask, tail_labels, 0)

    # 2. Split dense amastigote clusters using intensity peaks inside core_mask
    core_cc, n_core_cc = ndi.label(core_mask)
    diag.n_core_cc = int(n_core_cc)

    peaks = peak_local_max(
        fg_smooth,
        min_distance=cfg.parasite_split_min_distance,
        threshold_abs=cfg.parasite_min_peak_intensity,
        labels=core_mask.astype(np.int32),
    )
    diag.n_peaks = int(len(peaks))
    if return_diagnostics and len(peaks) > 0:
        peak_cc = core_cc[peaks[:, 0], peaks[:, 1]]
        _, peak_counts = np.unique(peak_cc[peak_cc > 0], return_counts=True)
        diag.n_multi_peak_cc = int(np.sum(peak_counts > 1))

    markers = np.zeros((h, w), dtype=np.int32)
    for idx, (r, c) in enumerate(peaks, start=1):
        markers[r, c] = idx

    # Ensure every bright core component without a detected peak still gets one if above min_peak_intensity
    next_id = len(peaks) + 1
    for cc_id in range(1, n_core_cc + 1):
        m = core_cc == cc_id
        if not np.any(markers[m]):
            max_val = float(fg_smooth[m].max())
            if max_val >= cfg.parasite_min_peak_intensity:
                sub = np.where(m, fg_smooth, -1.0)
                rm, cm = np.unravel_index(int(np.argmax(sub)), sub.shape)
                markers[rm, cm] = next_id
                next_id += 1

    if next_id == 1:
        diag.ms = (perf_counter() - t0) * 1000.0
        if return_diagnostics:
            return [], diag
        return []

    core_labels = watershed(-fg_smooth, markers, mask=core_mask)

    # Map each tail component -> list of core regions inside it
    core_props = regionprops(core_labels, intensity_image=fg)
    tail_props_map = {p.label: p for p in regionprops(tail_labels, intensity_image=fg)}

    tail_to_cores: dict[int, list] = {}
    for cp in core_props:
        if cp.area < cfg.parasite_min_area:
            continue
        if float(cp.intensity_max) < cfg.parasite_min_peak_intensity:
            continue
        cy, cx = cp.centroid
        t_id = int(tail_labels[int(round(cy)), int(round(cx))])
        if t_id == 0:
            # Fallback to any pixel of cp
            coords = cp.coords
            t_vals = tail_labels[coords[:, 0], coords[:, 1]]
            nonzero = t_vals[t_vals > 0]
            t_id = int(nonzero[0]) if nonzero.size else 0
        tail_to_cores.setdefault(t_id, []).append(cp)
        diag.n_candidates += 1

    detections: list[ParasiteDetection] = []
    for t_id, cores in tail_to_cores.items():
        tp = tail_props_map.get(t_id)

        # Guard against a single bright trypomastigote whose undulating flagellum produces
        # 2-3 secondary peaks along a long thin filament: if the enclosing tail mask is
        # strongly filamentous (high aspect ratio, low fill), collapse it to 1 trypomastigote.
        if tp is not None and 2 <= len(cores) <= 3:
            tp_major = float(tp.axis_major_length)
            tp_minor = max(float(tp.axis_minor_length), 1.0)
            tp_aspect = tp_major / tp_minor
            brightest = max(cores, key=lambda c: float(c.intensity_max))
            by, bx = brightest.centroid
            coords = tp.coords
            dists = np.hypot(coords[:, 0] - by, coords[:, 1] - bx)
            t_len = float(dists.max()) if dists.size else 0.0
            enc_fill = float(tp.area) / max(float(np.pi * t_len * t_len), 1.0)
            if tp_aspect >= 2.8 and enc_fill <= 0.30 and t_len >= cfg.flagellum_max_tail_length:
                diag.n_collapse += 1
                detections.append(
                    ParasiteDetection(
                        id=0,
                        x=float(bx),
                        y=float(by),
                        kind="trypomastigote",
                        core_area=int(brightest.area),
                        peak_intensity=float(brightest.intensity_max),
                        tail_length=t_len,
                        aspect_ratio=tp_aspect,
                        solidity=float(tp.solidity),
                        in_cluster=False,
                        uncertain=False,
                        manual=False,
                    )
                )
                continue

        is_cluster = len(cores) >= 2
        if is_cluster:
            diag.n_clusters += 1

        for cp in cores:
            cy, cx = cp.centroid
            peak_val = float(cp.intensity_max)
            core_area = int(cp.area)

            if is_cluster or tp is None:
                # Inside a multi-body cluster (e.g., 24hpi intracellular amastigote cluster)
                # Compute local core shape metrics
                major = float(cp.axis_major_length)
                minor = max(float(cp.axis_minor_length), 1.0)
                aspect = major / minor
                solidity = float(cp.solidity)
                tail_len = major * 0.5
                kind: ParasiteKind = "amastigote"
                uncertain = False
            else:
                # Single isolated parasite: analyze full hysteresis mask (body + tail)
                major = float(tp.axis_major_length)
                minor = max(float(tp.axis_minor_length), 1.0)
                aspect = major / minor
                solidity = float(tp.solidity)

                # Maximum Euclidean reach from bright body centroid to any pixel of the tail mask
                coords = tp.coords  # (N, 2) as (row, col)
                dists = np.hypot(coords[:, 0] - cy, coords[:, 1] - cx)
                tail_len = float(dists.max()) if dists.size else 0.0
                enclosing_fill = float(tp.area) / max(float(np.pi * tail_len * tail_len), 1.0)
                tail_area_ratio = float(tp.area) / max(float(core_area), 1.0)

                # Separate true flagella from bright circular optical halos:
                # A circular bright amastigote has high solidity (~0.93-0.98) and high enclosing_fill (~0.65-0.95).
                # A flagellated trypomastigote has a thin asymmetric protrusion -> low enclosing_fill,
                # high aspect ratio, or low solidity (for curved tails).
                non_circular = (
                    enclosing_fill <= cfg.flagellum_max_enclosing_fill
                    or aspect >= cfg.flagellum_max_aspect_ratio
                    or solidity <= cfg.flagellum_min_solidity
                )

                has_flagellum = (
                    (tail_len >= cfg.flagellum_max_tail_length and non_circular)
                    or (aspect >= cfg.flagellum_max_aspect_ratio and major >= 22.0)
                    or (major >= cfg.flagellum_max_major_axis and enclosing_fill <= 0.50)
                    or (solidity <= cfg.flagellum_min_solidity and tail_len >= 18.0)
                    or (tail_area_ratio >= cfg.flagellum_tail_area_ratio and aspect >= 2.0)
                )

                if has_flagellum:
                    kind = "trypomastigote"
                    # Flag short/borderline trypomastigotes for quick human check
                    uncertain = tail_len < cfg.flagellum_max_tail_length * 1.4 and aspect < 2.8
                else:
                    kind = "amastigote"
                    # Flag slightly elongated or curved amastigotes for quick human check
                    uncertain = (
                        (tail_len >= cfg.flagellum_max_tail_length * 0.85 and enclosing_fill <= 0.55)
                        or aspect >= 1.85
                        or solidity <= 0.86
                    )

            detections.append(
                ParasiteDetection(
                    id=0,
                    x=float(cx),
                    y=float(cy),
                    kind=kind,
                    core_area=core_area,
                    peak_intensity=peak_val,
                    tail_length=tail_len,
                    aspect_ratio=aspect,
                    solidity=solidity,
                    in_cluster=is_cluster,
                    uncertain=uncertain,
                    manual=False,
                )
            )

    # Sort deterministically and assign 1-based IDs
    detections.sort(key=lambda p: (int(p.y // 80), p.x))
    for i, det in enumerate(detections, start=1):
        det.id = i

    diag.n_detections = int(len(detections))
    diag.ms = (perf_counter() - t0) * 1000.0
    if return_diagnostics:
        return detections, diag
    return detections
